// exact_gpu.cc — see exact_gpu.hh. The GPU half exists only when the build has
// vk_compute (VKC_AVAILABLE); the CPU half is always here.
#include "exact_gpu.hh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(VKC_AVAILABLE)
#include "vkc/context.hh"
#include "vkc/device.hh"
#include "vkc/graph.hh"
#include "vkc/stream.hh"
#endif

namespace vfe::exact {

namespace {

using Clock = std::chrono::steady_clock;
double msSince(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

// Budgets per batch: same order as GlyphBaker's (bounded scratch, not a design limit).
constexpr uint32_t kMaxEdges = 3u << 20;       // 1/2048 px flattening makes ~4x the edges of 1/128 px
constexpr uint32_t kMaxCells = 8192;
constexpr uint32_t kMaxSegs = 1u << 20;        // curve threads in one batch (cached or not)
constexpr uint32_t kScratchSegs = 1u << 18;    // curves uploaded for ONE batch (cells without a cached glyph)
constexpr uint32_t kTableSegs = 1u << 20;      // curve table: [0, kPersistSegs) persistent, then the batch scratch
constexpr uint32_t kAccInts = 24u << 20;
constexpr uint32_t kCovBytes = 48u << 20;

struct Batch {
  std::vector<uint32_t> cellIdx, accOff, covOff;
  uint32_t accInts = 0, covBytes = 0, segCount = 0, scratchCount = 0, edgeBound = 0;
};

uint32_t cellAccInts(const Cell& c) { return (uint32_t)(c.w + 1) * (uint32_t)c.h; }
uint32_t cellCovBytes(const Cell& c) { return (((uint32_t)c.w + 3u) & ~3u) * (uint32_t)c.h; }  // 4-aligned: rows are multiples of 4

// Splits cells into batches that fit the scratch budgets. `edges[i]` is the
// number of edges cell i flattens to. False (with *why) if a single cell cannot fit.
bool planBatches(const std::vector<Cell>& cells, const std::vector<uint32_t>& edges, const std::vector<uint8_t>& cached,
                 std::vector<Batch>& out, std::string* why) {
  out.clear();
  Batch cur;
  for (uint32_t i = 0; i < cells.size(); ++i) {
    const Cell& c = cells[i];
    if (c.w <= 0 || c.h <= 0 || !c.segs) {
      if (why) *why = "cell with no size or no curves";
      return false;
    }
    const uint32_t a = cellAccInts(c), cb = cellCovBytes(c), ns = (uint32_t)c.segs->size(), nu = cached[i] ? 0u : ns;
    if (a > kAccInts || cb > kCovBytes || edges[i] > kMaxEdges || ns > kMaxSegs || nu > kScratchSegs) {
      if (why) *why = "a single cell exceeds the batch budget";
      return false;
    }
    if (cur.cellIdx.size() >= kMaxCells || cur.accInts + a > kAccInts || cur.covBytes + cb > kCovBytes ||
        cur.edgeBound + edges[i] > kMaxEdges || cur.segCount + ns > kMaxSegs || cur.scratchCount + nu > kScratchSegs) {
      out.push_back(std::move(cur));
      cur = Batch{};
    }
    cur.cellIdx.push_back(i);
    cur.accOff.push_back(cur.accInts);
    cur.covOff.push_back(cur.covBytes);
    cur.accInts += a; cur.covBytes += cb; cur.segCount += ns; cur.scratchCount += nu; cur.edgeBound += edges[i];
  }
  if (!cur.cellIdx.empty()) out.push_back(std::move(cur));
  return true;
}

// 12 floats per curve: 4 points (x,y), the kind as raw bits, then padding (the kernel's record).
void packSeg(const Seg& s, std::vector<float>& out) {
  float d[12];
  d[0] = s.p[0][0]; d[1] = s.p[0][1]; d[2] = s.p[1][0]; d[3] = s.p[1][1];
  d[4] = s.p[2][0]; d[5] = s.p[2][1]; d[6] = s.p[3][0]; d[7] = s.p[3][1];
  const uint32_t kind = s.kind, zero = 0;
  std::memcpy(d + 8, &kind, 4); std::memcpy(d + 9, &zero, 4);
  d[10] = d[11] = 0.0f;
  out.insert(out.end(), d, d + 12);
}

void cpuBatch(const std::vector<Cell>& cells, const Batch& b, std::vector<std::vector<uint8_t>>& out,
              std::vector<AreaEdge>& scratch, std::vector<int32_t>& acc) {
  for (uint32_t i : b.cellIdx) {
    const Cell& c = cells[i];
    rasterize(*c.segs, c.xf, c.w, c.h, out[i], acc, scratch);
  }
}

}  // namespace

#if defined(VKC_AVAILABLE)

struct Rasterizer::Gpu {
  vkc::Device* dev = nullptr;
  bool bda = false;
  double msUpload = 0, msGpu = 0;  // accumulated by runBatch, copied into Stats by the caller
  uint64_t cachedCells = 0, uploadedCells = 0;
  struct Run { uint32_t base, count; std::vector<std::pair<uint32_t, uint32_t>> edgesByScale; };  // edge count per quantized scale
  std::vector<Run> registry;       // glyph id -> its run in the curve table
  uint32_t persistEnd = 0;
  std::vector<uint32_t> flatSpv, areaSpv, resolveSpv;
  std::unique_ptr<vkc::Kernel> kFlatten, kArea, kResolve;
  std::unique_ptr<vkc::Buffer> edges, edgeCell, acc, ctr, ctrRead, segs, cells, xf, covHost, covDev;
  // Declared after the buffers and kernels, so they are destroyed before them.
  std::unique_ptr<vkc::Stream> stream;
  struct Pipe {
    std::unique_ptr<vkc::CompiledGraph> graph;
    vkc::NodeId flatten = 0, area = 0, resolve = 0;
  } hostPipe, devPipe;

  static bool load(AssetReader& assets, const char* path, std::vector<uint32_t>& words, std::string* why) {
    std::vector<uint8_t> bytes;
    if (!assets.read(path, bytes) || bytes.size() < 20 || bytes.size() % 4) {
      if (why) *why = std::string("cannot read kernel ") + path;
      return false;
    }
    words.resize(bytes.size() / 4);
    std::memcpy(words.data(), bytes.data(), bytes.size());
    return true;
  }

  bool makeKernel(const char* name, const std::vector<uint32_t>& words, std::unique_ptr<vkc::Kernel>& out, std::string* why) {
    vkc::KernelSet set;
    set.name = name;
    vkc::KernelVariant v;
    v.name = "slang";
    v.code = {words.data(), words.size()};
    v.push_constant_bytes = 16;
    v.storage_buffers = 8;
    v.precision = vkc::Precision::Strict;  // compiled with -fp-mode precise: no fused multiply-add
    v.local_size[0] = 64;
    if ((std::string(name) == "exact_flatten" || std::string(name) == "exact_area") && dev->capabilities().int64) v.needs.int64 = true;  // the parity kernels
    set.variants.push_back(std::move(v));
    auto r = dev->create_kernel(set);
    if (!r.ok()) { if (why) *why = std::string(name) + ": " + r.status().message; return false; }
    out = std::move(r.value());
    return true;
  }

  bool makeBuf(std::unique_ptr<vkc::Buffer>& out, size_t bytes, vkc::MemoryKind kind, uint32_t extraUsage,
               const char* name, std::string* why) {
    vkc::BufferDesc d;
    d.size = bytes;
    d.memory = kind;
    d.usage = vkc::kStorage | vkc::kTransferSrc | vkc::kTransferDst | extraUsage;
    d.debug_name = name;
    auto r = dev->create_buffer(d);
    if (!r.ok()) { if (why) *why = std::string("buffer ") + name + ": " + r.status().message; return false; }
    out = std::move(r.value());
    return true;
  }

  bool makePipe(Pipe& p, vkc::Buffer& cov, std::string* why) {
    using vkc::Access;
    // All three kernels bind the same 8 buffers (bindings 0..7); the access
    // each one really needs is what lets vk_compute order them correctly.
    auto uses = [&](Access aEdges, Access aEdgeCell, Access aAcc, Access aCov, Access aCtr) {
      return std::vector<vkc::BufferUse>{
          {edges.get(), aEdges}, {edgeCell.get(), aEdgeCell}, {cells.get(), Access::Read}, {acc.get(), aAcc},
          {&cov, aCov}, {segs.get(), Access::Read}, {ctr.get(), aCtr}, {xf.get(), Access::Read}};
    };
    vkc::Graph g;
    const vkc::NodeId clr = g.fill(*ctr, 0, 16, 0);
    const uint32_t push[4] = {0, 0, 0, 0};
    p.flatten = g.dispatch(*kFlatten, {1, 1, 1}, uses(Access::Write, Access::Write, Access::Read, Access::Read, Access::ReadWrite), push, 16, {clr});
    p.area = g.dispatch(*kArea, {1, 1, 1}, uses(Access::Read, Access::Read, Access::ReadWrite, Access::Read, Access::Read), push, 16, {p.flatten});
    p.resolve = g.dispatch(*kResolve, {1, 1, 1}, uses(Access::Read, Access::Read, Access::ReadWrite, Access::Write, Access::Read), push, 16, {p.area});
    g.copy(*ctr, 0, *ctrRead, 0, 16, {p.flatten});
    auto r = dev->compile(g);
    if (!r.ok()) { if (why) *why = "compile graph: " + r.status().message; return false; }
    p.graph = std::move(r.value());
    return true;
  }

  bool ensureDevPipe(std::string* why) {
    if (devPipe.graph) return true;
    if (!bda) { if (why) *why = "the device was imported without buffer_device_address"; return false; }
    if (!makeBuf(covDev, kCovBytes, vkc::MemoryKind::DeviceLocal, vkc::kDeviceAddress, "exact.cov.device", why)) return false;
    return makePipe(devPipe, *covDev, why);
  }

  // One batch on the GPU. `overflow` is set (and true returned) when the edge
  // list ran out: the caller then redoes the batch on the CPU. False on error.
  bool runBatch(Pipe& p, const std::vector<Cell>& cs, const Batch& b, float boundScale, bool& overflow, std::string* why) {
    overflow = false;
    const auto tUp = Clock::now();
    const uint32_t nCells = (uint32_t)b.cellIdx.size();
    std::vector<uint32_t> cd(8 * (size_t)nCells);
    std::vector<float> xfv(8 * (size_t)nCells), sg;
    sg.reserve(12 * (size_t)b.scratchCount);
    uint32_t threads = 0, maxH = 0, scratchUsed = 0;
    for (uint32_t k = 0; k < nCells; ++k) {
      const Cell& c = cs[b.cellIdx[k]];
      const uint32_t ns = (uint32_t)c.segs->size();
      uint32_t base;
      if (c.glyph != kNoGlyph && c.glyph < registry.size() && registry[c.glyph].count == ns) {
        base = registry[c.glyph].base;           // already on the GPU
        ++cachedCells;
      } else {
        base = kPersistSegs + scratchUsed;       // uploaded for this call
        scratchUsed += ns;
        ++uploadedCells;
        for (const Seg& s : *c.segs) packSeg(s, sg);
      }
      cd[8 * k + 0] = (uint32_t)c.w; cd[8 * k + 1] = (uint32_t)c.h; cd[8 * k + 2] = b.accOff[k]; cd[8 * k + 3] = b.covOff[k];
      cd[8 * k + 4] = base; cd[8 * k + 5] = ns; cd[8 * k + 6] = threads; cd[8 * k + 7] = 0;
      threads += ns;
      xfv[8 * k + 0] = c.xf.a; xfv[8 * k + 1] = c.xf.b; xfv[8 * k + 2] = c.xf.c; xfv[8 * k + 3] = c.xf.d;
      xfv[8 * k + 4] = c.xf.tx; xfv[8 * k + 5] = c.xf.ty;
      maxH = std::max(maxH, (uint32_t)c.h);
    }
    auto bad = [&](const vkc::Status& st, const char* what) {
      if (why) *why = std::string(what) + ": " + st.message;
      return false;
    };
    vkc::Status st;
    if (!(st = dev->upload(*cells, cd.data(), cd.size() * 4)).ok()) return bad(st, "upload cells");
    if (!(st = dev->upload(*xf, xfv.data(), xfv.size() * 4)).ok()) return bad(st, "upload matrices");
    if (!sg.empty() && !(st = dev->upload(*segs, sg.data(), sg.size() * 4, (size_t)kPersistSegs * 48)).ok()) return bad(st, "upload curves");

    msUpload += msSince(tUp);
    // vk_compute has no indirect dispatch, so the area pass is dispatched over an
    // upper bound (the CPU's exact step count plus slack for a float rounding
    // difference at a step boundary); the kernel reads the real count itself.
    // The flatten kernel refuses edges past the bound and flags it: never silent.
    const uint32_t bound = std::min<uint32_t>(kMaxEdges, (uint32_t)((float)b.edgeBound * boundScale) + b.segCount / 8 + 64);
    const uint32_t push[4] = {nCells, threads, bound, 0};
    auto ceil64 = [](uint32_t n) { return (n + 63u) / 64u; };
    if (!(st = p.graph->set_push(p.flatten, push, 16)).ok() || !(st = p.graph->set_push(p.area, push, 16)).ok() ||
        !(st = p.graph->set_push(p.resolve, push, 16)).ok())
      return bad(st, "set_push");
    if (!(st = p.graph->set_groups(p.flatten, {ceil64(threads), 1, 1})).ok() ||
        !(st = p.graph->set_groups(p.area, {ceil64(bound), 1, 1})).ok() ||
        !(st = p.graph->set_groups(p.resolve, {ceil64(maxH), nCells, 1})).ok())
      return bad(st, "set_groups");
    const auto tGpu = Clock::now();
    auto t = stream->submit(*p.graph);
    if (!t.ok()) return bad(t.status(), "submit");
    if (!(st = stream->wait(t.value())).ok()) return bad(st, "wait");
    msGpu += msSince(tGpu);
    uint32_t ctrv[4] = {};
    if (!(st = dev->download(*ctrRead, ctrv, 16)).ok()) return bad(st, "download counters");
    overflow = ctrv[1] != 0 || ctrv[0] > bound;
    return true;
  }
};

namespace {
// Unpacks cell k of a batch from the GPU's packed rows (stride = w rounded up to 4).
void unpack(const std::vector<uint8_t>& packed, const Cell& c, uint32_t covOff, std::vector<uint8_t>& out) {
  const uint32_t stride = ((uint32_t)c.w + 3u) & ~3u;
  out.resize((size_t)c.w * c.h);
  for (int y = 0; y < c.h; ++y) std::memcpy(&out[(size_t)y * c.w], &packed[covOff + (size_t)y * stride], (size_t)c.w);
}
}  // namespace

#else
struct Rasterizer::Gpu {};
#endif

namespace {
#if defined(VKC_AVAILABLE)
// Which cells' curves are already in the GPU table (and still describe the same number of curves).
std::vector<uint8_t> cachedFlags(const Rasterizer::Gpu* g, const std::vector<Cell>& cells) {
  std::vector<uint8_t> f(cells.size(), 0);
  if (!g) return f;
  for (size_t i = 0; i < cells.size(); ++i)
    f[i] = cells[i].glyph != kNoGlyph && cells[i].glyph < g->registry.size() && cells[i].segs &&
           g->registry[cells[i].glyph].count == cells[i].segs->size();
  return f;
}
#else
std::vector<uint8_t> cachedFlags(const void*, const std::vector<Cell>& cells) { return std::vector<uint8_t>(cells.size(), 0); }
#endif
}  // namespace


namespace {
// Edges a cell flattens to. The count depends on the matrix only through its SCALE when the matrix is a
// similarity (rotation x uniform scale: second differences keep their length), so a registered glyph's count
// is remembered per quantized scale and reused for any rotation/translation. The count is only used to size
// the dispatch bound (plus slack) and the batch budget: a rounding difference at a step boundary is caught by
// the overflow flag and redone on the CPU, so a reused count can cost time but never correctness.
uint32_t exactEdgeCount(Rasterizer::Gpu* g, const Cell& c, bool cached) {
  auto count = [&]() { uint32_t n = 0; if (c.segs) for (const Seg& s : *c.segs) n += (uint32_t)segSteps(s, c.xf); return n; };
#if defined(VKC_AVAILABLE)
  if (g && cached) {
    const float s2 = c.xf.a * c.xf.a + c.xf.b * c.xf.b;
    const float t2 = c.xf.c * c.xf.c + c.xf.d * c.xf.d;
    const float dot = c.xf.a * c.xf.c + c.xf.b * c.xf.d;
    if (s2 > 0 && std::fabs(t2 - s2) <= 1e-5f * s2 && std::fabs(dot) <= 1e-5f * s2) {
      uint32_t bits; std::memcpy(&bits, &s2, 4);
      bits &= ~0xFFu;   // ~2^-15 relative: rotations of one scale share a key
      auto& run = g->registry[c.glyph];
      for (const auto& e : run.edgesByScale) if (e.first == bits) return e.second;
      const uint32_t n = count();
      if (run.edgesByScale.size() < 16) run.edgesByScale.push_back({bits, n});
      return n;
    }
  }
#else
  (void)g; (void)cached;
#endif
  return count();
}
}  // namespace

Rasterizer::Rasterizer() = default;
Rasterizer::~Rasterizer() = default;

Rasterizer::Backend Rasterizer::backend() const { return gpu_ ? Backend::Gpu : Backend::Cpu; }

bool Rasterizer::deviceOutputAvailable() const {
#if defined(VKC_AVAILABLE)
  return gpu_ && gpu_->bda;
#else
  return false;
#endif
}

bool Rasterizer::initGpu(vkc::Device* device, AssetReader& assets, std::string* why) {
#if defined(VKC_AVAILABLE)
  gpu_.reset();
  if (!device) { if (why) *why = "no device given: using the CPU"; return false; }
  auto g = std::make_unique<Gpu>();
  g->dev = device;
  g->bda = device->capabilities().buffer_device_address;
  // The flatten kernel that equals the CPU model bit for bit needs 64-bit integers; without them the legacy kernel
  // (the GPU's own division and square root) is used and the edges can differ from the CPU's in the last bits.
  const char* flatName = device->capabilities().int64 ? "shaders/exact_flatten_vkc.spv" : "shaders/exact_flatten_vkc_legacy.spv";
  if (!Gpu::load(assets, flatName, g->flatSpv, why) ||
      !Gpu::load(assets, device->capabilities().int64 ? "shaders/exact_area_vkc.spv" : "shaders/exact_area_vkc_legacy.spv", g->areaSpv, why) ||
      !Gpu::load(assets, "shaders/exact_resolve_vkc.spv", g->resolveSpv, why))
    return false;
  if (!g->makeKernel("exact_flatten", g->flatSpv, g->kFlatten, why) || !g->makeKernel("exact_area", g->areaSpv, g->kArea, why) ||
      !g->makeKernel("exact_resolve", g->resolveSpv, g->kResolve, why))
    return false;
  using MK = vkc::MemoryKind;
  if (!g->makeBuf(g->edges, (size_t)kMaxEdges * 16, MK::DeviceLocal, 0, "exact.edges", why) ||
      !g->makeBuf(g->edgeCell, (size_t)kMaxEdges * 4, MK::DeviceLocal, 0, "exact.edgeCell", why) ||
      !g->makeBuf(g->acc, (size_t)kAccInts * 4, MK::DeviceLocal, 0, "exact.acc", why) ||
      !g->makeBuf(g->ctr, 16, MK::DeviceLocal, 0, "exact.ctr", why) ||
      !g->makeBuf(g->ctrRead, 16, MK::Readback, 0, "exact.ctrRead", why) ||
      !g->makeBuf(g->segs, (size_t)kTableSegs * 48, MK::Upload, 0, "exact.curves", why) ||
      !g->makeBuf(g->cells, (size_t)kMaxCells * 32, MK::Upload, 0, "exact.cells", why) ||
      !g->makeBuf(g->xf, (size_t)kMaxCells * 32, MK::Upload, 0, "exact.xf", why) ||
      !g->makeBuf(g->covHost, kCovBytes, MK::Readback, 0, "exact.cov.host", why))
    return false;
  auto sr = device->create_stream();
  if (!sr.ok()) { if (why) *why = "create_stream: " + sr.status().message; return false; }
  g->stream = std::move(sr.value());
  // The accumulator must start at zero; afterwards the resolve kernel zeroes
  // every cell it consumes, so it never needs clearing again.
  {
    vkc::Graph z;
    z.fill(*g->acc, 0, (size_t)kAccInts * 4, 0);
    auto zr = device->compile(z);
    if (!zr.ok()) { if (why) *why = "compile clear: " + zr.status().message; return false; }
    auto zt = g->stream->submit(*zr.value());
    if (!zt.ok() || !g->stream->wait(zt.value()).ok()) { if (why) *why = "clearing the accumulator failed"; return false; }
  }
  if (!g->makePipe(g->hostPipe, *g->covHost, why)) return false;
  gpu_ = std::move(g);
  return true;
#else
  (void)device; (void)assets;
  if (why) *why = "built without vk_compute: using the CPU";
  return false;
#endif
}


std::vector<uint32_t> Rasterizer::registerGlyphs(const std::vector<const std::vector<Seg>*>& glyphs, std::string* why) {
  std::vector<uint32_t> ids(glyphs.size(), kNoGlyph);
#if defined(VKC_AVAILABLE)
  if (!gpu_) { if (why) *why = "CPU backend: curves are not cached"; return ids; }
  std::vector<float> data;
  std::vector<Gpu::Run> runs;
  uint32_t end = gpu_->persistEnd;
  for (size_t i = 0; i < glyphs.size(); ++i) {
    if (!glyphs[i]) continue;
    const uint32_t n = (uint32_t)glyphs[i]->size();
    if (n == 0 || end + n > kPersistSegs) { ++stats_.cacheFull; if (why) *why = "curve table is full; those glyphs upload every call"; continue; }
    ids[i] = (uint32_t)(gpu_->registry.size() + runs.size());
    runs.push_back({end, n, {}});
    for (const Seg& s : *glyphs[i]) packSeg(s, data);
    end += n;
  }
  if (data.empty()) return ids;
  auto st = gpu_->dev->upload(*gpu_->segs, data.data(), data.size() * 4, (size_t)gpu_->persistEnd * 48);
  if (!st.ok()) {
    if (why) *why = "upload curves: " + st.message;
    return std::vector<uint32_t>(glyphs.size(), kNoGlyph);
  }
  gpu_->registry.insert(gpu_->registry.end(), runs.begin(), runs.end());
  gpu_->persistEnd = end;
  return ids;
#else
  if (why) *why = "built without vk_compute: curves are not cached";
  return ids;
#endif
}

bool Rasterizer::rasterize(const std::vector<Cell>& cells, std::vector<std::vector<uint8_t>>& coverage, std::string* why) {
  const auto tPlan = Clock::now();
  coverage.assign(cells.size(), {});
  const std::vector<uint8_t> cachedF = cachedFlags(gpu_.get(), cells);
  std::vector<uint32_t> edges(cells.size(), 0);
  for (size_t i = 0; i < cells.size(); ++i) edges[i] = exactEdgeCount(gpu_.get(), cells[i], cachedF[i] != 0);
  std::vector<Batch> batches;
  if (!planBatches(cells, edges, cachedF, batches, why)) return false;
  stats_.msPlan += msSince(tPlan);
  std::vector<AreaEdge> scratch; std::vector<int32_t> acc;
  for (const Batch& b : batches) {
#if defined(VKC_AVAILABLE)
    if (gpu_) {
      bool overflow = false;
      gpu_->msUpload = gpu_->msGpu = 0;
      const bool ran = gpu_->runBatch(gpu_->hostPipe, cells, b, boundScale_, overflow, why);
      stats_.msUpload += gpu_->msUpload; stats_.msGpu += gpu_->msGpu;
      stats_.cachedCells = gpu_->cachedCells; stats_.uploadedCells = gpu_->uploadedCells;
      if (!ran) return false;
      if (!overflow) {
        const auto tRead = Clock::now();
        std::vector<uint8_t> packed(b.covBytes);
        auto st = gpu_->dev->download(*gpu_->covHost, packed.data(), packed.size());
        if (!st.ok()) { if (why) *why = "download coverage: " + st.message; return false; }
        for (size_t k = 0; k < b.cellIdx.size(); ++k) unpack(packed, cells[b.cellIdx[k]], b.covOff[k], coverage[b.cellIdx[k]]);
        stats_.msRead += msSince(tRead);
        ++stats_.gpuBatches;
        continue;
      }
      ++stats_.overflowFallbacks;
    }
#endif
    const auto tCpu = Clock::now();
    cpuBatch(cells, b, coverage, scratch, acc);
    stats_.msCpu += msSince(tCpu);
    ++stats_.cpuBatches;
  }
  // T26: cells whose contours overlap were accumulated wrongly by the GPU (signed area counts the shared part
  // twice); the CPU model unites the contours first. (Cells already done by the CPU model are correct.)
  if (stats_.gpuBatches) {
    for (size_t i = 0; i < cells.size(); ++i) {
      if (!cells[i].overlaps) continue;
      vfe::exact::rasterize(*cells[i].segs, cells[i].xf, cells[i].w, cells[i].h, coverage[i], acc, scratch);
      ++stats_.overlapCells;
    }
  }
  return true;
}

bool Rasterizer::rasterizeDevice(const std::vector<Cell>& cells, DeviceCoverage& out, std::string* why) {
#if defined(VKC_AVAILABLE)
  out = DeviceCoverage{};
  if (!gpu_) { if (why) *why = "no GPU backend: device output is not available"; return false; }
  if (!gpu_->ensureDevPipe(why)) return false;
  const std::vector<uint8_t> cachedF = cachedFlags(gpu_.get(), cells);
  std::vector<uint32_t> edges(cells.size(), 0);
  for (size_t i = 0; i < cells.size(); ++i) edges[i] = exactEdgeCount(gpu_.get(), cells[i], cachedF[i] != 0);
  std::vector<Batch> batches;
  if (!planBatches(cells, edges, cachedF, batches, why)) return false;
  if (batches.size() != 1) { if (why) *why = "rasterizeDevice handles one batch; split the cells"; return false; }
  const Batch& b = batches[0];
  bool overflow = false;
  if (!gpu_->runBatch(gpu_->devPipe, cells, b, boundScale_, overflow, why)) return false;
  if (overflow) {
    // Same result from the CPU, placed in device memory with the same layout.
    ++stats_.overflowFallbacks;
    std::vector<std::vector<uint8_t>> cpu(cells.size());
    std::vector<AreaEdge> scratch; std::vector<int32_t> acc;
    cpuBatch(cells, b, cpu, scratch, acc);
    std::vector<uint8_t> packed(b.covBytes, 0);
    for (size_t k = 0; k < b.cellIdx.size(); ++k) {
      const Cell& c = cells[b.cellIdx[k]];
      const uint32_t stride = ((uint32_t)c.w + 3u) & ~3u;
      for (int y = 0; y < c.h; ++y)
        std::memcpy(&packed[b.covOff[k] + (size_t)y * stride], &cpu[b.cellIdx[k]][(size_t)y * c.w], (size_t)c.w);
    }
    auto st = gpu_->dev->upload(*gpu_->covDev, packed.data(), packed.size());
    if (!st.ok()) { if (why) *why = "upload coverage: " + st.message; return false; }
    ++stats_.cpuBatches;
  } else {
    ++stats_.gpuBatches;
    // overlapping contours: the CPU model's result replaces the GPU's rows in device memory
    std::vector<AreaEdge> scratch; std::vector<int32_t> acc; std::vector<uint8_t> cov;
    for (size_t k = 0; k < b.cellIdx.size(); ++k) {
      const Cell& c = cells[b.cellIdx[k]];
      if (!c.overlaps) continue;
      vfe::exact::rasterize(*c.segs, c.xf, c.w, c.h, cov, acc, scratch);
      const uint32_t stride = ((uint32_t)c.w + 3u) & ~3u;
      std::vector<uint8_t> rows((size_t)stride * c.h, 0);
      for (int y = 0; y < c.h; ++y) std::memcpy(&rows[(size_t)y * stride], &cov[(size_t)y * c.w], (size_t)c.w);
      auto st = gpu_->dev->upload(*gpu_->covDev, rows.data(), rows.size(), b.covOff[k]);
      if (!st.ok()) { if (why) *why = "upload overlap cell: " + st.message; return false; }
      ++stats_.overlapCells;
    }
  }
  out.address = gpu_->covDev->device_address();
  out.bytes = b.covBytes;
  out.cells.assign(cells.size(), {});
  for (size_t k = 0; k < b.cellIdx.size(); ++k) {
    const Cell& c = cells[b.cellIdx[k]];
    out.cells[b.cellIdx[k]] = {b.covOff[k], ((uint32_t)c.w + 3u) & ~3u, (uint32_t)c.w, (uint32_t)c.h};
  }
  return true;
#else
  (void)cells; (void)out;
  if (why) *why = "built without vk_compute: device output is not available";
  return false;
#endif
}

}  // namespace vfe::exact

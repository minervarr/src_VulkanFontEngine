// exact_gpu.cc — see exact_gpu.hh. The GPU half exists only when the build has
// Vulkan (VFE_EXACT_GPU); the CPU half is always here.
#include "exact_gpu.hh"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>

#if defined(VFE_EXACT_GPU)
#include "exact_vulkan.hh"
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

#if defined(VFE_EXACT_GPU)

struct Rasterizer::Gpu {
  vk::Context vk;
  bool bda = false;
  double msUpload = 0, msGpu = 0;  // accumulated by runBatch, copied into Stats by the caller
  uint64_t cachedCells = 0, uploadedCells = 0;
  struct Run { uint32_t base, count; std::vector<std::pair<uint32_t, uint32_t>> edgesByScale; };  // edge count per quantized scale
  std::vector<Run> registry;       // glyph id -> its run in the curve table
  uint32_t persistEnd = 0;
  // Declared after `vk`, so they are destroyed before the device objects they use.
  vk::Kernel kFlatten, kArea, kResolve;
  vk::Buffer edges, edgeCell, acc, ctr, ctrRead, segs, cells, xf, covHost, covDev, staging;
  vk::Binding hostBinding, devBinding;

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

  // All three kernels bind the same 8 buffers (bindings 0..7); only the coverage
  // buffer (binding 4) differs between the host and the device output.
  bool makeBinding(vk::Binding& out, const vk::Buffer& cov, std::string* why) {
    return vk.bind(out, {&edges, &edgeCell, &cells, &acc, &cov, &segs, &ctr, &xf}, why);
  }

  bool ensureDevPipe(std::string* why) {
    if (devBinding.set) return true;
    if (!bda) { if (why) *why = "the device was given without buffer_device_address"; return false; }
    if (!vk.create(covDev, kCovBytes, vk::Memory::Device, /*deviceAddress=*/true, "exact.cov.device", why)) return false;
    return makeBinding(devBinding, covDev, why);
  }

  // Copies `bytes` into the device-memory coverage buffer (through a staging buffer).
  bool uploadDev(const void* data, size_t bytes, size_t offset, std::string* why) {
    if (!staging.buffer && !vk.create(staging, kCovBytes, vk::Memory::Upload, false, "exact.staging", why)) return false;
    std::memcpy(staging.mapped, data, bytes);
    return vk.submit([&](VkCommandBuffer cb) {
      const VkBufferCopy region{0, offset, bytes};
      vkCmdCopyBuffer(cb, staging.buffer, covDev.buffer, 1, &region);
    }, why);
  }

  // One batch on the GPU. `overflow` is set (and true returned) when the edge
  // list ran out: the caller then redoes the batch on the CPU. False on error.
  bool runBatch(const vk::Binding& bound_, const std::vector<Cell>& cs, const Batch& b, float boundScale, bool& overflow, std::string* why) {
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
    std::memcpy(cells.mapped, cd.data(), cd.size() * 4);
    std::memcpy(xf.mapped, xfv.data(), xfv.size() * 4);
    if (!sg.empty()) std::memcpy(static_cast<uint8_t*>(segs.mapped) + (size_t)kPersistSegs * 48, sg.data(), sg.size() * 4);

    msUpload += msSince(tUp);
    // No indirect dispatch: the area pass is dispatched over an upper bound (the
    // CPU's exact step count plus slack for a float rounding difference at a step
    // boundary); the kernel reads the real count itself. The flatten kernel
    // refuses edges past the bound and flags it: never silent.
    const uint32_t bound = std::min<uint32_t>(kMaxEdges, (uint32_t)((float)b.edgeBound * boundScale) + b.segCount / 8 + 64);
    const uint32_t push[4] = {nCells, threads, bound, 0};
    auto ceil64 = [](uint32_t n) { return (n + 63u) / 64u; };
    const auto tGpu = Clock::now();
    const bool ok = vk.submit([&](VkCommandBuffer cb) {
      vkCmdFillBuffer(cb, ctr.buffer, 0, 16, 0);
      vk::barrier(cb);
      vk::dispatch(cb, kFlatten, bound_, push, ceil64(threads), 1);
      vk::barrier(cb);
      const VkBufferCopy counters{0, 0, 16};
      vkCmdCopyBuffer(cb, ctr.buffer, ctrRead.buffer, 1, &counters);
      vk::dispatch(cb, kArea, bound_, push, ceil64(bound), 1);
      vk::barrier(cb);
      vk::dispatch(cb, kResolve, bound_, push, ceil64(maxH), nCells);
    }, why);
    if (!ok) return false;
    msGpu += msSince(tGpu);
    uint32_t ctrv[4] = {};
    std::memcpy(ctrv, ctrRead.mapped, 16);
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
#if defined(VFE_EXACT_GPU)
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
#if defined(VFE_EXACT_GPU)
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
#if defined(VFE_EXACT_GPU)
  return gpu_ && gpu_->bda;
#else
  return false;
#endif
}

bool Rasterizer::initGpu(const VulkanHost& host, AssetReader& assets, std::string* why) {
#if defined(VFE_EXACT_GPU)
  gpu_.reset();
  if (!host.physicalDevice || !host.device || !host.queue) { if (why) *why = "no device given: using the CPU"; return false; }
  auto g = std::make_unique<Gpu>();
  if (!g->vk.init(host, why)) return false;
  g->bda = host.bufferDeviceAddress;
  // The flatten kernel that equals the CPU model bit for bit needs 64-bit integers; without them the legacy kernel
  // (the GPU's own division and square root) is used and the edges can differ from the CPU's in the last bits.
  std::vector<uint32_t> flat, area, resolve;
  if (!Gpu::load(assets, host.shaderInt64 ? "shaders/exact_flatten_vkc.spv" : "shaders/exact_flatten_vkc_legacy.spv", flat, why) ||
      !Gpu::load(assets, host.shaderInt64 ? "shaders/exact_area_vkc.spv" : "shaders/exact_area_vkc_legacy.spv", area, why) ||
      !Gpu::load(assets, "shaders/exact_resolve_vkc.spv", resolve, why))
    return false;
  if (!g->vk.create(g->kFlatten, flat, "exact_flatten", why) || !g->vk.create(g->kArea, area, "exact_area", why) ||
      !g->vk.create(g->kResolve, resolve, "exact_resolve", why))
    return false;
  using M = vk::Memory;
  auto buf = [&](vk::Buffer& b, size_t bytes, M m, const char* name) { return g->vk.create(b, bytes, m, false, name, why); };
  if (!buf(g->edges, (size_t)kMaxEdges * 16, M::Device, "exact.edges") ||
      !buf(g->edgeCell, (size_t)kMaxEdges * 4, M::Device, "exact.edgeCell") ||
      !buf(g->acc, (size_t)kAccInts * 4, M::Device, "exact.acc") ||
      !buf(g->ctr, 16, M::Device, "exact.ctr") ||
      !buf(g->ctrRead, 16, M::Readback, "exact.ctrRead") ||
      !buf(g->segs, (size_t)kTableSegs * 48, M::Upload, "exact.curves") ||
      !buf(g->cells, (size_t)kMaxCells * 32, M::Upload, "exact.cells") ||
      !buf(g->xf, (size_t)kMaxCells * 32, M::Upload, "exact.xf") ||
      !buf(g->covHost, kCovBytes, M::Readback, "exact.cov.host"))
    return false;
  // The accumulator must start at zero; afterwards the resolve kernel zeroes
  // every cell it consumes, so it never needs clearing again.
  if (!g->vk.submit([&](VkCommandBuffer cb) { vkCmdFillBuffer(cb, g->acc.buffer, 0, VK_WHOLE_SIZE, 0); }, why)) return false;
  if (!g->makeBinding(g->hostBinding, g->covHost, why)) return false;
  gpu_ = std::move(g);
  return true;
#else
  (void)host; (void)assets;
  if (why) *why = "built without Vulkan: using the CPU";
  return false;
#endif
}


std::vector<uint32_t> Rasterizer::registerGlyphs(const std::vector<const std::vector<Seg>*>& glyphs, std::string* why) {
  std::vector<uint32_t> ids(glyphs.size(), kNoGlyph);
#if defined(VFE_EXACT_GPU)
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
  std::memcpy(static_cast<uint8_t*>(gpu_->segs.mapped) + (size_t)gpu_->persistEnd * 48, data.data(), data.size() * 4);
  gpu_->registry.insert(gpu_->registry.end(), runs.begin(), runs.end());
  gpu_->persistEnd = end;
  return ids;
#else
  if (why) *why = "built without Vulkan: curves are not cached";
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
#if defined(VFE_EXACT_GPU)
    if (gpu_) {
      bool overflow = false;
      gpu_->msUpload = gpu_->msGpu = 0;
      const bool ran = gpu_->runBatch(gpu_->hostBinding, cells, b, boundScale_, overflow, why);
      stats_.msUpload += gpu_->msUpload; stats_.msGpu += gpu_->msGpu;
      stats_.cachedCells = gpu_->cachedCells; stats_.uploadedCells = gpu_->uploadedCells;
      if (!ran) return false;
      if (!overflow) {
        const auto tRead = Clock::now();
        std::vector<uint8_t> packed(b.covBytes);
        std::memcpy(packed.data(), gpu_->covHost.mapped, packed.size());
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
#if defined(VFE_EXACT_GPU)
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
  if (!gpu_->runBatch(gpu_->devBinding, cells, b, boundScale_, overflow, why)) return false;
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
    if (!gpu_->uploadDev(packed.data(), packed.size(), 0, why)) return false;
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
      if (!gpu_->uploadDev(rows.data(), rows.size(), b.covOff[k], why)) return false;
      ++stats_.overlapCells;
    }
  }
  out.address = gpu_->covDev.address;
  out.bytes = b.covBytes;
  out.cells.assign(cells.size(), {});
  for (size_t k = 0; k < b.cellIdx.size(); ++k) {
    const Cell& c = cells[b.cellIdx[k]];
    out.cells[b.cellIdx[k]] = {b.covOff[k], ((uint32_t)c.w + 3u) & ~3u, (uint32_t)c.w, (uint32_t)c.h};
  }
  return true;
#else
  (void)cells; (void)out;
  if (why) *why = "built without Vulkan: device output is not available";
  return false;
#endif
}

}  // namespace vfe::exact

#include "outline_cache.hh"
#include "gpos_kern.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <mutex>
#include <unordered_map>

#include "glyph_outline.hh"
#include "outline_walk.hh"

namespace vfe {

Affine2 Affine2::textMatrix(float size, float radians) {
  const float c = std::cos(radians), s = std::sin(radians);
  Affine2 m;
  m.a = size * c;  m.c = size * s;
  m.b = size * s;  m.d = -size * c;
  return m;
}

namespace {

struct Face {
  std::vector<uint8_t> bytes;   // the parsed font views these: must outlive it
  sfnt::Font font;
  uint32_t upem = 0;
  std::unordered_map<uint32_t, std::unique_ptr<GlyphContours>> glyphs;
  bool kernParsed = false;       // GPOS is parsed on the first kernEm() call
  KernTable kern;
};

// Sink for vfe::walkOutline (FT_Outline_Decompose semantics): font units -> em.
struct Decomp {
  GlyphContours* g;
  float inv;
  OutlinePoint cur;
  OutlinePoint pt(int32_t x, int32_t y) const { return { x * inv, y * inv }; }
  void moveTo(int32_t x, int32_t y) {
    g->contours.emplace_back();
    cur = pt(x, y);
    g->contours.back().start = cur;
  }
  void lineTo(int32_t x, int32_t y) {
    OutlineSeg s; s.kind = OutlineSegKind::Line; s.p[0] = pt(x, y);
    g->contours.back().segs.push_back(s);
    cur = s.p[0];
  }
  void conicTo(int32_t cx, int32_t cy, int32_t x, int32_t y) {
    OutlineSeg s; s.kind = OutlineSegKind::Quad; s.p[0] = pt(cx, cy); s.p[1] = pt(x, y);
    g->contours.back().segs.push_back(s);
    cur = s.p[1];
  }
  void cubicTo(int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t x, int32_t y) {
    OutlineSeg s; s.kind = OutlineSegKind::Cubic;
    s.p[0] = pt(ax, ay); s.p[1] = pt(bx, by); s.p[2] = pt(x, y);
    g->contours.back().segs.push_back(s);
    cur = s.p[2];
  }
};

}  // namespace

struct OutlineCache::Impl {
  mutable std::mutex mu;
  std::vector<std::unique_ptr<Face>> faces;
  Stats stats;

  Face* face(FaceId id) const {
    return id < faces.size() ? faces[id].get() : nullptr;
  }

  // Caller holds mu.
  const GlyphContours* load(Face& f, uint32_t gid) {
    auto it = f.glyphs.find(gid);
    if (it != f.glyphs.end()) { ++stats.hits; return it->second.get(); }
    ++stats.misses;
    ++stats.ftLoads;
    // Font units, unhinted. A glyph the font cannot load (index out of range,
    // malformed charstring) is simply absent.
    sfnt::Outline ol;
    if (!sfnt::loadOutline(f.font, gid, ol)) return nullptr;
    auto g = std::make_unique<GlyphContours>();
    const float inv = 1.0f / static_cast<float>(f.upem);
    g->advance = static_cast<float>(ol.advance) * inv;
    {
      Decomp d{g.get(), inv, {}};
      if (!walkOutline(ol, d)) return nullptr;
      bool first = true;
      for (const auto& c : g->contours) {
        auto grow = [&](OutlinePoint p) {
          if (first) { g->xMin = g->xMax = p.x; g->yMin = g->yMax = p.y; first = false; }
          g->xMin = std::min(g->xMin, p.x); g->xMax = std::max(g->xMax, p.x);
          g->yMin = std::min(g->yMin, p.y); g->yMax = std::max(g->yMax, p.y);
        };
        grow(c.start);
        for (const auto& s : c.segs) {
          const int n = s.kind == OutlineSegKind::Line ? 1
                      : s.kind == OutlineSegKind::Quad ? 2 : 3;
          for (int i = 0; i < n; ++i) grow(s.p[i]);
        }
      }
    }
    const GlyphContours* out = g.get();
    f.glyphs.emplace(gid, std::move(g));
    return out;
  }
};

OutlineCache::OutlineCache() : impl_(new Impl) {}

OutlineCache::~OutlineCache() = default;

FaceId OutlineCache::addFace(const uint8_t* data, size_t size) {
  std::lock_guard<std::mutex> lk(impl_->mu);
  if (!data || size == 0) return kNoFace;
  auto f = std::make_unique<Face>();
  f->bytes.assign(data, data + size);
  if (!sfnt::Font::parse(f->bytes.data(), f->bytes.size(), 0, f->font, nullptr)) return kNoFace;
  f->upem = f->font.unitsPerEm() ? f->font.unitsPerEm() : 1000;
  impl_->faces.push_back(std::move(f));
  return static_cast<FaceId>(impl_->faces.size() - 1);
}

uint32_t OutlineCache::glyphIndex(FaceId face, uint32_t cp) const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  Face* f = impl_->face(face);
  return f ? f->font.glyphForCodepoint(cp) : 0;
}

uint32_t OutlineCache::unitsPerEm(FaceId face) const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  Face* f = impl_->face(face);
  return f ? f->upem : 0;
}

const GlyphContours* OutlineCache::get(FaceId face, uint32_t gid) const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  Face* f = impl_->face(face);
  return f ? impl_->load(*f, gid) : nullptr;
}

float OutlineCache::advance(FaceId face, uint32_t gid) const {
  const GlyphContours* g = get(face, gid);
  return g ? g->advance : 0.0f;
}

float OutlineCache::kernEm(FaceId face, uint32_t prevCp, uint32_t cp) const {
  if (!prevCp) return 0.0f;
  std::lock_guard<std::mutex> lk(impl_->mu);
  Face* f = impl_->face(face);
  if (!f) return 0.0f;
  if (!f->kernParsed) {
    f->kernParsed = true;
    parseGposKernPairs(f->bytes.data(), f->bytes.size(), f->kern);
  }
  const auto it = f->kern.find(kernKey(prevCp, cp));
  return it == f->kern.end() ? 0.0f : it->second;
}

bool OutlineCache::transform(FaceId face, uint32_t gid, const Affine2& m,
                             float penX, float penY, std::vector<CurveSeg>& out) const {
  const GlyphContours* g = get(face, gid);   // contours are immutable once cached
  if (!g) return false;
  Affine2 mm = m; mm.tx += penX; mm.ty += penY;
  uint32_t ci = 0;
  for (const auto& c : g->contours) {
    OutlinePoint cur = mm.apply(c.start);
    for (const auto& s : c.segs) {
      CurveSeg o; o.kind = s.kind; o.p0 = cur; o.contour = ci;
      const int n = s.kind == OutlineSegKind::Line ? 1
                  : s.kind == OutlineSegKind::Quad ? 2 : 3;
      for (int i = 0; i < n; ++i) o.p[i] = mm.apply(s.p[i]);
      cur = o.p[n - 1];
      out.push_back(o);
    }
    // Implicit closing line, so every contour is a closed curve list.
    const OutlinePoint st = mm.apply(c.start);
    if (cur.x != st.x || cur.y != st.y) {
      CurveSeg o; o.kind = OutlineSegKind::Line; o.p0 = cur; o.p[0] = st; o.contour = ci;
      out.push_back(o);
    }
    ++ci;
  }
  return true;
}

bool OutlineCache::bounds(const std::vector<CurveSeg>& cs,
                          float& x0, float& y0, float& x1, float& y1) {
  if (cs.empty()) return false;
  x0 = x1 = cs[0].p0.x; y0 = y1 = cs[0].p0.y;
  auto grow = [&](OutlinePoint p) {
    x0 = std::min(x0, p.x); x1 = std::max(x1, p.x);
    y0 = std::min(y0, p.y); y1 = std::max(y1, p.y);
  };
  for (const auto& s : cs) {
    grow(s.p0);
    const int n = s.kind == OutlineSegKind::Line ? 1
                : s.kind == OutlineSegKind::Quad ? 2 : 3;
    for (int i = 0; i < n; ++i) grow(s.p[i]);
  }
  return true;
}

OutlineCache::Stats OutlineCache::stats() const {
  std::lock_guard<std::mutex> lk(impl_->mu);
  return impl_->stats;
}

}  // namespace vfe

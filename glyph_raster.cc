#include "glyph_raster.hh"
#include "raster_tuning.hh"
#include "area_union.hh"

// For kPhaseCount alone. The phase denominator MUST be the one the cell key
// encodes — a face that shifted by thirds while the key indexed quarters would
// bake perfectly good glyphs at positions nothing ever asks for. cell_key.hh
// pulls in text_font.hh, which is <cstdint>/<string_view>/<vector> and nothing
// else, so this keeps glyph_raster_test's standalone link intact.
#include "cell_key.hh"
#include "glyph_outline.hh"
#include "log.hh"
#include "outline_walk.hh"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <utility>

namespace vfe {
namespace {

// 26.6 fixed point -> pixels.
constexpr float k26_6 = 1.0f / 64.0f;

}  // namespace

RasterFace::~RasterFace() = default;
RasterFace::RasterFace(RasterFace&&) noexcept = default;
RasterFace& RasterFace::operator=(RasterFace&&) noexcept = default;

bool RasterFace::openFromMemory(const uint8_t* data, size_t size) {
  close();
  if (!data || size == 0) return false;

  // Our own copy: the parsed font only VIEWS these bytes, so a caller's
  // temporary buffer would be read after it died.
  bytes_ = std::make_shared<const std::vector<uint8_t>>(data, data + size);
  return openBytes();
}

bool RasterFace::openSharedWith(const RasterFace& other) {
  if (!other.bytes_ || other.bytes_->empty()) return false;
  close();
  bytes_ = other.bytes_;   // same buffer, its own parsed Font
  return openBytes();
}

void RasterFace::close() {
  var_.reset();  // its views point into the font's bytes
  inst_.reset();
  font_.reset();
  bytes_.reset();
}

// Parse whatever bytes_ already points at.
bool RasterFace::openBytes() {
  auto f = std::make_unique<sfnt::Font>();
  std::string err;
  if (!sfnt::Font::parse(bytes_->data(), bytes_->size(), 0, *f, &err)) {
    VFE_LOGE("Raster", "cannot open face: %s", err.c_str());
    bytes_.reset();
    return false;
  }
  // A face with no usable Unicode cmap cannot serve a codepoint lookup, which
  // is the only way this class is used.
  if (!f->hasTable(sfnt::tag('c','m','a','p'))) { bytes_.reset(); return false; }
  font_ = std::move(f);
  return true;
}

uint32_t RasterFace::unitsPerEm() const {
  return font_ ? font_->unitsPerEm() : 0u;
}

bool RasterFace::hasCodepoint(uint32_t cp) const {
  return font_ && font_->glyphForCodepoint(cp) != 0;
}

// ── Outline extraction ──────────────────────────────────────────────────────
//
// Everything render() does except FT_Render_Glyph. The cell it reports must be
// the SAME cell FreeType would have produced, so the geometry is taken from
// FT_Outline_Get_CBox grid-fitted exactly the way FreeType's own rasterizer
// does it: floor the minimum, ceil the maximum, in 26.6.

namespace {

// Flatten in cell-local pixels, y down. FreeType hands us 26.6 y-up
// coordinates with the origin at the pen.
struct OutlineCtx {
  std::vector<vfe::AreaEdge>* edges;
  float originX = 0.0f;   // 26.6 x of the cell's left edge
  float originY = 0.0f;   // 26.6 y of the cell's TOP edge
  float invUnit = 1.0f / 64.0f;  // one outline unit in px: 1/64 for 26.6, finer with geomBits
  float curX = 0.0f, curY = 0.0f;
  float startX = 0.0f, startY = 0.0f;
  bool  open = false;
  std::vector<uint32_t>* segStarts = nullptr;   // edges.size() where each line/curve/closing line starts (overlap union)
  void markSeg() { if (segStarts) segStarts->push_back((uint32_t)edges->size()); }

  float toX(int32_t v) const { return ((float)v - originX) * invUnit; }
  // y-up (font) -> y-down (cell)
  float toY(int32_t v) const { return (originY - (float)v) * invUnit; }

  void lineTo(float x, float y) {
    edges->push_back(vfe::AreaEdge{curX, curY, x, y});
    curX = x; curY = y;
  }

  // FT_Outline_Decompose starts each contour with move_to and never emits the
  // closing edge back to its first point. An unclosed contour has no defined
  // interior — the row's running winding sum never returns to zero and the
  // fill bleeds to the right edge of the cell — so close them here.
  void closeContour() {
    if (!open) return;
    if (curX != startX || curY != startY) { markSeg(); lineTo(startX, startY); }
    open = false;
  }
};

// ── Flattening ──────────────────────────────────────────────────────────────
//
// Uniform subdivision, with the segment count derived from the curve's own
// SECOND DIFFERENCE rather than from its length. The maximum distance a
// Bézier strays from its chord is a fixed multiple of that second difference,
// and splitting into n uniform pieces divides the deviation by n squared — so
// the count below is the smallest n that holds the error under the flattening tolerance.
//
// A length-proportional heuristic (segments per pixel) was tried first and is
// strictly worse in both directions: it over-subdivides a long gentle curve
// into thousands of edges the GPU then has to process, and under-subdivides a
// short sharp one, which is where the error actually lives.
//
// The tolerance is deliberately BELOW the 1/64 pixel the outline itself is
// quantized to, so flattening is not the limiting factor in the result —
// area_raster_test measures what is, and it is the rasterizer's own
// fixed-point rounding at +/-2/255.
//
// Note this makes the curves FINER than FreeType's, whose own splitting stops
// at a quarter pixel. That is a deliberate choice (see area_raster_test): the
// output is closer to the designer's outline than FreeType's is, at the cost
// of not being bit-identical to it.
// The tolerance (1/128 px by default) lives in raster_tuning.hh, where tools/fidelity
// can change it to measure a candidate.

int stepsForDeviation(float d) {
  if (d <= 0.0f) return 1;
  // areaCeilI is exactly ceil() for this range, without the libm call.
  int n = vfe::areaCeilI(std::sqrt(d / vfe::rasterTuning().flatTol));
  if (n < 1) n = 1;
  if (n > 1024) n = 1024;
  return n;
}

float vlen(float x, float y) { return std::sqrt(x * x + y * y); }


// Adaptive flattening (candidate, off by default): recursive halving until the piece's own deviation bound is
// within the tolerance. Emits the line ends in curve order.
template <class Emit>
void flattenQuadAdaptive(float x0, float y0, float cx, float cy, float x1, float y1, float tol, int depth, Emit& emit) {
  const float dev = vlen(x0 - 2 * cx + x1, y0 - 2 * cy + y1) * 0.125f;
  if (dev <= tol || depth >= 12) { emit(x1, y1); return; }
  const float ax = (x0 + cx) * 0.5f, ay = (y0 + cy) * 0.5f, bx = (cx + x1) * 0.5f, by = (cy + y1) * 0.5f;
  const float mx = (ax + bx) * 0.5f, my = (ay + by) * 0.5f;
  flattenQuadAdaptive(x0, y0, ax, ay, mx, my, tol, depth + 1, emit);
  flattenQuadAdaptive(mx, my, bx, by, x1, y1, tol, depth + 1, emit);
}
template <class Emit>
void flattenCubicAdaptive(float x0, float y0, float ax, float ay, float bx, float by, float x1, float y1, float tol, int depth, Emit& emit) {
  const float d1 = vlen(x0 - 2 * ax + bx, y0 - 2 * ay + by), d2 = vlen(ax - 2 * bx + x1, ay - 2 * by + y1);
  if (0.75f * (d1 > d2 ? d1 : d2) <= tol || depth >= 12) { emit(x1, y1); return; }
  const float abx = (x0 + ax) * 0.5f, aby = (y0 + ay) * 0.5f, bcx = (ax + bx) * 0.5f, bcy = (ay + by) * 0.5f, cdx = (bx + x1) * 0.5f, cdy = (by + y1) * 0.5f;
  const float ex = (abx + bcx) * 0.5f, ey = (aby + bcy) * 0.5f, fx = (bcx + cdx) * 0.5f, fy = (bcy + cdy) * 0.5f;
  const float mx = (ex + fx) * 0.5f, my = (ey + fy) * 0.5f;
  flattenCubicAdaptive(x0, y0, abx, aby, ex, ey, mx, my, tol, depth + 1, emit);
  flattenCubicAdaptive(mx, my, fx, fy, cdx, cdy, x1, y1, tol, depth + 1, emit);
}

// Sink for vfe::walkOutline. The walk reproduces FT_Outline_Decompose, so the
// flattening below sees the same moveTo/lineTo/conicTo/cubicTo stream it did
// when FreeType produced it.
struct Sink {
  OutlineCtx* c;
  void moveTo(int32_t x, int32_t y) {
    c->closeContour();
    c->curX = c->startX = c->toX(x);
    c->curY = c->startY = c->toY(y);
    c->open = true;
  }
  void lineTo(int32_t x, int32_t y) { c->markSeg(); c->lineTo(c->toX(x), c->toY(y)); }
  void conicTo(int32_t qx, int32_t qy, int32_t x, int32_t y) {
    c->markSeg();
    const float x0 = c->curX, y0 = c->curY;
    const float cx = c->toX(qx), cy = c->toY(qy);
    const float x1 = c->toX(x),  y1 = c->toY(y);
    if (vfe::rasterTuning().adaptive) {
      auto emit = [&](float ex, float ey) { c->lineTo(ex, ey); };
      flattenQuadAdaptive(x0, y0, cx, cy, x1, y1, vfe::rasterTuning().flatTol, 0, emit);
      return;
    }
    // |P0 - 2*P1 + P2| / 8 is the quadratic's maximum deviation from its chord.
    const int n = stepsForDeviation(vlen(x0 - 2 * cx + x1, y0 - 2 * cy + y1) * 0.125f);
    for (int i = 1; i <= n; ++i) {
      const float t = (float)i / (float)n, u = 1.0f - t;
      c->lineTo(u * u * x0 + 2 * u * t * cx + t * t * x1,
                u * u * y0 + 2 * u * t * cy + t * t * y1);
    }
  }
  void cubicTo(int32_t ax_, int32_t ay_, int32_t bx_, int32_t by_, int32_t x, int32_t y) {
    c->markSeg();
    const float x0 = c->curX, y0 = c->curY;
    const float ax = c->toX(ax_), ay = c->toY(ay_);
    const float bx = c->toX(bx_), by = c->toY(by_);
    const float x1 = c->toX(x), y1 = c->toY(y);
    if (vfe::rasterTuning().adaptive) {
      auto emit = [&](float ex, float ey) { c->lineTo(ex, ey); };
      flattenCubicAdaptive(x0, y0, ax, ay, bx, by, x1, y1, vfe::rasterTuning().flatTol, 0, emit);
      return;
    }
    // (3/4) * max of the two second differences bounds the cubic's deviation.
    const float d1 = vlen(x0 - 2 * ax + bx, y0 - 2 * ay + by);
    const float d2 = vlen(ax - 2 * bx + x1, ay - 2 * by + y1);
    const int n = stepsForDeviation(0.75f * (d1 > d2 ? d1 : d2));
    for (int i = 1; i <= n; ++i) {
      const float t = (float)i / (float)n, u = 1.0f - t;
      c->lineTo(u*u*u*x0 + 3*u*u*t*ax + 3*u*t*t*bx + t*t*t*x1,
                u*u*u*y0 + 3*u*u*t*ay + 3*u*t*t*by + t*t*t*y1);
    }
  }
};

// A phase's horizontal offset, in 26.6. Defined once because outline() and
// outlinePhases() must agree on it exactly — the latter walks the phases by
// DIFFERENCES of this function, so any disagreement would put the two APIs'
// phase p in different places.
int32_t phaseOffset26_6(uint32_t phase) {
  // `unit` outline units per pixel: 64 for 26.6, more with geomBits. The
  // shipped (geomBits 0) value is 21 and 43 for phases 1 and 2, as before.
  const uint32_t unit = 64u << vfe::rasterTuning().geomBits;
  return (int32_t)((phase * unit + vfe::cellkey::kPhaseCount / 2) /
                  vfe::cellkey::kPhaseCount);
}

}  // namespace

// Load the glyph at `sizePx`, unhinted, as FreeType would have: 26.6 pixel
// coordinates and an unrounded 26.6 advance. False when absent or malformed.
bool RasterFace::loadScaled(uint32_t cp, int sizePx, sfnt::Outline& ol, float& advance) const {
  if (!font_ || sizePx <= 0) return false;
  if ((uint32_t)sizePx > kMaxRenderPx) return false;
  const uint32_t gid = font_->glyphForCodepoint(cp);
  if (gid == 0) return false;
  const int gb = vfe::rasterTuning().geomBits;
  const sfnt::Scale sc = sfnt::Scale::forPpem((uint32_t)sizePx << gb, font_->unitsPerEm());
  const sfnt::VarView vv{var_.get(), inst_.get()};
  if (!sfnt::loadOutline(*font_, gid, ol, nullptr, sc, inst_ ? &vv : nullptr)) return false;
  advance = (float)ol.advance * (k26_6 / (float)(1 << gb));
  return true;
}

bool RasterFace::setVariation(const AxisSetting* settings, size_t n, float opticalSizePx,
                              std::string* why) {
  if (!font_) { if (why) *why = "face is not open"; return false; }
  auto vf = std::make_shared<sfnt::VarFont>();
  if (!vf->init(*font_, why)) return false;
  std::vector<int32_t> design;
  for (const sfnt::Axis& ax : vf->axes()) {
    double v = ax.def / 65536.0;
    bool set = false;
    for (size_t i = 0; i < n && !set; ++i)
      if (settings[i].tag == ax.tag) { v = settings[i].value; set = true; }
    if (!set && ax.tag == sfnt::tag('o', 'p', 's', 'z') && opticalSizePx > 0) v = opticalSizePx;
    const double lo = ax.minimum / 65536.0, hi = ax.maximum / 65536.0;
    v = v < lo ? lo : (v > hi ? hi : v);
    design.push_back(int32_t(std::lround(v * 65536.0)));
  }
  auto inst = std::make_shared<sfnt::Instance>();
  if (!vf->instance(design.data(), design.size(), *inst)) {
    if (why) *why = "malformed variation tables";
    return false;
  }
  var_ = std::move(vf);
  inst_ = std::move(inst);
  return true;
}

const std::vector<sfnt::Axis>& RasterFace::variationAxes() const {
  static const std::vector<sfnt::Axis> kNone;
  return var_ ? var_->axes() : kNone;
}

bool RasterFace::outline(uint32_t cp, int sizePx, OutlineGlyph& out,
                         uint32_t phase) const {
  out = OutlineGlyph{};
  if (phase >= vfe::cellkey::kPhaseCount) return false;

  sfnt::Outline ol;
  if (!loadScaled(cp, sizePx, ol, out.advance)) return false;

  // ── The subpixel shift ───────────────────────────────────────────────────
  //
  // Applied to the OUTLINE, before the box is measured, rather than to the
  // edges afterwards. Doing it here is what makes everything below — the
  // grid-fitted box, bearingX, w, and the cell-local origin the edges are
  // expressed against — describe the shifted glyph consistently. Shifting the
  // edges after the box had been measured would move the ink inside a cell
  // that no longer contained it, and the right-hand column would be clipped.
  //
  // 64/3 is not an integer in 26.6, so a third of a pixel rounds to 21/64 and
  // two thirds to 43/64 — under a hundredth of a pixel from the ideal, which is
  // an order of magnitude finer than the half-pixel error this exists to remove
  // and far below the rasterizer's own +/-2/255.
  if (phase != 0) {
    const int32_t dx = phaseOffset26_6(phase);
    for (auto& p : ol.points) p.x += dx;
  }
  return emitOutline(ol, out);
}

namespace {
// Collects walkOutline's stream as exact::Seg (float coordinates; the caller keeps them exactly
// representable: font units * 128 stay below 2^24 for any sane em).
struct SegCollector {
  std::vector<exact::Seg>* out;
  float cx = 0, cy = 0, sx = 0, sy = 0;
  bool open = false;
  void line(float x, float y) {
    exact::Seg s; s.kind = exact::kLine;
    s.p[0][0] = cx; s.p[0][1] = cy; s.p[1][0] = x; s.p[1][1] = y;
    out->push_back(s); cx = x; cy = y;
  }
  void close() { if (open && (cx != sx || cy != sy)) line(sx, sy); open = false; }
  void moveTo(int32_t x, int32_t y) { close(); cx = sx = (float)x; cy = sy = (float)y; open = true; }
  void lineTo(int32_t x, int32_t y) { line((float)x, (float)y); }
  void conicTo(int32_t qx, int32_t qy, int32_t x, int32_t y) {
    exact::Seg s; s.kind = exact::kQuad;
    s.p[0][0] = cx; s.p[0][1] = cy; s.p[1][0] = (float)qx; s.p[1][1] = (float)qy; s.p[2][0] = (float)x; s.p[2][1] = (float)y;
    out->push_back(s); cx = (float)x; cy = (float)y;
  }
  void cubicTo(int32_t ax, int32_t ay, int32_t bx, int32_t by, int32_t x, int32_t y) {
    exact::Seg s; s.kind = exact::kCubic;
    s.p[0][0] = cx; s.p[0][1] = cy; s.p[1][0] = (float)ax; s.p[1][1] = (float)ay;
    s.p[2][0] = (float)bx; s.p[2][1] = (float)by; s.p[3][0] = (float)x; s.p[3][1] = (float)y;
    out->push_back(s); cx = (float)x; cy = (float)y;
  }
};
}  // namespace

bool RasterFace::exactCurves(uint32_t cp, std::vector<exact::Seg>& out, bool* overlaps) const {
  out.clear();
  if (overlaps) *overlaps = false;
  if (!font_) return false;
  const uint32_t gid = font_->glyphForCodepoint(cp);
  if (gid == 0) return false;
  // Scale for ppem == unitsPerEm is exactly 64.0 in 16.16: coordinates come out in 1/64 font unit.
  const uint32_t upem = font_->unitsPerEm();
  const sfnt::Scale sc = sfnt::Scale::forPpem(upem, upem);
  const sfnt::VarView vv{var_.get(), inst_.get()};
  sfnt::Outline ol;
  if (!sfnt::loadOutline(*font_, gid, ol, nullptr, sc, inst_ ? &vv : nullptr) || ol.points.empty()) return false;
  for (auto& p : ol.points) { p.x *= 2; p.y *= 2; }   // halvings of implied midpoints become exact
  SegCollector k{&out};
  if (!vfe::walkOutline(ol, k)) { out.clear(); return false; }
  k.close();
  if (out.empty()) return false;
  if (overlaps) {
    // Detection only: flatten at a nominal 48 px/em with a local uniform subdivision (this file must not include
    // exact_cov.hh, whose constants depend on the executable) and ask the union whether anything overlaps.
    constexpr float kTolNominal = 1.0f / 2048.0f;
    const float sc = 48.0f / ((float)upem * 128.0f);
    std::vector<AreaEdge> edges, merged; std::vector<uint32_t> starts;
    for (const exact::Seg& sg : out) {
      starts.push_back((uint32_t)edges.size());
      float X[4], Y[4];
      const int np = sg.kind == exact::kLine ? 2 : sg.kind == exact::kQuad ? 3 : 4;
      for (int i = 0; i < np; ++i) { X[i] = sg.p[i][0] * sc; Y[i] = -sg.p[i][1] * sc; }
      auto len = [](float a, float b) { return std::sqrt(a * a + b * b); };
      int n = 1;
      if (sg.kind == exact::kQuad) n = (int)std::ceil(std::sqrt(len(X[0] - 2 * X[1] + X[2], Y[0] - 2 * Y[1] + Y[2]) * 0.125f / kTolNominal));
      else if (sg.kind == exact::kCubic) {
        const float d1 = len(X[0] - 2 * X[1] + X[2], Y[0] - 2 * Y[1] + Y[2]), d2 = len(X[1] - 2 * X[2] + X[3], Y[1] - 2 * Y[2] + Y[3]);
        n = (int)std::ceil(std::sqrt(0.75f * (d1 > d2 ? d1 : d2) / kTolNominal));
      }
      n = std::max(1, std::min(n, 1024));
      float px = X[0], py = Y[0];
      for (int i = 1; i <= n; ++i) {
        const float t = (float)i / (float)n, u = 1.0f - t;
        float nx, ny;
        if (sg.kind == exact::kLine) { nx = X[1]; ny = Y[1]; }
        else if (sg.kind == exact::kQuad) { nx = u*u*X[0] + 2*u*t*X[1] + t*t*X[2]; ny = u*u*Y[0] + 2*u*t*Y[1] + t*t*Y[2]; }
        else { nx = u*u*u*X[0] + 3*u*u*t*X[1] + 3*u*t*t*X[2] + t*t*t*X[3]; ny = u*u*u*Y[0] + 3*u*u*t*Y[1] + 3*u*t*t*Y[2] + t*t*t*Y[3]; }
        edges.push_back(AreaEdge{px, py, nx, ny}); px = nx; py = ny;
      }
    }
    *overlaps = vfe::areaUnionEdges(edges, starts, (float)(vfe::kUnionCoarseStride * vfe::kUnionCoarseStride + 1) * kTolNominal + 1e-3f, merged);
  }
  return true;
}

bool RasterFace::outlinePhases(uint32_t cp, int sizePx, OutlineGlyph* out,
                               uint32_t nPhases) const {
  if (!out || nPhases == 0) return false;
  for (uint32_t p = 0; p < nPhases; ++p) out[p] = OutlineGlyph{};
  if (nPhases > vfe::cellkey::kPhaseCount) return false;

  // THE ONE LOAD. Every phase below reuses it — that is the point of this
  // function.
  sfnt::Outline ol;
  float advance = 0.0f;
  if (!loadScaled(cp, sizePx, ol, advance)) return false;

  // Walk the phases by DIFFERENCES, translating in place rather than reloading.
  // The offsets are exact 26.6 integers, so accumulating the deltas lands on
  // phaseOffset26_6(p) precisely — phase p's outline here is the same integer
  // coordinates outline(cp, sizePx, ., p) produces.
  int32_t applied = 0;
  int overlap = -1;   // decided by the first phase, see emitOutline
  for (uint32_t p = 0; p < nPhases; ++p) {
    const int32_t want = phaseOffset26_6(p);
    if (want != applied) {
      for (auto& pt : ol.points) pt.x += want - applied;
      applied = want;
    }
    out[p].advance = advance;   // phase-independent, by definition
    if (!emitOutline(ol, out[p], &overlap)) return false;
  }
  return true;
}

bool RasterFace::emitOutline(const sfnt::Outline& ol, OutlineGlyph& out, int* overlap) {
  // The cell, grid-fitted the way FreeType's rasterizer does: the bitmap
  // covers whole pixels from floor(min) to ceil(max) of the control box (every
  // point, control points included — FT_Outline_Get_CBox).
  int32_t bx0 = 0, by0 = 0, bx1 = 0, by1 = 0;
  for (size_t i = 0; i < ol.points.size(); ++i) {
    const auto& p = ol.points[i];
    if (i == 0) { bx0 = bx1 = p.x; by0 = by1 = p.y; continue; }
    if (p.x < bx0) bx0 = p.x;
    if (p.x > bx1) bx1 = p.x;
    if (p.y < by0) by0 = p.y;
    if (p.y > by1) by1 = p.y;
  }
  const int fb = 6 + vfe::rasterTuning().geomBits;   // fractional bits of the outline
  const int32_t pxMask = (1 << fb) - 1;
  const int32_t xMin = bx0 & ~pxMask;
  const int32_t yMin = by0 & ~pxMask;
  const int32_t xMax = (bx1 + pxMask) & ~pxMask;
  const int32_t yMax = (by1 + pxMask) & ~pxMask;

  out.bearingX = (int)(xMin >> fb);
  out.bearingY = (int)(yMax >> fb);
  out.w = (int)((xMax - xMin) >> fb);
  out.h = (int)((yMax - yMin) >> fb);

  // Whitespace: a real advance and no ink, reported as success.
  if (out.w <= 0 || out.h <= 0) {
    out.w = out.h = 0;
    return true;
  }

  // Most outlines flatten to 2-4 edges per point; reserving avoids the
  // log2(n) reallocations push_back would otherwise make per glyph.
  out.edges.reserve(ol.points.size() * 3);
  OutlineCtx ctx;
  ctx.edges   = &out.edges;
  ctx.invUnit = 1.0f / (float)(1 << fb);
  ctx.originX = (float)xMin;
  ctx.originY = (float)yMax;
  std::vector<uint32_t> segStarts;
  ctx.segStarts = &segStarts;

  Sink sink{&ctx};
  if (!walkOutline(ol, sink)) return false;
  ctx.closeContour();   // the last contour gets no trailing move_to
  // Overlapping contours (common in variable fonts): the area accumulator would count the shared part twice.
  // Only glyphs where an overlap is found are touched; the rest keep their edges byte for byte.
  if (vfe::rasterTuning().unionOverlaps && !(overlap && *overlap == 0)) {
    std::vector<vfe::AreaEdge> merged;
    // The coarse filter subsamples the uniform flattening, whose deviation is known; the adaptive candidate
    // has no such structure, so it goes straight to the exact test.
    const float tol = vfe::rasterTuning().flatTol;
    const float pad = (float)(vfe::kUnionCoarseStride * vfe::kUnionCoarseStride + 1) * tol + 1e-3f;
    const bool overlaps = vfe::areaUnionEdges(out.edges, vfe::rasterTuning().adaptive ? std::vector<uint32_t>() : segStarts, pad, merged);
    if (overlaps) out.edges.swap(merged);
    if (overlap && *overlap < 0) *overlap = overlaps ? 1 : 0;
  }
  return true;
}

// FreeType's face->ascender / descender / height, in font units, for an
// unhinted sfnt face (sfnt/sfobjs.c): typo metrics when USE_TYPO_METRICS is
// set, else hhea, falling back to typo then win metrics when hhea is zero.
bool RasterFace::fontUnitMetrics(int& asc, int& desc, int& height) const {
  if (!font_) return false;
  const auto& hh = font_->hhea();
  const auto& os = font_->os2();
  const bool hasOs2 = os.present;
  if (hasOs2 && (os.fsSelection & 128)) {
    asc = os.typoAscender; desc = os.typoDescender;
    height = asc - desc + os.typoLineGap;
  } else {
    asc = hh.ascender; desc = hh.descender;
    height = asc - desc + hh.lineGap;
    if (!(asc || desc) && hasOs2) {
      if (os.typoAscender || os.typoDescender) {
        asc = os.typoAscender; desc = os.typoDescender;
        height = asc - desc + os.typoLineGap;
      } else {
        asc = (int16_t)os.winAscent; desc = -(int16_t)os.winDescent;
        height = asc - desc;
      }
    }
  }
  return true;
}

bool RasterFace::designMetrics(float& ascenderEm, float& descenderEm,
                               float& lineHeightEm) const {
  int a, d, h;
  if (!fontUnitMetrics(a, d, h)) return false;
  const float upem = (float)font_->unitsPerEm();
  if (upem <= 0.0f) return false;

  ascenderEm   = (float)a / upem;
  descenderEm  = (float)d / upem;   // negative
  lineHeightEm = (float)h / upem;
  return true;
}

bool RasterFace::verticalMetrics(int sizePx, float& ascender, float& descender,
                                 float& lineHeight) const {
  if (!font_ || sizePx <= 0) return false;
  int a, d, h;
  if (!fontUnitMetrics(a, d, h)) return false;
  // FreeType's ft_recompute_scaled_metrics with GRID_FIT_METRICS: ascender
  // ceiled, descender floored, height rounded, all to whole pixels.
  const sfnt::Scale sc = sfnt::Scale::forPpem((uint32_t)sizePx, font_->unitsPerEm());
  const int32_t as = sfnt::mulFix(a, sc.y), ds = sfnt::mulFix(d, sc.y), hs = sfnt::mulFix(h, sc.y);
  ascender   = (float)((as + 63) & ~63) * k26_6;
  descender  = (float)(ds & ~63) * k26_6;   // negative
  lineHeight = (float)((hs + 32) & ~63) * k26_6;
  return true;
}

}  // namespace vfe

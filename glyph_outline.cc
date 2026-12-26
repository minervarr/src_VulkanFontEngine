// glyph_outline.cc — TrueType (glyf) half. The CFF half lives in cff_outline.cc
// and is reached through loadCffOutline().
//
// The arithmetic deliberately mirrors FreeType's unscaled, unhinted load so the
// results can be compared point for point:
//   * composite transforms use 16.16 fixed point with FT_MulFix rounding
//     (half away from zero);
//   * the finished glyph is shifted by -pp1.x, where pp1.x = xMin - lsb, the
//     first phantom point (zero for any well-formed font);
//   * USE_MY_METRICS makes the composite take the component's pp1.
//
// Hard limits (a hostile font hits these, not memory): component depth 16,
// 4096 components per glyph, 65535 points per glyph.
#include "glyph_outline.hh"

#include <algorithm>
#include <cmath>
#include <cstdlib>

namespace vfe::sfnt {

int32_t mulFix(int32_t a, int32_t b) {  // FT_MulFix: 16.16, round half away from 0
  const int64_t p = int64_t(a) * b;
  const int64_t r = (std::llabs(p) + 0x8000) >> 16;
  return int32_t(p < 0 ? -r : r);
}

Scale Scale::forPpem(uint32_t ppem, uint32_t upem) {
  // FT_DivFix(ppem * 64, upem): ((a << 16) + b / 2) / b.
  Scale s;
  if (upem == 0) return s;
  const int64_t a = int64_t(ppem) * 64;
  const int32_t v = int32_t(((a << 16) + int64_t(upem) / 2) / int64_t(upem));
  s.x = s.y = v;
  return s;
}

bool loadCffOutline(const Font& font, uint32_t glyph, Outline& out, std::string* err);

namespace {

constexpr int kMaxDepth = 16;
constexpr int kMaxComponents = 4096;
constexpr size_t kMaxPoints = 65535;

bool fail(std::string* err, const char* msg) {
  if (err) *err = msg;
  return false;
}


struct Ctx {
  const Font& font;
  ByteView glyf, loca;
  bool longLoca;
  int components = 0;
  Scale scale;
  std::string* err;
  const VarView* var = nullptr;
};

// Byte range of glyph `g` inside glyf; empty range => empty glyph.
bool glyphRange(const Ctx& c, uint32_t g, size_t& start, size_t& len) {
  const size_t n = c.font.numGlyphs();
  if (g >= n) return false;
  uint32_t a, b;
  if (c.longLoca) {
    if (!c.loca.u32(size_t(g) * 4, a) || !c.loca.u32(size_t(g) * 4 + 4, b)) return false;
  } else {
    uint16_t x, y;
    if (!c.loca.u16(size_t(g) * 2, x) || !c.loca.u16(size_t(g) * 2 + 2, y)) return false;
    a = uint32_t(x) * 2;
    b = uint32_t(y) * 2;
  }
  if (a > c.glyf.size()) return false;
  b = std::min<uint64_t>(b, c.glyf.size());  // FreeType tolerates a long last entry
  start = a;
  len = b > a ? b - a : 0;
  return true;
}

// ── variable-instance helpers (arithmetic of FreeType's TT_Vary_Apply_Glyph_Deltas) ──
int64_t fixedToInt(int64_t v) { return (v + 0x8000) >> 16; }   // FT_fixedToInt: round half up
int64_t fixedToFdot6(int64_t v) { return (v + 0x200) >> 10; }  // FT_fixedToFdot6

// Some axis is away from its default: the glyph's deltas are not all zero.
bool varBlend(const Ctx& c) { return c.var && c.var->instance->varying(); }
// HVAR supplies the advance, so the phantom points' own deltas are dropped.
bool varHvar(const Ctx& c) { return varBlend(c) && c.var->font->hasHvar(); }

// hmtx advance with the HVAR delta, truncated to 16 bits like tt_face_get_metrics.
int32_t advanceOf(const Ctx& c, uint32_t g, const HMetric& hm) {
  int32_t a = int32_t(hm.advance);
  if (varHvar(c)) a = int32_t(uint16_t(a + c.var->font->advanceDelta(g, *c.var->instance)));
  return a;
}

// gvar deltas for `n` points (the last 4 are the phantom points). All zeros when
// the instance is the default one. With HVAR, pp1/pp2 deltas are cleared.
bool varDeltas(Ctx& c, uint32_t g, const std::vector<int32_t>& px, const std::vector<int32_t>& py,
               const std::vector<uint16_t>& ends, std::vector<int64_t>& dx, std::vector<int64_t>& dy) {
  const size_t n = px.size();
  dx.assign(n, 0);
  dy.assign(n, 0);
  if (!varBlend(c)) return true;
  if (!c.var->font->glyphDeltas(g, *c.var->instance, px.data(), py.data(), n, ends.data(), ends.size(),
                                dx, dy, c.err))
    return false;
  if (varHvar(c)) dx[n - 4] = dy[n - 4] = dx[n - 3] = dy[n - 3] = 0;
  return true;
}

// 26.6 value (unrounded, from gvar) scaled the way FreeType scales variable outlines.
int32_t scaleUnrounded(int32_t u26, int32_t scale) { return (mulFix(u26, scale) + 32) >> 6; }

// Loads one glyph (recursively for composites) into `out`, appending nothing
// else. `pp1x` / `pp2x` receive the first two phantom points' x, each scaled on
// its own like FreeType does (the advance is their difference, so rounding it
// as one product would differ by 1/64 px).
bool loadTT(Ctx& c, uint32_t g, int depth, Outline& out, int32_t& pp1x, int32_t& pp2x) {
  if (depth > kMaxDepth) return fail(c.err, "composite nesting too deep");
  size_t start, len;
  if (!glyphRange(c, g, start, len)) return fail(c.err, "glyph outside loca/glyf");
  HMetric hm;
  c.font.hmtx(g, hm);  // a short hmtx leaves lsb 0, like FreeType
  const int32_t adv = advanceOf(c, g, hm);
  ByteView d;
  int16_t nc = 0, xMin = 0;
  if (len != 0) {
    if (!c.glyf.sub(start, len, d) || len < 10) return fail(c.err, "glyph header truncated");
    d.i16(0, nc);
    d.i16(2, xMin);
  }
  const int32_t p1 = int32_t(xMin) - hm.lsb, p2 = p1 + adv;  // phantom points, font units

  if (len == 0 || nc == 0) {  // empty glyph: only the phantom points move
    std::vector<int64_t> dx, dy;
    if (!varDeltas(c, g, {p1, p2, 0, 0}, {0, 0, 0, 0}, {}, dx, dy)) return false;
    pp1x = mulFix(p1 + int32_t(fixedToInt(dx[0])), c.scale.x);
    pp2x = mulFix(p2 + int32_t(fixedToInt(dx[1])), c.scale.x);
    return true;
  }

  if (nc > 0) {
    // ── simple glyph ──
    size_t p = 10;
    std::vector<uint16_t> ends(static_cast<size_t>(nc), uint16_t(0));
    uint16_t prev = 0;
    for (int i = 0; i < nc; ++i) {
      uint16_t e;
      if (!d.u16(p, e)) return fail(c.err, "endPts truncated");
      p += 2;
      if (i > 0 && e <= prev) return fail(c.err, "contours not ascending");
      if (e == 0xFFFF) return fail(c.err, "too many points");
      ends[size_t(i)] = prev = e;
    }
    const size_t np = nc ? size_t(ends.back()) + 1 : 0;
    if (np > kMaxPoints) return fail(c.err, "too many points");
    uint16_t instr;
    if (!d.u16(p, instr)) return fail(c.err, "instructions truncated");
    p += 2;
    if (instr > d.size() - std::min(p, d.size()) ) return fail(c.err, "instructions past glyph");
    p += instr;

    std::vector<uint8_t> fl(np);
    for (size_t i = 0; i < np;) {
      uint8_t f;
      if (!d.u8(p++, f)) return fail(c.err, "flags truncated");
      fl[i++] = f;
      if (f & 8) {
        uint8_t r;
        if (!d.u8(p++, r)) return fail(c.err, "flag repeat truncated");
        if (i + r > np) return fail(c.err, "flag repeat overruns");
        for (uint8_t k = 0; k < r; ++k) fl[i++] = f;
      }
    }
    // Raw coordinates in font units (the last 4 slots are the phantom points).
    std::vector<int32_t> rx(np + 4, 0), ry(np + 4, 0);
    int32_t v = 0;
    for (size_t i = 0; i < np; ++i) {  // x coordinates
      const uint8_t f = fl[i];
      if (f & 2) {
        uint8_t b;
        if (!d.u8(p++, b)) return fail(c.err, "x coordinates truncated");
        v += (f & 16) ? int32_t(b) : -int32_t(b);
      } else if (!(f & 16)) {
        int16_t w;
        if (!d.i16(p, w)) return fail(c.err, "x coordinates truncated");
        p += 2;
        v += w;
      }
      rx[i] = v;
    }
    v = 0;
    for (size_t i = 0; i < np; ++i) {  // y coordinates
      const uint8_t f = fl[i];
      if (f & 4) {
        uint8_t b;
        if (!d.u8(p++, b)) return fail(c.err, "y coordinates truncated");
        v += (f & 32) ? int32_t(b) : -int32_t(b);
      } else if (!(f & 32)) {
        int16_t w;
        if (!d.i16(p, w)) return fail(c.err, "y coordinates truncated");
        p += 2;
        v += w;
      }
      ry[i] = v;
    }
    rx[np] = p1;
    rx[np + 1] = p2;

    std::vector<int64_t> dx, dy;
    if (!varDeltas(c, g, rx, ry, ends, dx, dy)) return false;

    const size_t base = out.points.size();
    out.points.resize(base + np);
    const bool varPath = c.var != nullptr;  // only ever set for a non-default instance
    const bool unit = c.scale.identity();
    for (size_t i = 0; i < np; ++i) {
      OutlinePoint& pt = out.points[base + i];
      if (!varPath) {
        pt.x = mulFix(rx[i], c.scale.x);
        pt.y = mulFix(ry[i], c.scale.y);
      } else if (unit) {
        pt.x = rx[i] + int32_t(fixedToInt(dx[i]));
        pt.y = ry[i] + int32_t(fixedToInt(dy[i]));
      } else {
        pt.x = scaleUnrounded(rx[i] * 64 + int32_t(fixedToFdot6(dx[i])), c.scale.x);
        pt.y = scaleUnrounded(ry[i] * 64 + int32_t(fixedToFdot6(dy[i])), c.scale.y);
      }
      pt.tag = (fl[i] & 1) ? kOn : 0;
    }
    if (!varPath) {
      pp1x = mulFix(p1, c.scale.x);
      pp2x = mulFix(p2, c.scale.x);
    } else if (unit) {
      pp1x = p1 + int32_t(fixedToInt(dx[np]));
      pp2x = p2 + int32_t(fixedToInt(dx[np + 1]));
    } else {
      pp1x = scaleUnrounded(p1 * 64 + int32_t(fixedToFdot6(dx[np])), c.scale.x);
      pp2x = scaleUnrounded(p2 * 64 + int32_t(fixedToFdot6(dx[np + 1])), c.scale.x);
    }
    for (uint16_t e : ends) out.contourEnds.push_back(uint16_t(base + e));
    return true;
  }

  // ── composite glyph ──
  enum : uint16_t {
    kArgsWords = 0x1, kArgsXY = 0x2, kHaveScale = 0x8, kMore = 0x20,
    kXYScale = 0x40, kTwoByTwo = 0x80, kUseMyMetrics = 0x200,
    kScaledOffset = 0x800, kUnscaledOffset = 0x1000
  };
  struct Comp {
    uint16_t flags = 0, gi = 0;
    int32_t a1 = 0, a2 = 0;
    int32_t xx = 0x10000, xy = 0, yx = 0, yy = 0x10000;
    bool haveMatrix = false;
  };
  std::vector<Comp> comps;
  size_t p = 10;
  uint16_t flags;
  do {
    Comp cp;
    if (!d.u16(p, flags) || !d.u16(p + 2, cp.gi)) return fail(c.err, "component truncated");
    cp.flags = flags;
    p += 4;
    if (++c.components > kMaxComponents) return fail(c.err, "too many components");
    if (flags & kArgsWords) {
      int16_t x, y;
      uint16_t ux, uy;
      if (!d.i16(p, x) || !d.i16(p + 2, y) || !d.u16(p, ux) || !d.u16(p + 2, uy))
        return fail(c.err, "component args truncated");
      cp.a1 = (flags & kArgsXY) ? x : ux;
      cp.a2 = (flags & kArgsXY) ? y : uy;
      p += 4;
    } else {
      uint8_t ux, uy;
      if (!d.u8(p, ux) || !d.u8(p + 1, uy)) return fail(c.err, "component args truncated");
      cp.a1 = (flags & kArgsXY) ? int32_t(int8_t(ux)) : ux;
      cp.a2 = (flags & kArgsXY) ? int32_t(int8_t(uy)) : uy;
      p += 2;
    }
    int16_t m0, m1, m2, m3;
    if (flags & kHaveScale) {
      if (!d.i16(p, m0)) return fail(c.err, "component scale truncated");
      cp.xx = cp.yy = int32_t(m0) * 4;
      p += 2;
    } else if (flags & kXYScale) {
      if (!d.i16(p, m0) || !d.i16(p + 2, m1)) return fail(c.err, "component scale truncated");
      cp.xx = int32_t(m0) * 4;
      cp.yy = int32_t(m1) * 4;
      p += 4;
    } else if (flags & kTwoByTwo) {
      if (!d.i16(p, m0) || !d.i16(p + 2, m1) || !d.i16(p + 4, m2) || !d.i16(p + 6, m3))
        return fail(c.err, "component matrix truncated");
      cp.xx = int32_t(m0) * 4;
      cp.yx = int32_t(m1) * 4;
      cp.xy = int32_t(m2) * 4;
      cp.yy = int32_t(m3) * 4;
      p += 8;
    }
    cp.haveMatrix = flags & (kHaveScale | kXYScale | kTwoByTwo);
    comps.push_back(cp);
  } while (flags & kMore);

  // Variable instance: component offsets and the phantom points carry gvar deltas.
  int32_t q1 = p1, q2 = p2;
  if (varBlend(c)) {
    const size_t k = comps.size();
    std::vector<int32_t> px(k + 4, 0), py(k + 4, 0);
    std::vector<uint16_t> ends(k);
    for (size_t i = 0; i < k; ++i) { px[i] = comps[i].a1; py[i] = comps[i].a2; ends[i] = uint16_t(i); }
    px[k] = p1;
    px[k + 1] = p2;
    std::vector<int64_t> dx, dy;
    if (!varDeltas(c, g, px, py, ends, dx, dy)) return false;
    for (size_t i = 0; i < k; ++i)
      if (comps[i].flags & kArgsXY) {
        comps[i].a1 = int16_t(comps[i].a1 + fixedToInt(dx[i]));
        comps[i].a2 = int16_t(comps[i].a2 + fixedToInt(dy[i]));
      }
    q1 = p1 + int32_t(fixedToInt(dx[k]));
    q2 = p2 + int32_t(fixedToInt(dx[k + 1]));
  }
  pp1x = mulFix(q1, c.scale.x);
  pp2x = mulFix(q2, c.scale.x);

  for (const Comp& cp : comps) {
    const uint16_t cflags = cp.flags;
    const int32_t a1 = cp.a1, a2 = cp.a2, xx = cp.xx, xy = cp.xy, yx = cp.yx, yy = cp.yy;
    const bool haveMatrix = cp.haveMatrix;

    Outline child;
    int32_t childPp1, childPp2;
    if (!loadTT(c, cp.gi, depth + 1, child, childPp1, childPp2)) return false;
    if (cflags & kUseMyMetrics) { pp1x = childPp1; pp2x = childPp2; }
    if (child.points.empty()) continue;

    if (haveMatrix)
      for (auto& pt : child.points) {
        const int32_t nx = mulFix(pt.x, xx) + mulFix(pt.y, xy);
        const int32_t ny = mulFix(pt.x, yx) + mulFix(pt.y, yy);
        pt.x = nx;
        pt.y = ny;
      }

    int32_t dx, dy;
    if (!(cflags & kArgsXY)) {
      // Point matching: parent point a1 meets child point a2.
      if (size_t(a1) >= out.points.size() || size_t(a2) >= child.points.size())
        return fail(c.err, "component point index out of range");
      dx = out.points[size_t(a1)].x - child.points[size_t(a2)].x;
      dy = out.points[size_t(a1)].y - child.points[size_t(a2)].y;
    } else {
      dx = a1;
      dy = a2;
      if (haveMatrix && (cflags & kScaledOffset) && !(cflags & kUnscaledOffset)) {
        const double sx = std::hypot(xx / 65536.0, xy / 65536.0);
        const double sy = std::hypot(yy / 65536.0, yx / 65536.0);
        dx = mulFix(dx, int32_t(std::lround(sx * 65536.0)));
        dy = mulFix(dy, int32_t(std::lround(sy * 65536.0)));
      }
      dx = mulFix(dx, c.scale.x);  // FreeType scales the offset last, unrounded
      dy = mulFix(dy, c.scale.y);
    }
    if (out.points.size() + child.points.size() > kMaxPoints)
      return fail(c.err, "too many points");
    const size_t base = out.points.size();
    for (auto pt : child.points) {
      pt.x += dx;
      pt.y += dy;
      out.points.push_back(pt);
    }
    for (uint16_t e : child.contourEnds) out.contourEnds.push_back(uint16_t(base + e));
  }
  return true;
}

}  // namespace

bool loadOutline(const Font& font, uint32_t glyph, Outline& out, std::string* err,
                 const Scale& scale, const VarView* var) {
  out.clear();
  if (glyph >= font.numGlyphs()) return fail(err, "glyph id out of range");
  if (var && (!var->font || !var->instance)) return fail(err, "incomplete variation instance");
  if (var && font.outlineKind() != OutlineKind::TrueType)
    return fail(err, "variations are supported for TrueType outlines only (no CFF2)");
  // FreeType marks a face as a variation only when some normalized coordinate is
  // non-zero; the default instance takes the ordinary (rounded) path.
  if (var && !var->instance->varying()) var = nullptr;
  bool ok;
  if (font.outlineKind() == OutlineKind::TrueType) {
    Ctx c{font, font.table(tag('g', 'l', 'y', 'f')), font.table(tag('l', 'o', 'c', 'a')),
          font.head().indexToLocFormat != 0, 0, scale, err, var};
    int32_t pp1x = 0, pp2x = 0;
    ok = loadTT(c, glyph, 0, out, pp1x, pp2x);
    out.advance = pp2x - pp1x;
    if (ok && pp1x != 0)
      for (auto& pt : out.points) pt.x -= pp1x;
  } else if (font.outlineKind() == OutlineKind::Cff) {
    ok = loadCffOutline(font, glyph, out, err);
    {
      HMetric hm;
      font.hmtx(glyph, hm);
      out.advance = mulFix(int32_t(hm.advance), scale.x);
    }
    // FreeType interprets the charstring unscaled and scales the finished
    // integer outline point by point.
    if (ok && !scale.identity())
      for (auto& pt : out.points) {
        pt.x = mulFix(pt.x, scale.x);
        pt.y = mulFix(pt.y, scale.y);
      }
    out.cubic = true;
  } else {
    ok = fail(err, "no supported outline table (glyf/CFF)");
  }
  if (!ok) out.clear();
  return ok;
}

bool glyphAdvance(const Font& font, uint32_t glyph, const Scale& scale, int32_t& advance,
                  const VarView* var) {
  Outline o;
  if (!loadOutline(font, glyph, o, nullptr, scale, var)) return false;
  advance = o.advance;
  return true;
}

}  // namespace vfe::sfnt

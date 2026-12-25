#include "variation.hh"
#include "wide_math.hh"

#include <algorithm>
#include <cstdlib>

namespace vfe::sfnt {
namespace {

// ── FreeType's fixed-point helpers, on 64-bit values ────────────────────────
using Fixed = int64_t;

Fixed mulFix64(Fixed a, Fixed b) {  // FT_MulFix: (a*b) >> 16, half away from zero
  const bool neg = (a < 0) != (b < 0);
  const uint64_t r = (uint64_t(std::llabs(a)) * uint64_t(std::llabs(b)) + 0x8000) >> 16;
  return neg ? -Fixed(r) : Fixed(r);
}
Fixed mulDiv64(Fixed a, Fixed b, Fixed c) {  // FT_MulDiv: a*b/c, half away from zero
  if (c == 0) return 0x7FFFFFFF;
  const bool neg = ((a < 0) != (b < 0)) != (c < 0);
  const uint64_t ua = uint64_t(std::llabs(a)), ub = uint64_t(std::llabs(b)), uc = uint64_t(std::llabs(c));
  if (ua < (1ull << 31) && ub < (1ull << 31)) {  // product fits 64 bits: the common case
    const uint64_t q = (ua * ub + (uc >> 1)) / uc;
    return neg ? -Fixed(q) : Fixed(q);
  }
  const uint64_t q = wide::mulAddDiv(ua, ub, uc >> 1, uc);   // 128-bit intermediate, no __int128 (armeabi-v7a)
  return neg ? -Fixed(q) : Fixed(q);
}
Fixed divFix64(Fixed a, Fixed b) {  // FT_DivFix: (a << 16) / b, half away from zero
  if (b == 0) return 0x7FFFFFFF;
  const bool neg = (a < 0) != (b < 0);
  const uint64_t ua = uint64_t(std::llabs(a)), ub = uint64_t(std::llabs(b));
  if (ua < (1ull << 46)) {
    const uint64_t q = ((ua << 16) + (ub >> 1)) / ub;
    return neg ? -Fixed(q) : Fixed(q);
  }
  const uint64_t q = wide::shl16AddDiv(ua, ub >> 1, ub);
  return neg ? -Fixed(q) : Fixed(q);
}
Fixed fdot14ToFixed(int32_t v) { return Fixed(v) * 4; }

// Hard limits: a hostile gvar fails instead of running away.
constexpr size_t kMaxAxes = 64;
constexpr size_t kMaxTuples = 4095;
constexpr uint64_t kMaxWork = 16u << 20;  // tuples x points per glyph

uint16_t U16(const ByteView& v, size_t o) { uint16_t x = 0; v.u16(o, x); return x; }
int16_t I16(const ByteView& v, size_t o) { int16_t x = 0; v.i16(o, x); return x; }
uint32_t U32(const ByteView& v, size_t o) { uint32_t x = 0; v.u32(o, x); return x; }
int32_t I32(const ByteView& v, size_t o) { int32_t x = 0; v.i32(o, x); return x; }

bool fail(std::string* why, const char* m) { if (why) *why = m; return false; }

// ── gvar packed data (ft_var_readpackedpoints / ft_var_readpackeddeltas) ────

// Returns false on a malformed run. `all` is set for "every point" (count 0).
bool readPackedPoints(const ByteView& d, size_t& p, std::vector<uint16_t>& pts, bool& all) {
  pts.clear();
  all = false;
  uint8_t b;
  if (!d.u8(p++, b)) return false;
  size_t n = b;
  if (n == 0) { all = true; return true; }
  if (n & 0x80) {
    uint8_t b2;
    if (!d.u8(p++, b2)) return false;
    n = ((n & 0x7F) << 8) | b2;
  }
  uint16_t first = 0;
  while (pts.size() < n) {
    uint8_t run;
    if (!d.u8(p++, run)) return false;
    size_t cnt = size_t(run & 0x7F) + 1;
    if (cnt > n - pts.size()) cnt = n - pts.size();
    for (size_t j = 0; j < cnt; ++j) {
      if (run & 0x80) {
        uint16_t w;
        if (!d.u16(p, w)) return false;
        p += 2;
        first = uint16_t(first + w);
      } else {
        uint8_t w;
        if (!d.u8(p, w)) return false;
        p += 1;
        first = uint16_t(first + w);
      }
      pts.push_back(first);
    }
  }
  return true;
}

bool readPackedDeltas(const ByteView& d, size_t& p, size_t count, std::vector<Fixed>& out) {
  out.assign(count, 0);
  size_t i = 0;
  while (i < count) {
    uint8_t run;
    if (!d.u8(p++, run)) return false;
    size_t cnt = size_t(run & 0x3F) + 1;
    if (cnt > count - i) cnt = count - i;
    if (run & 0x80) {
      i += cnt;  // zeros
    } else if (run & 0x40) {
      for (size_t j = 0; j < cnt; ++j) {
        int16_t w;
        if (!d.i16(p, w)) return false;
        p += 2;
        out[i++] = Fixed(w) * 65536;
      }
    } else {
      for (size_t j = 0; j < cnt; ++j) {
        uint8_t w;
        if (!d.u8(p++, w)) return false;
        out[i++] = Fixed(int8_t(w)) * 65536;
      }
    }
  }
  return true;
}

// ── inferred deltas (tt_delta_shift / tt_delta_interpolate / tt_interpolate_deltas) ──

struct Pts {  // 16.16 original and varied positions of every point, x then y
  std::vector<Fixed> ix, iy, ox, oy;
};

void deltaShift(size_t p1, size_t p2, size_t ref, Pts& s) {
  const Fixed dx = s.ox[ref] - s.ix[ref], dy = s.oy[ref] - s.iy[ref];
  if (dx == 0 && dy == 0) return;
  for (size_t p = p1; p < ref; ++p) { s.ox[p] += dx; s.oy[p] += dy; }
  for (size_t p = ref + 1; p <= p2; ++p) { s.ox[p] += dx; s.oy[p] += dy; }
}

void deltaInterpolate(size_t p1, size_t p2, size_t ref1, size_t ref2, Pts& s) {
  if (p1 > p2) return;
  for (int i = 0; i <= 1; ++i) {  // x, then y: ref1/ref2 swaps carry over, as in FreeType
    std::vector<Fixed>& in = i == 0 ? s.ix : s.iy;
    std::vector<Fixed>& out = i == 0 ? s.ox : s.oy;
    if (in[ref1] > in[ref2]) std::swap(ref1, ref2);
    const Fixed in1 = in[ref1], in2 = in[ref2], out1 = out[ref1], out2 = out[ref2];
    const Fixed d1 = out1 - in1, d2 = out2 - in2;
    if (in1 != in2 || out1 == out2) {
      const Fixed scale = in1 != in2 ? divFix64(out2 - out1, in2 - in1) : 0;
      for (size_t p = p1; p <= p2; ++p) {
        Fixed o = in[p];
        if (o <= in1) o += d1;
        else if (o >= in2) o += d2;
        else o = out1 + mulFix64(o - in1, scale);
        out[p] = o;
      }
    }
  }
}

void interpolateDeltas(const uint16_t* contourEnds, size_t nContours, size_t nPoints,
                       const std::vector<char>& has, Pts& s) {
  size_t point = 0;
  for (size_t c = 0; c < nContours; ++c) {
    const size_t endPoint = contourEnds[c];
    if (endPoint >= nPoints) return;  // malformed contour table: nothing more to infer
    const size_t firstPoint = point;
    while (point <= endPoint && !has[point]) ++point;
    if (point > endPoint) { point = endPoint + 1; continue; }
    const size_t firstDelta = point;
    size_t cur = point;
    ++point;
    while (point <= endPoint) {
      if (has[point]) {
        deltaInterpolate(cur + 1, point - 1, cur, point, s);
        cur = point;
      }
      ++point;
    }
    if (cur == firstDelta) {
      deltaShift(firstPoint, endPoint, cur, s);
    } else {
      deltaInterpolate(cur + 1, endPoint, cur, firstDelta, s);
      if (firstDelta > 0) deltaInterpolate(firstPoint, firstDelta - 1, cur, firstDelta, s);
    }
  }
}

}  // namespace

// ── fvar / avar / gvar / HVAR ───────────────────────────────────────────────

bool VarFont::init(const Font& font, std::string* why) {
  font_ = &font;
  axes_.clear();
  avar_.clear();
  gvar_ = hvar_ = ByteView();
  const ByteView fv = font.table(tag('f', 'v', 'a', 'r'));
  if (fv.empty()) return fail(why, "no fvar table");
  if (font.table(tag('C', 'F', 'F', '2')).size())
    return fail(why, "CFF2 variable fonts are not supported");
  if (U16(fv, 0) != 1) return fail(why, "unsupported fvar version");
  const size_t axesOff = U16(fv, 4), axisCount = U16(fv, 8), axisSize = U16(fv, 10);
  if (axisCount == 0 || axisCount > kMaxAxes || axisSize < 20) return fail(why, "bad fvar axes");
  for (size_t i = 0; i < axisCount; ++i) {
    const size_t r = axesOff + i * axisSize;
    Axis a;
    uint32_t t;
    if (!fv.u32(r, t) || !fv.i32(r + 4, a.minimum) || !fv.i32(r + 8, a.def) || !fv.i32(r + 12, a.maximum))
      return fail(why, "fvar axis truncated");
    a.tag = t;
    axes_.push_back(a);
  }

  // avar: version 1 only. FreeType ignores an avar whose axis count disagrees.
  const ByteView av = font.table(tag('a', 'v', 'a', 'r'));
  if (!av.empty()) {
    const uint16_t major = U16(av, 0);
    if (major == 2) return fail(why, "avar version 2 is not supported");
    if (major == 1 && U16(av, 6) == axisCount) {
      size_t p = 8;
      std::vector<Seg> segs(axisCount);
      bool ok = true;
      for (size_t i = 0; i < axisCount && ok; ++i) {
        uint16_t pairs;
        if (!av.u16(p, pairs) || size_t(pairs) * 4 > av.size()) { ok = false; break; }
        p += 2;
        for (uint16_t j = 0; j < pairs; ++j) {
          int16_t from, to;
          if (!av.i16(p, from) || !av.i16(p + 2, to)) { ok = false; break; }
          p += 4;
          segs[i].from.push_back(int32_t(fdot14ToFixed(from)));
          segs[i].to.push_back(int32_t(fdot14ToFixed(to)));
        }
      }
      if (ok) avar_ = std::move(segs);
    }
  }

  // gvar
  gvar_ = font.table(tag('g', 'v', 'a', 'r'));
  if (!gvar_.empty()) {
    if (U16(gvar_, 0) != 1 || U16(gvar_, 4) != axisCount) {
      gvar_ = ByteView();
    } else {
      gvAxisCount_ = U16(gvar_, 4);
      gvSharedCount_ = U16(gvar_, 6);
      gvSharedOffset_ = U32(gvar_, 8);
      gvGlyphCount_ = U16(gvar_, 12);
      gvFlags_ = U16(gvar_, 14);
      gvDataOffset_ = U32(gvar_, 16);
      shared_.clear();
      for (size_t i = 0; i < size_t(gvSharedCount_) * gvAxisCount_; ++i) {
        int16_t v;
        if (!gvar_.i16(gvSharedOffset_ + 2 * i, v)) { gvar_ = ByteView(); break; }
        shared_.push_back(int32_t(fdot14ToFixed(v)));
      }
    }
  }

  // HVAR (advance deltas). A table that fails to parse is treated as absent,
  // like FreeType: the glyph's phantom-point deltas then carry the advance.
  const ByteView hv = font.table(tag('H', 'V', 'A', 'R'));
  hvStore_ = Store();
  hvWidth_ = IdxMap();
  if (!hv.empty() && U16(hv, 0) == 1) {
    const uint32_t storeOff = U32(hv, 4), widthOff = U32(hv, 8);
    if (storeOff && loadStore(hv, storeOff, hvStore_) &&
        (!widthOff || loadMap(hv, widthOff, hvStore_, hvWidth_)))
      hvar_ = hv;
    else
      hvStore_ = Store();
  }
  return true;
}

bool VarFont::instance(const int32_t* design, size_t n, Instance& out) const {
  const size_t na = axes_.size();
  out.normalized.assign(na, 0);
  if (n > na) n = na;
  std::vector<Fixed> coords(na);
  for (size_t i = 0; i < na; ++i) coords[i] = i < n ? design[i] : axes_[i].def;
  // ft_var_to_normalized
  for (size_t i = 0; i < na; ++i) {
    const Axis& a = axes_[i];
    Fixed c = coords[i], v;
    if (c > a.def)
      v = c >= a.maximum ? 0x10000 : divFix64(c - a.def, Fixed(a.maximum) - a.def);
    else if (c < a.def)
      v = c <= a.minimum ? -0x10000 : divFix64(c - a.def, Fixed(a.def) - a.minimum);
    else
      v = 0;
    out.normalized[i] = int32_t(v);
  }
  if (!avar_.empty()) {
    for (size_t i = 0; i < na; ++i) {
      const Seg& sg = avar_[i];
      for (size_t j = 1; j < sg.from.size(); ++j) {
        if (out.normalized[i] < sg.from[j]) {
          out.normalized[i] = int32_t(
              mulDiv64(Fixed(out.normalized[i]) - sg.from[j - 1], Fixed(sg.to[j]) - sg.to[j - 1],
                       Fixed(sg.from[j]) - sg.from[j - 1]) + sg.to[j - 1]);
          break;
        }
      }
    }
  }
  return true;
}

bool VarFont::loadStore(const ByteView& t, size_t off, Store& s) const {
  s = Store();
  if (U16(t, off) != 1) return false;
  const uint32_t regionOff = U32(t, off + 2);
  const uint16_t dataCount = U16(t, off + 6);
  if (dataCount == 0) return false;
  const size_t ra = off + regionOff;
  const uint16_t axisCount = U16(t, ra), regionCount = U16(t, ra + 2);
  if (axisCount != axes_.size() || regionCount >= 32768) return false;
  s.axisCount = axisCount;
  s.regions.resize(regionCount);
  for (size_t r = 0; r < regionCount; ++r) {
    Region& g = s.regions[r];
    for (size_t a = 0; a < axisCount; ++a) {
      int16_t st, pk, en;
      const size_t q = ra + 4 + (r * axisCount + a) * 6;
      if (!t.i16(q, st) || !t.i16(q + 2, pk) || !t.i16(q + 4, en)) return false;
      if ((st < 0 && en > 0) || st > pk || pk > en) pk = 0;
      g.start.push_back(int32_t(fdot14ToFixed(st)));
      g.peak.push_back(int32_t(fdot14ToFixed(pk)));
      g.end.push_back(int32_t(fdot14ToFixed(en)));
    }
  }
  s.data.resize(dataCount);
  for (size_t i = 0; i < dataCount; ++i) {
    uint32_t doff;
    if (!t.u32(off + 8 + 4 * i, doff)) return false;
    const size_t d = off + doff;
    VarData& vd = s.data[i];
    vd.itemCount = U16(t, d);
    uint16_t wdc = U16(t, d + 2);
    vd.regionIdxCount = U16(t, d + 4);
    vd.longWords = wdc & 0x8000;
    vd.wordDeltaCount = wdc & 0x7FFF;
    if (vd.wordDeltaCount > vd.regionIdxCount || vd.regionIdxCount > regionCount) return false;
    for (size_t j = 0; j < vd.regionIdxCount; ++j) {
      uint16_t ri;
      if (!t.u16(d + 6 + 2 * j, ri) || ri >= regionCount) return false;
      vd.regionIndices.push_back(ri);
    }
    size_t per = size_t(vd.wordDeltaCount) + vd.regionIdxCount;
    if (vd.longWords) per *= 2;
    if (!t.sub(d + 6 + 2 * size_t(vd.regionIdxCount), per * vd.itemCount, vd.deltaSet)) return false;
  }
  s.ok = true;
  return true;
}

bool VarFont::loadMap(const ByteView& t, size_t off, const Store& s, IdxMap& m) const {
  m = IdxMap();
  uint8_t format, entryFormat;
  if (!t.u8(off, format) || !t.u8(off + 1, entryFormat)) return false;
  uint32_t count;
  size_t p;
  if (format == 0) { count = U16(t, off + 2); p = off + 4; }
  else if (format == 1) { count = U32(t, off + 2); p = off + 6; }
  else return false;
  if (entryFormat & 0xC0) return false;
  const size_t entrySize = ((entryFormat & 0x30) >> 4) + 1;
  const unsigned innerBits = (entryFormat & 0x0F) + 1;
  const uint32_t innerMask = (1u << innerBits) - 1;
  if (uint64_t(count) * entrySize > t.size() || count == 0) return false;
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t data = 0;
    for (size_t j = 0; j < entrySize; ++j) {
      uint8_t b;
      if (!t.u8(p++, b)) return false;
      data = (data << 8) | b;
    }
    if (data == 0xFFFFFFFFu) { m.outer.push_back(0xFFFF); m.inner.push_back(0xFFFF); continue; }
    const uint32_t outer = data >> innerBits, inner = data & innerMask;
    if (outer >= s.data.size() || inner >= s.data[outer].itemCount) return false;
    m.outer.push_back(uint16_t(outer));
    m.inner.push_back(uint16_t(inner));
  }
  m.present = true;
  return true;
}

int32_t VarFont::itemDelta(const Store& s, uint32_t outer, uint32_t inner, const Instance& inst) const {
  if (outer == 0xFFFF && inner == 0xFFFF) return 0;
  if (outer >= s.data.size()) return 0;
  const VarData& vd = s.data[outer];
  if (inner >= vd.itemCount || vd.regionIdxCount == 0) return 0;
  size_t per = size_t(vd.wordDeltaCount) + vd.regionIdxCount;
  if (vd.longWords) per *= 2;
  size_t p = per * inner;
  int64_t total = 0;
  for (size_t m = 0; m < vd.regionIdxCount; ++m) {
    const Region& r = s.regions[vd.regionIndices[m]];
    // tt_calculate_scalar
    Fixed scalar = 0x10000;
    for (size_t a = 0; a < s.axisCount && a < inst.normalized.size(); ++a) {
      const Fixed ncv = inst.normalized[a];
      if (r.peak[a] == ncv || r.peak[a] == 0) continue;
      if (ncv <= r.start[a] || ncv >= r.end[a]) { scalar = 0; break; }
      if (ncv < r.peak[a]) scalar = mulDiv64(scalar, ncv - r.start[a], Fixed(r.peak[a]) - r.start[a]);
      else scalar = mulDiv64(scalar, Fixed(r.end[a]) - ncv, Fixed(r.end[a]) - r.peak[a]);
    }
    const bool word = m < vd.wordDeltaCount;
    const size_t width = vd.longWords ? (word ? 4 : 2) : (word ? 2 : 1);
    if (scalar) {
      int32_t delta;
      if (vd.longWords) delta = word ? I32(vd.deltaSet, p) : I16(vd.deltaSet, p);
      else delta = word ? I16(vd.deltaSet, p) : int8_t(vd.deltaSet.data()[p]);
      total += int64_t(delta) * scalar;
    }
    p += width;
  }
  return int32_t((total + 0x8000) >> 16);
}

int32_t VarFont::advanceDelta(uint32_t glyph, const Instance& inst) const {
  if (hvar_.empty() || !hvStore_.ok || !inst.varying()) return 0;
  uint32_t outer = 0, inner = glyph;
  if (hvWidth_.present) {
    const size_t idx = std::min<size_t>(glyph, hvWidth_.outer.size() - 1);
    outer = hvWidth_.outer[idx];
    inner = hvWidth_.inner[idx];
  }
  return itemDelta(hvStore_, outer, inner, inst);
}

bool VarFont::glyphDeltas(uint32_t glyph, const Instance& inst, const int32_t* px, const int32_t* py,
                          size_t n, const uint16_t* contourEnds, size_t nContours,
                          std::vector<int64_t>& dx, std::vector<int64_t>& dy, std::string* err) const {
  dx.assign(n, 0);
  dy.assign(n, 0);
  if (!inst.varying() || gvar_.empty()) return true;
  if (glyph >= gvGlyphCount_) return true;
  // glyph data range
  uint32_t a, b;
  if (gvFlags_ & 1) {
    a = U32(gvar_, 20 + 4 * size_t(glyph));
    b = U32(gvar_, 20 + 4 * size_t(glyph) + 4);
  } else {
    a = uint32_t(U16(gvar_, 20 + 2 * size_t(glyph))) * 2;
    b = uint32_t(U16(gvar_, 20 + 2 * size_t(glyph) + 2)) * 2;
  }
  if (a == b) return true;
  if (b < a) return fail(err, "gvar offsets not ascending");
  ByteView d;
  if (!gvar_.sub(size_t(gvDataOffset_) + a, size_t(b) - a, d)) return fail(err, "gvar glyph data outside table");
  const size_t dataSize = d.size();

  uint16_t tupleCount, offsetToData;
  if (!d.u16(0, tupleCount) || !d.u16(2, offsetToData)) return fail(err, "gvar header truncated");
  if (offsetToData > dataSize || (tupleCount & 0x0FFF) * 4u > dataSize) return fail(err, "bad gvar glyph header");
  const size_t nTuples = tupleCount & 0x0FFF;
  if (nTuples > kMaxTuples || uint64_t(nTuples) * n > kMaxWork) return fail(err, "gvar glyph too heavy");

  const size_t na = gvAxisCount_;
  size_t dataPos = offsetToData;
  // Scratch buffers live per thread so a glyph load does not allocate.
  static thread_local std::vector<uint16_t> sharedPts, localPts;
  static thread_local std::vector<char> has;
  static thread_local std::vector<int32_t> peak, imStart, imEnd;
  static thread_local std::vector<Fixed> ddx, ddy;
  static thread_local Pts s;
  sharedPts.clear();
  bool sharedAll = false, haveShared = false;
  if (tupleCount & 0x8000) {
    size_t q = dataPos;
    haveShared = readPackedPoints(d, q, sharedPts, sharedAll);
    if (!haveShared) { sharedPts.clear(); sharedAll = false; }
    dataPos = q;  // FreeType continues after whatever was consumed
  }

  s.ix.resize(n); s.iy.resize(n); s.ox.resize(n); s.oy.resize(n);
  has.assign(n, 0);
  for (size_t j = 0; j < n; ++j) { s.ix[j] = Fixed(px[j]) * 65536; s.iy[j] = Fixed(py[j]) * 65536; }

  size_t hp = 4;  // tuple headers follow the 4-byte glyph header
  peak.assign(na, 0); imStart.assign(na, 0); imEnd.assign(na, 0);
  for (size_t i = 0; i < nTuples; ++i) {
    uint16_t tupleDataSize, tupleIndex;
    if (!d.u16(hp, tupleDataSize) || !d.u16(hp + 2, tupleIndex)) return fail(err, "gvar tuple header truncated");
    hp += 4;
    const int32_t* tc;
    if (tupleIndex & 0x8000) {
      for (size_t j = 0; j < na; ++j) {
        int16_t v;
        if (!d.i16(hp, v)) return fail(err, "gvar peak tuple truncated");
        hp += 2;
        peak[j] = int32_t(fdot14ToFixed(v));
      }
      tc = peak.data();
    } else if ((tupleIndex & 0x0FFF) < gvSharedCount_) {
      tc = shared_.data() + size_t(tupleIndex & 0x0FFF) * na;
    } else {
      return fail(err, "gvar shared tuple index out of range");
    }
    if (tupleIndex & 0x4000) {
      for (size_t j = 0; j < na; ++j) {
        int16_t v;
        if (!d.i16(hp, v)) return fail(err, "gvar intermediate tuple truncated");
        hp += 2;
        imStart[j] = int32_t(fdot14ToFixed(v));
      }
      for (size_t j = 0; j < na; ++j) {
        int16_t v;
        if (!d.i16(hp, v)) return fail(err, "gvar intermediate tuple truncated");
        hp += 2;
        imEnd[j] = int32_t(fdot14ToFixed(v));
      }
    }
    // ft_var_apply_tuple
    Fixed apply = 0x10000;
    for (size_t j = 0; j < na; ++j) {
      if (tc[j] == 0) continue;
      const Fixed ncv = inst.normalized[j];
      if (ncv == 0) { apply = 0; break; }
      if (tc[j] == ncv) continue;
      if (!(tupleIndex & 0x4000)) {
        if ((tc[j] > ncv && ncv > 0) || (tc[j] < ncv && ncv < 0)) apply = mulDiv64(apply, ncv, tc[j]);
        else { apply = 0; break; }
      } else {
        if (ncv <= imStart[j] || ncv >= imEnd[j]) { apply = 0; break; }
        if (ncv < tc[j]) apply = mulDiv64(apply, ncv - imStart[j], Fixed(tc[j]) - imStart[j]);
        else apply = mulDiv64(apply, Fixed(imEnd[j]) - ncv, Fixed(imEnd[j]) - tc[j]);
      }
    }
    const size_t thisData = dataPos;
    dataPos += tupleDataSize;
    if (apply == 0) continue;

    size_t q = thisData;
    const std::vector<uint16_t>* pts = &sharedPts;
    bool all = sharedAll;
    // Without private numbers a tuple uses the shared set; with neither there
    // is nothing to apply (FreeType's NULL points).
    bool ptsOk = (tupleCount & 0x8000) ? haveShared : false;
    if (tupleIndex & 0x2000) {
      ptsOk = readPackedPoints(d, q, localPts, all);
      pts = &localPts;
    }
    const size_t cnt = ptsOk ? (all ? n : pts->size()) : 0;
    if (!ptsOk) continue;
    if (!readPackedDeltas(d, q, cnt, ddx) || !readPackedDeltas(d, q, cnt, ddy)) continue;

    if (all) {
      for (size_t j = 0; j < n; ++j) {
        dx[j] += mulFix64(ddx[j], apply);
        dy[j] += mulFix64(ddy[j], apply);
      }
    } else {
      for (size_t j = 0; j < n; ++j) { has[j] = 0; s.ox[j] = s.ix[j]; s.oy[j] = s.iy[j]; }
      for (size_t j = 0; j < pts->size(); ++j) {
        const size_t idx = (*pts)[j];
        if (idx >= n) continue;
        has[idx] = 1;
        s.ox[idx] += mulFix64(ddx[j], apply);
        s.oy[idx] += mulFix64(ddy[j], apply);
      }
      interpolateDeltas(contourEnds, nContours, n, has, s);
      for (size_t j = 0; j < n; ++j) {
        dx[j] += s.ox[j] - s.ix[j];
        dy[j] += s.oy[j] - s.iy[j];
      }
    }
  }
  return true;
}

}  // namespace vfe::sfnt

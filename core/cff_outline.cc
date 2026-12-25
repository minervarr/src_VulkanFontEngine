// cff_outline.cc — OpenType-CFF (CFF1) glyph outlines: a Type 2 charstring
// interpreter with its own bounds-checked INDEX/DICT readers.
//
// Numbers are 16.16 fixed point inside the interpreter (Type 2 allows
// fractions). The outline is emitted in font units rounded to nearest
// ((v + 0.5) floored); every font of the test corpus has integer coordinates,
// so the rounding rule is only observable on fonts that use fractional
// operands — see docs/05 (T7) for the measured count.
//
// Contour closing follows FreeType's CFF builder: a contour implicitly closes
// at the next moveto / endchar, and a last point equal to the first is dropped.
//
// Hard limits (a hostile font hits these): operand stack 48, subroutine
// nesting 10, 96 stems, 2,000,000 interpreted bytes per glyph, 65535 points,
// seac nesting 1.
#include "glyph_outline.hh"

#include <algorithm>
#include <cmath>

namespace vfe::sfnt {

namespace {

constexpr int kMaxStack = 48;
constexpr int kMaxSubrDepth = 10;
constexpr int kMaxStems = 96;
constexpr long kMaxWork = 2000000;
constexpr size_t kMaxPoints = 65535;

bool fail(std::string* err, const char* msg) {
  if (err) *err = msg;
  return false;
}

// ── INDEX ───────────────────────────────────────────────────────────────────

struct Index {
  ByteView data;      // the object data region
  size_t count = 0;
  size_t offSize = 0;
  ByteView offsets;   // (count + 1) offsets
  size_t end = 0;     // offset just past the INDEX in the source, set by read()

  // Reads an INDEX at `pos` inside `cff`.
  bool read(const ByteView& cff, size_t pos) {
    uint16_t n;
    if (!cff.u16(pos, n)) return false;
    count = n;
    if (n == 0) {
      end = pos + 2;
      data = ByteView();
      return true;
    }
    uint8_t os;
    if (!cff.u8(pos + 2, os) || os < 1 || os > 4) return false;
    offSize = os;
    const size_t offBytes = (size_t(n) + 1) * os;
    if (!cff.sub(pos + 3, offBytes, offsets)) return false;
    uint32_t last;
    if (!off(count, last)) return false;
    // Offsets are 1-based from the byte before the data region.
    if (last < 1) return false;
    if (!cff.sub(pos + 3 + offBytes, last - 1, data)) return false;
    end = pos + 3 + offBytes + (last - 1);
    return true;
  }

  bool off(size_t i, uint32_t& v) const {
    if (i > count) return false;
    v = 0;
    for (size_t k = 0; k < offSize; ++k) {
      uint8_t b;
      if (!offsets.u8(i * offSize + k, b)) return false;
      v = (v << 8) | b;
    }
    return true;
  }

  bool get(size_t i, ByteView& out) const {
    out = ByteView();
    if (i >= count) return false;
    uint32_t a, b;
    if (!off(i, a) || !off(i + 1, b) || a < 1 || b < a) return false;
    return data.sub(a - 1, b - a, out);
  }
};

// ── DICT ────────────────────────────────────────────────────────────────────

// Calls f(op, operands) for each operator in a DICT. Real numbers are kept as 0
// (never needed here); returns false on malformed data.
template <class F>
bool parseDict(const ByteView& d, F&& f) {
  int32_t ops[48];
  int n = 0;
  size_t p = 0;
  while (p < d.size()) {
    uint8_t b0;
    d.u8(p, b0);
    if (b0 <= 21) {
      uint32_t op = b0;
      ++p;
      if (b0 == 12) {
        uint8_t b1;
        if (!d.u8(p++, b1)) return false;
        op = 0x0C00u | b1;
      }
      f(op, ops, n);
      n = 0;
      continue;
    }
    int32_t v = 0;
    if (b0 == 28) {
      int16_t w;
      if (!d.i16(p + 1, w)) return false;
      v = w;
      p += 3;
    } else if (b0 == 29) {
      int32_t w;
      if (!d.i32(p + 1, w)) return false;
      v = w;
      p += 5;
    } else if (b0 == 30) {  // real: skip nibbles to the terminating 0xF
      ++p;
      for (;;) {
        uint8_t b;
        if (!d.u8(p++, b)) return false;
        if ((b & 0xF) == 0xF || (b >> 4) == 0xF) break;
      }
    } else if (b0 >= 32 && b0 <= 246) {
      v = int32_t(b0) - 139;
      ++p;
    } else if (b0 >= 247 && b0 <= 250) {
      uint8_t b1;
      if (!d.u8(p + 1, b1)) return false;
      v = (int32_t(b0) - 247) * 256 + b1 + 108;
      p += 2;
    } else if (b0 >= 251 && b0 <= 254) {
      uint8_t b1;
      if (!d.u8(p + 1, b1)) return false;
      v = -(int32_t(b0) - 251) * 256 - b1 - 108;
      p += 2;
    } else {
      return false;  // reserved
    }
    if (n < 48) ops[n++] = v;
  }
  return true;
}

// ── Font-level data ─────────────────────────────────────────────────────────

struct FdInfo {
  Index subrs;
  bool hasSubrs = false;
  size_t bias = 107;
};

size_t biasFor(size_t count) { return count < 1240 ? 107 : count < 33900 ? 1131 : 32768; }

struct Cff {
  ByteView cff;
  Index charStrings, gsubrs, strings;
  size_t gbias = 107;
  std::vector<FdInfo> fds;       // one for non-CID fonts
  ByteView fdSelect;             // empty for non-CID
  int fdSelectFormat = 0;
  size_t charsetOff = 0;         // 0,1,2 predefined; else offset
  bool isCid = false;
  size_t numGlyphs = 0;

  bool load(const ByteView& t, std::string* err);
  bool fdFor(uint32_t gid, size_t& fd) const;
  bool sidToGid(uint32_t sid, uint32_t& gid) const;
};

bool loadPrivate(const ByteView& cff, size_t size, size_t off, FdInfo& fd) {
  ByteView priv;
  if (!cff.sub(off, size, priv)) return false;
  int32_t subrsOff = 0;
  bool has = false;
  if (!parseDict(priv, [&](uint32_t op, const int32_t* o, int n) {
        if (op == 19 && n >= 1) { subrsOff = o[0]; has = true; }
      }))
    return false;
  if (has) {
    if (subrsOff < 0 || !fd.subrs.read(cff, off + size_t(subrsOff))) return false;
    fd.hasSubrs = true;
    fd.bias = biasFor(fd.subrs.count);
  }
  return true;
}

bool Cff::load(const ByteView& t, std::string* err) {
  cff = t;
  uint8_t major, hdrSize;
  if (!t.u8(0, major) || !t.u8(2, hdrSize) || major != 1)
    return fail(err, "not a CFF1 table");
  Index names, tops;
  if (!names.read(t, hdrSize) || !tops.read(t, names.end) ||
      !strings.read(t, tops.end) || !gsubrs.read(t, strings.end))
    return fail(err, "CFF INDEX malformed");
  gbias = biasFor(gsubrs.count);
  ByteView top;
  if (!tops.get(0, top)) return fail(err, "CFF has no Top DICT");

  int32_t csOff = 0, privSize = 0, privOff = 0, fdArrayOff = 0, fdSelOff = 0, charset = 0;
  bool hasPriv = false;
  if (!parseDict(top, [&](uint32_t op, const int32_t* o, int n) {
        if (op == 17 && n >= 1) csOff = o[0];
        else if (op == 18 && n >= 2) { privSize = o[0]; privOff = o[1]; hasPriv = true; }
        else if (op == 15 && n >= 1) charset = o[0];
        else if (op == 0x0C1E) isCid = true;                       // ROS
        else if (op == 0x0C24 && n >= 1) fdArrayOff = o[0];        // FDArray
        else if (op == 0x0C25 && n >= 1) fdSelOff = o[0];          // FDSelect
      }))
    return fail(err, "Top DICT malformed");
  if (csOff <= 0 || !charStrings.read(t, size_t(csOff)))
    return fail(err, "CharStrings INDEX missing");
  numGlyphs = charStrings.count;
  charsetOff = charset < 0 ? 0 : size_t(charset);

  if (isCid) {
    if (fdArrayOff <= 0 || fdSelOff <= 0) return fail(err, "CID font without FDArray/FDSelect");
    Index fda;
    if (!fda.read(t, size_t(fdArrayOff))) return fail(err, "FDArray malformed");
    if (fda.count == 0 || fda.count > 256) return fail(err, "FDArray size");
    fds.resize(fda.count);
    for (size_t i = 0; i < fda.count; ++i) {
      ByteView fdDict;
      if (!fda.get(i, fdDict)) return fail(err, "FDArray entry");
      int32_t ps = 0, po = 0;
      bool hp = false;
      if (!parseDict(fdDict, [&](uint32_t op, const int32_t* o, int n) {
            if (op == 18 && n >= 2) { ps = o[0]; po = o[1]; hp = true; }
          }))
        return fail(err, "FD DICT malformed");
      if (hp && ps > 0 && po > 0 && !loadPrivate(t, size_t(ps), size_t(po), fds[i]))
        return fail(err, "Private DICT malformed");
    }
    uint8_t fmt;
    if (!t.u8(size_t(fdSelOff), fmt) || (fmt != 0 && fmt != 3))
      return fail(err, "FDSelect format");
    fdSelectFormat = fmt;
    if (!t.sub(size_t(fdSelOff), t.size() - size_t(fdSelOff), fdSelect))
      return fail(err, "FDSelect outside table");
  } else {
    fds.resize(1);
    if (hasPriv && privSize > 0 && privOff > 0 &&
        !loadPrivate(t, size_t(privSize), size_t(privOff), fds[0]))
      return fail(err, "Private DICT malformed");
  }
  return true;
}

bool Cff::fdFor(uint32_t gid, size_t& fd) const {
  if (!isCid) { fd = 0; return true; }
  if (fdSelectFormat == 0) {
    uint8_t v;
    if (!fdSelect.u8(1 + size_t(gid), v) || v >= fds.size()) return false;
    fd = v;
    return true;
  }
  uint16_t nr;
  if (!fdSelect.u16(1, nr)) return false;
  // Ranges: {first u16, fd u8} * nr, then a sentinel u16.
  for (size_t i = 0; i < nr; ++i) {
    uint16_t first, next;
    uint8_t v;
    if (!fdSelect.u16(3 + i * 3, first) || !fdSelect.u8(5 + i * 3, v) ||
        !fdSelect.u16(3 + (i + 1) * 3, next))
      return false;
    if (gid >= first && gid < next) {
      if (v >= fds.size()) return false;
      fd = v;
      return true;
    }
  }
  return false;
}

// Standard Encoding code -> SID (CFF Appendix B); 0 where unencoded.
uint16_t standardSid(uint8_t code) {
  if (code >= 32 && code <= 126) return uint16_t(code - 31);
  static const struct { uint8_t c; uint16_t s; } kHigh[] = {
      {161, 96}, {162, 97}, {163, 98}, {164, 99}, {165, 100}, {166, 101}, {167, 102},
      {168, 103}, {169, 104}, {170, 105}, {171, 106}, {172, 107}, {173, 108}, {174, 109},
      {175, 110}, {177, 111}, {178, 112}, {179, 113}, {180, 114}, {182, 115}, {183, 116},
      {184, 117}, {185, 118}, {186, 119}, {187, 120}, {188, 121}, {189, 122}, {191, 123},
      {193, 124}, {194, 125}, {195, 126}, {196, 127}, {197, 128}, {198, 129}, {199, 130},
      {200, 131}, {202, 132}, {203, 133}, {205, 134}, {206, 135}, {207, 136}, {208, 137},
      {225, 138}, {227, 139}, {232, 140}, {233, 141}, {234, 142}, {235, 143}, {241, 144},
      {245, 145}, {248, 146}, {249, 147}, {250, 148}, {251, 149}};
  for (const auto& e : kHigh)
    if (e.c == code) return e.s;
  return 0;
}

bool Cff::sidToGid(uint32_t sid, uint32_t& gid) const {
  if (charsetOff == 0) {  // ISOAdobe: gid == sid for the standard strings
    if (sid > 228 || sid >= numGlyphs) return false;
    gid = sid;
    return true;
  }
  if (charsetOff <= 2) return false;  // Expert charsets: not supported for seac
  uint8_t fmt;
  if (!cff.u8(charsetOff, fmt)) return false;
  size_t p = charsetOff + 1;
  uint32_t g = 1;  // glyph 0 is .notdef and has no entry
  if (fmt == 0) {
    for (; g < numGlyphs; ++g, p += 2) {
      uint16_t s;
      if (!cff.u16(p, s)) return false;
      if (s == sid) { gid = g; return true; }
    }
    return false;
  }
  while (g < numGlyphs) {
    uint16_t first;
    uint32_t nLeft;
    if (!cff.u16(p, first)) return false;
    if (fmt == 1) {
      uint8_t l;
      if (!cff.u8(p + 2, l)) return false;
      nLeft = l;
      p += 3;
    } else {
      uint16_t l;
      if (!cff.u16(p + 2, l)) return false;
      nLeft = l;
      p += 4;
    }
    if (sid >= first && sid <= first + nLeft) { gid = g + (sid - first); return gid < numGlyphs; }
    g += nLeft + 1;
  }
  return false;
}

// ── Type 2 interpreter ──────────────────────────────────────────────────────

struct Interp {
  const Cff& cff;
  Outline& out;
  std::string* err;
  long work = 0;
  int seacDepth = 0;

  int64_t stack[kMaxStack];  // 16.16
  int sp = 0;
  int64_t x = 0, y = 0;      // current point, 16.16
  int nStems = 0;
  bool haveWidth = false;
  bool open = false;         // a contour is in progress (moveto seen)
  bool started = false;      // its first point has been emitted
  size_t contourStart = 0;
  int64_t startX = 0, startY = 0;
  bool done = false;
  int64_t xOff = 0, yOff = 0;  // translation applied to emitted points (seac accent)
  int64_t trans[kMaxStack];    // storage for put/get (arithmetic ops)

  // 16.16 font units -> integer font units, the way FreeType's CFF engine
  // does it for an unscaled load: each absolute point is multiplied by 1/64
  // (0x400 in 16.16, FT_MulFix rounding half away from zero) and then shifted
  // down 10 bits, which floors. Reproducing it keeps fractional operands
  // bit-identical to FreeType; integer coordinates are unaffected.
  // `scaled` is the value BEFORE the shift: FreeType decides whether a closing
  // point repeats the first one on that finer value, so it is kept per point.
  // FreeType runs the charstring at unity scale (0x400) and scales the finished
  // integer outline afterwards (see loadOutline), so this stays unscaled.
  static int64_t scaleFt(int64_t v) {
    const int64_t p = v * 0x400;
    return p < 0 ? -((-p + 0x8000) >> 16) : (p + 0x8000) >> 16;
  }
  static int32_t toUnits(int64_t scaled) {
    return int32_t(std::clamp<int64_t>(scaled >> 10, INT32_MIN / 2, INT32_MAX / 2));
  }

  std::vector<int64_t> scaledX, scaledY;  // parallel to out.points

  bool addPoint(int64_t px, int64_t py, uint8_t tag) {
    if (out.points.size() >= kMaxPoints) return fail(err, "too many points");
    const int64_t sx = scaleFt(px + xOff), sy = scaleFt(py + yOff);
    OutlinePoint p;
    p.x = toUnits(sx);
    p.y = toUnits(sy);
    p.tag = tag;
    out.points.push_back(p);
    scaledX.push_back(sx);
    scaledY.push_back(sy);
    return true;
  }

  void closeContour() {
    if (!open) return;
    open = false;
    if (!started) return;
    started = false;
    size_t n = out.points.size();
    if (n > 1) {
      // Drop a last on-curve point that repeats the first (FreeType's builder
      // does), judged on the unrounded scaled values.
      const size_t l = n - 1;
      if (l > contourStart && out.points[l].tag == kOn &&
          scaledX[contourStart] == scaledX[l] && scaledY[contourStart] == scaledY[l]) {
        out.points.pop_back();
        scaledX.pop_back();
        scaledY.pop_back();
      }
    }
    n = out.points.size();
    if (n > contourStart) out.contourEnds.push_back(uint16_t(n - 1));
  }

  bool moveTo(int64_t dx, int64_t dy) {
    closeContour();
    x += dx;
    y += dy;
    open = true;
    started = false;
    startX = x;
    startY = y;
    return true;
  }

  bool ensureStarted() {
    if (!open) {  // drawing without a moveto: start at the current point
      open = true;
      startX = x;
      startY = y;
    }
    if (!started) {
      contourStart = out.points.size();
      if (!addPoint(startX, startY, kOn)) return false;
      started = true;
    }
    return true;
  }

  bool lineTo(int64_t dx, int64_t dy) {
    // A zero-length line draws nothing and starts nothing: FreeType's Adobe
    // engine drops it, so the point count only matches if we do too.
    if (dx == 0 && dy == 0) return true;
    if (!ensureStarted()) return false;
    x += dx;
    y += dy;
    return addPoint(x, y, kOn);
  }

  bool curveTo(int64_t d1x, int64_t d1y, int64_t d2x, int64_t d2y, int64_t d3x, int64_t d3y) {
    if (!ensureStarted()) return false;
    x += d1x; y += d1y;
    if (!addPoint(x, y, kCubic)) return false;
    x += d2x; y += d2y;
    if (!addPoint(x, y, kCubic)) return false;
    x += d3x; y += d3y;
    return addPoint(x, y, kOn);
  }

  // The first stack-clearing operator may carry a width argument; drop it.
  void takeWidth(bool extra) {
    if (!haveWidth) {
      haveWidth = true;
      if (extra && sp > 0) {
        for (int i = 1; i < sp; ++i) stack[i - 1] = stack[i];
        --sp;
      }
    }
  }

  bool run(const ByteView& cs, int depth, bool isGlobal, size_t fd);
  bool glyph(uint32_t gid);
};

bool Interp::run(const ByteView& cs, int depth, bool, size_t fd) {
  if (depth > kMaxSubrDepth) return fail(err, "subroutines nested too deep");
  size_t p = 0;
  auto need = [&](int n) { return sp >= n; };
  while (p < cs.size() && !done) {
    if (++work > kMaxWork) return fail(err, "charstring too long");
    uint8_t b0;
    cs.u8(p++, b0);
    // ── operands ──
    if (b0 >= 32 || b0 == 28) {
      if (sp >= kMaxStack) return fail(err, "operand stack overflow");
      int64_t v;
      if (b0 == 28) {
        int16_t w;
        if (!cs.i16(p, w)) return fail(err, "truncated number");
        p += 2;
        v = int64_t(w) * 65536;
      } else if (b0 <= 246) {
        v = int64_t(int(b0) - 139) * 65536;
      } else if (b0 <= 250) {
        uint8_t b1;
        if (!cs.u8(p++, b1)) return fail(err, "truncated number");
        v = int64_t((int(b0) - 247) * 256 + b1 + 108) * 65536;
      } else if (b0 <= 254) {
        uint8_t b1;
        if (!cs.u8(p++, b1)) return fail(err, "truncated number");
        v = int64_t(-(int(b0) - 251) * 256 - b1 - 108) * 65536;
      } else {
        int32_t w;
        if (!cs.i32(p, w)) return fail(err, "truncated number");
        p += 4;
        v = w;  // already 16.16
      }
      stack[sp++] = v;
      continue;
    }
    // ── operators ──
    switch (b0) {
      case 1: case 3: case 18: case 23:  // h/vstem(hm)
        takeWidth(sp & 1);
        nStems += sp / 2;
        sp = 0;
        break;
      case 19: case 20: {  // hintmask / cntrmask (implied vstem first)
        takeWidth(sp & 1);
        nStems += sp / 2;
        sp = 0;
        if (nStems > kMaxStems) return fail(err, "too many stems");
        p += size_t((nStems + 7) / 8);
        if (p > cs.size()) return fail(err, "hintmask truncated");
        break;
      }
      case 21:  // rmoveto
        takeWidth(sp > 2);
        if (!need(2)) return fail(err, "rmoveto operands");
        if (!moveTo(stack[sp - 2], stack[sp - 1])) return false;
        sp = 0;
        break;
      case 22:  // hmoveto
        takeWidth(sp > 1);
        if (!need(1)) return fail(err, "hmoveto operands");
        if (!moveTo(stack[sp - 1], 0)) return false;
        sp = 0;
        break;
      case 4:  // vmoveto
        takeWidth(sp > 1);
        if (!need(1)) return fail(err, "vmoveto operands");
        if (!moveTo(0, stack[sp - 1])) return false;
        sp = 0;
        break;
      case 5:  // rlineto
        for (int i = 0; i + 1 < sp; i += 2)
          if (!lineTo(stack[i], stack[i + 1])) return false;
        sp = 0;
        break;
      case 6: case 7: {  // hlineto / vlineto (alternating)
        bool horiz = b0 == 6;
        for (int i = 0; i < sp; ++i, horiz = !horiz)
          if (!(horiz ? lineTo(stack[i], 0) : lineTo(0, stack[i]))) return false;
        sp = 0;
        break;
      }
      case 8:  // rrcurveto
        for (int i = 0; i + 5 < sp; i += 6)
          if (!curveTo(stack[i], stack[i + 1], stack[i + 2], stack[i + 3], stack[i + 4],
                       stack[i + 5]))
            return false;
        sp = 0;
        break;
      case 24: {  // rcurveline
        int i = 0;
        for (; i + 7 < sp; i += 6)
          if (!curveTo(stack[i], stack[i + 1], stack[i + 2], stack[i + 3], stack[i + 4],
                       stack[i + 5]))
            return false;
        if (i + 1 < sp && !lineTo(stack[i], stack[i + 1])) return false;
        sp = 0;
        break;
      }
      case 25: {  // rlinecurve
        int i = 0;
        for (; i + 7 < sp; i += 2)
          if (!lineTo(stack[i], stack[i + 1])) return false;
        if (i + 5 < sp &&
            !curveTo(stack[i], stack[i + 1], stack[i + 2], stack[i + 3], stack[i + 4], stack[i + 5]))
          return false;
        sp = 0;
        break;
      }
      case 26: {  // vvcurveto
        int i = 0;
        int64_t dx1 = 0;
        if (sp & 1) dx1 = stack[i++];
        for (; i + 3 < sp; i += 4) {
          if (!curveTo(dx1, stack[i], stack[i + 1], stack[i + 2], 0, stack[i + 3])) return false;
          dx1 = 0;
        }
        sp = 0;
        break;
      }
      case 27: {  // hhcurveto
        int i = 0;
        int64_t dy1 = 0;
        if (sp & 1) dy1 = stack[i++];
        for (; i + 3 < sp; i += 4) {
          if (!curveTo(stack[i], dy1, stack[i + 1], stack[i + 2], stack[i + 3], 0)) return false;
          dy1 = 0;
        }
        sp = 0;
        break;
      }
      case 30: case 31: {  // vhcurveto / hvcurveto
        bool horiz = b0 == 31;
        int i = 0;
        while (i + 3 < sp) {
          const bool last = sp - i == 5;
          const int64_t extra = last ? stack[i + 4] : 0;
          bool ok;
          if (horiz)
            ok = curveTo(stack[i], 0, stack[i + 1], stack[i + 2], extra, stack[i + 3]);
          else
            ok = curveTo(0, stack[i], stack[i + 1], stack[i + 2], stack[i + 3], extra);
          if (!ok) return false;
          horiz = !horiz;
          i += 4;
        }
        sp = 0;
        break;
      }
      case 10: case 29: {  // callsubr / callgsubr
        if (!need(1)) return fail(err, "call operand");
        const bool g = b0 == 29;
        const FdInfo& f = cff.fds[fd];
        if (!g && !f.hasSubrs) return fail(err, "callsubr without Subrs");
        const Index& idx = g ? cff.gsubrs : f.subrs;
        const int64_t n = (stack[--sp] >> 16) + int64_t(g ? cff.gbias : f.bias);
        ByteView sub;
        if (n < 0 || !idx.get(size_t(n), sub)) return fail(err, "subroutine index out of range");
        if (!run(sub, depth + 1, g, fd)) return false;
        break;
      }
      case 11:  // return
        return true;
      case 14: {  // endchar (4 extra args => seac)
        takeWidth(sp == 1 || sp == 5);
        if (sp >= 4) {
          if (seacDepth > 0) return fail(err, "nested seac");
          const int64_t adx = stack[sp - 4], ady = stack[sp - 3];
          const uint8_t bchar = uint8_t(stack[sp - 2] >> 16), achar = uint8_t(stack[sp - 1] >> 16);
          closeContour();
          uint32_t bg, ag;
          if (!cff.sidToGid(standardSid(bchar), bg) || !cff.sidToGid(standardSid(achar), ag))
            return fail(err, "seac component not found");
          ++seacDepth;
          const int64_t sx = xOff, sy = yOff;
          // FreeType's Adobe engine emits the ACCENT first, translated by
          // (adx, ady), and the base afterwards; contour order is observable.
          xOff = sx + adx;
          yOff = sy + ady;
          bool ok = glyph(ag);
          xOff = sx;
          yOff = sy;
          if (ok) ok = glyph(bg);
          --seacDepth;
          if (!ok) return false;
        } else {
          closeContour();
        }
        done = true;
        sp = 0;
        return true;
      }
      case 12: {
        uint8_t b1;
        if (!cs.u8(p++, b1)) return fail(err, "truncated escape");
        auto bin = [&](auto f) {
          if (!need(2)) return false;
          stack[sp - 2] = f(stack[sp - 2], stack[sp - 1]);
          --sp;
          return true;
        };
        switch (b1) {
          case 34: {  // hflex
            if (!need(7)) return fail(err, "hflex operands");
            const int64_t* a = stack;
            if (!curveTo(a[0], 0, a[1], a[2], a[3], 0)) return false;
            if (!curveTo(a[4], 0, a[5], -a[2], a[6], 0)) return false;
            sp = 0;
            break;
          }
          case 35: {  // flex
            if (!need(12)) return fail(err, "flex operands");
            const int64_t* a = stack;
            if (!curveTo(a[0], a[1], a[2], a[3], a[4], a[5])) return false;
            if (!curveTo(a[6], a[7], a[8], a[9], a[10], a[11])) return false;
            sp = 0;
            break;
          }
          case 36: {  // hflex1
            if (!need(9)) return fail(err, "hflex1 operands");
            const int64_t* a = stack;
            if (!curveTo(a[0], a[1], a[2], a[3], a[4], 0)) return false;
            if (!curveTo(a[5], 0, a[6], a[7], a[8], -(a[1] + a[3] + a[7]))) return false;
            sp = 0;
            break;
          }
          case 37: {  // flex1
            if (!need(11)) return fail(err, "flex1 operands");
            const int64_t* a = stack;
            const int64_t dx = a[0] + a[2] + a[4] + a[6] + a[8];
            const int64_t dy = a[1] + a[3] + a[5] + a[7] + a[9];
            if (!curveTo(a[0], a[1], a[2], a[3], a[4], a[5])) return false;
            int64_t lx, ly;
            if (std::llabs(dx) > std::llabs(dy)) { lx = a[10]; ly = -dy; }
            else { lx = -dx; ly = a[10]; }
            if (!curveTo(a[6], a[7], a[8], a[9], lx, ly)) return false;
            sp = 0;
            break;
          }
          // Arithmetic, storage and conditional operators (legacy but legal).
          case 3: if (!bin([](int64_t a, int64_t b) { return int64_t((a >> 16) && (b >> 16)) << 16; })) return fail(err, "and"); break;
          case 4: if (!bin([](int64_t a, int64_t b) { return int64_t((a >> 16) || (b >> 16)) << 16; })) return fail(err, "or"); break;
          case 5: if (!need(1)) return fail(err, "not"); stack[sp - 1] = int64_t(!(stack[sp - 1] >> 16)) << 16; break;
          case 9: if (!need(1)) return fail(err, "abs"); stack[sp - 1] = std::llabs(stack[sp - 1]); break;
          case 10: if (!bin([](int64_t a, int64_t b) { return a + b; })) return fail(err, "add"); break;
          case 11: if (!bin([](int64_t a, int64_t b) { return a - b; })) return fail(err, "sub"); break;
          case 12:
            if (!need(2) || stack[sp - 1] == 0) return fail(err, "div");
            stack[sp - 2] = (stack[sp - 2] * 65536) / stack[sp - 1];
            --sp;
            break;
          case 14: if (!need(1)) return fail(err, "neg"); stack[sp - 1] = -stack[sp - 1]; break;
          case 15: if (!bin([](int64_t a, int64_t b) { return int64_t(a == b) << 16; })) return fail(err, "eq"); break;
          case 18: if (!need(1)) return fail(err, "drop"); --sp; break;
          case 20: {
            if (!need(2)) return fail(err, "put");
            const int64_t i = stack[sp - 1] >> 16;
            if (i < 0 || i >= kMaxStack) return fail(err, "put index");
            trans[i] = stack[sp - 2];
            sp -= 2;
            break;
          }
          case 21: {
            if (!need(1)) return fail(err, "get");
            const int64_t i = stack[sp - 1] >> 16;
            if (i < 0 || i >= kMaxStack) return fail(err, "get index");
            stack[sp - 1] = trans[i];
            break;
          }
          case 22:  // ifelse: s1 s2 v1 v2 -> (v1 <= v2 ? s1 : s2)
            if (!need(4)) return fail(err, "ifelse");
            stack[sp - 4] = stack[sp - 2] <= stack[sp - 1] ? stack[sp - 4] : stack[sp - 3];
            sp -= 3;
            break;
          case 23: if (sp >= kMaxStack) return fail(err, "stack"); stack[sp++] = 0x8000; break;  // random: fixed 0.5
          case 24: if (!bin([](int64_t a, int64_t b) { return (a * b) >> 16; })) return fail(err, "mul"); break;
          case 26: {
            if (!need(1) || stack[sp - 1] < 0) return fail(err, "sqrt");
            stack[sp - 1] = int64_t(std::sqrt(double(stack[sp - 1]) / 65536.0) * 65536.0);
            break;
          }
          case 27: if (!need(1) || sp >= kMaxStack) return fail(err, "dup"); stack[sp] = stack[sp - 1]; ++sp; break;
          case 28: if (!need(2)) return fail(err, "exch"); std::swap(stack[sp - 1], stack[sp - 2]); break;
          case 29: {
            if (!need(1)) return fail(err, "index");
            int64_t i = stack[sp - 1] >> 16;
            --sp;
            if (i < 0) i = 0;
            if (i >= sp) return fail(err, "index range");
            stack[sp] = stack[sp - 1 - i];
            ++sp;
            break;
          }
          case 30: {  // roll: N J
            if (!need(2)) return fail(err, "roll");
            const int64_t j = stack[sp - 1] >> 16, n = stack[sp - 2] >> 16;
            sp -= 2;
            if (n < 0 || n > sp) return fail(err, "roll range");
            if (n > 1) {
              int64_t k = ((j % n) + n) % n;
              std::rotate(stack + sp - n, stack + sp - k, stack + sp);
            }
            break;
          }
          default:
            return fail(err, "unsupported escape operator");
        }
        break;
      }
      default:
        return fail(err, "unsupported operator");
    }
  }
  return true;
}

bool Interp::glyph(uint32_t gid) {
  ByteView cs;
  if (!cff.charStrings.get(gid, cs)) return fail(err, "glyph outside CharStrings");
  size_t fd;
  if (!cff.fdFor(gid, fd)) return fail(err, "FDSelect has no entry for the glyph");
  sp = 0;
  x = y = 0;
  nStems = 0;
  haveWidth = false;
  open = started = false;
  done = false;
  const bool ok = run(cs, 0, false, fd);
  closeContour();
  done = false;
  return ok;
}

}  // namespace

bool loadCffOutline(const Font& font, uint32_t glyph, Outline& out, std::string* err) {
  Cff cff;
  if (!cff.load(font.table(tag('C', 'F', 'F', ' ')), err)) return false;
  Interp in{cff, out, err};
  return in.glyph(glyph);
}

}  // namespace vfe::sfnt

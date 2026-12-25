// sfnt.cc — see sfnt.hh. Every offset below is validated against a ByteView
// before it is dereferenced; nothing here indexes a raw pointer directly.
#include "sfnt.hh"

#include <algorithm>

namespace vfe::sfnt {

// ── ByteView ────────────────────────────────────────────────────────────────

bool ByteView::u8(size_t off, uint8_t& v) const {
  if (off >= n_) return false;
  v = d_[off];
  return true;
}

bool ByteView::u16(size_t off, uint16_t& v) const {
  if (n_ < 2 || off > n_ - 2) return false;
  v = uint16_t((uint16_t(d_[off]) << 8) | d_[off + 1]);
  return true;
}

bool ByteView::i16(size_t off, int16_t& v) const {
  uint16_t u;
  if (!u16(off, u)) return false;
  v = int16_t(u);
  return true;
}

bool ByteView::u32(size_t off, uint32_t& v) const {
  if (n_ < 4 || off > n_ - 4) return false;
  v = (uint32_t(d_[off]) << 24) | (uint32_t(d_[off + 1]) << 16) |
      (uint32_t(d_[off + 2]) << 8) | uint32_t(d_[off + 3]);
  return true;
}

bool ByteView::i32(size_t off, int32_t& v) const {
  uint32_t u;
  if (!u32(off, u)) return false;
  v = int32_t(u);
  return true;
}

bool ByteView::sub(size_t off, size_t len, ByteView& out) const {
  out = ByteView();
  if (off > n_ || len > n_ - off) return false;
  out = ByteView(d_ + off, len);
  return true;
}

// ── helpers ─────────────────────────────────────────────────────────────────

namespace {

bool fail(std::string* err, const char* msg) {
  if (err) *err = msg;
  return false;
}

// Offset of the table directory of face `faceIndex`, or false.
bool directoryOffset(const ByteView& f, uint32_t faceIndex, size_t& off) {
  uint32_t t;
  if (!f.u32(0, t)) return false;
  if (t == tag('t', 't', 'c', 'f')) {
    uint32_t n, o;
    if (!f.u32(8, n) || faceIndex >= n) return false;
    if (!f.u32(12 + size_t(faceIndex) * 4, o)) return false;
    off = o;
    return true;
  }
  if (faceIndex != 0) return false;
  off = 0;
  return true;
}

bool isSfntVersion(uint32_t v) {
  return v == 0x00010000u || v == tag('O', 'T', 'T', 'O') ||
         v == tag('t', 'r', 'u', 'e') || v == tag('t', 'y', 'p', '1');
}

// The Mac Roman high half (0x80..0xFF) as Unicode code points.
constexpr uint16_t kMacRoman[128] = {
    0x00C4, 0x00C5, 0x00C7, 0x00C9, 0x00D1, 0x00D6, 0x00DC, 0x00E1, 0x00E0,
    0x00E2, 0x00E4, 0x00E3, 0x00E5, 0x00E7, 0x00E9, 0x00E8, 0x00EA, 0x00EB,
    0x00ED, 0x00EC, 0x00EE, 0x00EF, 0x00F1, 0x00F3, 0x00F2, 0x00F4, 0x00F6,
    0x00F5, 0x00FA, 0x00F9, 0x00FB, 0x00FC, 0x2020, 0x00B0, 0x00A2, 0x00A3,
    0x00A7, 0x2022, 0x00B6, 0x00DF, 0x00AE, 0x00A9, 0x2122, 0x00B4, 0x00A8,
    0x2260, 0x00C6, 0x00D8, 0x221E, 0x00B1, 0x2264, 0x2265, 0x00A5, 0x00B5,
    0x2202, 0x2211, 0x220F, 0x03C0, 0x222B, 0x00AA, 0x00BA, 0x03A9, 0x00E6,
    0x00F8, 0x00BF, 0x00A1, 0x00AC, 0x221A, 0x0192, 0x2248, 0x2206, 0x00AB,
    0x00BB, 0x2026, 0x00A0, 0x00C0, 0x00C3, 0x00D5, 0x0152, 0x0153, 0x2013,
    0x2014, 0x201C, 0x201D, 0x2018, 0x2019, 0x00F7, 0x25CA, 0x00FF, 0x0178,
    0x2044, 0x20AC, 0x2039, 0x203A, 0xFB01, 0xFB02, 0x2021, 0x00B7, 0x201A,
    0x201E, 0x2030, 0x00C2, 0x00CA, 0x00C1, 0x00CB, 0x00C8, 0x00CD, 0x00CE,
    0x00CF, 0x00CC, 0x00D3, 0x00D4, 0xF8FF, 0x00D2, 0x00DA, 0x00DB, 0x00D9,
    0x0131, 0x02C6, 0x02DC, 0x00AF, 0x02D8, 0x02D9, 0x02DA, 0x00B8, 0x02DD,
    0x02DB, 0x02C7};

void appendUtf8(std::string& s, uint32_t cp) {
  if (cp > 0x10FFFF || (cp >= 0xD800 && cp <= 0xDFFF)) cp = 0xFFFD;
  if (cp < 0x80) {
    s += char(cp);
  } else if (cp < 0x800) {
    s += char(0xC0 | (cp >> 6));
    s += char(0x80 | (cp & 0x3F));
  } else if (cp < 0x10000) {
    s += char(0xE0 | (cp >> 12));
    s += char(0x80 | ((cp >> 6) & 0x3F));
    s += char(0x80 | (cp & 0x3F));
  } else {
    s += char(0xF0 | (cp >> 18));
    s += char(0x80 | ((cp >> 12) & 0x3F));
    s += char(0x80 | ((cp >> 6) & 0x3F));
    s += char(0x80 | (cp & 0x3F));
  }
}

std::string decodeUtf16be(const ByteView& v) {
  std::string out;
  for (size_t i = 0; i + 1 < v.size();) {
    uint16_t u;
    v.u16(i, u);
    i += 2;
    if (u >= 0xD800 && u <= 0xDBFF) {
      uint16_t lo;
      if (i + 1 < v.size() + 0 && v.u16(i, lo) && lo >= 0xDC00 && lo <= 0xDFFF) {
        i += 2;
        appendUtf8(out, 0x10000 + ((uint32_t(u) - 0xD800) << 10) + (lo - 0xDC00));
        continue;
      }
      appendUtf8(out, 0xFFFD);
      continue;
    }
    appendUtf8(out, u);
  }
  return out;
}

std::string decodeMacRoman(const ByteView& v) {
  std::string out;
  for (size_t i = 0; i < v.size(); ++i) {
    uint8_t b;
    v.u8(i, b);
    appendUtf8(out, b < 0x80 ? b : kMacRoman[b - 0x80]);
  }
  return out;
}

}  // namespace

// ── Font ────────────────────────────────────────────────────────────────────

uint32_t Font::faceCount(const uint8_t* data, size_t size) {
  ByteView f(data, size);
  uint32_t t;
  if (!f.u32(0, t)) return 0;
  if (t == tag('t', 't', 'c', 'f')) {
    uint32_t n;
    if (!f.u32(8, n)) return 0;
    return n > 0x10000 ? 0 : n;  // a count no real collection reaches
  }
  return isSfntVersion(t) ? 1 : 0;
}

bool Font::hasTable(uint32_t t) const {
  for (size_t i = 0; i < nDir_; ++i)
    if (dir_[i].tag == t) return true;
  return false;
}

ByteView Font::table(uint32_t t) const {
  for (size_t i = 0; i < nDir_; ++i) {
    if (dir_[i].tag != t) continue;
    ByteView v;
    whole_.sub(dir_[i].offset, dir_[i].length, v);  // empty when it lies
    return v;
  }
  return ByteView();
}

bool Font::parse(const uint8_t* data, size_t size, uint32_t faceIndex,
                 Font& out, std::string* err) {
  out = Font();
  if (!data) return fail(err, "null data");
  out.whole_ = ByteView(data, size);
  const ByteView& f = out.whole_;

  size_t dirOff;
  if (!directoryOffset(f, faceIndex, dirOff))
    return fail(err, "not an sfnt, or face index out of range");
  ByteView dir;
  if (!f.sub(dirOff, f.size() - std::min(dirOff, f.size()), dir))
    return fail(err, "directory offset outside the file");

  uint32_t version;
  uint16_t numTables;
  if (!dir.u32(0, version) || !isSfntVersion(version))
    return fail(err, "unknown sfnt version");
  if (!dir.u16(4, numTables) || numTables == 0)
    return fail(err, "no tables");
  if (numTables > kMaxTables) return fail(err, "too many tables");

  for (uint16_t i = 0; i < numTables; ++i) {
    const size_t r = 12 + size_t(i) * 16;
    Dir d;
    if (!dir.u32(r, d.tag) || !dir.u32(r + 8, d.offset) ||
        !dir.u32(r + 12, d.length))
      return fail(err, "table directory truncated");
    // A table that does not fit is kept (so hasTable() is honest) but reads
    // back empty through table().
    out.dir_[out.nDir_++] = d;
  }

  // Mandatory fixed-size tables.
  const ByteView head = out.table(tag('h', 'e', 'a', 'd'));
  const ByteView maxp = out.table(tag('m', 'a', 'x', 'p'));
  const ByteView hhea = out.table(tag('h', 'h', 'e', 'a'));
  out.hmtx_ = out.table(tag('h', 'm', 't', 'x'));
  if (head.size() < 54) return fail(err, "head missing or short");
  if (maxp.size() < 6) return fail(err, "maxp missing or short");
  if (hhea.size() < 36) return fail(err, "hhea missing or short");

  uint32_t magic = 0;
  head.u32(12, magic);
  if (magic != 0x5F0F3CF5u) return fail(err, "head magic mismatch");
  Head& h = out.head_;
  head.u16(16, h.flags);
  head.u16(18, h.unitsPerEm);
  head.i16(36, h.xMin);
  head.i16(38, h.yMin);
  head.i16(40, h.xMax);
  head.i16(42, h.yMax);
  head.u16(44, h.macStyle);
  head.i16(50, h.indexToLocFormat);
  if (h.unitsPerEm < 16 || h.unitsPerEm > 16384)
    return fail(err, "unitsPerEm out of range");

  maxp.u16(4, out.numGlyphs_);
  if (out.numGlyphs_ == 0) return fail(err, "font has no glyphs");

  Hhea& a = out.hhea_;
  hhea.i16(4, a.ascender);
  hhea.i16(6, a.descender);
  hhea.i16(8, a.lineGap);
  hhea.u16(10, a.advanceWidthMax);
  hhea.i16(12, a.minLeftSideBearing);
  hhea.i16(14, a.minRightSideBearing);
  hhea.i16(16, a.xMaxExtent);
  hhea.i16(18, a.caretSlopeRise);
  hhea.i16(20, a.caretSlopeRun);
  hhea.i16(22, a.caretOffset);
  hhea.u16(34, a.numberOfHMetrics);
  if (a.numberOfHMetrics == 0) return fail(err, "hhea has no metrics");

  // OS/2 is optional; fields past the version's size stay zero.
  const ByteView os2 = out.table(tag('O', 'S', '/', '2'));
  if (os2.size() >= 78) {
    Os2& o = out.os2_;
    o.present = true;
    os2.u16(0, o.version);
    os2.i16(2, o.xAvgCharWidth);
    os2.u16(4, o.weightClass);
    os2.u16(6, o.widthClass);
    os2.u16(8, o.fsType);
    os2.i16(26, o.strikeoutSize);
    os2.i16(28, o.strikeoutPosition);
    os2.u16(62, o.fsSelection);
    os2.u16(64, o.firstCharIndex);
    os2.u16(66, o.lastCharIndex);
    os2.i16(68, o.typoAscender);
    os2.i16(70, o.typoDescender);
    os2.i16(72, o.typoLineGap);
    os2.u16(74, o.winAscent);
    os2.u16(76, o.winDescent);
    if (o.version >= 2 && os2.size() >= 90) {
      os2.i16(86, o.xHeight);
      os2.i16(88, o.capHeight);
    }
  }

  if (out.hasTable(tag('g', 'l', 'y', 'f')) && out.hasTable(tag('l', 'o', 'c', 'a')))
    out.kind_ = OutlineKind::TrueType;
  else if (out.hasTable(tag('C', 'F', 'F', ' ')))
    out.kind_ = OutlineKind::Cff;
  else if (out.hasTable(tag('C', 'F', 'F', '2')))
    out.kind_ = OutlineKind::Cff2;

  // Pick the Unicode cmap subtable once. A full-repertoire subtable (format
  // 12) wins over a BMP one (format 4), as in FreeType's unicode charmap.
  out.cmap_ = out.table(tag('c', 'm', 'a', 'p'));
  uint16_t nSub = 0;
  int bestScore = 0;
  if (out.cmap_.u16(2, nSub)) {
    for (uint16_t i = 0; i < nSub; ++i) {
      const size_t r = 4 + size_t(i) * 8;
      uint16_t plat, enc;
      uint32_t off;
      if (!out.cmap_.u16(r, plat) || !out.cmap_.u16(r + 2, enc) ||
          !out.cmap_.u32(r + 4, off))
        break;
      uint16_t fmt;
      if (!out.cmap_.u16(off, fmt)) continue;
      const bool uni = (plat == 3 && (enc == 1 || enc == 10)) || plat == 0;
      if (!uni || (fmt != 4 && fmt != 12)) continue;
      const int score = (fmt == 12 ? 10 : 0) + ((plat == 3 && enc == 10) ? 2 : 0) +
                        ((plat == 0 && enc >= 4) ? 2 : 0) + 1;
      if (score > bestScore) {
        bestScore = score;
        out.cmapSub_ = off;
        out.cmapFormat_ = fmt;
      }
    }
  }
  // Optional vertical metrics: a malformed pair is ignored, never fatal.
  {
    const ByteView vh = out.table(tag('v', 'h', 'e', 'a'));
    out.vmtx_ = out.table(tag('v', 'm', 't', 'x'));
    uint16_t n = 0;
    Vhea& v = out.vhea_;
    if (vh.size() >= 36 && !out.vmtx_.empty() && vh.i16(4, v.ascender) && vh.i16(6, v.descender) &&
        vh.i16(8, v.lineGap) && vh.u16(34, n) && n > 0) {
      v.numberOfVMetrics = n;
      v.present = true;
    } else {
      v = Vhea();
    }
  }

  out.name_ = out.table(tag('n', 'a', 'm', 'e'));
  return true;
}

bool Font::hmtx(uint32_t glyph, HMetric& out) const {
  out = HMetric();
  if (glyph >= numGlyphs_) return false;
  const uint32_t n = hhea_.numberOfHMetrics;
  if (glyph < n) {
    const size_t o = size_t(glyph) * 4;
    return hmtx_.u16(o, out.advance) && hmtx_.i16(o + 2, out.lsb);
  }
  const size_t last = size_t(n - 1) * 4;
  const size_t lsbOff = size_t(n) * 4 + size_t(glyph - n) * 2;
  return hmtx_.u16(last, out.advance) && hmtx_.i16(lsbOff, out.lsb);
}

bool Font::vmtx(uint32_t glyph, VMetric& out) const {
  out = VMetric();
  if (!vhea_.present || glyph >= numGlyphs_) return false;
  const uint32_t n = vhea_.numberOfVMetrics;
  if (glyph < n) {
    const size_t o = size_t(glyph) * 4;
    return vmtx_.u16(o, out.advance) && vmtx_.i16(o + 2, out.tsb);
  }
  const size_t last = size_t(n - 1) * 4;
  const size_t tsbOff = size_t(n) * 4 + size_t(glyph - n) * 2;
  return vmtx_.u16(last, out.advance) && vmtx_.i16(tsbOff, out.tsb);
}

uint32_t Font::glyphForCodepoint(uint32_t cp) const {
  // A glyph id the font does not have is unmapped (FreeType does the same).
  auto ok = [this](uint32_t g) { return g < numGlyphs_ ? g : 0u; };
  if (cmapFormat_ == 4) {
    if (cp > 0xFFFF) return 0;
    const size_t s = cmapSub_;
    uint16_t segX2;
    if (!cmap_.u16(s + 6, segX2)) return 0;
    const size_t seg = segX2 / 2;
    const size_t endOff = s + 14;
    const size_t startOff = endOff + seg * 2 + 2;  // skip reservedPad
    const size_t deltaOff = startOff + seg * 2;
    const size_t rangeOff = deltaOff + seg * 2;
    // Binary search for the first segment whose endCode >= cp.
    size_t lo = 0, hi = seg;
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      uint16_t end;
      if (!cmap_.u16(endOff + mid * 2, end)) return 0;
      if (end < cp) lo = mid + 1; else hi = mid;
    }
    if (lo >= seg) return 0;
    uint16_t start, delta, range;
    if (!cmap_.u16(startOff + lo * 2, start) || !cmap_.u16(deltaOff + lo * 2, delta) ||
        !cmap_.u16(rangeOff + lo * 2, range))
      return 0;
    if (cp < start) return 0;
    if (range == 0) return ok(uint16_t(cp + delta));
    uint16_t g;
    if (!cmap_.u16(rangeOff + lo * 2 + range + size_t(cp - start) * 2, g)) return 0;
    return g == 0 ? 0 : ok(uint16_t(g + delta));
  }
  if (cmapFormat_ == 12) {
    const size_t s = cmapSub_;
    uint32_t n;
    if (!cmap_.u32(s + 12, n)) return 0;
    // The group array must fit; otherwise search only the part that does.
    const size_t avail = cmap_.size() > s + 16 ? (cmap_.size() - (s + 16)) / 12 : 0;
    size_t lo = 0, hi = std::min<size_t>(n, avail);
    while (lo < hi) {
      const size_t mid = lo + (hi - lo) / 2;
      uint32_t end;
      if (!cmap_.u32(s + 16 + mid * 12 + 4, end)) return 0;
      if (end < cp) lo = mid + 1; else hi = mid;
    }
    if (lo >= std::min<size_t>(n, avail)) return 0;
    uint32_t start, g;
    if (!cmap_.u32(s + 16 + lo * 12, start) || !cmap_.u32(s + 16 + lo * 12 + 8, g))
      return 0;
    if (cp < start) return 0;
    const uint64_t id = uint64_t(g) + (cp - start);
    return id < numGlyphs_ ? uint32_t(id) : 0;
  }
  return 0;
}

std::string Font::name(uint16_t nameId) const {
  uint16_t count, strOff;
  if (!name_.u16(2, count) || !name_.u16(4, strOff)) return std::string();
  int bestScore = 0;
  ByteView best;
  bool bestMac = false;
  for (uint16_t i = 0; i < count; ++i) {
    const size_t r = 6 + size_t(i) * 12;
    uint16_t plat, enc, lang, id, len, off;
    if (!name_.u16(r, plat) || !name_.u16(r + 2, enc) || !name_.u16(r + 4, lang) ||
        !name_.u16(r + 6, id) || !name_.u16(r + 8, len) || !name_.u16(r + 10, off))
      break;
    if (id != nameId) continue;
    int score = 0;
    if (plat == 3 && (enc == 1 || enc == 10)) score = lang == 0x0409 ? 5 : 4;
    else if (plat == 0) score = 3;
    else if (plat == 1 && enc == 0) score = lang == 0 ? 2 : 1;
    if (score <= bestScore) continue;
    ByteView v;
    if (!name_.sub(size_t(strOff) + off, len, v)) continue;
    bestScore = score;
    best = v;
    bestMac = plat == 1;
  }
  if (bestScore == 0) return std::string();
  return bestMac ? decodeMacRoman(best) : decodeUtf16be(best);
}

}  // namespace vfe::sfnt

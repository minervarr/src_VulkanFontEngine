// sfnt.hh — first-party reader for the OpenType/TrueType container (sfnt).
//
// Bytes in, tables out. No FreeType, no Vulkan, no allocation beyond the
// result strings: sfnt_test links sfnt.cc ALONE, which is what lets it be
// compared against FreeType as an oracle and fuzzed without a font library.
//
// Safety contract (the reason this file exists instead of trusting a font):
//   * Every read goes through ByteView, which checks offset + length against
//     the size of the buffer in 64-bit arithmetic. A truncated, overlapping or
//     lying table yields `false` / glyph 0 / an empty string, never an
//     out-of-bounds read and never an unbounded loop.
//   * The parser keeps a pointer into the caller's buffer; the buffer must
//     outlive the Font.
//
// Scope of this file (phase F2, task T6): the directory and the tables the
// text engine reads before it has an outline — head, maxp, hhea, hmtx, cmap
// (formats 4 and 12), OS/2, name. Outlines (glyf/loca/CFF) are T7.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace vfe::sfnt {

constexpr uint32_t tag(char a, char b, char c, char d) {
  return (uint32_t(uint8_t(a)) << 24) | (uint32_t(uint8_t(b)) << 16) |
         (uint32_t(uint8_t(c)) << 8) | uint32_t(uint8_t(d));
}

// A bounds-checked window over bytes. Big-endian reads; every accessor returns
// false when the requested bytes are not entirely inside the window.
class ByteView {
 public:
  ByteView() = default;
  ByteView(const uint8_t* d, size_t n) : d_(d), n_(n) {}

  size_t size() const { return n_; }
  const uint8_t* data() const { return d_; }
  bool empty() const { return n_ == 0; }

  bool u8(size_t off, uint8_t& v) const;
  bool u16(size_t off, uint16_t& v) const;
  bool i16(size_t off, int16_t& v) const;
  bool u32(size_t off, uint32_t& v) const;
  bool i32(size_t off, int32_t& v) const;
  // Sub-window [off, off+len); empty (and false) when it does not fit.
  bool sub(size_t off, size_t len, ByteView& out) const;

 private:
  const uint8_t* d_ = nullptr;
  size_t n_ = 0;
};

struct Head {
  uint16_t unitsPerEm = 0;
  int16_t xMin = 0, yMin = 0, xMax = 0, yMax = 0;
  uint16_t macStyle = 0;
  uint16_t flags = 0;
  int16_t indexToLocFormat = 0;  // 0 = short offsets, 1 = long
};

struct Hhea {
  int16_t ascender = 0, descender = 0, lineGap = 0;
  uint16_t advanceWidthMax = 0;
  int16_t minLeftSideBearing = 0, minRightSideBearing = 0, xMaxExtent = 0;
  int16_t caretSlopeRise = 0, caretSlopeRun = 0, caretOffset = 0;
  uint16_t numberOfHMetrics = 0;
};

// Vertical header (optional; vertical writing). Ascender/descender are the
// vertical analogue of hhea's, measured from the glyph's vertical origin.
struct Vhea {
  bool present = false;
  int16_t ascender = 0, descender = 0, lineGap = 0;
  uint16_t numberOfVMetrics = 0;
};

struct VMetric {
  uint16_t advance = 0;  // advance height, font units
  int16_t tsb = 0;       // top side bearing
};

struct Os2 {
  bool present = false;
  uint16_t version = 0;
  int16_t xAvgCharWidth = 0;
  uint16_t weightClass = 0, widthClass = 0, fsType = 0;
  int16_t strikeoutSize = 0, strikeoutPosition = 0;
  uint16_t fsSelection = 0;
  uint16_t firstCharIndex = 0, lastCharIndex = 0;
  int16_t typoAscender = 0, typoDescender = 0, typoLineGap = 0;
  uint16_t winAscent = 0, winDescent = 0;
  // Present from version 2; zero when the table is older.
  int16_t xHeight = 0, capHeight = 0;
};

struct HMetric {
  uint16_t advance = 0;
  int16_t lsb = 0;
};

// How the outlines are stored.
enum class OutlineKind { None, TrueType, Cff, Cff2 };

class Font {
 public:
  // Parses the directory and the fixed-size tables. `faceIndex` selects a face
  // of a .ttc collection (0 for ordinary fonts). Returns false, with `*err`
  // filled when given, for anything the engine cannot trust.
  static bool parse(const uint8_t* data, size_t size, uint32_t faceIndex,
                    Font& out, std::string* err = nullptr);

  // Number of faces in a .ttc (1 for an ordinary font, 0 if not an sfnt).
  static uint32_t faceCount(const uint8_t* data, size_t size);

  bool hasTable(uint32_t t) const;
  ByteView table(uint32_t t) const;  // empty when absent

  const Head& head() const { return head_; }
  const Hhea& hhea() const { return hhea_; }
  const Os2& os2() const { return os2_; }
  uint16_t numGlyphs() const { return numGlyphs_; }
  uint16_t unitsPerEm() const { return head_.unitsPerEm; }
  OutlineKind outlineKind() const { return kind_; }

  // Advance width and left side bearing in font units. Glyphs past
  // numberOfHMetrics reuse the last advance, as the specification says; an id
  // outside the font, or a table too short to hold it, returns false.
  bool hmtx(uint32_t glyph, HMetric& out) const;

  // Vertical metrics, when the font has vhea + vmtx. Same short-table rule as
  // hmtx: glyphs past numberOfVMetrics reuse the last advance height.
  const Vhea& vhea() const { return vhea_; }
  bool hasVertical() const { return vhea_.present; }
  bool vmtx(uint32_t glyph, VMetric& out) const;

  // Unicode code point -> glyph id; 0 (.notdef) when unmapped or when the font
  // has no usable Unicode cmap. Prefers a full-repertoire (format 12) subtable
  // over a BMP-only (format 4) one, like FreeType's unicode charmap.
  uint32_t glyphForCodepoint(uint32_t cp) const;
  bool hasUnicodeCmap() const { return cmapFormat_ != 0; }

  // A name-table string as UTF-8 (UTF-16BE and Mac Roman records are
  // decoded). Prefers Windows/Unicode English, then any Unicode platform, then
  // Mac Roman. Empty when the id is absent.
  std::string name(uint16_t nameId) const;

 private:
  struct Dir {
    uint32_t tag = 0, offset = 0, length = 0;
  };
  static constexpr size_t kMaxTables = 128;

  ByteView whole_;
  Dir dir_[kMaxTables];
  size_t nDir_ = 0;

  Head head_;
  Hhea hhea_;
  Os2 os2_;
  uint16_t numGlyphs_ = 0;
  OutlineKind kind_ = OutlineKind::None;
  ByteView hmtx_;
  ByteView vmtx_;
  Vhea vhea_;
  ByteView cmap_;       // the whole cmap table
  size_t cmapSub_ = 0;  // offset of the chosen Unicode subtable inside cmap_
  uint16_t cmapFormat_ = 0;
  ByteView name_;
};

}  // namespace vfe::sfnt

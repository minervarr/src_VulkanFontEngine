// glyph_outline.hh — first-party glyph outlines in FONT UNITS, straight from
// the sfnt tables (glyf/loca for TrueType, CFF charstrings for OpenType-CFF).
//
// No FreeType, no scaling, no hinting: what comes out is what the font file
// says, in the same point/tag/contour layout FreeType reports for an unscaled,
// unhinted load, so the two can be compared point for point (sfnt_test does).
//
//   TrueType: points are on-curve (kOn) or conic off-curve (0); consecutive
//             off-curve points imply the on-curve midpoint, exactly as stored.
//   CFF:      points are on-curve (kOn) or cubic control points (kCubic); a
//             cubic segment is two kCubic points followed by an on-curve one.
//
// Safety: all reads are bounds-checked (sfnt::ByteView); recursion depth,
// operand stack, subroutine nesting, total points and total work are capped,
// so a hostile font fails with `false` instead of crashing or running away.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include "sfnt.hh"
#include "variation.hh"

namespace vfe::sfnt {

enum : uint8_t { kOn = 1, kCubic = 2 };  // Point::tag bits (as FT_CURVE_TAG_*)

struct OutlinePoint {
  int32_t x = 0, y = 0;  // font units, or 26.6 pixels when scaled
  uint8_t tag = 0;
};

struct Outline {
  std::vector<OutlinePoint> points;
  std::vector<uint16_t> contourEnds;  // index of the last point of each contour
  bool cubic = false;                 // CFF-style (cubic) vs TrueType (conic)
  // Horizontal advance as FreeType reports it for the same unhinted load: font
  // units for the identity scale, unrounded 26.6 pixels otherwise. TrueType
  // takes it from the scaled phantom points (pp2.x - pp1.x), CFF from hmtx.
  int32_t advance = 0;
  void clear() { points.clear(); contourEnds.clear(); cubic = false; advance = 0; }
};

// How outline coordinates are scaled. The default (identity) yields font units.
// forPpem() reproduces FreeType's unhinted scaling for a pixel size so that the
// result is the 26.6 fixed-point outline FreeType would have produced:
//   scale = (ppem * 64 / unitsPerEm) in 16.16, each point FT_MulFix'ed once;
// composite children are scaled BEFORE their component transform, as FreeType
// does, which is observable in the last bit of 26.6.
struct Scale {
  int32_t x = 0x10000, y = 0x10000;
  static Scale forPpem(uint32_t ppem, uint32_t unitsPerEm);
  bool identity() const { return x == 0x10000 && y == 0x10000; }
};

// FreeType's FT_MulFix: (a * b) >> 16 rounded half away from zero.
int32_t mulFix(int32_t a, int32_t b);

// A variable-font instance to load at: the parsed font variations and the chosen
// position. A position whose normalized coordinates are all zero is the default
// instance and loads exactly like no VarView at all (as in FreeType, which then
// does not mark the face as a variation). TrueType (glyf) only: CFF2 is not
// supported (see variation.hh).
struct VarView {
  const VarFont* font = nullptr;
  const Instance* instance = nullptr;
};

// Loads `glyph` into `out`. An empty glyph (space) succeeds with no points.
// Returns false, with `*err` filled when given, for a malformed glyph; `out`
// is then empty. Hard limits are documented in the .cc and exercised by the
// fuzz test.
// Coordinates are font units for the identity scale, 26.6 pixels otherwise.
bool loadOutline(const Font& font, uint32_t glyph, Outline& out,
                 std::string* err = nullptr, const Scale& scale = Scale(),
                 const VarView* var = nullptr);

// Horizontal advance of `glyph` as FreeType reports it for an unhinted load:
// font units for the identity scale, 26.6 pixels (unrounded) otherwise. False
// when the glyph or its hmtx entry does not exist.
bool glyphAdvance(const Font& font, uint32_t glyph, const Scale& scale, int32_t& advance,
                  const VarView* var = nullptr);

}  // namespace vfe::sfnt

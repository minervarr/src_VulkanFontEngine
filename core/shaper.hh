// shaper.hh — first-party OpenType layout: GSUB substitutions, GPOS positioning
// and mark attachment, over the bounds-checked sfnt reader. No FreeType, no
// HarfBuzz: HarfBuzz is only the oracle the differential test compares against.
//
// Scope, stated so nobody assumes more:
//   GSUB  1 single, 2 multiple, 3 alternate, 4 ligature, 5 context, 6 chaining
//         context, 7 extension. (8 reverse chaining: not implemented.)
//   GPOS  1 single, 2 pair (class and glyph), 4 mark-to-base, 6 mark-to-mark,
//         7 context, 8 chaining context, 9 extension.
//         (3 cursive and 5 mark-to-ligature: not implemented.)
//   Lookup flags: IgnoreBase/Ligature/Marks, mark attachment class and mark
//         filtering sets, through GDEF.
//   Left-to-right horizontal text only, script/language selection by tag.
//   No complex-script shaping (reordering, joining): Latin-like runs.
// A lookup of an unimplemented type is skipped and REPORTED in
// Result::skippedLookupTypes — never silently.
//
// Safety: every read is bounds-checked; recursion depth, glyph count and the
// total number of lookup applications are capped, so a hostile font returns
// false (or a partial run) instead of crashing or running away.
#pragma once

#include "sfnt.hh"

#include <cstdint>
#include <memory>
#include <vector>

namespace vfe::shape {

struct Feature {
  uint32_t tag = 0;
  uint32_t value = 1;  // 0 = off; for GSUB type 3 the 1-based alternate to pick
};

struct Options {
  uint32_t script = sfnt::tag('l', 'a', 't', 'n');
  uint32_t language = 0;          // 0: the script's default language system
  std::vector<Feature> features;  // enabled when value != 0 (see defaultFeatures)
};

// One output glyph. Advances and offsets are in font units.
struct Glyph {
  uint32_t gid = 0;
  uint32_t cluster = 0;  // index of the first input code point it came from
  int32_t xAdvance = 0, yAdvance = 0;
  int32_t xOffset = 0, yOffset = 0;
};

struct Result {
  std::vector<Glyph> glyphs;
  // Lookup types met in a lookup that was applied, but not implemented. Each
  // entry is (table 'GSUB'/'GPOS', type). Empty means the whole run was handled.
  std::vector<std::pair<uint32_t, uint16_t>> skippedLookupTypes;
};

// What a text engine turns on by default for horizontal Latin text.
std::vector<Feature> defaultFeatures();

class Shaper {
 public:
  // Keeps a view of `font`'s tables: the font (and its bytes) must outlive it.
  bool init(const sfnt::Font& font);
  bool shape(const uint32_t* codepoints, size_t n, const Options& opt, Result& out) const;

 private:
  struct PlanCache;  // lookups chosen per (script, language, features), built once
  const sfnt::Font* font_ = nullptr;
  sfnt::ByteView gsub_, gpos_, gdef_;
  std::shared_ptr<PlanCache> plans_;  // thread-safe; shared by copies of the Shaper
};

}  // namespace vfe::shape

// variation.hh — first-party OpenType font variations for TrueType outlines:
// fvar (axes), avar v1 (segment maps), gvar (per-glyph point deltas, with the
// inferred-delta interpolation "IUP") and HVAR (advance deltas).
//
// The arithmetic follows FreeType's ttgxvar.c step by step (16.16 fixed point,
// FT_MulDiv/FT_MulFix/FT_DivFix rounding, deltas summed before rounding), so a
// variable instance can be compared point for point with FreeType's
// FT_Set_Var_Design_Coordinates. FreeType is only the test oracle.
//
// Scope, stated so nobody assumes more:
//   done      TrueType (glyf) variable fonts: fvar, avar version 1, gvar,
//             HVAR with an advance map or implicit indices.
//   NOT done  CFF2 (no CFF2 font exists in the corpus, so there is no oracle
//             to prove it against), avar version 2, MVAR (vertical metrics of
//             an instance stay the default ones), VVAR, cvar and hinting
//             deltas (the engine does not hint).
// A font using something not done is reported by VarFont::init / Instance
// creation returning false with the reason, never silently drawn wrong.
//
// Safety: every read is bounds-checked (sfnt::ByteView); tuple, point and work
// counts are capped so a hostile gvar fails instead of running away.
#pragma once

#include "sfnt.hh"

#include <cstdint>
#include <string>
#include <vector>

namespace vfe::sfnt {

struct Axis {
  uint32_t tag = 0;
  int32_t minimum = 0, def = 0, maximum = 0;  // design units, 16.16
};

// One chosen position in the design space.
struct Instance {
  std::vector<int32_t> normalized;  // per axis, 16.16 in [-1, 1] (after avar)
  bool varying() const {  // any axis away from its default
    for (int32_t v : normalized) if (v) return true;
    return false;
  }
};

class VarFont {
 public:
  // False (with `*why`) when the font has no fvar, or uses a feature that is
  // declared not done. Keeps views into the font's bytes: the font outlives it.
  bool init(const Font& font, std::string* why = nullptr);

  const std::vector<Axis>& axes() const { return axes_; }
  bool hasGvar() const { return !gvar_.empty(); }
  bool hasHvar() const { return !hvar_.empty() && hvStore_.ok; }

  // FT_Set_Var_Design_Coordinates: `design` are 16.16 design-space values, one
  // per axis (missing trailing axes take their default; values outside the
  // axis range are clamped). Returns false only for a malformed table.
  bool instance(const int32_t* design, size_t n, Instance& out) const;

  // HVAR advance delta in font units (0 without HVAR or for a default instance).
  int32_t advanceDelta(uint32_t glyph, const Instance& inst) const;

  // gvar deltas for one glyph. `px/py` are the glyph's points in font units
  // followed by its 4 phantom points (n = points + 4); `contourEnds` are the
  // contour end indices of the NON-phantom points. On success `dx/dy` hold the
  // summed deltas as 16.16 fixed (what FreeType calls point_deltas_x/y) for
  // all n points, already interpolated for points a tuple does not mention.
  // A glyph without variation data yields all zeros. `zeroPhantomAdvance`
  // clears the deltas of pp1/pp2 (FreeType does so when HVAR supplies advances).
  bool glyphDeltas(uint32_t glyph, const Instance& inst, const int32_t* px, const int32_t* py,
                   size_t n, const uint16_t* contourEnds, size_t nContours,
                   std::vector<int64_t>& dx, std::vector<int64_t>& dy, std::string* err) const;

 private:
  struct Region { std::vector<int32_t> start, peak, end; };
  struct VarData {
    uint16_t itemCount = 0, wordDeltaCount = 0, regionIdxCount = 0;
    bool longWords = false;
    std::vector<uint16_t> regionIndices;
    ByteView deltaSet;
  };
  struct Store {
    uint16_t axisCount = 0;
    std::vector<Region> regions;
    std::vector<VarData> data;
    bool ok = false;
  };
  struct IdxMap {
    bool present = false;
    std::vector<uint16_t> outer, inner;
  };

  bool loadStore(const ByteView& t, size_t off, Store& s) const;
  bool loadMap(const ByteView& t, size_t off, const Store& s, IdxMap& m) const;
  int32_t itemDelta(const Store& s, uint32_t outer, uint32_t inner, const Instance& inst) const;

  const Font* font_ = nullptr;
  std::vector<Axis> axes_;
  struct Seg { std::vector<int32_t> from, to; };
  std::vector<Seg> avar_;
  ByteView gvar_, hvar_;
  // gvar header
  uint16_t gvAxisCount_ = 0, gvSharedCount_ = 0, gvGlyphCount_ = 0;
  uint32_t gvFlags_ = 0, gvDataOffset_ = 0, gvSharedOffset_ = 0;
  std::vector<int32_t> shared_;  // sharedTupleCount * axisCount, 16.16
  // HVAR
  Store hvStore_;
  IdxMap hvWidth_;
};

}  // namespace vfe::sfnt

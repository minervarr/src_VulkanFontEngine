#pragma once
#include "area_raster.hh"
#include "exact_seg.hh"
#include "glyph_outline.hh"
#include "sfnt.hh"

#include <cstdint>
#include <memory>
#include <vector>

// ── Per-size glyph rasterization ────────────────────────────────────────────
//
// First-party glyph outlines (core/glyph_outline.hh), scaled to the exact pixel
// size the glyph will be drawn at, flattened to edges for the area rasterizer.
// RasterFont packs what comes out of here into an atlas. FreeType is no longer
// part of the product: it survives only as the oracle the tests compare against.
//
// UNHINTED, deliberately. Hinting snaps stems to the pixel grid by MOVING the
// outline, which trades the designer's shapes for crisper verticals. That is a
// distortion, not fidelity, and this path exists to reproduce the face.
//
// No Vulkan — which is what lets glyph_raster_test link it directly. Keep it
// that way, the same way gpos_kern.cc is kept clean.

namespace vfe {

// One rasterized glyph. `cov` is `w * h` bytes, row-major, 255 = fully inked.
// Empty for whitespace: `w == h == 0` with a real `advance`.
//
// bearingX/bearingY are FreeType's, in whole pixels: the offset from the pen
// origin to the bitmap's top-left corner, with Y measured UP from the
// baseline. Callers draw at (penX + bearingX, baselineY - bearingY).
struct RasterGlyph {
  int   w = 0, h = 0;
  int   bearingX = 0, bearingY = 0;
  float advance  = 0.0f;   // in pixels, at this size
  std::vector<uint8_t> cov;
  std::vector<uint16_t> cov16;   // T28: filled instead of `cov` when the font bakes 16-bit coverage
};

// The same glyph as flattened edges rather than coverage. Geometry fields
// mirror RasterGlyph exactly so the two can be compared cell for cell.
struct OutlineGlyph {
  int   w = 0, h = 0;
  int   bearingX = 0, bearingY = 0;
  float advance  = 0.0f;
  std::vector<AreaEdge> edges;   // cell-local pixels, y down
};

// A face opened once and rasterized from many times. Wraps FT_Face without
// leaking FreeType's headers to callers.
class RasterFace {
 public:
  // The largest size outline() will accept. Not a design limit — a backstop.
  // A corrupt size would otherwise become a multi-gigabyte cell. Deliberately far above anything a UI asks for (~120 px at 8K)
  // and far below anything that could hurt.
  static constexpr uint32_t kMaxRenderPx = 4096;

  RasterFace() = default;
  ~RasterFace();
  RasterFace(const RasterFace&)            = delete;
  RasterFace& operator=(const RasterFace&) = delete;
  RasterFace(RasterFace&&) noexcept;
  RasterFace& operator=(RasterFace&&) noexcept;

  // The parsed font only views the bytes, so RasterFace takes its own copy.
  bool openFromMemory(const uint8_t* data, size_t size);

  // A SECOND, independent face over the same font bytes.
  //
  // A parallel bake wants one face per worker. What it can share is the font
  // data, which is immutable once loaded and is the only large part; two
  // faces over one buffer cost one parsed table directory each, not another
  // copy of a 9 MB CJK font.
  bool openSharedWith(const RasterFace& other);
  bool isOpen() const { return font_ != nullptr; }

  // True if this face has a real (non-.notdef) glyph for `cp`.
  bool hasCodepoint(uint32_t cp) const;

  // The same glyph, at the same size, as flattened OUTLINE EDGES instead of
  // coverage. The geometry matches what FreeType's FT_Render_Glyph reports
  //
  // `out.edges` are in CELL-LOCAL pixel coordinates (x right, y DOWN, origin at
  // the cell's top-left texel), and out.w/h/bearingX/bearingY/advance are
  // exactly (the tests' oracle) at phase 0. That correspondence
  // is the whole point: it lets a different rasterizer be measured against
  // FreeType's pixel for pixel, and it is the only reason a comparison means
  // anything.
  //
  // `phase` shifts the outline RIGHT by phase/kPhaseCount of a pixel before
  // anything else happens, so the ink lands at a sub-texel offset inside a cell
  // that is still whole texels. Everything downstream — the grid-fitted box,
  // bearingX, w — is computed from the SHIFTED outline, which is what makes the
  // cell drawable at `floor(penX) + bearingX` with no further correction. A
  // shifted glyph may come out one pixel wider than the same glyph at phase 0;
  // that is correct, not slack.
  //
  // `advance` does NOT depend on the phase. The pen is float and accumulates
  // exact advances; the phase only decides which pre-shifted copy is blitted.
  //
  // Cheap — this is the part of glyph loading that ISN'T the expensive part.
  bool outline(uint32_t cp, int sizePx, OutlineGlyph& out,
               uint32_t phase = 0) const;

  // Every phase of one glyph, from ONE outline load.
  //
  // outline() loads the glyph each time it is called, and the bake calls it
  // once per phase — so the same charstring is parsed kPhaseCount times to
  // produce kPhaseCount outlines that differ only by a sub-pixel translation.
  //
  // That parse is the bake's largest single cost. Measured over the app's
  // faces at four sizes and three phases: FT_Load_Glyph is 71% of outline
  // extraction and the decompose/flatten only 29% — and extraction is in turn
  // ~80% of the whole bake, dwarfing the scan conversion a GPU could take.
  //
  // Results are bit-identical to calling outline() per phase, because that is
  // literally what this does after the load: translate the slot's outline by
  // the phase delta, then decompose. The translations are exact 26.6 integer
  // adds, so phase p's geometry here and there are the same numbers.
  //
  // `out` must have room for `nPhases` entries. Returns false if the glyph is
  // absent, exactly like outline().
  bool outlinePhases(uint32_t cp, int sizePx, OutlineGlyph* out,
                     uint32_t nPhases) const;

  // Vertical metrics as EM fractions, straight from the face's design units.
  //
  // Use THIS, not verticalMetrics(), for anything that must scale exactly.
  // FreeType grid-fits `size->metrics` to whole pixels even with hinting
  // disabled — that rounding is per-size, so deriving an em ratio from one
  // size and multiplying gives a different answer than asking at the other
  // size. Design units have no such rounding. (`descender` is negative.)
  bool designMetrics(float& ascenderEm, float& descenderEm,
                     float& lineHeightEm) const;

  // Grid-fitted vertical metrics at `sizePx`, in whole-ish pixels — what
  // FreeType itself would use to lay out a line. Kept for callers that want
  // to match that exactly; see designMetrics() for why it is not the default.
  bool verticalMetrics(int sizePx, float& ascender, float& descender,
                       float& lineHeight) const;

  // Units per em — the divisor that turns GPOS kern values (font units) into
  // em fractions. 0 if not open.
  uint32_t unitsPerEm() const;

  // ── Variable fonts (T15) ───────────────────────────────────────────────────
  // A TrueType font with fvar/gvar can be switched to one position of its design
  // space. A face is ONE instance: to draw two weights, open two faces (the
  // atlas is keyed per face, so they never mix).
  struct AxisSetting { uint32_t tag; float value; };  // design units, e.g. {'wght', 700}
  //
  // Axes not mentioned keep their default, except the optical-size axis
  // ('opsz'): unless set explicitly it follows `opticalSizePx` (clamped to the
  // axis range), which is what a variable text face wants — small text gets the
  // sturdier master. Pass 0 to leave 'opsz' at its default.
  //
  // False, with `*why`, for a font that is not variable or uses something not
  // supported (CFF2, avar 2); the face is then unchanged. Not applied to
  // designMetrics()/verticalMetrics() (no MVAR) nor to Exact outlines.
  bool setVariation(const AxisSetting* settings, size_t n, float opticalSizePx,
                    std::string* why = nullptr);
  bool isVariable() const { return var_ != nullptr; }
  // Axes of a variable font (empty otherwise), in design units as 16.16.
  const std::vector<sfnt::Axis>& variationAxes() const;

  // Curves of `cp` for the exact path (core/exact_gpu.hh, core/exact_cov.hh). y UP, coordinates in
  // 1/128 of a font unit: the outline is loaded on a 1/64-unit grid (a variable instance keeps its
  // gvar deltas to that precision) and doubled, so the on-curve midpoint implied between two
  // off-curve points is exact instead of truncated. To pixels: px = coord * (sizePx / (unitsPerEm() * 128)),
  // then flip y and add the cell offset. False when the glyph is absent or has no outline.
  // `overlaps` (optional): do the glyph's contours overlap? Decided on the flattened outline at a nominal
  // 48 px/em (overlap is a property of the shape, so one scale stands for all; a sliver that appears only at
  // another size is not seen). Put it in exact::Cell::overlaps.
  bool exactCurves(uint32_t cp, std::vector<exact::Seg>& out, bool* overlaps = nullptr) const;

  // The raw font bytes, for handing to the GPOS kern parser. Empty if closed.
  const std::vector<uint8_t>& bytes() const {
    static const std::vector<uint8_t> kNone;
    return bytes_ ? *bytes_ : kNone;
  }

 private:
  // Grid-fit a loaded, already-shifted outline and flatten it.
  // `overlap`: nullptr = detect on this outline. Else a per-glyph memo shared by the phases of one glyph (-1 unknown, 0 none,
  // 1 overlaps): whether contours overlap does not depend on the sub-pixel phase (the outline is only translated), so
  // the first phase decides it and an overlap-free glyph skips the detection on the other phases.
  static bool emitOutline(const sfnt::Outline& ol, OutlineGlyph& out, int* overlap = nullptr);
  bool loadScaled(uint32_t cp, int sizePx, sfnt::Outline& ol, float& advance) const;
  bool fontUnitMetrics(int& asc, int& desc, int& height) const;

  bool openBytes();
  void close();

  std::unique_ptr<sfnt::Font> font_;
  std::shared_ptr<sfnt::VarFont> var_;      // set by setVariation()
  std::shared_ptr<sfnt::Instance> inst_;
  // Shared so openSharedWith() can hand a second face the same buffer without
  // copying it, and so the buffer outlives whichever face is destroyed first.
  std::shared_ptr<const std::vector<uint8_t>> bytes_;
};

}  // namespace vfe

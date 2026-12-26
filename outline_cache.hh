#pragma once
// OutlineCache: each glyph's outline, decomposed ONCE per (face, glyph id) and
// kept in font units / em; transformed on demand for any 2D affine transform.
//
// This is the base of the "Exact" text path (offline export): the curves are
// transformed on the CPU and filled with analytic coverage, so no atlas, no
// per-size raster and no per-frame font parsing is involved. Loading a glyph
// is the expensive part (charstring/glyf interpretation + decomposition); transforming
// the cached contours is a few multiplies per control point.
//
// CPU only and first party: a test links outline_cache.cc + the sfnt/outline
// readers and nothing else (the same rule as glyph_raster.cc and gpos_kern.cc).
//
// Thread safety: all methods are safe to call concurrently (one mutex). Returned GlyphContours pointers stay valid
// until the cache is destroyed: entries are never evicted or moved.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace vfe {

struct OutlinePoint { float x = 0, y = 0; };

enum class OutlineSegKind : uint8_t { Line, Quad, Cubic };

// One segment of a contour. The start is the previous segment's end (or the
// contour's `start`). Line uses p[0]; Quad p[0]=control p[1]=end; Cubic
// p[0],p[1]=controls p[2]=end.
struct OutlineSeg {
  OutlineSegKind kind = OutlineSegKind::Line;
  OutlinePoint   p[3];
  OutlinePoint end() const {
    return kind == OutlineSegKind::Line ? p[0]
         : kind == OutlineSegKind::Quad ? p[1] : p[2];
  }
};

// Every contour is closed implicitly (end -> start); `closing` is not stored.
struct OutlineContour {
  OutlinePoint start;
  std::vector<OutlineSeg> segs;
};

// A glyph as the font designed it: y UP, x right, units of 1 em (so a 1000-
// unit/em font stores 0.5 for 500 units). Unhinted, unscaled.
struct GlyphContours {
  std::vector<OutlineContour> contours;
  float advance = 0.0f;                    // horizontal advance, em
  float xMin = 0, yMin = 0, xMax = 0, yMax = 0;  // control box, em (0 if empty)
  bool  empty() const { return contours.empty(); }
};

// x' = a*x + c*y + tx ; y' = b*x + d*y + ty. Maps em-space (y up) to wherever
// the caller draws: include the size, any y-flip for a y-down surface, and any
// rotation/shear in a..d. The pen position is added to (tx, ty) by transform().
struct Affine2 {
  float a = 1, b = 0, c = 0, d = 1, tx = 0, ty = 0;
  OutlinePoint apply(OutlinePoint p) const {
    return { a * p.x + c * p.y + tx, b * p.x + d * p.y + ty };
  }
  // Uniform `size` px/em, y flipped (em y-up -> surface y-down), rotated by
  // `radians` (clockwise on screen) about the pen.
  static Affine2 textMatrix(float size, float radians = 0.0f);
};

// A transformed segment with absolute start, ready to fill.
struct CurveSeg {
  OutlineSegKind kind = OutlineSegKind::Line;
  OutlinePoint   p0;       // start
  OutlinePoint   p[3];     // as OutlineSeg
  uint32_t       contour = 0;   // contour index within the glyph
};

using FaceId = uint32_t;
constexpr FaceId kNoFace = 0xFFFFFFFFu;

class OutlineCache {
 public:
  struct Stats {
    uint64_t ftLoads = 0;   // outline loads actually made (historical name: it was FT_Load_Glyph)
    uint64_t hits    = 0;   // get() answered from the cache
    uint64_t misses  = 0;   // get() that had to load
  };

  OutlineCache();
  ~OutlineCache();
  OutlineCache(const OutlineCache&)            = delete;
  OutlineCache& operator=(const OutlineCache&) = delete;

  // Register a face. The cache copies the bytes. Returns kNoFace on failure.
  FaceId addFace(const uint8_t* data, size_t size);

  // Glyph id for a codepoint (0 = .notdef / missing). 0 for an unknown face.
  uint32_t glyphIndex(FaceId face, uint32_t codepoint) const;

  // Units per em of the face (e.g. 1000, 2048); 0 for an unknown face.
  uint32_t unitsPerEm(FaceId face) const;

  // The cached outline for (face, glyph id); loads it on first use. nullptr if
  // the face or glyph is invalid. Whitespace returns a non-null entry with no
  // contours and a real advance.
  //
  // const although it fills the cache: the cache is a memo (results never
  // change, one mutex guards it), so a const OutlineCache* is enough for a
  // consumer such as Canvas::useExactText.
  const GlyphContours* get(FaceId face, uint32_t glyphId) const;

  // Advance in em, 0 if invalid. Cached like get().
  float advance(FaceId face, uint32_t glyphId) const;

  // GPOS pair kerning in em (negative = tighten) between two CODEPOINTS, 0 when
  // the face has none or the pair is absent. The face's GPOS `kern` feature is
  // parsed on the first call (gpos_kern.hh) and kept; later calls are one hash
  // lookup. Same table RasterFont uses, so the text paths agree.
  float kernEm(FaceId face, uint32_t prevCp, uint32_t cp) const;

  // The glyph's curves under `m`, with the pen at (penX, penY) in the output
  // space: appended to `out` (not cleared). Returns false if invalid. Never
  // calls FreeType on a cache hit.
  bool transform(FaceId face, uint32_t glyphId, const Affine2& m,
                 float penX, float penY, std::vector<CurveSeg>& out) const;

  // Control-point bounding box of a curve list; false if empty. Exact for
  // lines, a conservative hull for curves.
  static bool bounds(const std::vector<CurveSeg>& curves,
                     float& x0, float& y0, float& x1, float& y1);

  Stats stats() const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace vfe

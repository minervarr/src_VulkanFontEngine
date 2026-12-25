// exact_seg.hh — the curve types of the exact path, with NO constants that a build might change
// (the flattening tolerance lives in exact_cov.hh). Kept apart so headers that only need the types
// (glyph_raster.hh) never pull a tolerance into a program that links code built with another one.
#pragma once

#include <cstdint>

namespace vfe::exact {

enum SegKind : uint32_t { kLine = 0, kQuad = 1, kCubic = 2 };

// One curve of a contour (closing lines are explicit). p[0..1] for a line,
// p[0..2] for a quadratic (p[1] is the control), p[0..3] for a cubic.
struct Seg {
  uint32_t kind = kLine;
  float p[4][2] = {};
};

// x' = a*x + c*y + tx ; y' = b*x + d*y + ty, mapping the segment's units to
// cell-local pixels, y DOWN (callers fold in the y flip).
struct Xf {
  float a = 1, b = 0, c = 0, d = 1, tx = 0, ty = 0;
};

}  // namespace vfe::exact

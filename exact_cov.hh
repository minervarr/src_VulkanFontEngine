// exact_cov.hh — CPU model of "algorithm A" from docs/06 (T11): take glyph
// curves in their OWN units (font units or 26.6), apply any affine matrix,
// flatten with the Sharp path's tolerance, then accumulate exact signed area.
//
// It is the reference for the GPU kernel (shaders_src/exact_flatten.slang) and
// the CPU fallback of T12: same float operations in the same order, so a
// matching GPU run gives the same bytes. Pure: no Vulkan, no FreeType.
//
// The flattening is a transliteration of the Sink in glyph_raster.cc (second
// difference -> n = ceil(sqrt(d / tol)), uniform t steps). With the identity
// matrix and 26.6 points it reproduces the Sharp path's edges exactly.
#pragma once

#include "area_raster.hh"
#include "area_union.hh"
#include "exact_seg.hh"

#include <cmath>
#include <cstdint>
#include <vector>

namespace vfe::exact {

// Flattening tolerance and step cap. Default (T22): 1/2048 px and 1024 steps, the same as
// Sharp since T20 (core/raster_tuning.hh), so both paths sit at ~1/255 of the exact coverage.
// The T11 prototype (tools/exact_proto) is a PARITY experiment with the old Sharp (1/128 px,
// 256 steps) and builds with -DVFE_EXACT_TOL_DENOM=128 -DVFE_EXACT_MAX_STEPS=256, which must
// match the shader it loads (exact_flatten.slang defaults to the same two numbers).
#ifndef VFE_EXACT_TOL_DENOM
#define VFE_EXACT_TOL_DENOM 2048
#endif
#ifndef VFE_EXACT_MAX_STEPS
#define VFE_EXACT_MAX_STEPS 1024
#endif
inline constexpr float kTol = 1.0f / (float)VFE_EXACT_TOL_DENOM;
inline constexpr int kMaxSteps = VFE_EXACT_MAX_STEPS;

inline int stepsFor(float d) {
  if (d <= 0.0f) return 1;
  int n = (int)std::ceil(std::sqrt(d / kTol));
  if (n < 1) n = 1;
  if (n > kMaxSteps) n = kMaxSteps;
  return n;
}

inline float vlen(float x, float y) { return std::sqrt(x * x + y * y); }

inline int ptCount(uint32_t kind) { return kind == kLine ? 2 : (kind == kQuad ? 3 : 4); }

inline void transformPts(const Seg& s, const Xf& m, float* X, float* Y) {
  for (int i = 0; i < ptCount(s.kind); ++i) {
    X[i] = m.a * s.p[i][0] + m.c * s.p[i][1] + m.tx;
    Y[i] = m.b * s.p[i][0] + m.d * s.p[i][1] + m.ty;
  }
}

// How many edges one curve becomes (1 for a line), without producing them.
// flattenSeg() uses exactly this count; the GPU reproduces it, and a host that
// cannot dispatch indirectly (vk_compute) uses it to size the dispatch.
inline int segSteps(const Seg& s, const Xf& m) {
  if (s.kind == kLine) return 1;
  float X[4], Y[4];
  transformPts(s, m, X, Y);
  if (s.kind == kQuad)
    return stepsFor(vlen(X[0] - 2 * X[1] + X[2], Y[0] - 2 * Y[1] + Y[2]) * 0.125f);
  const float d1 = vlen(X[0] - 2 * X[1] + X[2], Y[0] - 2 * Y[1] + Y[2]);
  const float d2 = vlen(X[1] - 2 * X[2] + X[3], Y[1] - 2 * Y[2] + Y[3]);
  return stepsFor(0.75f * (d1 > d2 ? d1 : d2));
}

inline int edgeCount(const Seg& s, const Xf& m) { return segSteps(s, m); }

inline void flattenSeg(const Seg& s, const Xf& m, std::vector<AreaEdge>& out) {
  float X[4], Y[4];
  transformPts(s, m, X, Y);
  if (s.kind == kLine) { out.push_back(AreaEdge{X[0], Y[0], X[1], Y[1]}); return; }
  float px = X[0], py = Y[0];
  const int n = segSteps(s, m);
  if (s.kind == kQuad) {
    const float x0 = X[0], y0 = Y[0], cx = X[1], cy = Y[1], x1 = X[2], y1 = Y[2];
    for (int i = 1; i <= n; ++i) {
      const float t = (float)i / (float)n, u = 1.0f - t;
      const float nx = u * u * x0 + 2 * u * t * cx + t * t * x1;
      const float ny = u * u * y0 + 2 * u * t * cy + t * t * y1;
      out.push_back(AreaEdge{px, py, nx, ny});
      px = nx; py = ny;
    }
    return;
  }
  const float x0 = X[0], y0 = Y[0], ax = X[1], ay = Y[1], bx = X[2], by = Y[2], x1 = X[3], y1 = Y[3];
  for (int i = 1; i <= n; ++i) {
    const float t = (float)i / (float)n, u = 1.0f - t;
    const float nx = u*u*u*x0 + 3*u*u*t*ax + 3*u*t*t*bx + t*t*t*x1;
    const float ny = u*u*u*y0 + 3*u*u*t*ay + 3*u*t*t*by + t*t*t*y1;
    out.push_back(AreaEdge{px, py, nx, ny});
    px = nx; py = ny;
  }
}

// A cell to rasterize: the curves, the matrix that maps them to cell-local
// pixels (y down), and the cell's size in pixels.
inline constexpr uint32_t kNoGlyph = 0xFFFFFFFFu;

struct Cell {
  const std::vector<Seg>* segs = nullptr;   // always needed: the CPU backend and the overflow redo read it
  Xf xf;
  int w = 0, h = 0;
  // T22: id from Rasterizer::registerGlyphs() when this glyph's curves are already on the GPU, so the
  // call does not upload them again. `segs` must still describe the same curves.
  uint32_t glyph = kNoGlyph;
  // T26: the glyph's contours overlap (RasterFace::exactCurves tells). The GPU kernels accumulate signed area
  // and cannot unite contours, so these cells are redone by the CPU model, which does (area_union.hh).
  bool overlaps = false;
};

// Whole cell: flatten every segment, then the same accumulate + resolve the
// Sharp path and GlyphBaker use.
inline void rasterize(const std::vector<Seg>& segs, const Xf& m, int w, int h,
                      std::vector<uint8_t>& cov, std::vector<int32_t>& acc,
                      std::vector<AreaEdge>& scratch) {
  scratch.clear();
  std::vector<uint32_t> starts;
  starts.reserve(segs.size());
  for (const Seg& s : segs) { starts.push_back((uint32_t)scratch.size()); flattenSeg(s, m, scratch); }
  // Overlapping contours: unite them first (a glyph without overlap is returned untouched by the call).
  std::vector<AreaEdge> merged;
  if (areaUnionEdges(scratch, starts, (float)(kUnionCoarseStride * kUnionCoarseStride + 1) * (float)kTol + 1e-3f, merged))
    scratch.swap(merged);
  areaRasterize(scratch, w, h, cov, acc);
}

}  // namespace vfe::exact

#pragma once
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <vector>

#if defined(__SSE2__)
#include <emmintrin.h>
#endif

// ── Analytic area coverage, by signed-area accumulation ─────────────────────
//
// The same scanline algorithm FreeType's smooth rasterizer uses, and the same
// one font-rs implements: instead of sampling, each edge deposits the EXACT
// signed area it covers into the pixels it crosses, plus a "cover" delta that
// every pixel to its right inherits. A running sum along each row then turns
// those deltas into true coverage.
//
// This exists to be ported to a compute shader, and every decision here is
// made with that in mind:
//
// 1. **Fixed point, not float.** Accumulation on the GPU is one atomicAdd per
//    touched pixel, and atomics arrive in an order nobody controls. Integer
//    addition is associative and commutative, so the sum is bit-identical
//    however the hardware interleaves it; float addition is neither, and the
//    same glyph would rasterize differently from run to run. 32-bit integer
//    atomics on storage buffers are also core Vulkan with no feature bit,
//    while float atomics need an extension this engine does not request.
//
// 2. **One accumulator per pixel, one pass, no ordering between edges.** No
//    edge needs to see another, so the parallel version is one thread per
//    edge with no synchronisation beyond the atomic itself.
//
// 3. **The resolve is a per-row prefix sum**, which is one thread per row.
//
// Why this algorithm and not supersampling: it is the arithmetic the
// reference implementation performs, so it can actually MATCH the reference
// rather than approximate it. That is the whole bet — see area_raster_test,
// which measures the difference against FreeType directly.
//
// Pure: <cstdint>, <cstdlib> and <vector>. No FreeType, no Vulkan. Keep it
// that way; being checkable as arithmetic is the point.

namespace vfe {

// One flattened edge, in CELL-LOCAL pixel coordinates: x right, y DOWN, the
// origin at the cell's top-left texel corner. Curves are flattened to these
// before they arrive.
struct AreaEdge {
  float x0 = 0, y0 = 0;
  float x1 = 0, y1 = 0;
};

// Fixed-point scale for the accumulator. A pixel's area contribution is in
// [-1, 1], so 16 bits of fraction leaves ~15 bits of headroom for however many
// edges overlap it — far more than any glyph needs, and it keeps the whole
// accumulator in int32, which is what the shader can atomically add to.
inline constexpr int kAreaShift = 16;
inline constexpr float kAreaScale = float(1 << kAreaShift);

// The accumulator is (w + 1) wide per row.
//
// An edge whose crossing ends inside the last column still deposits the
// remainder of its cover one column further right, and that column has to
// exist to be written to. Nothing reads it — the resolve stops at w — but
// without it every glyph would corrupt the first pixel of the next row.
inline constexpr int areaAccStride(int w) { return w + 1; }

// floor/ceil as integers, WITHOUT a libm call. On the baseline x86-64 ISA there
// is no roundss, so std::floor/std::ceil compile to a call to floorf/ceilf, and
// the loop below makes six per row. For a finite value inside int range these
// give exactly floor(v) / ceil(v) (the truncating cast is then corrected by one
// when it went the wrong way), so the arithmetic that follows is unchanged.
// Cell coordinates are bounded by the size cap (kMaxRenderPx), far inside int.
inline int areaFloorI(float v) { const int i = (int)v; return (float)i > v ? i - 1 : i; }
inline int areaCeilI(float v)  { const int i = (int)v; return (float)i < v ? i + 1 : i; }

// A float contribution as the signed fixed-point integer it deposits: rounded half away from zero (see `add` below).
inline int32_t areaQuant(float v) {
  const float f = v * kAreaScale;
  return (int32_t)(f < 0.0f ? f - 0.5f : f + 0.5f);
}

// ── Accumulate one edge ─────────────────────────────────────────────────────
//
// `acc` is areaAccStride(w) * h int32 cells. Callers zero it once, then call
// this for every edge in any order, from any number of threads (with an
// atomic add in place of `+=`). Written as a function over a flat buffer so
// the shader port is a transliteration rather than a re-derivation.
//
// The decomposition below is the standard one (font-rs / libgd's `gdImageAA`
// lineage, and the same partitioning FreeType's `gray_render_line` performs).
// It is written out rather than derived because an ad-hoc version of it —
// splitting dy in proportion to the x span and giving each pixel "its own
// trapezoid" — is very nearly right, which is the worst thing it could be: it
// produced a mean error of 1.1/255 against FreeType, invisible on inspection,
// with a worst pixel of 53/255 and disagreements in pixels FreeType called
// fully inked. Those bounds are what area_raster_test now pins.
inline void areaAccumulateEdge(int32_t* acc, int w, int h, const AreaEdge& e) {
  // A horizontal edge covers no area and crosses no scanline.
  if (e.y0 == e.y1) return;

  // Orient the edge downward and remember which way it originally ran: the
  // sign is what makes a counter-clockwise contour subtract.
  float p0x = e.x0, p0y = e.y0, p1x = e.x1, p1y = e.y1;
  float dir = 1.0f;
  if (p0y > p1y) {
    float t;
    t = p0x; p0x = p1x; p1x = t;
    t = p0y; p0y = p1y; p1y = t;
    dir = -1.0f;
  }

  const int stride = areaAccStride(w);
  const float dxdy = (p1x - p0x) / (p1y - p0y);

  int yi = areaFloorI(p0y);
  const int yEnd = areaCeilI(p1y);
  float x = p0x;

  if (yi < 0) {                       // enter the cell from above
    x += dxdy * (0.0f - p0y);
    yi = 0;
  }

  for (; yi < h && yi < yEnd; ++yi) {
    const float rowTop    = (float)yi;
    const float rowBottom = rowTop + 1.0f;
    const float segTop    = p0y > rowTop    ? p0y : rowTop;
    const float segBottom = p1y < rowBottom ? p1y : rowBottom;
    const float dy = segBottom - segTop;
    if (dy <= 0.0f) { continue; }

    const float xnext = x + dxdy * dy;
    const float d = dy * dir;                  // total cover this row

    float x0 = x < xnext ? x : xnext;
    float x1 = x < xnext ? xnext : x;

    // The cell is the outline's own grid-fitted bounding box, so this only
    // trims float rounding at the edges — but an index off the end would
    // corrupt a neighbouring row, so it is clamped rather than trusted.
    if (x0 < 0.0f) x0 = 0.0f;
    if (x1 < 0.0f) x1 = 0.0f;
    if (x0 > (float)w) x0 = (float)w;
    if (x1 > (float)w) x1 = (float)w;

    int x0i = areaFloorI(x0);
    int x1i = areaCeilI(x1);
    const float x0floor = (float)x0i;
    const float x1ceil  = (float)x1i;
    if (x0i < 0) x0i = 0;
    if (x1i > w) x1i = w;

    int32_t* row = acc + (size_t)yi * stride;
    auto add = [&](int xi, float v) {
      if (xi < 0 || xi > w) return;
      // ROUND, never truncate. A C cast truncates toward zero, which shrinks
      // the magnitude of every single contribution — and since the resolve is
      // a running sum, those shrinkages accumulate along the row instead of
      // cancelling. Measured against FreeType it showed up as coverage that
      // was ALWAYS low, by up to 54/255 on a densely-flattened glyph, and it
      // got worse the finer the curves were subdivided.
      row[xi] += areaQuant(v);
    };

    if (x1i <= x0i + 1) {
      // The crossing stays inside one pixel: split its cover by where the
      // midpoint sits in that pixel.
      const float xmf = 0.5f * (x + xnext) - x0floor;
      add(x0i,     d - d * xmf);
      add(x0i + 1, d * xmf);
    } else {
      // It spans several. a0 is the first pixel's share, am the last's, and
      // the columns between take an equal slice each.
      const float s   = 1.0f / (x1 - x0);
      const float x0f = x0 - x0floor;
      const float a0  = 0.5f * s * (1.0f - x0f) * (1.0f - x0f);
      const float x1f = x1 - x1ceil + 1.0f;
      const float am  = 0.5f * s * x1f * x1f;

      add(x0i, d * a0);
      if (x1i == x0i + 2) {
        add(x0i + 1, d * (1.0f - a0 - am));
      } else {
        const float a1 = s * (1.5f - x0f);
        add(x0i + 1, d * (a1 - a0));
        // Every column in between takes the same slice, so it quantizes to the same integer: compute it once.
        // x0i >= 0 and x1i <= w here, so these columns are always inside the row.
        if (x0i + 2 < x1i - 1) {
          const int32_t q = areaQuant(d * s);
          for (int xi = x0i + 2; xi < x1i - 1; ++xi) row[xi] += q;
        }
        const float a2 = a1 + (float)(x1i - x0i - 3) * s;
        add(x1i - 1, d * (1.0f - a2 - am));
      }
      add(x1i, d * am);
    }

    x = xnext;
  }
}

// ── Resolve one row ─────────────────────────────────────────────────────────
//
// The running sum along the row is the winding-weighted coverage; abs() gives
// the non-zero fill rule and the clamp handles self-overlapping contours.
// One thread per row on the GPU.
inline void areaResolveRow(const int32_t* accRow, uint8_t* out, int w) {
  // Most accumulator cells are zero (only pixels an edge touched hold a delta),
  // and a zero delta leaves the running sum, and so the coverage, unchanged. So
  // the multiply/abs/clamp runs only where the sum moves; elsewhere the last
  // value is stored again. Same value as evaluating it every pixel.
  int32_t sum = 0;
  uint8_t c = 0;  // coverage of sum == 0
  int x = 0;
  auto step = [&](int32_t a) {
    if (a != 0) {
      sum += a;
      const int32_t v = sum < 0 ? -sum : sum;
      // Fixed-point 1.0 is (1 << kAreaShift); scale to 0..255 with rounding.
      int32_t k = (v * 255 + (1 << (kAreaShift - 1))) >> kAreaShift;
      if (k > 255) k = 255;
      c = uint8_t(k);
    }
  };
#if defined(__SSE2__)
  // Sixteen pixels at a time while the deltas are all zero: one test, one store.
  const __m128i zero = _mm_setzero_si128();
  for (; x + 16 <= w; x += 16) {
    const __m128i a0 = _mm_loadu_si128((const __m128i*)(accRow + x));
    const __m128i a1 = _mm_loadu_si128((const __m128i*)(accRow + x + 4));
    const __m128i a2 = _mm_loadu_si128((const __m128i*)(accRow + x + 8));
    const __m128i a3 = _mm_loadu_si128((const __m128i*)(accRow + x + 12));
    const __m128i any = _mm_or_si128(_mm_or_si128(a0, a1), _mm_or_si128(a2, a3));
    if (_mm_movemask_epi8(_mm_cmpeq_epi32(any, zero)) == 0xFFFF) {
      _mm_storeu_si128((__m128i*)(out + x), _mm_set1_epi8((char)c));
    } else {
      for (int k = 0; k < 16; ++k) { step(accRow[x + k]); out[x + k] = c; }
    }
  }
#endif
  for (; x < w; ++x) { step(accRow[x]); out[x] = c; }
}

// 16-bit resolve (T28): same sum, scaled to 0..65535 instead of 0..255. The accumulator already holds 16
// fractional bits, so nothing is lost until this rounding. Used by the optional 16-bit coverage atlas, where a
// linear-light blend of faint edge pixels no longer steps in 1/255 jumps.
inline void areaResolveRow16(const int32_t* accRow, uint16_t* out, int w) {
  int32_t sum = 0;
  uint16_t c = 0;
  for (int x = 0; x < w; ++x) {
    const int32_t a = accRow[x];
    if (a != 0) {
      sum += a;
      const int64_t v = sum < 0 ? -(int64_t)sum : (int64_t)sum;
      int64_t k = (v * 65535 + (1 << (kAreaShift - 1))) >> kAreaShift;
      if (k > 65535) k = 65535;
      c = (uint16_t)k;
    }
    out[x] = c;
  }
}

// Defined in area_simd.hh (included at the end of this file): the same resolve, run-time dispatched to AVX-512/AVX2/NEON.
inline void areaResolveRowAuto(const int32_t* accRow, uint8_t* out, int w);
inline void areaResolveRow16Auto(const int32_t* accRow, uint16_t* out, int w);

inline void areaRasterize16(const std::vector<AreaEdge>& edges, int w, int h,
                            std::vector<uint16_t>& cov, std::vector<int32_t>& acc) {
  if (w <= 0 || h <= 0) { cov.clear(); return; }
  cov.resize((size_t)w * h);
  const int stride = areaAccStride(w);
  acc.assign((size_t)stride * h, 0);
  for (const AreaEdge& e : edges) areaAccumulateEdge(acc.data(), w, h, e);
  for (int y = 0; y < h; ++y)
    areaResolveRow16Auto(acc.data() + (size_t)y * stride, cov.data() + (size_t)y * w, w);
}

// ── The whole thing, for a caller that just wants a cell ────────────────────
//
// `acc` is scratch. A caller baking thousands of cells should hand in the same
// buffer every time — one per thread — rather than let this allocate and free
// an accumulator per glyph, which at 17,000 cells is pure allocator churn.
inline void areaRasterize(const std::vector<AreaEdge>& edges, int w, int h,
                          std::vector<uint8_t>& cov, std::vector<int32_t>& acc) {
  if (w <= 0 || h <= 0) { cov.clear(); return; }
  cov.resize((size_t)w * h);   // every byte is written by the resolve below
  const int stride = areaAccStride(w);
  acc.assign((size_t)stride * h, 0);
  for (const AreaEdge& e : edges) areaAccumulateEdge(acc.data(), w, h, e);
  for (int y = 0; y < h; ++y)
    areaResolveRowAuto(acc.data() + (size_t)y * stride, cov.data() + (size_t)y * w, w);
}

inline void areaRasterize(const std::vector<AreaEdge>& edges, int w, int h,
                          std::vector<uint8_t>& cov) {
  std::vector<int32_t> acc;
  areaRasterize(edges, w, h, cov, acc);
}

}  // namespace vfe

#include "area_simd.hh"

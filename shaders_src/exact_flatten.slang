// T11 prototype, pass 0: flatten curves on the GPU. One thread per curve.
//
// Applies the cell's affine matrix, splits the curve with the SAME rule as the
// Sharp path (core/glyph_raster.cc: n = ceil(sqrt(secondDiff / (1/128)))) and
// appends the edges to a global list through one atomic counter. The list's
// order is arbitrary and does not matter: the next pass adds integers, which is
// commutative. A CPU model with the same float operations is core/exact_cov.hh.
//
// Edge list overflow is never silent: ctr[1] is set and the host refuses the
// batch.

struct CellDesc { uint w; uint h; uint accOff; uint covOff; };

struct Push { uint cellCount; uint segCount; uint maxEdges; uint pad; };
[[vk::push_constant]] ConstantBuffer<Push> push;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> edges;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint>   edgeCell;
[[vk::binding(5, 0)]] StructuredBuffer<float4>   segs;    // 3 float4 per curve
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>   ctr;     // [0] edges asked, [1] overflow
// Two layouts of the same kernel: the T11 prototype tool binds 9 buffers (xf at 8);
// the vk_compute layout (exact_*_vkc.slang) needs bindings 0..7 contiguous (xf at 7).
#ifdef VFE_VKC_LAYOUT
[[vk::binding(7, 0)]] StructuredBuffer<float4>   xf;      // 2 float4 per cell: abcd, tx ty
// T22: curves live in a table that outlives the batch (a glyph's curves are uploaded once). A cell
// names its run in the table (segBase, segCount); thread i of the dispatch is the i-th curve over
// all cells in order, and thrStart[c] is the first thread of cell c (found by binary search).
struct CellDescV { uint w; uint h; uint accOff; uint covOff; uint segBase; uint segCount; uint thrStart; uint pad; };
[[vk::binding(2, 0)]] StructuredBuffer<CellDescV> cells;
#else
[[vk::binding(8, 0)]] StructuredBuffer<float4>   xf;      // 2 float4 per cell: abcd, tx ty
#endif

// 1/128 px = Sharp's flattening tolerance (core/exact_cov.hh kTol). Experiments
// only: compile with -DVFE_EXACT_TOL_DENOM=N AND build the tool with the same N.
#ifndef VFE_EXACT_TOL_DENOM
#define VFE_EXACT_TOL_DENOM 128
#endif
// Cap on the steps one curve is split into. The T11 prototype keeps Sharp's 256 (1/128 px);
// the vk_compute layout (1/2048 px, T22) lifts it to 1024 like Sharp does since T20.
#ifndef VFE_EXACT_MAX_STEPS
#define VFE_EXACT_MAX_STEPS 256
#endif
static const float kTol = 1.0 / float(VFE_EXACT_TOL_DENOM);

#ifdef VFE_EXACT_PARITY
#include "exact_parity.slang"
int stepsFor(float d) { return stepsForParity(d, VFE_EXACT_MAX_STEPS, kTol); }
#else
int stepsFor(float d) {
  if (d <= 0.0) return 1;
  int n = int(ceil(sqrt(d / kTol)));
  return clamp(n, 1, VFE_EXACT_MAX_STEPS);
}
#endif

float vlen(float x, float y) { return sqrt(x * x + y * y); }

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
  const uint i = tid.x;
  if (i >= push.segCount) return;

#ifdef VFE_VKC_LAYOUT
  uint lo = 0, hi = push.cellCount;
  while (hi - lo > 1) { const uint mid = (lo + hi) >> 1; if (cells[mid].thrStart <= i) lo = mid; else hi = mid; }
  const uint cell = lo;
  const uint si = cells[lo].segBase + (i - cells[lo].thrStart);
#else
  const uint si = i;
  const uint cell = asuint(segs[3 * i + 2].y);
#endif
  const float4 s0 = segs[3 * si], s1 = segs[3 * si + 1], s2 = segs[3 * si + 2];
  const uint kind = asuint(s2.x);
  const float4 m0 = xf[2 * cell], m1 = xf[2 * cell + 1];

  float X[4]; float Y[4];
  const float2 q[4] = { s0.xy, s0.zw, s1.xy, s1.zw };
  const int np = kind == 0 ? 2 : (kind == 1 ? 3 : 4);
  [unroll] for (int k = 0; k < 4; ++k) {
    X[k] = m0.x * q[k].x + m0.z * q[k].y + m1.x;
    Y[k] = m0.y * q[k].x + m0.w * q[k].y + m1.y;
  }

  int n = 1;
  if (kind == 1) {
    n = stepsFor(vlen(X[0] - 2 * X[1] + X[2], Y[0] - 2 * Y[1] + Y[2]) * 0.125);
  } else if (kind == 2) {
    const float d1 = vlen(X[0] - 2 * X[1] + X[2], Y[0] - 2 * Y[1] + Y[2]);
    const float d2 = vlen(X[1] - 2 * X[2] + X[3], Y[1] - 2 * Y[2] + Y[3]);
    n = stepsFor(0.75 * (d1 > d2 ? d1 : d2));
  }

  uint base;
  InterlockedAdd(ctr[0], uint(n), base);
  if (base + uint(n) > push.maxEdges) { uint o; InterlockedOr(ctr[1], 1u, o); return; }

  float px = X[0], py = Y[0];
  for (int e = 1; e <= n; ++e) {
    float nx, ny;
    if (kind == 0) {
      nx = X[1]; ny = Y[1];
    } else {
#ifdef VFE_EXACT_PARITY
      const float t = divSmall(uint(e), uint(n)), u = 1.0 - t;
#else
      const float t = float(e) / float(n), u = 1.0 - t;
#endif
      if (kind == 1) {
        nx = u * u * X[0] + 2 * u * t * X[1] + t * t * X[2];
        ny = u * u * Y[0] + 2 * u * t * Y[1] + t * t * Y[2];
      } else {
        nx = u*u*u*X[0] + 3*u*u*t*X[1] + 3*u*t*t*X[2] + t*t*t*X[3];
        ny = u*u*u*Y[0] + 3*u*u*t*Y[1] + 3*u*t*t*Y[2] + t*t*t*Y[3];
      }
    }
    const uint at = base + uint(e - 1);
    edges[at] = float4(px, py, nx, ny);
    edgeCell[at] = cell;
    px = nx; py = ny;
  }
}

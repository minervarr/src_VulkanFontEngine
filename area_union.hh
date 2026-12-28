// area_union.hh — turns a set of directed edges whose contours OVERLAP into the edges of their union
// (nonzero winding rule), so the signed-area accumulator of area_raster.hh renders overlaps exactly.
//
// The accumulator adds the signed coverage of every edge, which is exact only when the filled regions do
// not overlap: where two contours cross inside one pixel it counts the shared sliver twice (196 + 13 = 209
// where the union is 200). FreeType has the same limit. Variable fonts ship overlapping contours on
// purpose, so this is not rare (T21 measured it).
//
// Two steps:
//  1. Detection, cheap and run on every glyph: edges go into a uniform grid and only edges that share a
//     cell are tested (proper crossing, an end resting on the other edge, or a collinear stretch), the
//     contour crossing itself included. A glyph without overlap returns false and its edges stay untouched,
//     so those glyphs are byte-identical to before.
//  2. Only when an overlap exists: a sweep over horizontal slabs. Event heights are every edge end and
//     every crossing; between two events no two edges cross, so edges are ordered by x, the winding number
//     is a running sum, and the union boundary is exactly the edges where it passes between zero and
//     non-zero. Those slab pieces are re-emitted with a canonical direction (entering = down, leaving = up),
//     which makes the interior sum +1 everywhere. Exact for straight edges, which flattening produces.
//
// Both the CPU rasterizer and the GPU baker take edges, so both get the fix.
#pragma once

#include "area_raster.hh"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace vfe {

namespace area_union_detail {
struct E { double x0, y0, x1, y1; int dir; };   // y0 < y1 (non-horizontal edges only)
inline double xAt(const E& e, double y) { return e.x0 + (y - e.y0) * (e.x1 - e.x0) / (e.y1 - e.y0); }

// Overlap test between two segments (a0->a1, b0->b1). Returns true on an overlap; sets `crossY` (and
// `hasY`) to the height of a proper crossing so the slab sweep can cut there.
inline bool segOverlap(double ax0, double ay0, double ax1, double ay1, double bx0, double by0, double bx1, double by1,
                       double& crossY, bool& hasY) {
  const double rx = ax1 - ax0, ry = ay1 - ay0, sx = bx1 - bx0, sy = by1 - by0;
  const double den = rx * sy - ry * sx;
  const double qx = bx0 - ax0, qy = by0 - ay0;
  const double lr = std::sqrt(rx * rx + ry * ry), ls = std::sqrt(sx * sx + sy * sy);
  if (lr == 0 || ls == 0) return false;
  hasY = false;
  if (std::fabs(den) <= 1e-9 * lr * ls) {
    // parallel: an overlap only if collinear and sharing a stretch (measured along the dominant axis)
    if (std::fabs(qx * ry - qy * rx) / lr > 1e-6) return false;
    const bool useX = std::fabs(rx) >= std::fabs(ry);
    const double a0 = useX ? ax0 : ay0, a1 = useX ? ax1 : ay1, b0 = useX ? bx0 : by0, b1 = useX ? bx1 : by1;
    return std::min(std::max(a0, a1), std::max(b0, b1)) - std::max(std::min(a0, a1), std::min(b0, b1)) > 1e-6;
  }
  const double t = (qx * sy - qy * sx) / den, u = (qx * ry - qy * rx) / den;
  const double eps = 1e-9;
  if (t < -eps || t > 1 + eps || u < -eps || u > 1 + eps) return false;
  // a proper crossing, or one edge's end resting on the other's interior (T contact). For a mere touch the
  // union is the same shape; only the (rare) cost is paid. Shared end points of neighbours (t,u both at an
  // end) are not an overlap.
  if (!((t > eps && t < 1 - eps) || (u > eps && u < 1 - eps))) return false;
  crossY = ay0 + t * ry; hasY = true;
  return true;
}
inline bool joined(const AreaEdge& a, const AreaEdge& b) {
  return (a.x1 == b.x0 && a.y1 == b.y0) || (b.x1 == a.x0 && b.y1 == a.y0);
}
}  // namespace area_union_detail

// Coarse filter stride: every kUnionCoarseStride-th vertex of each curve's uniform flattening. Subdividing a
// curve in m times fewer pieces multiplies the deviation of a piece by at most m^2.
constexpr int kUnionCoarseStride = 8;

// `work`, when given, bounds the effort (pairs examined); the call returns false with *work == 0 if it ran out.
// With `evenOdd` the edges returned bound the region of odd winding number instead (the SVG even-odd fill
// rule), and the call returns true whether or not anything overlaps.
// `segStarts[k]` = index of the first edge of the k-th line/curve/closing line (empty = no coarse filter).
// `pad` = bound on how far a fine edge can be from the coarse chord that replaced it, in px.
inline bool areaUnionEdges(const std::vector<AreaEdge>& in, const std::vector<uint32_t>& segStarts, float pad,
                           std::vector<AreaEdge>& out, bool evenOdd = false, size_t* work = nullptr) {
  using namespace area_union_detail;
  const size_t n = in.size();
  if (n < 3) return false;
  // Optional budget: every pair looked at costs one. When it runs out the edges are left as they were.
  size_t unbounded = ~size_t{0};
  size_t& left = work ? *work : unbounded;
  auto spend = [&](size_t k) {
    if (left <= k) { left = 0; return false; }
    left -= k;
    return true;
  };

  // ---- 1. coarse filter: can any two non-neighbouring pieces come within `pad` of each other? ----
  // (Even-odd always sweeps: nested contours that never cross still need the inner one to become a hole.)
  if (!segStarts.empty() && !evenOdd) {
    struct C { float x0, y0, x1, y1, lx, hx, ly, hy; uint32_t fa, fb; };   // fa..fb = the fine edges it stands for
    std::vector<C> cs;
    cs.reserve(n / kUnionCoarseStride + segStarts.size() + 4);
    auto add = [&](float x0, float y0, float x1, float y1, size_t fa, size_t fb) {
      cs.push_back({x0, y0, x1, y1, std::min(x0, x1) - pad, std::max(x0, x1) + pad, std::min(y0, y1) - pad, std::max(y0, y1) + pad,
                    (uint32_t)fa, (uint32_t)fb});
    };
    for (size_t k = 0; k < segStarts.size(); ++k) {
      const size_t a = segStarts[k], b = (k + 1 < segStarts.size()) ? segStarts[k + 1] : n;
      if (a >= b) continue;
      float px = in[a].x0, py = in[a].y0;
      size_t fa = a;
      for (size_t i = a + kUnionCoarseStride; i < b; i += kUnionCoarseStride) { add(px, py, in[i - 1].x1, in[i - 1].y1, fa, i); px = in[i - 1].x1; py = in[i - 1].y1; fa = i; }
      add(px, py, in[b - 1].x1, in[b - 1].y1, fa, b);
    }
    std::vector<uint32_t> byX(cs.size());
    for (uint32_t i = 0; i < byX.size(); ++i) byX[i] = i;
    std::sort(byX.begin(), byX.end(), [&](uint32_t a, uint32_t b) { return cs[a].lx < cs[b].lx; });
    bool candidate = false;
    for (size_t ii = 0; ii < byX.size() && !candidate; ++ii) {
      const C& A = cs[byX[ii]];
      for (size_t jj = ii + 1; jj < byX.size() && cs[byX[jj]].lx <= A.hx; ++jj) {
        const C& B = cs[byX[jj]];
        if (!spend(1)) return false;
        if (B.hy < A.ly || B.ly > A.hy) continue;
        // pieces that share an end point are neighbours: two straight pieces meeting at a point cannot cross
        const bool nb = (A.x1 == B.x0 && A.y1 == B.y0) || (B.x1 == A.x0 && B.y1 == A.y0) ||
                        (A.x0 == B.x0 && A.y0 == B.y0) || (A.x1 == B.x1 && A.y1 == B.y1);
        // (Unless both ends coincide: that is the same piece drawn twice, which is an overlap.)
        const bool same = (A.x0 == B.x0 && A.y0 == B.y0 && A.x1 == B.x1 && A.y1 == B.y1) ||
                          (A.x0 == B.x1 && A.y0 == B.y1 && A.x1 == B.x0 && A.y1 == B.y0);
        if (nb && !same) continue;
        // the padded boxes touch: look at the real edges these pieces stand for (most pairs fall to a box test)
        for (uint32_t fi = A.fa; fi < A.fb && !candidate; ++fi) {
          const AreaEdge& e = in[fi];
          if (!spend(B.fb - B.fa)) return false;
          const float ex0 = std::min(e.x0, e.x1), ex1 = std::max(e.x0, e.x1), ey0 = std::min(e.y0, e.y1), ey1 = std::max(e.y0, e.y1);
          for (uint32_t fj = B.fa; fj < B.fb; ++fj) {
            const AreaEdge& g = in[fj];
            if ((fj + 1 == fi || fi + 1 == fj) && joined(e, g)) continue;
            if (std::max(g.x0, g.x1) < ex0 || std::min(g.x0, g.x1) > ex1 || std::max(g.y0, g.y1) < ey0 || std::min(g.y0, g.y1) > ey1) continue;
            double cy; bool hasY;
            if (segOverlap(e.x0, e.y0, e.x1, e.y1, g.x0, g.y0, g.x1, g.y1, cy, hasY)) { candidate = true; break; }
          }
        }
        if (candidate) break;
      }
    }
    if (!candidate) return false;
  }

  // ---- 2. exact detection by a sweep over edges ordered by top y ----
  struct S { double x0, y0, x1, y1, lo, hi; };
  std::vector<S> ss(n);
  std::vector<uint64_t> keys(n);
  for (size_t i = 0; i < n; ++i) {
    const AreaEdge& a = in[i];
    ss[i] = {a.x0, a.y0, a.x1, a.y1, std::min((double)a.y0, (double)a.y1), std::max((double)a.y0, (double)a.y1)};
    const float yf = (float)ss[i].lo;
    uint32_t bits; std::memcpy(&bits, &yf, 4);
    bits = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    keys[i] = ((uint64_t)bits << 32) | (uint32_t)i;
  }
  std::sort(keys.begin(), keys.end());
  bool overlap = false;
  std::vector<double> ys;   // crossing heights, only meaningful once an overlap is known
  {
    std::vector<uint32_t> active;
    for (uint64_t key : keys) {
      const uint32_t ji = (uint32_t)(key & 0xFFFFFFFFu);
      const S& j = ss[ji];
      size_t w = 0;
      for (uint32_t ai : active) if (ss[ai].hi >= j.lo - 1e-12) active[w++] = ai;
      active.resize(w);
      if (!spend(active.size() + 1)) return false;
      for (uint32_t ai : active) {
        // consecutive edges of a contour share only an end point (consecutive in the array is not enough: two
        // contours may meet there, or an edge between them may have been left out)
        if ((ai + 1 == ji || ji + 1 == ai) && joined(in[ai], in[ji])) continue;
        const S& i = ss[ai];
        if (std::max(i.x0, i.x1) < std::min(j.x0, j.x1) || std::max(j.x0, j.x1) < std::min(i.x0, i.x1)) continue;
        double cy; bool hasY;
        if (segOverlap(i.x0, i.y0, i.x1, i.y1, j.x0, j.y0, j.x1, j.y1, cy, hasY)) { overlap = true; if (hasY) ys.push_back(cy); }
      }
      active.push_back(ji);
    }
  }
  if (!overlap && !evenOdd) return false;

  // ---- slab sweep ----
  std::vector<E> es;
  es.reserve(n);
  for (const AreaEdge& a : in) {
    if (a.y0 == a.y1) continue;
    if (a.y0 < a.y1) es.push_back({a.x0, a.y0, a.x1, a.y1, +1});
    else es.push_back({a.x1, a.y1, a.x0, a.y0, -1});
  }
  std::vector<uint64_t> slabKeys(es.size());
  for (uint32_t i = 0; i < slabKeys.size(); ++i) {
    const float yf = (float)es[i].y0;
    uint32_t bits; std::memcpy(&bits, &yf, 4);
    bits = (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
    slabKeys[i] = ((uint64_t)bits << 32) | i;
  }
  std::sort(slabKeys.begin(), slabKeys.end());
  std::vector<uint32_t> order(es.size());
  for (size_t i = 0; i < slabKeys.size(); ++i) order[i] = (uint32_t)(slabKeys[i] & 0xFFFFFFFFu);

  for (const E& e : es) { ys.push_back(e.y0); ys.push_back(e.y1); }
  std::sort(ys.begin(), ys.end());
  ys.erase(std::unique(ys.begin(), ys.end(), [](double a, double b) { return b - a < 1e-9; }), ys.end());
  out.clear();
  out.reserve(es.size() * 2);
  struct Ord { double xm, xa, xb; int dir; };
  std::vector<Ord> ord;
  std::vector<uint32_t> active;
  size_t next = 0;
  for (size_t k = 0; k + 1 < ys.size(); ++k) {
    const double ya = ys[k], yb = ys[k + 1];
    if (yb - ya < 1e-9) continue;
    while (next < order.size() && es[order[next]].y0 < yb - 1e-12) active.push_back(order[next++]);
    size_t w = 0;
    for (uint32_t ai : active) if (es[ai].y1 > ya + 1e-12) active[w++] = ai;
    active.resize(w);
    if (!spend(active.size() + 1)) return false;
    const double ym = 0.5 * (ya + yb);
    ord.clear();
    for (uint32_t ai : active) {
      const E& e = es[ai];
      if (e.y0 > ya + 1e-9 || e.y1 < yb - 1e-9) continue;   // does not span the whole slab
      ord.push_back({xAt(e, ym), xAt(e, ya), xAt(e, yb), e.dir});
    }
    std::sort(ord.begin(), ord.end(), [](const Ord& a, const Ord& b) { return a.xm < b.xm; });
    int wind = 0;
    for (const Ord& o : ord) {
      const int before = wind;
      wind += o.dir;
      const bool was = evenOdd ? (before & 1) != 0 : before != 0;
      const bool is = evenOdd ? (wind & 1) != 0 : wind != 0;
      if (!was && is) out.push_back({(float)o.xa, (float)ya, (float)o.xb, (float)yb});       // enters: down
      else if (was && !is) out.push_back({(float)o.xb, (float)yb, (float)o.xa, (float)ya});  // leaves: up
    }
  }
  return true;
}

}  // namespace vfe

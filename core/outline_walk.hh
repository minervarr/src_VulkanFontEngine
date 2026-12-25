// outline_walk.hh — walk a first-party sfnt::Outline as moveTo / lineTo /
// conicTo / cubicTo calls, with EXACTLY the semantics of FT_Outline_Decompose
// (shift 0, delta 0): a contour may start on a conic control point (it then
// starts at the last point, or at the midpoint of first and last), two
// consecutive conics imply the on-curve midpoint (C integer division, toward
// zero), and a contour that does not end back on its start gets a closing
// lineTo. Header-only so every consumer can inline its own sink.
//
// Sink needs: moveTo(x,y), lineTo(x,y), conicTo(cx,cy,x,y),
// cubicTo(c1x,c1y,c2x,c2y,x,y). Coordinates are the Outline's int32 values.
#pragma once

#include "glyph_outline.hh"

namespace vfe {

template <class Sink>
bool walkOutline(const sfnt::Outline& o, Sink& s) {
  using sfnt::kOn;
  using sfnt::kCubic;
  const auto& P = o.points;
  auto tagOf = [&](long i) { return int(P[size_t(i)].tag & 3); };  // 0 conic, 1 on, 2 cubic
  long last = -1;
  for (size_t n = 0; n < o.contourEnds.size(); ++n) {
    const long first = last + 1;
    last = o.contourEnds[n];
    if (last < first || size_t(last) >= P.size()) return false;
    long limit = last;
    int32_t sx = P[size_t(first)].x, sy = P[size_t(first)].y;
    const int32_t lx = P[size_t(last)].x, ly = P[size_t(last)].y;
    int32_t cx = sx, cy = sy;
    long point = first;
    const int t0 = tagOf(first);
    if (t0 == kCubic) return false;  // a contour cannot start with a cubic control
    if (t0 == 0) {
      if (tagOf(last) == kOn) { sx = lx; sy = ly; --limit; }
      else { sx = (sx + lx) / 2; sy = (sy + ly) / 2; }
      --point;
    }
    s.moveTo(sx, sy);
    bool closedByCurve = false;
    while (point < limit && !closedByCurve) {
      ++point;
      const int tag = tagOf(point);
      if (tag == kOn) { s.lineTo(P[size_t(point)].x, P[size_t(point)].y); continue; }
      if (tag == 0) {
        cx = P[size_t(point)].x; cy = P[size_t(point)].y;
        for (;;) {
          if (point < limit) {
            ++point;
            const int tg = tagOf(point);
            const int32_t vx = P[size_t(point)].x, vy = P[size_t(point)].y;
            if (tg == kOn) { s.conicTo(cx, cy, vx, vy); break; }
            if (tg != 0) return false;
            s.conicTo(cx, cy, (cx + vx) / 2, (cy + vy) / 2);
            cx = vx; cy = vy;
            continue;
          }
          s.conicTo(cx, cy, sx, sy);
          closedByCurve = true;
          break;
        }
        continue;
      }
      // cubic
      if (point + 1 > limit || tagOf(point + 1) != kCubic) return false;
      point += 2;
      const int32_t ax = P[size_t(point - 2)].x, ay = P[size_t(point - 2)].y;
      const int32_t bx = P[size_t(point - 1)].x, by = P[size_t(point - 1)].y;
      if (point <= limit) { s.cubicTo(ax, ay, bx, by, P[size_t(point)].x, P[size_t(point)].y); continue; }
      s.cubicTo(ax, ay, bx, by, sx, sy);
      closedByCurve = true;
    }
    if (!closedByCurve) s.lineTo(sx, sy);
  }
  return true;
}

}  // namespace vfe

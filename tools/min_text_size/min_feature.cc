// min_feature: see min_feature.hh.
//
// Copyright (C) 2026 nava. Licensed under the GNU AGPLv3 or later; see LICENSE.
//
// Method. Curves are flattened to within 0.05/1000 em. From samples every 2/1000 em of edge, a ray
// goes along the normal into the ink (stroke width) and another into the empty side (gap width).
// Fill is the nonzero rule, so edges buried under overlapping contours are not edges. A width is
// only defined when the ray meets the opposite edge nearly head on (within 25 degrees), which
// leaves corners and wide wedges out. Thin wedges and cusps narrow all the way down to a point:
// a width is rejected if, walking along the contour, a narrower one comes before a wider one.
#include "min_feature.hh"

#include <algorithm>
#include <cmath>
#include <vector>

#include "outline_walk.hh"

namespace {

struct V { double x, y; };
V operator+(V a, V b) { return {a.x + b.x, a.y + b.y}; }
V operator-(V a, V b) { return {a.x - b.x, a.y - b.y}; }
V operator*(V a, double k) { return {a.x * k, a.y * k}; }
double dot(V a, V b) { return a.x * b.x + a.y * b.y; }
double cross(V a, V b) { return a.x * b.y - a.y * b.x; }
double len(V a) { return std::hypot(a.x, a.y); }

// Collects each contour as a closed polyline.
struct Flatten {
    double tol;
    std::vector<std::vector<V>> contours;
    V at{0, 0};
    void add(V p) { if (len(p - at) > 1e-9) contours.back().push_back(p); at = p; }
    void moveTo(double x, double y) { at = {x, y}; contours.push_back({at}); }
    void lineTo(double x, double y) { add({x, y}); }
    int steps(double deviation) const { return std::max(1, int(std::ceil(std::sqrt(deviation / tol)))); }
    void conicTo(double cx, double cy, double x, double y) {
        const V a = at, b{cx, cy}, c{x, y};
        const int n = steps(len(a - b * 2 + c) / 4);
        for (int i = 1; i <= n; ++i) {
            const double t = double(i) / n, u = 1 - t;
            add(a * (u * u) + b * (2 * u * t) + c * (t * t));
        }
    }
    void cubicTo(double ax, double ay, double bx, double by, double x, double y) {
        const V a = at, b{ax, ay}, c{bx, by}, d{x, y};
        const int n = steps(0.75 * std::max(len(a - b * 2 + c), len(b - c * 2 + d)));
        for (int i = 1; i <= n; ++i) {
            const double t = double(i) / n, u = 1 - t;
            add(a * (u * u * u) + b * (3 * u * u * t) + c * (3 * u * t * t) + d * (t * t * t));
        }
    }
};

struct Edge { V a, b; };
struct Crossing { double t; int winding; const Edge* edge; };

constexpr double kNone = -1;  // no width here (no opposite edge, or not head on)

struct Sample { double width; double length; V mid; };

// Does the width at seq[i] count? (see the header of this file)
bool counts(const std::vector<Sample>& seq, size_t i, double unit) {
    const double w = seq[i].width, noise = std::min(0.1 * unit, 0.05 * w);
    const double lo = w * 0.99 - noise, hi = w * 1.01 + noise;
    const size_t n = seq.size();
    double run = seq[i].length;
    bool gentle = true;
    size_t used = 1;
    for (int dir : {1, -1}) {
        for (size_t j = (i + n + dir) % n; used < n; j = (j + n + dir) % n, ++used) {
            const double v = seq[j].width;
            if (v != kNone && v < lo) return false;  // narrower first: slope of a tip or of a neck
            if (v == kNone || v > hi) {
                if (v == kNone || v > w * 1.15 + noise) gentle = false;
                break;
            }
            run += seq[j].length;
        }
    }
    return used >= n || gentle || run >= std::max(0.75 * w, 8 * unit);
}

}  // namespace

std::optional<MinFeature> thinnestFeature(const vfe::sfnt::Outline& outline, unsigned unitsPerEm) {
    const double unit = unitsPerEm / 1000.0, step = 2 * unit, buried = 0.05 * unit;
    const double headOn = std::sin(25 * std::acos(-1.0) / 180), tipCos = std::cos(150 * std::acos(-1.0) / 180);

    Flatten flat{0.05 * unit, {}, {0, 0}};
    if (!vfe::walkOutline(outline, flat)) return std::nullopt;

    std::vector<Edge> edges;
    for (auto& c : flat.contours) {
        if (c.size() > 1 && len(c.front() - c.back()) < 1e-9) c.pop_back();
        if (c.size() < 3) { c.clear(); continue; }
        for (size_t i = 0; i < c.size(); ++i) edges.push_back({c[i], c[(i + 1) % c.size()]});
    }

    std::optional<MinFeature> best;
    std::vector<Crossing> hits;
    for (const auto& c : flat.contours) {
        std::vector<Sample> seq[2];  // [0] stroke widths, [1] gap widths, in contour order
        for (size_t i = 0; i < c.size(); ++i) {
            const V a = c[i], b = c[(i + 1) % c.size()], e = b - a, before = a - c[(i + c.size() - 1) % c.size()];
            if (dot(before, e) < tipCos * len(before) * len(e))  // sharp point: the width there is zero
                for (auto& s : seq) s.push_back({0, 0, a});
            const double length = len(e);
            const V n{-e.y / length, e.x / length};
            const int count = std::max(1, int(std::ceil(length / step)));
            for (int k = 0; k < count; ++k) {
                const V p = a + e * ((k + 0.5) / count);
                hits.clear();
                for (const Edge& g : edges) {
                    const double sa = cross(n, g.a - p), sb = cross(n, g.b - p);
                    if ((sa > 0) == (sb > 0)) continue;
                    const V q = g.a + (g.b - g.a) * (sa / (sa - sb));
                    hits.push_back({dot(q - p, n), sb > 0 ? -1 : 1, &g});
                }
                // Winding just past t along n = sum of the crossings beyond t.
                int above = 0, here = 0;
                for (const Crossing& h : hits) {
                    if (h.t > buried) above += h.winding;
                    else if (h.t >= -buried) here += h.winding;
                }
                const bool inkAbove = above != 0, inkBelow = above + here != 0;
                if (inkAbove == inkBelow) continue;  // buried under another contour: not an edge
                std::sort(hits.begin(), hits.end(), [](const Crossing& x, const Crossing& y) { return x.t < y.t; });
                for (int gap = 0; gap < 2; ++gap) {
                    const bool up = gap ? !inkAbove : inkAbove;
                    int w = up ? above : above + here;
                    double width = kNone;
                    V mid = p;
                    const int m = int(hits.size());
                    for (int h = up ? 0 : m - 1; h >= 0 && h < m; h += up ? 1 : -1) {
                        const Crossing& x = hits[h];
                        if (up ? x.t <= buried : x.t >= -buried) continue;
                        w += up ? -x.winding : x.winding;
                        if ((w != 0) == bool(gap)) {  // ink ends (stroke) or begins (gap)
                            const V g = x.edge->b - x.edge->a;
                            if (std::fabs(dot(n, g)) <= headOn * len(g)) {
                                width = std::fabs(x.t);
                                mid = p + n * (x.t / 2);
                            }
                            break;
                        }
                    }
                    seq[gap].push_back({width, length / count, mid});
                }
            }
        }
        for (int gap = 0; gap < 2; ++gap)
            for (size_t i = 0; i < seq[gap].size(); ++i) {
                const double w = seq[gap][i].width;
                if (w <= 0 || (best && w >= best->width) || !counts(seq[gap], i, unit)) continue;
                best = MinFeature{w, gap == 1, seq[gap][i].mid.x, seq[gap][i].mid.y};
            }
    }
    return best;
}

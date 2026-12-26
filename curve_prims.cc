#include "curve_prims.hh"
#include "curve_record.hh"
#include <algorithm>

// The only piece of the old hand-drawn "stroke glyph" file that has a user
// other than the fallback text: emitFilledRect, the rounded-box SDF record
// Canvas::clear/rect() emit on the curve path. The segment tables, emitGlyph,
// emitString, glyphAdvance and stringWidth were erased with the stroke
// fallback (see CHANGELOG.tex); they live in git history.

namespace {

void pushCurve(std::vector<float>& out,
               float type, float a, float b, float c, float d, float e,
               float r, float g, float bb, float aa, float lineWidth,
               float minX, float minY, float maxX, float maxY) {
  size_t n = out.size();
  out.resize(n + vfe::kCurveFloats, 0.0f);
  // [0-4]: type + params (a,b,c,d); [5-8]: reserved for cubic P2/P3 (stay 0)
  out[n+ 0] = type; out[n+ 1] = a;   out[n+ 2] = b;   out[n+ 3] = c;
  out[n+ 4] = d;    out[n+ 5] = e;
  // [9-12]: RGBA color
  out[n+ 9] = r;   out[n+10] = g;   out[n+11] = bb;  out[n+12] = aa;
  // [13]: lineWidth; [14-17]: bounding box
  out[n+13] = lineWidth;
  out[n+14] = minX; out[n+15] = minY; out[n+16] = maxX; out[n+17] = maxY;
}

} // namespace

void emitFilledRect(std::vector<float>& out,
                    float cx, float cy, float halfW, float halfH,
                    float r, float g, float b, float a, float radius) {
  pushCurve(out, 2.0f, cx, cy, halfW, halfH, radius, r, g, b, a, 0.0f,
            cx-halfW-1.0f, cy-halfH-1.0f, cx+halfW+1.0f, cy+halfH+1.0f);
}

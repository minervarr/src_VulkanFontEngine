#pragma once
#include <vector>

// Type-2 rounded-box SDF curve record (a filled rect, optionally rounded).
// Appends vfe::kCurveFloats floats to `out`. Used by Canvas on the curve path.
void emitFilledRect(std::vector<float>& out,
                    float cx, float cy, float halfW, float halfH,
                    float r, float g, float b, float a, float radius = 0.0f);

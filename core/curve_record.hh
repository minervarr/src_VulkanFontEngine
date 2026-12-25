#pragma once
// The curve record layout shared by Font::emit* and curve_prims: 20 floats per
// record, [0] = type, [1..8] geometry, [9..12] RGBA, [13] line width,
// [14..17] bounding box. It used to live on CurveRasterizer (erased in the
// phase-3 text cut); the compute rasterizer that consumes the records is owned
// by vk_canvas (core/gpu/overlay.*), so this is only the producer's constant.
namespace vfe {
constexpr int kCurveFloats = 20;
}  // namespace vfe

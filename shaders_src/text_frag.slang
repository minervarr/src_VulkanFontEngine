// Text fragment stage: coverage in, premultiplied colour out.
//
// Every atlas cell holds true area coverage of the glyph outline in its R
// channel (8-bit, baked at the size it is drawn at; see raster_font.hh). There
// is no field to reconstruct and no edge to sharpen: the only work is turning
// that coverage into a colour the blend stage can add. Filtering an already
// antialiased edge a second time would soften it, so nothing here does.
//
// (A distance-field branch used to live here. It was removed on 2026-12-23 and
// is recoverable from the git tag `mtsdf-final`.)
struct Push {
  float2 screen;
  float2 scroll;     // (unused in fragment; keeps push layout identical to the vertex stage)
};

[[vk::push_constant]] ConstantBuffer<Push> push;

// An ARRAY sampler, always — a single-page atlas is bound as a one-layer array
// view and sampled at layer 0, which the spec defines identically to a plain 2D
// sample. One shader, one pipeline, whatever the atlas is.
[[vk::binding(0, 0)]] Sampler2DArray atlas;

// 1 when the colour attachment blends in linear light: an sRGB view of the
// swapchain image, or a float linear swapchain. 0 is the legacy UNORM (and
// PQ) path. Constant id 1, not 0 — id 0 is OUTPUT_ENCODE in the other
// shaders, and this file must not include output_encode.slang. The font
// engine's own Android slang compile does not have that include path, and a
// default of 0 leaves a pipeline that never sets the constant on the old
// encode. the canvas text pipeline is what sets it.
//
// The two results are textCoverLinear and textCoverLegacy in
// framework/vk_canvas/core/text_cover.hh. That header is the tested copy.
[[vk::constant_id(1)]] const int LINEAR_SURFACE = 0;

// Authored colours are display-referred sRGB. These are the IEC curve, the
// same one text_cover.hh uses. Kept here rather than included: see above.
float3 srgbToLinear(float3 c) {
  return select(c <= 0.04045,
                c / 12.92,
                pow((c + 0.055) / 1.055, 2.4));
}
float3 linearToSrgb(float3 c) {
  return select(c <= 0.0031308,
                c * 12.92,
                1.055 * pow(c, 1.0 / 2.4) - 0.055);
}

// Premultiplied coverage. The pipeline's colour source factor is ONE
// (the canvas text pipeline); these two are one change.
//
// LINEAR_SURFACE 0 — the attachment is UNORM, presented as SRGB_NONLINEAR,
// so fixed-function blend treats the stored bytes as linear. Encode the
// premultiplied source and let ONE / ONE_MINUS_SRC_ALPHA add it. Exact when
// the destination is black, which is why light type on a dark page stays
// the right weight (gamma SRC_ALPHA at 50% white is ~128, linear is ~178).
// On a chromatic or light page the destination's share is still attenuated
// in gamma, the edge goes pale, and a channel can clamp to white. That is
// the ring around pink type. This branch is the fallback for a device that
// cannot open an sRGB view, and for PQ.
//
// LINEAR_SURFACE 1 — the attachment is an sRGB view or a linear float
// surface. The hardware decodes the destination, blends in linear light, and
// (for sRGB) encodes on store. The source must already be linear. Encoding
// here as well would encode twice and wash the glyph out. Alpha is coverage
// and is not an sRGB quantity; the hardware does not convert it.
// select() rather than ?: — componentwise, and Slang deprecates the
// non-short-circuiting ?: for that.
float4 compositeCoverage(float3 srgbColor, float cov) {
  float3 lin = srgbToLinear(srgbColor) * cov;
  if (LINEAR_SURFACE != 0)
    return float4(lin, cov);
  return float4(linearToSrgb(lin), cov);
}

struct PSIn {
  float2 uv    : TEXCOORD0;
  float4 color : COLOR0;
  nointerpolation uint layer : TEXCOORD1;
};

[shader("fragment")]
float4 main(PSIn i) : SV_Target {
  float cov = i.color.a * atlas.Sample(float3(i.uv, (float)i.layer)).r;
  return compositeCoverage(i.color.rgb, cov);
}

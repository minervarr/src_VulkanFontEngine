#pragma once
#include <cstdint>
#include <string_view>
#include <vector>

// ── The text-font seam ──────────────────────────────────────────────────────
//
// One font implements this today: RasterFont (raster_font.hh), whose atlas cell
// holds actual 8-bit coverage of the outline, baked at the size it will be
// drawn at. The seam stays a seam because everything above it — Canvas's
// layout/measure calls, Renderer's atlas upload, the glyph-quad vertex format,
// the shader's gamma-correct composite — must not depend on how a cell was
// produced (CPU bake, GPU bake, and later exact curves on the GPU).
//
// Distance-field text was removed on 2026-12-23: its approximate
// edges and wide per-glyph margins did not meet the fidelity goal. The code is
// recoverable from the git tag `mtsdf-final`.

// A laid-out glyph quad in screen px + atlas UVs normalised WITHIN ITS PAGE.
// draw=false for blanks (space) or missing glyphs.
struct GlyphQuad {
  float x0 = 0, y0 = 0, x1 = 0, y1 = 0;
  float u0 = 0, v0 = 0, u1 = 0, v1 = 0;
  // Which atlas page (array layer) the cell lives on. A font with a single
  // sheet leaves this 0 and never thinks about it again.
  uint32_t page = 0;
  bool  draw = false;
};

enum class FontStyle : uint8_t { Roman = 0, Bold = 1, Math = 2, Italic = 3 };
inline constexpr int kFontStyleCount = 4;

class TextFont {
 public:
  // x, y, u, v, r, g, b, a, page. The page rides along per vertex rather than
  // as a per-draw push constant because the whole frame's text is ONE draw
  // call with one flat vertex buffer — batching it by page would mean
  // inventing batching that does not exist.
  static constexpr int FLOATS_PER_VERT = 9;
  static constexpr int VERTS_PER_GLYPH = 6;

  virtual ~TextFont() = default;

  // ── What Canvas needs (layout + measurement) ──────────────────────────────
  //
  // Every one of these takes sizePx. For a per-size raster cache it SELECTS the
  // cell baked at that size; a font that scaled geometry would use it to scale.
  // The callers cannot tell the difference — which is the point.

  virtual float layout(uint32_t cp, float penX, float baselineY, float sizePx,
                       GlyphQuad& q, uint32_t prevCp = 0) const = 0;
  virtual float layoutByKey(uint32_t key, float penX, float baselineY,
                            float sizePx, GlyphQuad& q) const = 0;
  virtual float advance(uint32_t cp, float sizePx) const = 0;
  virtual float advanceKey(uint32_t key, float sizePx) const = 0;
  virtual float textWidth(std::string_view s, float sizePx) const = 0;
  virtual float lineHeight(float sizePx) const = 0;
  virtual float ascender(float sizePx) const = 0;

  // Resolve a codepoint to a glyph key in a given style. 0 if uncovered, which
  // is the caller's signal to fall back to the default face.
  virtual uint32_t keyForStyle(FontStyle s, uint32_t cp) const = 0;

  // Horizontal adjustment (EM, negative = tighten) to apply before drawing `cp`
  // when it follows `prevCp`. Baked from GPOS — see gpos_kern.hh for why
  // FreeType cannot supply this. EVERY path that advances a pen must apply it,
  // and textWidth() must agree with the emitters EXACTLY: a measure that
  // disagrees with the draw makes every centred and right-aligned label drift.
  virtual float kernEmStyled(FontStyle s, uint32_t prevCp, uint32_t cp) const = 0;

  virtual bool hasCodepoint(uint32_t cp) const = 0;

  // True when `cp` resolves through a face registered specifically to claim
  // it (RasterFont::addOverride), not through ordinary coverage.
  //
  // The default is hasCodepoint(): a font with no override concept cannot
  // distinguish the two, and for its consumers that is the right answer.
  // RasterFont overrides this so the icon path can tell an icon face
  // from New Computer Modern's own U+E000 ligature glyphs — the distinction
  // hasCodepoint() alone cannot make.
  virtual bool hasOverride(uint32_t cp) const { return hasCodepoint(cp); }

  // ── What Renderer needs (atlas upload) ────────────────────────────────────

  // An always-opaque texel in this font's atlas, if it has one.
  //
  // Canvas::quadAtlasRect() draws a solid rectangle through the text pipeline
  // and needs a texel that samples to full coverage. It used to find one by
  // laying out 'I' at a HARDCODED 100 px and taking the middle of the glyph —
  // a trap for a per-size cache: it requests a 100 px cell that nothing else
  // will ever draw, and (before the miss path stopped adopting sizes) dragged
  // the entire codepoint set into a 100 px bake behind it.
  //
  // A font that can reserve a solid texel says so here; one that cannot keeps
  // the 'I' probe.
  virtual bool solidTexel(float& u, float& v) const { (void)u; (void)v; return false; }

  virtual bool valid() const = 0;
  virtual const std::vector<uint8_t>& atlas() const = 0;
  virtual uint32_t atlasW() const = 0;
  virtual uint32_t atlasH() const = 0;

  // Bytes per atlas texel: 1 for 8-bit coverage. Chooses the Vulkan format when
  // the host creates the atlas image.
  virtual uint32_t atlasChannels() const = 0;

  // How many pages atlas() holds, laid out one after another (page-major), all
  // atlasW() x atlasH(). They become the layers of one 2D array image, so the
  // consumer binds a single descriptor whatever this returns.
  //
  // One sheet is the ordinary case and stays the default.
  virtual uint32_t atlasPages() const { return 1; }

  // True when the atlas pixels live only on the GPU and atlas() is empty.
  // The consumer then allocates the image and uploads nothing — something
  // else writes it. See GlyphBaker.
  virtual bool atlasOnGpu() const { return false; }

  // Pages whose bytes have changed since this was last called, and clears the
  // record. The consumer re-uploads exactly these instead of the whole atlas.
  //
  // The default reports EVERY page, which is always correct and is what a font
  // that does not track its own writes should say. RasterFont tracks precisely,
  // because it is the one that grows: a lazily-baked glyph used to cost a
  // vkDeviceWaitIdle, a teardown of the image, view, sampler, descriptor pool
  // and PIPELINE, and a re-upload of every byte — for a handful of new cells on
  // one page, in the middle of a frame.
  virtual void takeDirtyPages(std::vector<uint32_t>& out) const {
    out.clear();
    for (uint32_t p = 0; p < atlasPages(); ++p) out.push_back(p);
  }

  // ── Pending bakes: how a per-size cache gets filled without host code ─────
  //
  // A font that fills its atlas lazily (RasterFont: layout() records a miss and
  // draws nothing) says so here, and Renderer::draw() does the rest at frame
  // begin: when hasPendingBakes() it calls bakePending() and re-uploads the
  // pages that changed, so a new size shows up on the NEXT frame with no host
  // code. Chosen over a Renderer-side RasterFont dependency (the renderer only
  // knows this seam) and over a callback (a virtual query is one load and one
  // branch per frame, and there is nothing to register or unregister).
  //
  // hasPendingBakes() must be cheap and true only when bakePending() can finish
  // the job on the CPU. A font whose bake needs a GPU pass the Renderer does not
  // own (RasterFont in useGpuBake mode, which needs GlyphBaker) reports false
  // and the host keeps baking it. The defaults make any fixed test font a
  // no-op.
  virtual bool hasPendingBakes() const { return false; }
  // Bakes everything pending; returns the number of cells added. Not const: it
  // changes the atlas. Never called unless hasPendingBakes() was true.
  virtual int  bakePending() { return 0; }
};

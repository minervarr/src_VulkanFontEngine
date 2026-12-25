// ft_oracle.hh — FreeType as a TEST ORACLE only. The product no longer links
// FreeType; the tests that compare against it include this header.
//
// ftRender() reproduces what RasterFace::render() did before T9: load the glyph
// unhinted at `sizePx`, run FreeType's own scan converter, return 8-bit coverage
// with the bitmap placement. It opens its own FT_Face over the RasterFace's
// bytes (cached per buffer), so it never touches the product code under test.
#pragma once

#include "glyph_raster.hh"

#include <ft2build.h>
#include FT_FREETYPE_H

#include <cstring>
#include <map>
#include <vector>

namespace oracle {

struct Ft {
  std::vector<uint8_t> own;   // FreeType parses lazily: it needs its own stable copy
  FT_Library lib = nullptr;
  FT_Face face = nullptr;
  ~Ft() { if (face) FT_Done_Face(face); if (lib) FT_Done_FreeType(lib); }
};

// One FT face per distinct font CONTENT. Keyed by buffer address but verified by
// content: a freed buffer's address is reused by the next font, and a stale face
// would read freed memory.
inline FT_Face faceFor(const std::vector<uint8_t>& bytes) {
  static std::map<const uint8_t*, Ft*> cache;   // leaked on purpose: test process
  auto it = cache.find(bytes.data());
  if (it != cache.end()) {
    if (it->second->own == bytes) return it->second->face;
    delete it->second;
    cache.erase(it);
  }
  auto* f = new Ft;
  f->own = bytes;
  if (FT_Init_FreeType(&f->lib) ||
      FT_New_Memory_Face(f->lib, f->own.data(), (FT_Long)f->own.size(), 0, &f->face) ||
      FT_Select_Charmap(f->face, FT_ENCODING_UNICODE)) { delete f; return nullptr; }
  cache[bytes.data()] = f;
  return f->face;
}

inline bool ftRender(const vfe::RasterFace& rf, uint32_t cp, int sizePx, vfe::RasterGlyph& out) {
  out = vfe::RasterGlyph{};
  if (sizePx <= 0 || (uint32_t)sizePx > vfe::RasterFace::kMaxRenderPx) return false;
  FT_Face f = faceFor(rf.bytes());
  if (!f) return false;
  const FT_UInt gid = FT_Get_Char_Index(f, (FT_ULong)cp);
  if (gid == 0 || FT_Set_Pixel_Sizes(f, 0, (FT_UInt)sizePx)) return false;
  if (FT_Load_Glyph(f, gid, FT_LOAD_NO_HINTING | FT_LOAD_TARGET_NORMAL)) return false;
  out.advance = (float)f->glyph->advance.x / 64.0f;
  if (FT_Render_Glyph(f->glyph, FT_RENDER_MODE_NORMAL)) return false;
  const FT_Bitmap& bm = f->glyph->bitmap;
  out.bearingX = f->glyph->bitmap_left;
  out.bearingY = f->glyph->bitmap_top;
  if (bm.width == 0 || bm.rows == 0) return true;
  out.w = (int)bm.width;
  out.h = (int)bm.rows;
  out.cov.resize((size_t)out.w * (size_t)out.h);
  for (int y = 0; y < out.h; ++y)
    std::memcpy(out.cov.data() + (size_t)y * out.w, bm.buffer + (ptrdiff_t)y * bm.pitch, (size_t)out.w);
  return true;
}

}  // namespace oracle

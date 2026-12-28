// min_text_size — computes the minimum device-pixel size a font can be drawn
// at before its thinnest stroke can no longer be reliably rasterized.
//
// Copyright (C) 2026 nava. Licensed under the GNU AGPLv3 or later; see LICENSE.
//
// This is NOT a rendering-quality comparison. It asks a narrower, fully
// objective question: what is the thinnest stroke this font ever draws (as a
// fraction of its em square), and therefore at what pixel size does that stroke
// first drop below one device pixel wide — the point below which it cannot be
// reliably rasterized *at all*, independent of any rendering technique,
// hinting, or human judgment.
//
// Method: for every glyph in the app's charset, rasterize its outline at a
// high fixed resolution with the engine's own exact-area rasterizer (unhinted,
// true area coverage), and scan every row and column of the coverage bitmap for
// the minimum contiguous run of "filled" pixels (coverage > 0.5). The 10th
// percentile across the whole charset, converted back to an em-fraction, is
// thinnestStrokeEm.
//
//   minReadableSizePx = pixelCriterion / thinnestStrokeEm
//
// pixelCriterion defaults to 0.5 device pixel: the engine renders antialiased
// text, so a sub-pixel-wide stroke shows up as a fainter line rather than
// vanishing outright. See computeForFont() for why a percentile is used and
// not the absolute minimum.
//
// History: this tool used msdfgen to load and rasterize outlines (point-sampled
// at pixel centres). msdfgen was removed on 2026-12-23; the original is in git
// tag `mtsdf-final`, and docs/baseline/min_text_size_original.txt holds its
// output on the apps' fonts, which this port is checked against.
//
// Usage:
//   min_text_size <font.otf> [pixelCriterion=0.5] [rasterEmPx=512]
//   min_text_size --emit-header <out.h> <pixelCriterion> <rasterEmPx> <font1.otf> [font2.otf ...]
//     Computes minReadableSizePx for every listed font and writes a header
//     defining kMinReadableTextSizePx as the max (strictest) across them — the
//     single floor the app should enforce, since whichever style ends up
//     smallest on screen is the binding one.
//   min_text_size --dump-image <out.bmp> <rasterEmPx> <font.otf> [text]
//     Rasterizes `text` at rasterEmPx-per-em resolution through the same
//     pipeline the analysis uses, laid out left-to-right in one BMP, so you can
//     see exactly what geometry the numbers come from.

#include "min_feature.hh"
#include "glyph_raster.hh"

#include <atomic>
#include <fstream>
#include <iterator>
#include <optional>
#include <thread>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

namespace {

std::vector<uint8_t> readFile(const char* path) {
  FILE* f = std::fopen(path, "rb");
  if (!f) return {};
  std::fseek(f, 0, SEEK_END);
  long sz = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> buf(static_cast<size_t>(sz));
  std::fread(buf.data(), 1, buf.size(), f);
  std::fclose(f);
  return buf;
}

// Same charset core/msdf.cc's generate() bakes — the set this tool must
// cover, since anything not in it is never actually drawn by the app.
std::vector<uint32_t> charset() {
  std::vector<uint32_t> chars;
  for (uint32_t c = 0x20; c <= 0x7E; c++) chars.push_back(c);
  for (uint32_t c = 0xA1; c <= 0xFF; c++) chars.push_back(c);
  uint32_t extras[] = {0x152, 0x153, 0x178, 0x20AC, 0x2212, 0x221A, 0x03C0, 0x03B8};
  for (uint32_t c : extras) chars.push_back(c);
  return chars;
}

// Minimal uncompressed 24-bit BMP writer — no external deps (no libpng
// vendored in this tree; atlas_gen itself disables PNG for the same reason).
void writeBMP(const char* path, const std::vector<uint8_t>& gray, int w, int h) {
  int rowSize = ((w * 3 + 3) / 4) * 4;
  std::vector<uint8_t> pixels(static_cast<size_t>(rowSize) * h, 0);
  for (int y = 0; y < h; y++) {
    for (int x = 0; x < w; x++) {
      uint8_t v = gray[static_cast<size_t>(h - 1 - y) * w + x];  // BMP is bottom-up
      uint8_t* p = &pixels[static_cast<size_t>(y) * rowSize + x * 3];
      p[0] = p[1] = p[2] = v;
    }
  }
  uint8_t header[54] = {0};
  uint32_t fileSize = 54u + static_cast<uint32_t>(pixels.size());
  uint32_t dataOffset = 54, dibSize = 40, planesAndBits = 0x00180001;
  uint32_t dataSize = static_cast<uint32_t>(pixels.size());
  int32_t ww = w, hh = h;
  header[0] = 'B'; header[1] = 'M';
  std::memcpy(&header[2], &fileSize, 4);
  std::memcpy(&header[10], &dataOffset, 4);
  std::memcpy(&header[14], &dibSize, 4);
  std::memcpy(&header[18], &ww, 4);
  std::memcpy(&header[22], &hh, 4);
  std::memcpy(&header[26], &planesAndBits, 4);
  std::memcpy(&header[34], &dataSize, 4);
  FILE* f = std::fopen(path, "wb");
  if (!f) return;
  std::fwrite(header, 1, 54, f);
  std::fwrite(pixels.data(), 1, pixels.size(), f);
  std::fclose(f);
}

// Appends the length of every contiguous run of `filled` pixels (coverage >
// 0.5) in `bmp` to `out` — scanning rows (measuring vertical stems) and
// columns (measuring horizontal stems/crossbars). One sample per run.
//
// We pool these across the WHOLE charset and later take a low PERCENTILE
// rather than the absolute minimum: a plain global minimum is dominated by
// rare single-pixel corner/tip artifacts (a serif's tapered tip, a curve
// nearly tangent to horizontal/vertical) that occur on only one or two
// scanlines and aren't a real "stroke" — whereas a genuine thin stem/hairline
// produces the SAME narrow width across many consecutive scanlines, so it
// shows up as many samples at that width and survives a percentile cut that
// a one-off artifact doesn't.
void collectRunLengths(const vfe::RasterGlyph& g, std::vector<int>& out) {
  const int w = g.w, h = g.h;
  auto record = [&](int runLen) { if (runLen > 0) out.push_back(runLen); };
  for (int y = 0; y < h; y++) {
    int run = 0;
    for (int x = 0; x < w; x++) {
      bool filled = g.cov[static_cast<size_t>(y) * w + x] > 127;   // coverage > 0.5
      if (filled) { run++; }
      else { record(run); run = 0; }
    }
    record(run);
  }
  for (int x = 0; x < w; x++) {
    int run = 0;
    for (int y = 0; y < h; y++) {
      bool filled = g.cov[static_cast<size_t>(y) * w + x] > 127;   // coverage > 0.5
      if (filled) { run++; }
      else { record(run); run = 0; }
    }
    record(run);
  }
}

// One glyph at `sizePx` per em as 8-bit coverage, by the engine itself. False if
// the face has no such glyph.
bool renderGlyph(const vfe::RasterFace& face, uint32_t cp, int sizePx, vfe::RasterGlyph& out) {
  vfe::OutlineGlyph o;
  if (!face.outline(cp, sizePx, o)) return false;
  out = vfe::RasterGlyph{};
  out.w = o.w; out.h = o.h; out.bearingX = o.bearingX; out.bearingY = o.bearingY; out.advance = o.advance;
  if (o.w > 0 && o.h > 0) vfe::areaRasterize(o.edges, o.w, o.h, out.cov);
  return true;
}

// Returns false on load failure. On success, fills thinnestStrokeEm and
// minReadableSizePx for this one font.
bool computeForFont(const std::string& fontPath, double pixelCriterion, int rasterEmPx,
                    double* thinnestStrokeEm, double* minReadableSizePx, int* glyphsWithInk) {
  std::vector<uint8_t> fontData = readFile(fontPath.c_str());
  if (fontData.empty()) {
    std::fprintf(stderr, "Could not read font: %s\n", fontPath.c_str());
    return false;
  }
  vfe::RasterFace face;
  if (!face.openFromMemory(fontData.data(), fontData.size())) {
    std::fprintf(stderr, "Could not open font: %s\n", fontPath.c_str());
    return false;
  }

  // render(cp, rasterEmPx) is exactly rasterEmPx pixels per em, unhinted.
  std::vector<int> runLengths;
  *glyphsWithInk = 0;

  for (uint32_t cp : charset()) {
    vfe::RasterGlyph g;
    if (!renderGlyph(face, cp, rasterEmPx, g)) continue;
    if (g.w <= 0 || g.h <= 0) continue;  // whitespace glyph

    size_t before = runLengths.size();
    collectRunLengths(g, runLengths);
    if (runLengths.size() > before) (*glyphsWithInk)++;
  }

  if (runLengths.empty()) {
    std::fprintf(stderr, "No ink found in any charset glyph: %s\n", fontPath.c_str());
    return false;
  }

  // 10th percentile across every scanline run in the whole charset. Started
  // as the 1st percentile, but visual inspection (min_text_size --dump-image)
  // showed that was dominated by a single decorative flourish (the thin
  // trailing tail on '@') rather than any stroke ordinary alphabetic text
  // actually recurs with — 10th percentile reflects the strokes that show up
  // repeatedly across normal letters instead of one rare outlier detail.
  std::sort(runLengths.begin(), runLengths.end());
  size_t idx = std::min(runLengths.size() - 1, runLengths.size() * 10 / 100);
  int globalMinRunPx = runLengths[idx];

  *thinnestStrokeEm = (double)globalMinRunPx / rasterEmPx;
  *minReadableSizePx = pixelCriterion / *thinnestStrokeEm;
  return true;
}

int runSingleFont(const std::string& fontPath, double pixelCriterion, int rasterEmPx) {
  double thinnestStrokeEm = 0, minReadableSizePx = 0;
  int glyphsWithInk = 0;
  if (!computeForFont(fontPath, pixelCriterion, rasterEmPx, &thinnestStrokeEm, &minReadableSizePx, &glyphsWithInk))
    return 1;

  std::printf("Font: %s\n", fontPath.c_str());
  std::printf("Glyphs with ink: %d / raster resolution: %dpx/em\n", glyphsWithInk, rasterEmPx);
  std::printf("Thinnest stroke run at %dpx/em -> thinnestStrokeEm = %.6f\n", rasterEmPx, thinnestStrokeEm);
  std::printf("Minimum readable size (%.1fpx criterion): %.2fpx\n", pixelCriterion, minReadableSizePx);
  return 0;
}

int runEmitHeader(const std::string& outHeaderPath, double pixelCriterion, int rasterEmPx,
                   const std::vector<std::string>& fontPaths) {
  double worstMinReadable = -1;
  std::string worstFont;
  std::vector<std::string> lines;
  for (const std::string& fontPath : fontPaths) {
    double thinnestStrokeEm = 0, minReadableSizePx = 0;
    int glyphsWithInk = 0;
    if (!computeForFont(fontPath, pixelCriterion, rasterEmPx, &thinnestStrokeEm, &minReadableSizePx, &glyphsWithInk))
      return 1;
    char line[512];
    std::snprintf(line, sizeof(line), "//   %-40s thinnestStrokeEm=%.6f  minReadableSizePx=%.2f",
                  fontPath.c_str(), thinnestStrokeEm, minReadableSizePx);
    lines.push_back(line);
    if (minReadableSizePx > worstMinReadable) { worstMinReadable = minReadableSizePx; worstFont = fontPath; }
  }

  FILE* out = std::fopen(outHeaderPath.c_str(), "w");
  if (!out) { std::fprintf(stderr, "Could not open %s for writing\n", outHeaderPath.c_str()); return 1; }
  std::fprintf(out,
      "// Generated by min_text_size --emit-header. Do not edit by hand.\n"
      "// Per-font results (pixelCriterion=%.1f, rasterEmPx=%d):\n", pixelCriterion, rasterEmPx);
  for (const std::string& line : lines) std::fprintf(out, "%s\n", line.c_str());
  std::fprintf(out,
      "// Binding constraint: %s\n"
      "#pragma once\n"
      "constexpr float kMinReadableTextSizePx = %.4ff;\n",
      worstFont.c_str(), worstMinReadable);
  std::fclose(out);

  std::printf("Wrote %s: kMinReadableTextSizePx = %.4f (from %s)\n",
              outHeaderPath.c_str(), worstMinReadable, worstFont.c_str());
  return 0;
}

int runDumpImage(const std::string& outPath, int rasterEmPx, const std::string& fontPath,
                  const std::string& text) {
  std::vector<uint8_t> fontData = readFile(fontPath.c_str());
  if (fontData.empty()) { std::fprintf(stderr, "Could not read font: %s\n", fontPath.c_str()); return 1; }
  vfe::RasterFace face;
  if (!face.openFromMemory(fontData.data(), fontData.size())) {
    std::fprintf(stderr, "Could not open font: %s\n", fontPath.c_str());
    return 1;
  }

  struct Glyph { std::vector<uint8_t> gray; int w = 0, h = 0; };
  std::vector<Glyph> glyphs;
  int totalW = 0, maxH = 0;
  int margin = rasterEmPx / 32;  // a little breathing room so serifs aren't clipped

  for (size_t i = 0; i < text.size(); ) {
    uint32_t cp = (uint8_t)text[i++];  // ASCII-only sample string is enough here
    if (cp == ' ') {
      Glyph g; g.w = rasterEmPx / 2; g.h = 1; g.gray.assign((size_t)g.w, 0);
      totalW += g.w + margin; glyphs.push_back(std::move(g));
      continue;
    }
    vfe::RasterGlyph rg;
    if (!renderGlyph(face, cp, rasterEmPx, rg) || rg.w <= 0 || rg.h <= 0) continue;

    // Add the margin around the coverage bitmap (row 0 = top, like an image).
    Glyph g; g.w = rg.w + 2 * margin; g.h = rg.h + 2 * margin;
    g.gray.assign((size_t)g.w * g.h, 0);
    for (int y = 0; y < rg.h; y++)
      for (int x = 0; x < rg.w; x++)
        g.gray[(size_t)(y + margin) * g.w + x + margin] = rg.cov[(size_t)y * rg.w + x];
    maxH = std::max(maxH, g.h);
    totalW += g.w + margin;
    glyphs.push_back(std::move(g));
  }

  if (glyphs.empty()) { std::fprintf(stderr, "Nothing to render\n"); return 1; }

  std::vector<uint8_t> canvas((size_t)totalW * maxH, 0);
  int penX = 0;
  for (const Glyph& g : glyphs) {
    int yOff = maxH - g.h;  // bottom-align (baselines roughly line up)
    for (int y = 0; y < g.h; y++)
      for (int x = 0; x < g.w; x++)
        canvas[(size_t)(y + yOff) * totalW + penX + x] = g.gray[(size_t)y * g.w + x];
    penX += g.w + margin;
  }
  writeBMP(outPath.c_str(), canvas, totalW, maxH);
  std::printf("Wrote %s (%dx%d, %dpx/em, %zu glyphs)\n", outPath.c_str(), totalW, maxH, rasterEmPx, glyphs.size());
  return 0;
}

}  // namespace

// --exact: the size the SCREEN needs, in pixels per em, for the thinnest stroke or gap of any glyph
// to cover one pixel (min_feature.hh). One number on stdout; which glyph decides it, on stderr.
static int runExact(const std::string& path, bool listGlyphs) {
  std::ifstream in(path, std::ios::binary);
  const std::vector<uint8_t> data((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
  vfe::sfnt::Font font;
  std::string err;
  if (data.empty() || !vfe::sfnt::Font::parse(data.data(), data.size(), 0, font, &err)) {
    std::fprintf(stderr, "%s: cannot read font %s\n", path.c_str(), err.c_str());
    return 1;
  }
  const uint32_t count = font.numGlyphs();
  std::vector<std::optional<MinFeature>> found(count);
  std::atomic<uint32_t> next{0}, unreadable{0};
  auto work = [&] {
    vfe::sfnt::Outline outline;
    for (uint32_t g; (g = next++) < count;) {
      if (!vfe::sfnt::loadOutline(font, g, outline)) { ++unreadable; continue; }
      found[g] = thinnestFeature(outline, font.unitsPerEm());
    }
  };
  std::vector<std::thread> threads;
  for (unsigned i = std::max(1u, std::thread::hardware_concurrency()); i > 0; --i) threads.emplace_back(work);
  for (auto& t : threads) t.join();

  if (listGlyphs) {  // one line per glyph: px/em, glyph, code point, what, where
    std::vector<uint32_t> cp(count, 0);
    for (uint32_t c = 0x10FFFF; c > 0; --c)
      if (const uint32_t g = font.glyphForCodepoint(c); g && g < count) cp[g] = c;
    for (uint32_t g = 0; g < count; ++g)
      if (found[g])
        std::printf("%.2f %u U+%04X %s %.0f,%.0f\n", font.unitsPerEm() / found[g]->width, g, cp[g],
                    found[g]->gap ? "gap" : "stroke", found[g]->x, found[g]->y);
    return 0;
  }
  uint32_t best = count;
  for (uint32_t g = 0; g < count; ++g)
    if (found[g] && (best == count || found[g]->width < found[best]->width)) best = g;
  if (best == count) {
    std::fprintf(stderr, "%s: no stroke or gap in any glyph\n", path.c_str());
    return 1;
  }
  uint32_t codepoint = 0;
  for (uint32_t c = 1; c <= 0x10FFFF && !codepoint; ++c)
    if (font.glyphForCodepoint(c) == best) codepoint = c;
  const MinFeature& f = *found[best];
  std::printf("%.2f\n", font.unitsPerEm() / f.width);
  std::fprintf(stderr, "%s: %s of %.2f/%u em in glyph %u (U+%04X) at %.0f,%.0f; %u glyphs, %u unreadable\n",
               path.c_str(), f.gap ? "gap" : "stroke", f.width, unsigned(font.unitsPerEm()), best, codepoint,
               f.x, f.y, count, unreadable.load());
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 2 && (std::string(argv[1]) == "--exact" || std::string(argv[1]) == "--exact-glyphs")) {
    int failed = 0;
    for (int i = 2; i < argc; i++) failed |= runExact(argv[i], std::string(argv[1]) == "--exact-glyphs");
    return failed;
  }

  if (argc > 1 && std::string(argv[1]) == "--dump-image") {
    if (argc < 5) {
      std::printf("Usage: %s --dump-image <out.bmp> <rasterEmPx> <font.otf> [text]\n", argv[0]);
      return 1;
    }
    std::string outPath = argv[2];
    int rasterEmPx = std::atoi(argv[3]);
    std::string fontPath = argv[4];
    std::string text = argc > 5 ? argv[5] : "AaGg8&@lni Matrix";
    return runDumpImage(outPath, rasterEmPx, fontPath, text);
  }

  if (argc > 1 && std::string(argv[1]) == "--emit-header") {
    if (argc < 6) {
      std::printf("Usage: %s --emit-header <out.h> <pixelCriterion> <rasterEmPx> <font1.otf> [font2.otf ...]\n", argv[0]);
      return 1;
    }
    std::string outHeaderPath = argv[2];
    double pixelCriterion = std::atof(argv[3]);
    int rasterEmPx = std::atoi(argv[4]);
    std::vector<std::string> fontPaths;
    for (int i = 5; i < argc; i++) fontPaths.push_back(argv[i]);
    return runEmitHeader(outHeaderPath, pixelCriterion, rasterEmPx, fontPaths);
  }

  std::string fontPath = argc > 1 ? argv[1] : "";
  double pixelCriterion = argc > 2 ? std::atof(argv[2]) : 0.5;
  int rasterEmPx = argc > 3 ? std::atoi(argv[3]) : 512;
  if (fontPath.empty()) {
    std::printf("Usage: %s <font.otf> [pixelCriterion=1.0] [rasterEmPx=512]\n", argv[0]);
    std::printf("   or: %s --emit-header <out.h> <pixelCriterion> <rasterEmPx> <font1.otf> [font2.otf ...]\n", argv[0]);
    return 1;
  }
  return runSingleFont(fontPath, pixelCriterion, rasterEmPx);
}

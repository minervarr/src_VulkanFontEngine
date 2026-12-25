#pragma once
#include <cstdint>
#include <vector>

#include "sfnt.hh"

// A parsed font face holder (first party; FreeType is not involved). It no
// longer draws anything: the per-frame curve text path was erased on
// 2026-12-19. Text has two paths: Sharp (RasterFont) and Exact
// (vfe::OutlineCache, offline export only). MTSDF was removed 2026-12-23.
struct Font {
    std::vector<uint8_t> fontBuffer;  // the parsed face views these bytes
    vfe::sfnt::Font face;

    // Load from a file path (desktop/test use).
    bool load(const char* otfPath);

    // Load from a byte buffer — required for Android assets (no fs path).
    // The Font stores its own copy of the data.
    bool loadFromMemory(const uint8_t* data, size_t size);

    void destroy();
};

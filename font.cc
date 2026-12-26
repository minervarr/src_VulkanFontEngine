#include "font.hh"

#include <cstdio>

// Font is only a holder (load / loadFromMemory / destroy) over the first-party
// sfnt reader. The per-frame curve text path that used to live here was erased
// on 2026-12-19: the "Exact" text path is vfe::OutlineCache. The old record
// emitters are in git history (last present at engine commit 5f6d642).

bool Font::load(const char* path) {
    FILE* f = std::fopen(path, "rb");
    if (!f) return false;
    std::vector<uint8_t> bytes;
    uint8_t chunk[65536];
    size_t n;
    while ((n = std::fread(chunk, 1, sizeof chunk, f)) > 0) bytes.insert(bytes.end(), chunk, chunk + n);
    std::fclose(f);
    return loadFromMemory(bytes.data(), bytes.size());
}

bool Font::loadFromMemory(const uint8_t* data, size_t size) {
    destroy();
    if (!data || size == 0) return false;
    fontBuffer.assign(data, data + size);
    if (!vfe::sfnt::Font::parse(fontBuffer.data(), fontBuffer.size(), 0, face, nullptr)) {
        fontBuffer.clear();
        return false;
    }
    return true;
}

void Font::destroy() {
    face = vfe::sfnt::Font();
    fontBuffer.clear();
}

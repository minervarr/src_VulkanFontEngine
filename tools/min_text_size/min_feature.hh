// min_feature: the thinnest stroke or gap of a glyph, measured on its curves (no pixels).
//
// Copyright (C) 2026 nava. Licensed under the GNU AGPLv3 or later; see LICENSE.
//
// A width is the distance between two facing edges. It counts when it is a neck (wider on both
// sides) or when it holds for a stretch of edge (a stroke or a gap). Places that narrow down to a
// point are tips and do not count.
#pragma once

#include <optional>

#include "glyph_outline.hh"

struct MinFeature {
    double width = 0;    // font units
    bool gap = false;    // false: ink (stroke), true: empty space between ink
    double x = 0, y = 0; // middle of the measured chord, font units
};

// nullopt: the outline has no stroke and no gap (empty, or nothing but tips).
std::optional<MinFeature> thinnestFeature(const vfe::sfnt::Outline& outline, unsigned unitsPerEm);

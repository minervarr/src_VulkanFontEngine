// raster_tuning.hh — the two numbers that decide how close Sharp's coverage is to
// the exact one. T20 (docs/baseline/fidelity_T20_candidates.txt) measured seven
// pairs against the exact reference and chose 1/2048 px and 4 extra bits: the max
// error against the exact coverage went from 12.3/255 to 0.9/255 (floor 0.5) on
// Inter, 5.9 to 0.8 on NewCM. They are variables so tools/fidelity can still
// measure a candidate without rebuilding the engine.
// Set them before any bake, from one thread, and leave them alone while baking.
#pragma once

namespace vfe {

struct RasterTuning {
  // Largest distance (px) a flattened chord may stray from its curve.
  float flatTol = 1.0f / 2048.0f;   // was 1/128 until T20
  // Extra fractional bits of the scaled outline beyond FreeType's 26.6: 0 keeps
  // the 1/64 px grid (what FreeType uses), 4 gives 1/1024 px. The cell box, phase
  // offsets and advances follow it.
  int geomBits = 4;                 // was 0 until T20
  // Candidate measured in T20b: split each curve where ITS OWN deviation exceeds flatTol (recursive
  // halving) instead of into n equal pieces. Same error bound, fewer edges on uneven curves.
  bool adaptive = false;
  // T24: replace overlapping contours by their union before rasterizing (core/area_union.hh).
  bool unionOverlaps = true;

  // The behavior before T20: FreeType's 1/64 px outline grid and a flattening of
  // 1/128 px. The tests that define themselves as "agrees with FreeType" (the
  // oracle works on that grid) pin this mode; they test the pipeline, not the
  // fidelity, which tools/fidelity and vfe_fidelity_gate measure against the
  // exact reference with the shipped defaults.
  static RasterTuning freetypeParity() { RasterTuning t; t.flatTol = 1.0f / 128.0f; t.geomBits = 0; t.unionOverlaps = false; return t; }
};

inline RasterTuning& rasterTuning() {
  static RasterTuning t;
  return t;
}

}  // namespace vfe

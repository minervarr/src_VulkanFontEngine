// T12: resolve for the vk_compute layout. Same arithmetic as glyph_resolve.slang
// (transliteration of areaResolveRow in core/area_raster.hh), plus one thing:
// it ZEROES each accumulator cell as it consumes it. The accumulator is then
// clean for the next batch without clearing the whole 96 MB (vk_compute's Fill
// node has a fixed size, and only the used part needs clearing anyway).
// Bindings 0..7 as in exact_flatten_vkc; only cells, acc, cov are used here.
struct CellDesc { uint w; uint h; uint accOff; uint covOff; uint segBase; uint segCount; uint thrStart; uint pad; };
struct Push { uint cellCount; uint segCount; uint maxEdges; uint pad; };
[[vk::push_constant]] ConstantBuffer<Push> push;

[[vk::binding(0, 0)]] RWStructuredBuffer<float4> edges;
[[vk::binding(1, 0)]] RWStructuredBuffer<uint>   edgeCell;
[[vk::binding(2, 0)]] StructuredBuffer<CellDesc> cells;
[[vk::binding(3, 0)]] RWStructuredBuffer<int>    acc;
[[vk::binding(4, 0)]] RWStructuredBuffer<uint>   cov;
[[vk::binding(5, 0)]] StructuredBuffer<float4>   segs;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint>   ctr;
[[vk::binding(7, 0)]] StructuredBuffer<float4>   xf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
  const uint cellIdx = tid.y;
  if (cellIdx >= push.cellCount) return;
  const CellDesc c = cells[cellIdx];
  const uint row = tid.x;
  if (row >= c.h || c.w == 0) return;

  const uint accBase   = c.accOff + row * (c.w + 1);
  const uint rowStride = (c.w + 3u) & ~3u;
  const uint outBase   = (c.covOff + row * rowStride) >> 2;

  int sum = 0;
  for (uint xb = 0; xb < rowStride; xb += 4) {
    uint packed = 0;
    for (uint k = 0; k < 4; ++k) {
      const uint x = xb + k;
      uint b = 0;
      if (x < c.w) {
        sum += acc[accBase + x];
        acc[accBase + x] = 0;
        const int v = abs(sum);
        b = uint(min((v * 255 + 32768) >> 16, 255));
      }
      packed |= b << (k * 8);
    }
    cov[outBase + (xb >> 2)] = packed;
  }
  // The column past the last pixel (the accumulator is w+1 wide) is never read
  // by the sum but is written by edges: clear it too.
  acc[accBase + c.w] = 0;
}

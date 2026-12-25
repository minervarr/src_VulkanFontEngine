// T11 prototype, pass 0.5: one thread turns the edge counter into the indirect
// dispatch size of the accumulate pass (so no readback sits between passes).
struct Push { uint cellCount; uint segCount; uint maxEdges; uint pad; };
[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(6, 0)]] RWStructuredBuffer<uint> ctr;       // [2] = edges to process
[[vk::binding(7, 0)]] RWStructuredBuffer<uint> indirect;  // x y z group counts

[shader("compute")]
[numthreads(1, 1, 1)]
void main() {
  const uint count = min(ctr[0], push.maxEdges);
  ctr[2] = count;
  indirect[0] = (count + 63u) / 64u;
  indirect[1] = 1u;
  indirect[2] = 1u;
}

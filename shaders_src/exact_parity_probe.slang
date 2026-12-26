// Probe of exact_parity.slang for the test (test-vulkan-font-engine/tools/exact_proto/exact_parity_test.cc): not part of
// the engine's pipeline. mode 0: out = divRN(in[2i], in[2i+1]); mode 1: out = divSmall(uint(in[2i]), uint(in[2i+1]));
// mode 2: out = stepsForParity(in[i], 1024, 1/2048) as a float.
#define VFE_EXACT_PARITY 1
#include "exact_parity.slang"

struct Push { uint count; uint mode; };
[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(0, 0)]] RWStructuredBuffer<float> inp;
[[vk::binding(1, 0)]] RWStructuredBuffer<float> outp;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
  const uint i = tid.x;
  if (i >= push.count) return;
  if (push.mode == 0) outp[i] = divRN(inp[2 * i], inp[2 * i + 1]);
  else if (push.mode == 1) outp[i] = divSmall(uint(inp[2 * i]), uint(inp[2 * i + 1]));
  else outp[i] = float(stepsForParity(inp[i], 1024, 1.0 / 2048.0));
}

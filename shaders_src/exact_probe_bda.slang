// T12 probe, NOT product: proves a consumer outside vk_compute can read the
// exact coverage by its 64-bit device address (what vk_compute's Buffer gives:
// device_address(), no VkBuffer). A fragment shader reading the same way uses the
// same SPIR-V capability (PhysicalStorageBufferAddresses); this compute copy is
// the test's proxy for it. Copies `wordCount` 32-bit words from `address` into a
// normal storage buffer the test then reads on the CPU.
struct Push { uint64_t address; uint wordCount; uint pad; };
[[vk::push_constant]] ConstantBuffer<Push> push;
[[vk::binding(0, 0)]] RWStructuredBuffer<uint> outBuf;

[shader("compute")]
[numthreads(64, 1, 1)]
void main(uint3 tid : SV_DispatchThreadID) {
  if (tid.x >= push.wordCount) return;
  uint* p = (uint*)push.address;
  outBuf[tid.x] = p[tid.x];
}

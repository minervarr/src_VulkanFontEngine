// The pre-parity vk_compute layout of exact_flatten.slang, for a device without 64-bit integers: the GPU's own
// division and square root, so its edges can differ from the CPU model's in the last bits (bytes within 1/255).
#define VFE_VKC_LAYOUT 1
#define VFE_EXACT_TOL_DENOM 2048
#define VFE_EXACT_MAX_STEPS 1024
#include "exact_flatten.slang"

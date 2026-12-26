// vk_compute layout of exact_area.slang (bindings 0..7, no indirect dispatch).
// This is the PARITY kernel: its two float divisions are correctly rounded, as the CPU's are (needs 64-bit integers).
#define VFE_VKC_LAYOUT 1
#define VFE_EXACT_PARITY 1
#include "exact_area.slang"

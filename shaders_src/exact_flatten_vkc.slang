// vk_compute layout of exact_flatten.slang (bindings 0..7, no indirect dispatch, curve table).
// 1/2048 px flattening with a 1024-step cap: the Exact mode's tolerance since T22 (Sharp's since T20).
#define VFE_VKC_LAYOUT 1
#define VFE_EXACT_TOL_DENOM 2048
#define VFE_EXACT_MAX_STEPS 1024
#include "exact_flatten.slang"

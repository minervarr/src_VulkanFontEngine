#pragma once
// ── Run-time dispatched row resolve for the area rasterizer ─────────────────
//
// areaResolveRow / areaResolveRow16 (area_raster.hh) turn one row of the signed-area accumulator into coverage: a
// running sum along the row, then |sum| scaled to 0..255 (or 0..65535) with rounding and a clamp. The running sum is
// a prefix sum; here it is computed in vector registers (log-step shifts inside a register, the carry between
// registers), so a row of 16 pixels costs a handful of instructions instead of 16 dependent adds.
//
// Contract (same as the scalar reference): the result is BYTE-IDENTICAL to areaResolveRow / areaResolveRow16, whatever
// ISA runs. Integer arithmetic only, so there is no rounding to argue about. It holds while |running sum| * 255 (or
// 65535 for the 16-bit one, 64-bit there) does not overflow int32, i.e. |sum| < 2^23: that is 128 pixels of full
// coverage, far beyond any glyph (the scalar code has signed overflow, undefined, past that).
//
// Header only on purpose: area_raster.hh is checkable with no library at all. Each kernel carries its own `target`
// attribute (no global -mavx2) and is selected at run time from the CPU; scalar is always available.
//
// Test and benchmark hooks: areaIsaForce(), areaIsaReset().
#include <atomic>
#include <cstdint>

#include "area_raster.hh"

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <immintrin.h>
#define VFE_AREA_X86 1
#else
#define VFE_AREA_X86 0
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#define VFE_AREA_NEON 1
#else
#define VFE_AREA_NEON 0
#endif

namespace vfe {

static_assert(kAreaShift == 16, "area_simd.hh is written for 16 fractional bits");

enum class AreaIsa : int { Scalar = 0, Avx2 = 1, Avx512 = 2, Neon = 3 };

namespace area_simd_detail {
inline std::atomic<int>& forced() { static std::atomic<int> f{-1}; return f; }

#if VFE_AREA_X86
#define VFE_AVX2 __attribute__((target("avx2")))
#define VFE_AVX512 __attribute__((target("avx2,avx512f,avx512bw,avx512vl")))

// Inclusive prefix sum of 8 int32 plus the running carry (the sum of everything before); `next` is the new carry.
VFE_AVX2 inline __m256i prefix8(__m256i x, __m256i carry, __m256i& next) {
  x = _mm256_add_epi32(x, _mm256_slli_si256(x, 4));
  x = _mm256_add_epi32(x, _mm256_slli_si256(x, 8));
  const __m256i t = _mm256_shuffle_epi32(x, 0xFF);                       // each 128-bit half: its own total
  x = _mm256_add_epi32(x, _mm256_permute2x128_si256(t, t, 0x08));        // low half's total into the high half
  x = _mm256_add_epi32(x, carry);
  next = _mm256_permutevar8x32_epi32(x, _mm256_set1_epi32(7));
  return x;
}
VFE_AVX2 inline __m256i cov8(__m256i s) {   // (|s|*255 + 2^15) >> 16, clamped to 255
  const __m256i c255 = _mm256_set1_epi32(255);
  return _mm256_min_epi32(
      _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(_mm256_abs_epi32(s), c255), _mm256_set1_epi32(1 << 15)), 16), c255);
}
VFE_AVX2 inline __m256i cov16(__m256i s) {  // (|s|*65535 + 2^15) >> 16 in 64 bits, clamped to 65535, 8 lanes of int32
  const __m256i a = _mm256_abs_epi32(s), c = _mm256_set1_epi32(65535), r = _mm256_set1_epi64x(1 << 15);
  const __m256i ev = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epu32(a, c), r), 16);
  const __m256i od = _mm256_srli_epi64(_mm256_add_epi64(_mm256_mul_epu32(_mm256_srli_epi64(a, 32), c), r), 16);
  return _mm256_min_epu32(_mm256_blend_epi32(ev, _mm256_slli_epi64(od, 32), 0xAA), c);
}

VFE_AVX2 inline void resolve8_avx2(const int32_t* a, uint8_t* out, int w) {
  int x = 0;
  __m256i carry = _mm256_setzero_si256();
  for (; x + 16 <= w; x += 16) {
    const __m256i a0 = _mm256_loadu_si256((const __m256i*)(a + x)), a1 = _mm256_loadu_si256((const __m256i*)(a + x + 8));
    const __m256i any = _mm256_or_si256(a0, a1);
    if (_mm256_testz_si256(any, any)) {   // no deltas: the coverage of the running sum repeats
      const __m128i b = _mm256_castsi256_si128(_mm256_packus_epi16(_mm256_packus_epi32(cov8(carry), cov8(carry)), _mm256_setzero_si256()));
      _mm_storeu_si128((__m128i*)(out + x), _mm_set1_epi8((char)_mm_extract_epi8(b, 0)));
      continue;
    }
    __m256i c1, c2;
    const __m256i s0 = prefix8(a0, carry, c1), s1 = prefix8(a1, c1, c2);
    carry = c2;
    __m256i p = _mm256_permute4x64_epi64(_mm256_packus_epi32(cov8(s0), cov8(s1)), 0xD8);
    p = _mm256_permute4x64_epi64(_mm256_packus_epi16(p, p), 0x08);
    _mm_storeu_si128((__m128i*)(out + x), _mm256_castsi256_si128(p));
  }
  int32_t sum = _mm256_extract_epi32(carry, 0);
  for (; x < w; ++x) {
    sum += a[x];
    const int32_t v = sum < 0 ? -sum : sum;
    const int32_t k = (v * 255 + (1 << (kAreaShift - 1))) >> kAreaShift;
    out[x] = (uint8_t)(k > 255 ? 255 : k);
  }
}

VFE_AVX2 inline void resolve16_avx2(const int32_t* a, uint16_t* out, int w) {
  int x = 0;
  __m256i carry = _mm256_setzero_si256();
  for (; x + 16 <= w; x += 16) {
    __m256i c1, c2;
    const __m256i s0 = prefix8(_mm256_loadu_si256((const __m256i*)(a + x)), carry, c1);
    const __m256i s1 = prefix8(_mm256_loadu_si256((const __m256i*)(a + x + 8)), c1, c2);
    carry = c2;
    _mm256_storeu_si256((__m256i*)(out + x), _mm256_permute4x64_epi64(_mm256_packus_epi32(cov16(s0), cov16(s1)), 0xD8));
  }
  int32_t sum = _mm256_extract_epi32(carry, 0);
  for (; x < w; ++x) {
    sum += a[x];
    const int64_t v = sum < 0 ? -(int64_t)sum : (int64_t)sum;
    int64_t k = (v * 65535 + (1 << (kAreaShift - 1))) >> kAreaShift;
    out[x] = (uint16_t)(k > 65535 ? 65535 : k);
  }
}

// AVX-512: 16 lanes in one register, prefix sum by four cross-lane shifts.
VFE_AVX512 inline __m512i prefix16(__m512i x, __m512i carry, __m512i& next) {
  const __m512i z = _mm512_setzero_si512();
  x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, z, 15));
  x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, z, 14));
  x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, z, 12));
  x = _mm512_add_epi32(x, _mm512_alignr_epi32(x, z, 8));
  x = _mm512_add_epi32(x, carry);
  next = _mm512_permutexvar_epi32(_mm512_set1_epi32(15), x);
  return x;
}
VFE_AVX512 inline __m512i cov8_512(__m512i s) {
  const __m512i c255 = _mm512_set1_epi32(255);
  return _mm512_min_epi32(
      _mm512_srli_epi32(_mm512_add_epi32(_mm512_mullo_epi32(_mm512_abs_epi32(s), c255), _mm512_set1_epi32(1 << 15)), 16), c255);
}
VFE_AVX512 inline void resolve8_avx512(const int32_t* a, uint8_t* out, int w) {
  int x = 0;
  __m512i carry = _mm512_setzero_si512();
  for (; x + 16 <= w; x += 16) {
    const __m512i v = _mm512_loadu_si512(a + x);
    if (_mm512_test_epi32_mask(v, v) == 0) {
      _mm_storeu_si128((__m128i*)(out + x), _mm512_cvtepi32_epi8(cov8_512(carry)));
      continue;
    }
    __m512i next;
    const __m512i s = prefix16(v, carry, next);
    carry = next;
    _mm_storeu_si128((__m128i*)(out + x), _mm512_cvtepi32_epi8(cov8_512(s)));
  }
  int32_t sum = _mm_cvtsi128_si32(_mm512_castsi512_si128(carry));
  for (; x < w; ++x) {
    sum += a[x];
    const int32_t v = sum < 0 ? -sum : sum;
    const int32_t k = (v * 255 + (1 << (kAreaShift - 1))) >> kAreaShift;
    out[x] = (uint8_t)(k > 255 ? 255 : k);
  }
}
VFE_AVX512 inline void resolve16_avx512(const int32_t* a, uint16_t* out, int w) {
  int x = 0;
  __m512i carry = _mm512_setzero_si512();
  const __m512i c = _mm512_set1_epi32(65535), r = _mm512_set1_epi64(1 << 15);
  for (; x + 16 <= w; x += 16) {
    __m512i next;
    const __m512i s = prefix16(_mm512_loadu_si512(a + x), carry, next);
    carry = next;
    const __m512i ab = _mm512_abs_epi32(s);
    const __m512i ev = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epu32(ab, c), r), 16);
    const __m512i od = _mm512_srli_epi64(_mm512_add_epi64(_mm512_mul_epu32(_mm512_srli_epi64(ab, 32), c), r), 16);
    const __m512i k = _mm512_min_epu32(_mm512_mask_blend_epi32(0xAAAA, ev, _mm512_slli_epi64(od, 32)), c);
    _mm256_storeu_si256((__m256i*)(out + x), _mm512_cvtepi32_epi16(k));
  }
  int32_t sum = _mm_cvtsi128_si32(_mm512_castsi512_si128(carry));
  for (; x < w; ++x) {
    sum += a[x];
    const int64_t v = sum < 0 ? -(int64_t)sum : (int64_t)sum;
    int64_t k = (v * 65535 + (1 << (kAreaShift - 1))) >> kAreaShift;
    out[x] = (uint16_t)(k > 65535 ? 65535 : k);
  }
}
#endif  // VFE_AREA_X86

#if VFE_AREA_NEON
// Inclusive prefix sum of 4 lanes WITHOUT the carry; `total` is its last lane in every lane. The carry is added by the
// caller, so the only loop-carried dependency is one vector add per 4 pixels.
inline int32x4_t prefix4(int32x4_t x, int32x4_t& total) {
  const int32x4_t z = vdupq_n_s32(0);
  x = vaddq_s32(x, vextq_s32(z, x, 3));
  x = vaddq_s32(x, vextq_s32(z, x, 2));
  total = vdupq_laneq_s32(x, 3);
  return x;
}
inline uint32x4_t cov8_neon(int32x4_t s) {
  const uint32x4_t v = vreinterpretq_u32_s32(vabsq_s32(s));
  return vminq_u32(vshrq_n_u32(vaddq_u32(vmulq_n_u32(v, 255), vdupq_n_u32(1 << 15)), 16), vdupq_n_u32(255));
}
inline uint32x4_t cov16_neon(int32x4_t s) {
  // (v*65535 + 2^15) >> 16 == v + ((2^15 - v) >> 16) with an arithmetic shift: exact, and 32-bit only (no 64-bit product).
  const int32x4_t v = vabsq_s32(s);
  const int32x4_t k = vaddq_s32(v, vshrq_n_s32(vsubq_s32(vdupq_n_s32(1 << 15), v), 16));
  return vminq_u32(vreinterpretq_u32_s32(k), vdupq_n_u32(65535));
}
inline void resolve8_neon(const int32_t* a, uint8_t* out, int w) {
  int x = 0;
  int32x4_t carry = vdupq_n_s32(0);
  for (; x + 16 <= w; x += 16) {
    const int32x4_t v0 = vld1q_s32(a + x), v1 = vld1q_s32(a + x + 4), v2 = vld1q_s32(a + x + 8), v3 = vld1q_s32(a + x + 12);
    const uint32x4_t any = vorrq_u32(vorrq_u32(vreinterpretq_u32_s32(v0), vreinterpretq_u32_s32(v1)),
                                     vorrq_u32(vreinterpretq_u32_s32(v2), vreinterpretq_u32_s32(v3)));
    if (vmaxvq_u32(any) == 0) {
      vst1q_u8(out + x, vdupq_n_u8((uint8_t)vgetq_lane_u32(cov8_neon(carry), 0)));
      continue;
    }
    int32x4_t t0, t1, t2, t3;
    const int32x4_t p0 = prefix4(v0, t0), p1 = prefix4(v1, t1), p2 = prefix4(v2, t2), p3 = prefix4(v3, t3);
    const int32x4_t c1 = vaddq_s32(carry, t0), c2 = vaddq_s32(c1, t1), c3 = vaddq_s32(c2, t2);
    const int32x4_t s0 = vaddq_s32(p0, carry), s1 = vaddq_s32(p1, c1), s2 = vaddq_s32(p2, c2), s3 = vaddq_s32(p3, c3);
    carry = vaddq_s32(c3, t3);
    const uint16x8_t lo = vcombine_u16(vmovn_u32(cov8_neon(s0)), vmovn_u32(cov8_neon(s1)));
    const uint16x8_t hi = vcombine_u16(vmovn_u32(cov8_neon(s2)), vmovn_u32(cov8_neon(s3)));
    vst1q_u8(out + x, vcombine_u8(vmovn_u16(lo), vmovn_u16(hi)));
  }
  int32_t sum = vgetq_lane_s32(carry, 0);
  for (; x < w; ++x) {
    sum += a[x];
    const int32_t v = sum < 0 ? -sum : sum;
    const int32_t k = (v * 255 + (1 << (kAreaShift - 1))) >> kAreaShift;
    out[x] = (uint8_t)(k > 255 ? 255 : k);
  }
}
inline void resolve16_neon(const int32_t* a, uint16_t* out, int w) {
  int x = 0;
  int32x4_t carry = vdupq_n_s32(0);
  for (; x + 8 <= w; x += 8) {
    const int32x4_t v0 = vld1q_s32(a + x), v1 = vld1q_s32(a + x + 4);
    if (vmaxvq_u32(vreinterpretq_u32_s32(vorrq_s32(v0, v1))) == 0) {   // no deltas: the coverage of the running sum repeats
      vst1q_u16(out + x, vdupq_n_u16((uint16_t)vgetq_lane_u32(cov16_neon(carry), 0)));
      continue;
    }
    int32x4_t t0, t1;
    const int32x4_t p0 = prefix4(v0, t0), p1 = prefix4(v1, t1);
    const int32x4_t c1 = vaddq_s32(carry, t0);
    const int32x4_t s0 = vaddq_s32(p0, carry), s1 = vaddq_s32(p1, c1);
    carry = vaddq_s32(c1, t1);
    vst1q_u16(out + x, vcombine_u16(vmovn_u32(cov16_neon(s0)), vmovn_u32(cov16_neon(s1))));
  }
  int32_t sum = vgetq_lane_s32(carry, 0);
  for (; x < w; ++x) {
    sum += a[x];
    const int64_t v = sum < 0 ? -(int64_t)sum : (int64_t)sum;
    int64_t k = (v * 65535 + (1 << (kAreaShift - 1))) >> kAreaShift;
    out[x] = (uint16_t)(k > 65535 ? 65535 : k);
  }
}
#endif  // VFE_AREA_NEON

inline bool cpuHas(AreaIsa isa) {
  switch (isa) {
    case AreaIsa::Scalar: return true;
    case AreaIsa::Avx2:
#if VFE_AREA_X86
      return __builtin_cpu_supports("avx2");
#else
      return false;
#endif
    case AreaIsa::Avx512:
#if VFE_AREA_X86
      return __builtin_cpu_supports("avx2") && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
             __builtin_cpu_supports("avx512vl");
#else
      return false;
#endif
    case AreaIsa::Neon: return VFE_AREA_NEON != 0;
  }
  return false;
}
inline AreaIsa best() {
  static const AreaIsa b = cpuHas(AreaIsa::Avx512) ? AreaIsa::Avx512 : cpuHas(AreaIsa::Avx2) ? AreaIsa::Avx2
                          : cpuHas(AreaIsa::Neon) ? AreaIsa::Neon : AreaIsa::Scalar;
  return b;
}
}  // namespace area_simd_detail

inline const char* areaIsaName(AreaIsa isa) {
  switch (isa) {
    case AreaIsa::Scalar: return "scalar";
    case AreaIsa::Avx2: return "avx2";
    case AreaIsa::Avx512: return "avx512";
    case AreaIsa::Neon: return "neon";
  }
  return "?";
}
inline bool areaIsaAvailable(AreaIsa isa) { return area_simd_detail::cpuHas(isa); }
inline AreaIsa areaIsaActive() {
  const int f = area_simd_detail::forced().load(std::memory_order_relaxed);
  return f >= 0 ? (AreaIsa)f : area_simd_detail::best();
}
inline bool areaIsaForce(AreaIsa isa) {
  if (!area_simd_detail::cpuHas(isa)) return false;
  area_simd_detail::forced().store((int)isa, std::memory_order_relaxed);
  return true;
}
inline void areaIsaReset() { area_simd_detail::forced().store(-1, std::memory_order_relaxed); }

// The entry points areaRasterize / areaRasterize16 use.
inline void areaResolveRowAuto(const int32_t* accRow, uint8_t* out, int w) {
  if (w >= 16) {
    switch (areaIsaActive()) {
#if VFE_AREA_X86
      case AreaIsa::Avx512: area_simd_detail::resolve8_avx512(accRow, out, w); return;
      case AreaIsa::Avx2: area_simd_detail::resolve8_avx2(accRow, out, w); return;
#endif
#if VFE_AREA_NEON
      case AreaIsa::Neon: area_simd_detail::resolve8_neon(accRow, out, w); return;
#endif
      default: break;
    }
  }
  areaResolveRow(accRow, out, w);
}
inline void areaResolveRow16Auto(const int32_t* accRow, uint16_t* out, int w) {
  if (w >= 16) {
    switch (areaIsaActive()) {
#if VFE_AREA_X86
      case AreaIsa::Avx512: area_simd_detail::resolve16_avx512(accRow, out, w); return;
      case AreaIsa::Avx2: area_simd_detail::resolve16_avx2(accRow, out, w); return;
#endif
#if VFE_AREA_NEON
      case AreaIsa::Neon: area_simd_detail::resolve16_neon(accRow, out, w); return;
#endif
      default: break;
    }
  }
  areaResolveRow16(accRow, out, w);
}

}  // namespace vfe

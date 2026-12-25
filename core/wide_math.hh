// wide_math.hh — exact (a*b + add) / d and ((a << 16) + add) / d over 128-bit intermediates, WITHOUT the compiler
// extension __int128, which 32-bit ARM (armeabi-v7a) does not have. The result is the low 64 bits of the quotient,
// exactly what `Fixed(unsigned __int128 q)` produced. Where __int128 exists the native path is used; the portable
// one is always compiled so wide_math_test can prove both agree on a desktop.
#pragma once
#include <cstdint>

namespace vfe::wide {

struct U128 { uint64_t hi, lo; };

// a * b as 128 bits, via 32-bit limbs.
inline U128 mul64(uint64_t a, uint64_t b) {
  const uint64_t a0 = a & 0xFFFFFFFFu, a1 = a >> 32, b0 = b & 0xFFFFFFFFu, b1 = b >> 32;
  const uint64_t p00 = a0 * b0, p01 = a0 * b1, p10 = a1 * b0, p11 = a1 * b1;
  const uint64_t mid = (p00 >> 32) + (p01 & 0xFFFFFFFFu) + (p10 & 0xFFFFFFFFu);
  return { p11 + (p01 >> 32) + (p10 >> 32) + (mid >> 32), (mid << 32) | (p00 & 0xFFFFFFFFu) };
}
inline U128 add64(U128 x, uint64_t y) {
  const uint64_t lo = x.lo + y;
  return { x.hi + (lo < x.lo ? 1u : 0u), lo };
}
inline U128 shl16(uint64_t a) { return { a >> 48, a << 16 }; }

// Low 64 bits of x / d (d != 0): binary long division, rare path only.
inline uint64_t divLow64(U128 x, uint64_t d) {
  uint64_t rem = 0, q = 0;
  for (int i = 127; i >= 0; --i) {
    const uint64_t bit = i >= 64 ? (x.hi >> (i - 64)) & 1u : (x.lo >> i) & 1u;
    const uint64_t carry = rem >> 63;
    rem = (rem << 1) | bit;
    q <<= 1;
    if (carry || rem >= d) { rem -= d; q |= 1u; }
  }
  return q;
}

inline uint64_t mulAddDivPortable(uint64_t a, uint64_t b, uint64_t add, uint64_t d) {
  return divLow64(add64(mul64(a, b), add), d);
}
inline uint64_t shl16AddDivPortable(uint64_t a, uint64_t add, uint64_t d) {
  return divLow64(add64(shl16(a), add), d);
}

#if defined(__SIZEOF_INT128__)
inline uint64_t mulAddDivNative(uint64_t a, uint64_t b, uint64_t add, uint64_t d) {
  return uint64_t((((unsigned __int128)a * b) + add) / d);
}
inline uint64_t shl16AddDivNative(uint64_t a, uint64_t add, uint64_t d) {
  return uint64_t((((unsigned __int128)a << 16) + add) / d);
}
inline uint64_t mulAddDiv(uint64_t a, uint64_t b, uint64_t add, uint64_t d) { return mulAddDivNative(a, b, add, d); }
inline uint64_t shl16AddDiv(uint64_t a, uint64_t add, uint64_t d) { return shl16AddDivNative(a, add, d); }
#else
inline uint64_t mulAddDiv(uint64_t a, uint64_t b, uint64_t add, uint64_t d) { return mulAddDivPortable(a, b, add, d); }
inline uint64_t shl16AddDiv(uint64_t a, uint64_t add, uint64_t d) { return shl16AddDivPortable(a, add, d); }
#endif

}  // namespace vfe::wide

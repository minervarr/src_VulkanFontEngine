// exact_parity.slang -- integer formulas that give the CPU model's (core/exact_cov.hh, core/area_raster.hh) float results
// exactly, on a GPU whose own float division and square root are not correctly rounded and whose fma may not be fused.
// Measured on an Intel UHD (Mesa) and an NVIDIA RTX 3050: the hardware division differs from the CPU in 20-30 % of the
// operand pairs and its sqrt by one ulp in 17 %. Needs 64-bit integers (shaderInt64); a host without them gets the
// legacy kernels. The step count and the divisions are proved in test-vulkan-font-engine/lean/FontProofs.lean and checked
// against the CPU on both GPUs by test-vulkan-font-engine/tools/exact_proto/exact_parity_test.cc.
#pragma once

// float(e) / float(n), correctly rounded, for 1 <= e <= n <= 1024.
float divSmall(uint e, uint n) {
  const uint j = firstbithigh(n / e);              // floor(log2(n / e))
  const uint k = 24u + j;                          // e * 2^k / n lies in (2^23, 2^24]
  const uint64_t num = uint64_t(e) << k;
  const uint64_t q0 = num / uint64_t(n);
  const uint64_t rem = num - q0 * uint64_t(n);
  uint64_t q = q0;
  if (2 * rem > uint64_t(n) || (2 * rem == uint64_t(n) && (q0 & 1) == 1)) q += 1;
  return float(uint(q)) * asfloat((127u - k) << 23);   // an integer below 2^24 times a power of two: exact
}

// Does the correctly rounded float square root of x come out <= k?  Exactly when x <= k*k + k * 2^(floor(log2 k) - 23).
bool sqrtLE(float x, uint k) {
  const float kk = float(k * k);
  if (x <= kk) return true;
  if (x > 2.0 * kk) return false;
  const float dx = x - kk;                         // exact (Sterbenz)
  const uint f = firstbithigh(k);
  return dx <= float(k) * asfloat((127u + f - 23u) << 23);
}

// float division, correctly rounded to nearest even, by integer arithmetic. A GPU's own division is not correctly
// rounded (it differs from the CPU in about 20 % of random operand pairs on the two GPUs measured), which is the one
// place the accumulation stage can differ from the CPU model's float result. Zero, subnormal, infinite and NaN
// operands, and results below 2^-125 or above 2^127, take the hardware division. Exact on 6.9 million random normal
// pairs on both GPUs (test-vulkan-font-engine/tools/exact_proto/exact_parity_test.cc). Needs 64-bit integers.
float divRN(float a, float b) {
  const uint ua = asuint(a), ub = asuint(b);
  const uint ea = (ua >> 23) & 255u, eb = (ub >> 23) & 255u;
  if (ea == 0u || ea == 255u || eb == 0u || eb == 255u) return a / b;
  const uint sgn = (ua ^ ub) & 0x80000000u;
  const uint ma = (ua & 0x7FFFFFu) | 0x800000u, mb = (ub & 0x7FFFFFu) | 0x800000u;
  int e = int(ea) - int(eb) + 127;
  const uint64_t num = uint64_t(ma) << 25;
  const uint64_t Q = num / uint64_t(mb);
  const uint64_t R = num - Q * uint64_t(mb);
  uint drop = 2u;
  if (Q < (uint64_t(1) << 25)) { drop = 1u; e -= 1; }
  const uint64_t low = Q & ((uint64_t(1) << drop) - 1);
  const uint64_t hlf = uint64_t(1) << (drop - 1u);
  uint64_t mant = Q >> drop;
  if (low > hlf || (low == hlf && (R != 0 || (mant & 1) == 1))) mant += 1;
  if (mant == (uint64_t(1) << 24)) { mant = uint64_t(1) << 23; e += 1; }
  if (e <= 0 || e >= 255) return a / b;
  return asfloat(sgn | (uint(e) << 23) | (uint(mant) & 0x7FFFFFu));
}

// the step count of core/exact_cov.hh stepsFor, for the tolerance tol (a power of two) and the cap maxSteps (maxSteps^2 exact in float)
int stepsForParity(float d, int maxSteps, float tol) {
  if (d <= 0.0) return 1;
  const float x = d / tol;                        // exact: kTol is a power of two
  if (x > float(maxSteps * maxSteps)) return maxSteps;
  int kk = max(int(ceil(sqrt(x))) - 1, 1);         // the hardware sqrt is within one step of the answer
  while (!sqrtLE(x, uint(kk)) && kk < maxSteps) ++kk;
  return clamp(kk, 1, maxSteps);
}

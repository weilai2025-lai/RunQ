#ifndef RUNQ_WO_FIXED14_MATH_H
#define RUNQ_WO_FIXED14_MATH_H

#include <math.h>
#include <stdint.h>

/* Coefficients have 48 fractional bits; the high 16 storage bits are zero. */
#define WO14_FRACTION 32
#define WO14_COEFF_LIMIT (UINT64_C(1) << WO14_FRACTION)

static int wo14_encode_scale(double scale, uint64_t *code) {
  if (!isfinite(scale) || scale < 0.0 || scale >= 1.0) return 0;
  double rounded = floor(ldexp(scale, WO14_FRACTION) + 0.5);
  if (rounded >= (double)WO14_COEFF_LIMIT || (scale > 0.0 && rounded == 0.0)) return 0;
  *code = (uint64_t)rounded;
  return 1;
}

static int wo14_fits_signed(__int128 value, unsigned bits) {
  __int128 bound = ((__int128)1 << (bits - 1));
  return value >= -bound && value < bound;
}

static float wo14_to_float(__int128 value, unsigned fraction) {
  return ldexpf((float)value, -(int)fraction);
}

#endif

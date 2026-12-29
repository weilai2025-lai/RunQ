/* Grid conversion and signed/unsigned shifts. The signed right shift rounds the
 * magnitude and then restores the sign. Keep negative half ties away from zero. */

static float kv_fakeq_value(float value, float scale, int qmax) {
  if (scale <= 0.0f || qmax <= 0) {
    return value;
  }
  float q = roundf(value / scale);
  if (q > (float)qmax) {
    q = (float)qmax;
  } else if (q < (float)-qmax) {
    q = (float)-qmax;
  }
  return q * scale;
}

static float fixedq_value(float value, float step, float clamp_min,
                          float clamp_max) {
  if (step <= 0.0f) {
    return value;
  }
  float q = roundf(value / step) * step;
  if (q > clamp_max) {
    q = clamp_max;
  } else if (q < clamp_min) {
    q = clamp_min;
  }
  return q;
}

static int fixedq_fractional_bits(float step) {
  if (!(step > 0.0f)) {
    return -1;
  }
  int fractional_bits = (int)lroundf(-log2f(step));
  float expected = ldexpf(1.0f, -fractional_bits);
  if (fabsf(expected - step) > fmaxf(1.0e-12f, step * 1.0e-5f)) {
    return -1;
  }
  return fractional_bits;
}

static int64_t fixedq_code_from_float(float value, float step,
                                      float clamp_min, float clamp_max) {
  int64_t min_code = llround((double)clamp_min / (double)step);
  int64_t max_code = llround((double)clamp_max / (double)step);
  int64_t code = llround((double)value / (double)step);
  if (code < min_code) {
    return min_code;
  }
  if (code > max_code) {
    return max_code;
  }
  return code;
}

static float fixedq_float_from_code(int64_t code, int fractional_bits) {
  return (float)ldexp((double)code, -fractional_bits);
}

static __int128 round_shift_signed_away_from_zero(__int128 value,
                                                   int right_shift) {
  if (right_shift <= 0) {
    return value << (-right_shift);
  }
  __int128 magnitude = value < 0 ? -value : value;
  magnitude = (magnitude + (((__int128)1) << (right_shift - 1))) >>
              right_shift;
  return value < 0 ? -magnitude : magnitude;
}

static unsigned __int128
round_shift_unsigned_away_from_zero(unsigned __int128 value,
                                    int right_shift) {
  if (right_shift <= 0) {
    return value << (-right_shift);
  }
  return (value + (((unsigned __int128)1) << (right_shift - 1))) >>
         right_shift;
}


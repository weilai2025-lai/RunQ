#ifndef RUNQ_WO_STATIC_ENCODER_H
#define RUNQ_WO_STATIC_ENCODER_H

#include <stdint.h>
#include <stdlib.h>

/* The caller supplies the experiment-12 signed 24-bit code directly. */
static int64_t wo_static_requested(int32_t y_code, unsigned y_fraction,
                                   uint32_t reciprocal_code,
                                   unsigned reciprocal_fraction) {
  if (y_code < -8388608 || y_code > 8388607 || y_fraction > 23 ||
      reciprocal_fraction > 31 || !reciprocal_code) abort();
  unsigned shift = y_fraction + reciprocal_fraction;
  uint64_t magnitude = y_code < 0 ? (uint64_t)(-(int64_t)y_code) : (uint64_t)y_code;
  uint64_t product = magnitude * (uint64_t)reciprocal_code;
  uint64_t rounded = shift ? (product + (UINT64_C(1) << (shift - 1))) >> shift : product;
  return y_code < 0 ? -(int64_t)rounded : (int64_t)rounded;
}

static int8_t wo_static_clamp(int64_t requested) {
  return requested > 127 ? 127 : requested < -127 ? -127 : (int8_t)requested;
}

#endif

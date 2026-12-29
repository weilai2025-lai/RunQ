/* QKV and W1/W3 each take one quantized activation vector. With the fixed encoder
 * enabled the input comes from the integer RMSNorm capture; dynamic quantize is the
 * reference fallback. */

// ----------------------------------------------------------------------------
// Quantization functions

void dequantize(QuantizedTensor *qx, float *x, int n) {
  for (int i = 0; i < n; i++) {
    x[i] = qx->q[i] * qx->s[i / GS];
  }
}

void quantize(QuantizedTensor *qx, float *x, int n) {
  int num_groups = n / GS;
  float Q_MAX = 127.0f;

  for (int group = 0; group < num_groups; group++) {

    // find the max absolute value in the current group
    float wmax = 0.0;
    for (int i = 0; i < GS; i++) {
      float val = fabs(x[group * GS + i]);
      if (val > wmax) {
        wmax = val;
      }
    }

    // calculate and write the scaling factor
    float scale = wmax / Q_MAX;
    qx->s[group] = scale;

    // calculate and write the quantized values
    for (int i = 0; i < GS; i++) {
      float quant_value = x[group * GS + i] / scale; // scale
      int8_t quantized = (int8_t)round(quant_value); // round and clamp
      qx->q[group * GS + i] = quantized;
    }
  }
}

#include "fixed_input_encoder.h"

static int quantize_with_static_scale(QuantizedTensor *qx, float *x, int n,
                                      float scale) {
  int num_groups = n / GS;
  int sat_count = 0;

  for (int group = 0; group < num_groups; group++) {
    qx->s[group] = scale;
    for (int i = 0; i < GS; i++) {
      float quant_value = x[group * GS + i] / scale;
      int quantized = (int)roundf(quant_value);
      if (quantized > 127) {
        quantized = 127;
      } else if (quantized < -127) {
        quantized = -127;
      }
      if (quantized == 127 || quantized == -127) {
        sat_count++;
      }
      qx->q[group * GS + i] = (int8_t)quantized;
    }
  }
  return sat_count;
}

static int count_static_preclamp_overflow(float *x, int n, float scale) {
  int overflow_count = 0;
  for (int i = 0; i < n; i++) {
    int requested_code = (int)roundf(x[i] / scale);
    if (requested_code > 127 || requested_code < -127) {
      overflow_count++;
    }
  }
  return overflow_count;
}

static int qkv_quantize_static_input(QuantizedTensor *qx, float *x, int n,
                                     int layer) {
  if (encoder_enabled) return encoder_quantize(qx->q, qx->s, x, n, QKV_STATIC_INPUT.scale[layer], layer, 0);
  return quantize_with_static_scale(qx, x, n, QKV_STATIC_INPUT.scale[layer]);
}

static int ffn_quantize_static_input(QuantizedTensor *qx, float *x, int n,
                                     int layer) {
  if (encoder_enabled) return encoder_quantize(qx->q, qx->s, x, n, FFN_STATIC_INPUT.scale[layer], layer, 1);
  return quantize_with_static_scale(qx, x, n, FFN_STATIC_INPUT.scale[layer]);
}

static int wo_quantize_static_input(QuantizedTensor *qx, float *x, int n,
                                    int layer) {
  return quantize_with_static_scale(qx, x, n, WO_STATIC_INPUT.scale[layer]);
}

static TraceStats qkv_dequant_error_stats(QuantizedTensor *qx, float *x,
                                          int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    float reconstructed = ((float)qx->q[i]) * qx->s[i / GS];
    trace_stats_add(&st, fabsf(reconstructed - x[i]));
  }
  return st;
}

static TraceStats qkv_dequant_diff_stats(int8_t *ref_q, float *ref_s,
                                         QuantizedTensor *candidate, int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    float ref = ((float)ref_q[i]) * ref_s[i / GS];
    float cand = ((float)candidate->q[i]) * candidate->s[i / GS];
    trace_stats_add(&st, fabsf(cand - ref));
  }
  return st;
}


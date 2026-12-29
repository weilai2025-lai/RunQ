/* Capture the integer RMSNorm result before any display conversion. Multiply by the
 * site-specific reciprocal, round and clamp to the signed input code for the shared
 * projection group. */

#ifndef RUNQ_FIXED_INPUT_ENCODER_H
#define RUNQ_FIXED_INPUT_ENCODER_H

#include <inttypes.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int fractional, coefficient_fractional, coefficient_bits, product_bits;
  uint64_t reciprocal_code;
  float scale;
} EncoderCoefficient;

static int64_t encoder_requested(int32_t code, const EncoderCoefficient *c) {
  uint64_t magnitude = code < 0 ? (uint64_t)(-(int64_t)code) : (uint64_t)code;
  uint64_t product = magnitude * c->reciprocal_code;
  int shift = c->fractional + c->coefficient_fractional;
  uint64_t half = UINT64_C(1) << (shift - 1);
  uint64_t limit = UINT64_C(1) << (c->product_bits - 1);
  if (product >= limit || product + half >= limit) {
    fprintf(stderr, "Encoder product/rounding temporary exceeds declared width\n");
    exit(2);
  }
  int64_t rounded = (int64_t)((product + half) >> shift);
  return code < 0 ? -rounded : rounded;
}

static int encoder_clamp(int64_t value) {
  return value > 127 ? 127 : value < -127 ? -127 : (int)value;
}

static int64_t encoder_float_reference(int32_t code, const EncoderCoefficient *c) {
  float value = ldexpf((float)code, -c->fractional);
  volatile float quotient = value / c->scale;
  return (int64_t)roundf(quotient);
}

#ifndef ENCODER_ARITHMETIC_ONLY
typedef struct {
  uint64_t count, code_mismatch, requested_mismatch, outside, edge;
  uint64_t max_product, max_adjusted, histogram[255];
  int max_code_difference;
  double code_error_sum, reconstruction_delta_sum, reconstruction_delta_sumsq;
  double max_reconstruction_delta, value_error_sum, value_error_sumsq, max_value_error;
} EncoderStats;

static EncoderCoefficient encoder_coefficients[28][2];
static EncoderStats encoder_stats[28][2];
static int encoder_enabled, encoder_stats_enabled;
static int16_t encoder_input_codes[3072];
static int encoder_input_layer = -1, encoder_input_site = -1;
static int encoder_input_fractional = -1, encoder_input_count;

static void encoder_load(void) {
  const char *path = getenv("RUNQ_FIXED_ENCODER_TABLE");
  encoder_stats_enabled = getenv("RUNQ_FIXED_ENCODER_OUTPUT") != NULL;
  if (!path) return;
  FILE *file = fopen(path, "r");
  if (!file) { perror(path); exit(2); }
  char line[512];
  int seen[28][2] = {{0}}, rows = 0;
  if (!fgets(line, sizeof(line), file) || strcmp(line,
      "layer,site,input_fractional,coefficient_fractional,coefficient_bits,product_bits,reciprocal_code,scale\n")) {
    fprintf(stderr, "Invalid encoder table header\n"); exit(2);
  }
  while (fgets(line, sizeof(line), file)) {
    EncoderCoefficient c;
    int layer, site;
    double scale;
    if (sscanf(line, "%d,%d,%d,%d,%d,%d,%" SCNu64 ",%lf",
        &layer, &site, &c.fractional, &c.coefficient_fractional,
        &c.coefficient_bits, &c.product_bits, &c.reciprocal_code, &scale) != 8 ||
        layer < 0 || layer >= 28 || site < 0 || site > 1 || seen[layer][site] ||
        c.fractional < 0 || c.fractional > 15 ||
        c.coefficient_fractional < 1 || c.coefficient_fractional > 28 ||
        c.coefficient_bits < 1 || c.coefficient_bits > 40 ||
        c.product_bits != 16 + c.coefficient_bits || c.product_bits > 62 ||
        c.reciprocal_code == 0 || c.reciprocal_code >= (UINT64_C(1) << c.coefficient_bits) ||
        !isfinite(scale) || scale <= 0) {
      fprintf(stderr, "Invalid encoder table row\n"); exit(2);
    }
    c.scale = (float)scale;
    encoder_coefficients[layer][site] = c;
    seen[layer][site] = 1; rows++;
  }
  fclose(file);
  if (rows != 56) { fprintf(stderr, "Encoder table requires 56 positions\n"); exit(2); }
  encoder_enabled = 1;
}

static void encoder_capture(int64_t code, int index, int fractional,
                            const char *block, int layer, int size) {
  if (!encoder_enabled) return;
  int site = strncmp(block, "att", 3) != 0;
  if (size != 3072 || layer < 0 || layer >= 28 || index < 0 || index >= size ||
      code < -32768 || code > 32767 ||
      encoder_coefficients[layer][site].fractional != fractional) {
    fprintf(stderr, "Encoder input differs from signed16 RMSNorm contract\n"); exit(2);
  }
  if (index == 0) {
    encoder_input_layer = layer; encoder_input_site = site;
    encoder_input_fractional = fractional; encoder_input_count = 0;
  }
  encoder_input_codes[index] = (int16_t)code;
  encoder_input_count++;
}

static int encoder_quantize(int8_t *out, float *scales, const float *values,
                            int n, float scale, int layer, int site) {
  const EncoderCoefficient *c = &encoder_coefficients[layer][site];
  if (n != 3072 || encoder_input_count != n || encoder_input_layer != layer ||
      encoder_input_site != site || encoder_input_fractional != c->fractional ||
      memcmp(&scale, &c->scale, sizeof(float))) {
    fprintf(stderr, "Encoder code/scale context mismatch\n"); exit(2);
  }
  int edges = 0;
  for (int group = 0; group < n / 64; group++) scales[group] = scale;
  for (int i = 0; i < n; i++) {
    int32_t code = encoder_input_codes[i];
    int64_t requested = encoder_requested(code, c);
    int encoded = encoder_clamp(requested);
    out[i] = (int8_t)encoded;
    if (encoded == -127 || encoded == 127) edges++;
    if (!encoder_stats_enabled) continue;
    if (values[i] != ldexpf((float)code, -c->fractional)) {
      fprintf(stderr, "Captured RMSNorm code does not reconstruct actual input\n"); exit(2);
    }
    EncoderStats *s = &encoder_stats[layer][site];
    int64_t reference = encoder_float_reference(code, c);
    int reference_code = encoder_clamp(reference);
    int difference = abs(encoded - reference_code);
    uint64_t magnitude = code < 0 ? (uint64_t)(-(int64_t)code) : (uint64_t)code;
    uint64_t product = magnitude * c->reciprocal_code;
    uint64_t adjusted = product + (UINT64_C(1) << (c->fractional + c->coefficient_fractional - 1));
    if (product > s->max_product) s->max_product = product;
    if (adjusted > s->max_adjusted) s->max_adjusted = adjusted;
    s->count++; s->code_mismatch += difference != 0;
    s->requested_mismatch += requested != reference;
    s->outside += requested < -127 || requested > 127;
    s->edge += encoded == -127 || encoded == 127;
    s->histogram[encoded + 127]++;
    if (difference > s->max_code_difference) s->max_code_difference = difference;
    s->code_error_sum += difference;
    float rebuilt = (float)encoded * scale;
    float reference_rebuilt = (float)reference_code * scale;
    double delta = fabs((double)rebuilt - reference_rebuilt);
    double error = fabs((double)values[i] - rebuilt);
    s->reconstruction_delta_sum += delta;
    s->reconstruction_delta_sumsq += delta * delta;
    s->value_error_sum += error; s->value_error_sumsq += error * error;
    if (delta > s->max_reconstruction_delta) s->max_reconstruction_delta = delta;
    if (error > s->max_value_error) s->max_value_error = error;
  }
  return edges;
}

static void encoder_write(void) {
  const char *path = getenv("RUNQ_FIXED_ENCODER_OUTPUT");
  if (!path) return;
  FILE *file = fopen(path, "w");
  if (!file) { perror(path); exit(2); }
  fputs("{\"rows\":[", file);
  for (int layer = 0; layer < 28; layer++) for (int site = 0; site < 2; site++) {
    EncoderStats *s = &encoder_stats[layer][site];
    if (layer || site) fputc(',', file);
    fprintf(file, "{\"layer\":%d,\"site\":\"%s\",\"count\":%" PRIu64
      ",\"code_mismatch\":%" PRIu64 ",\"requested_mismatch\":%" PRIu64
      ",\"outside\":%" PRIu64 ",\"edge\":%" PRIu64
      ",\"max_product\":%" PRIu64 ",\"max_adjusted\":%" PRIu64
      ",\"max_code_difference\":%d,\"code_error_sum\":%.17g"
      ",\"reconstruction_delta_sum\":%.17g,\"reconstruction_delta_sumsq\":%.17g"
      ",\"max_reconstruction_delta\":%.17g,\"value_error_sum\":%.17g"
      ",\"value_error_sumsq\":%.17g,\"max_value_error\":%.17g,\"histogram\":[",
      layer, site ? "ffn" : "att", s->count, s->code_mismatch,
      s->requested_mismatch, s->outside, s->edge, s->max_product, s->max_adjusted,
      s->max_code_difference, s->code_error_sum, s->reconstruction_delta_sum,
      s->reconstruction_delta_sumsq, s->max_reconstruction_delta,
      s->value_error_sum, s->value_error_sumsq, s->max_value_error);
    for (int i = 0; i < 255; i++) fprintf(file, "%s%" PRIu64, i ? "," : "", s->histogram[i]);
    fputs("]}", file);
  }
  fputs("]}\n", file);
  if (fclose(file)) { perror(path); exit(2); }
}
#endif
#endif

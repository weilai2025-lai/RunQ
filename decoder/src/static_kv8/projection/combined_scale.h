/* Resolve the per-layer input scale and the weight scale for each group before
 * decoding. A CPU file or setup helper is not an RTL port: export the table and
 * address the correct layer, row and group. */

#ifndef RUNQ_COMBINED_SCALE_H
#define RUNQ_COMBINED_SCALE_H

#include <inttypes.h>
#include <limits.h>

typedef struct {
  uint64_t coefficients, code_hash, samples, outputs;
  uint32_t max_code;
  double min_coefficient, max_coefficient, max_relative_error;
  double error_sum, error_sumsq, max_error, max_reference;
  double coefficient_error_max, association_error_max, output_error_max;
  int32_t max_group_sum;
  int64_t max_product;
  float first_weight_scale, input_scale;
  uint32_t first_code;
} CombinedStats;
static CombinedStats combined_stats[28][5];
static uint32_t *combined_codes[28][5];
static int combined_g, combined_enabled, combined_profile;
static const char *combined_names[] = {"Wq", "Wk", "Wv", "W1", "W3"};

static float combined_value(int32_t sum, uint32_t code, int g) {
  int64_t product = (int64_t)sum * (int64_t)code;
  return ldexpf((float)product, -g);
}

static void combined_write(void) {
  const char *path = getenv("RUNQ_COMBINED_OUTPUT");
  if (!path || !combined_enabled) return;
  FILE *file = fopen(path, "w");
  if (!file) { perror(path); exit(2); }
  fprintf(file, "{\"fractional\":%d,\"rows\":[", combined_g);
  for (int layer = 0; layer < 28; layer++) for (int projection = 0; projection < 5; projection++) {
    CombinedStats *s = &combined_stats[layer][projection];
    fprintf(file, "%s{\"layer\":%d,\"projection\":\"%s\","
      "\"coefficients\":%" PRIu64 ",\"code_hash\":\"%016" PRIx64 "\","
      "\"max_code\":%u,\"min_coefficient\":%.17g,\"max_coefficient\":%.17g,"
      "\"max_relative_error\":%.17g,\"samples\":%" PRIu64 ",\"outputs\":%" PRIu64 ","
      "\"error_sum\":%.17g,\"error_sumsq\":%.17g,\"max_error\":%.17g,"
      "\"max_reference\":%.17g,\"coefficient_error_max\":%.17g,"
      "\"association_error_max\":%.17g,\"output_error_max\":%.17g,"
      "\"max_group_sum\":%d,\"max_product\":%" PRId64 ","
      "\"first_weight_scale\":%.17g,\"input_scale\":%.17g,\"first_code\":%u}",
      layer || projection ? "," : "", layer, combined_names[projection],
      s->coefficients, s->code_hash, s->max_code, s->min_coefficient,
      s->max_coefficient, s->max_relative_error, s->samples, s->outputs,
      s->error_sum, s->error_sumsq, s->max_error, s->max_reference,
      s->coefficient_error_max, s->association_error_max, s->output_error_max,
      s->max_group_sum, s->max_product, s->first_weight_scale,
      s->input_scale, s->first_code);
  }
  fputs("]}\n", file);
  if (fclose(file)) { perror(path); exit(2); }
}

static void combined_prepare(Transformer *t) {
  const char *g = getenv("RUNQ_COMBINED_FRACTIONAL");
  if (!g) return;
  combined_g = atoi(g);
  if (combined_g < 1 || combined_g > 32 || GS != 64 || t->config.n_layers != 28 ||
      !QKV_STATIC_INPUT.enabled || !FFN_STATIC_INPUT.enabled || !encoder_enabled) {
    fprintf(stderr, "Invalid combined-scale inherited configuration\n"); exit(2);
  }
  int dim = t->config.dim;
  int kv_dim = dim * t->config.n_kv_heads / t->config.n_heads;
  int outputs[] = {dim, kv_dim, kv_dim, t->config.hidden_dim, t->config.hidden_dim};
  QuantizedTensor *weights[] = {t->weights.wq, t->weights.wk, t->weights.wv, t->weights.w1, t->weights.w3};
  combined_profile = getenv("RUNQ_COMBINED_OUTPUT") != NULL;
  for (int layer = 0; layer < 28; layer++) for (int projection = 0; projection < 5; projection++) {
    CombinedStats *s = &combined_stats[layer][projection];
    s->input_scale = projection < 3 ? QKV_STATIC_INPUT.scale[layer] : FFN_STATIC_INPUT.scale[layer];
    size_t count = (size_t)dim * outputs[projection] / GS;
    combined_codes[layer][projection] = malloc(count * sizeof(uint32_t));
    if (!combined_codes[layer][projection]) { fprintf(stderr, "Coefficient allocation failed\n"); exit(2); }
    s->code_hash = UINT64_C(14695981039346656037);
    for (size_t index = 0; index < count; index++) {
      float weight_scale = weights[projection][layer].s[index];
      double coefficient = (double)weight_scale * (double)s->input_scale;
      double rounded = floor(ldexp(coefficient, combined_g) + 0.5);
      if (!isfinite(coefficient) || coefficient < 0 || rounded > UINT32_MAX ||
          rounded >= ldexp(1.0, combined_g)) {
        fprintf(stderr, "Coefficient does not fit unsigned U0.G\n"); exit(2);
      }
      uint32_t code = (uint32_t)rounded;
      combined_codes[layer][projection][index] = code;
      if (!index) { s->min_coefficient = coefficient; s->first_weight_scale = weight_scale; s->first_code = code; }
      if (coefficient < s->min_coefficient) s->min_coefficient = coefficient;
      if (coefficient > s->max_coefficient) s->max_coefficient = coefficient;
      if (code > s->max_code) s->max_code = code;
      double relative = coefficient ? fabs(ldexp((double)code, -combined_g) - coefficient) / coefficient : 0;
      if (relative > s->max_relative_error) s->max_relative_error = relative;
      for (int byte = 0; byte < 4; byte++) {
        s->code_hash ^= (code >> (8 * byte)) & 255;
        s->code_hash *= UINT64_C(1099511628211);
      }
    }
    s->coefficients = count;
  }
  combined_enabled = 1;
  atexit(combined_write);
  if (getenv("RUNQ_COMBINED_AUDIT_ONLY")) exit(0);
}

void matmul(float *, QuantizedTensor *, QuantizedTensor *, int, int);

static void combined_matmul(float *out, QuantizedTensor *x, QuantizedTensor *w,
                            int n, int d, int layer, int projection) {
  if (!combined_enabled) { matmul(out, x, w, n, d); return; }
  CombinedStats *s = &combined_stats[layer][projection];
  for (int group = 0; group < n / GS; group++) {
    if (x->s[group] != s->input_scale) { fprintf(stderr, "Input scale drift\n"); exit(2); }
  }
  for (int row = 0; row < d; row++) {
    int sample = combined_profile && (row == 0 || row == d / 2 || row == d - 1);
    float value = 0, reference_output = 0;
    for (int j = 0; j <= n - GS; j += GS) {
      int32_t sum = 0;
      int offset = row * n + j;
      for (int k = 0; k < GS; k++) sum += (int32_t)x->q[j+k] * (int32_t)w->q[offset+k];
      uint32_t code = combined_codes[layer][projection][offset / GS];
      float scaled = combined_value(sum, code, combined_g);
      value += scaled;
      if (sample) {
        /* Preserve the two sequential FP32 multiplications of experiment 05. */
        float intermediate = (float)sum * w->s[offset / GS];
        float reference = intermediate * x->s[j / GS];
        double exact = (double)sum * (double)w->s[offset / GS] * (double)x->s[j / GS];
        double quantized = ldexp((double)((int64_t)sum * code), -combined_g);
        double error = fabs((double)scaled - reference);
        double coefficient_error = fabs(quantized - exact);
        double association_error = fabs(exact - reference);
        s->samples++; s->error_sum += error; s->error_sumsq += error * error;
        if (error > s->max_error) s->max_error = error;
        if (fabs(reference) > s->max_reference) s->max_reference = fabs(reference);
        if (coefficient_error > s->coefficient_error_max) s->coefficient_error_max = coefficient_error;
        if (association_error > s->association_error_max) s->association_error_max = association_error;
        int32_t absolute = sum < 0 ? -sum : sum;
        int64_t product = (int64_t)absolute * code;
        if (absolute > s->max_group_sum) s->max_group_sum = absolute;
        if (product > s->max_product) s->max_product = product;
        reference_output += reference;
      }
    }
    out[row] = value;
    if (sample) {
      s->outputs++;
      double error = fabs((double)value - reference_output);
      if (error > s->output_error_max) s->output_error_max = error;
    }
  }
}
#endif

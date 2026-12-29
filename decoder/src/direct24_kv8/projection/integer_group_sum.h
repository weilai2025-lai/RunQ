/* Use the already encoded activation vector and Q8 weight rows. Scale each 64-term
 * sum once before adding it to the row. Projection IDs 0/1/2 select Q/K/V; 3/4 select
 * W1/W3. */

#ifndef RUNQ_INTEGER_GROUP_SUM_H
#define RUNQ_INTEGER_GROUP_SUM_H

#include "../diagnostics/combined_scale_full_rows.h"
#include "../ffn/ffn_output18.h"

typedef struct {
  uint64_t calls, groups, outputs;
  int32_t max_group_sum;
  int64_t max_product, max_prefix, min_total, max_total;
  int32_t example_sums[48];
  uint32_t example_codes[48];
  int64_t example_products[48], example_total;
  float example_reference, example_output;
  FullErrorDistribution output;
} IntegerGroupStats;

static IntegerGroupStats integer_group_stats[28][5];
static int integer_group_profile;

static float integer_group_value(int64_t total) {
  return ldexpf((float)total, -32);
}

static void integer_group_write(void) {
  const char *path = getenv("RUNQ_INTEGER_GROUP_OUTPUT");
  if (!path) return;
  FILE *file = fopen(path, "w");
  if (!file) { perror(path); exit(2); }
  fputs("{\"rows\":[", file);
  for (int l = 0; l < 28; l++) for (int p = 0; p < 5; p++) {
    IntegerGroupStats *s = &integer_group_stats[l][p];
    CombinedStats *c = &combined_stats[l][p];
    fprintf(file, "%s{\"layer\":%d,\"projection\":\"%s\","
      "\"tokens\":%" PRIu64 ",\"groups\":%" PRIu64 ",\"outputs\":%" PRIu64 ","
      "\"max_group_sum\":%d,\"max_product\":%" PRId64 ",\"max_prefix\":%" PRId64 ","
      "\"min_total\":%" PRId64 ",\"max_total\":%" PRId64 ","
      "\"coefficients\":%" PRIu64 ",\"code_hash\":\"%016" PRIx64 "\",\"max_code\":%u,"
      "\"input_scale\":%.17g,\"output_error_distribution\":",
      l || p ? "," : "", l, combined_names[p], s->calls, s->groups, s->outputs,
      s->max_group_sum, s->max_product, s->max_prefix, s->min_total, s->max_total,
      c->coefficients, c->code_hash, c->max_code, c->input_scale);
    full_error_write(file, &s->output);
    fprintf(file, ",\"example\":{\"token\":0,\"row\":0,\"total\":%" PRId64
      ",\"reference\":%.17g,\"output\":%.17g,\"groups\":[",
      s->example_total, s->example_reference, s->example_output);
    for (int g = 0; g < 48; g++)
      fprintf(file, "%s{\"group\":%d,\"group_sum\":%d,\"coefficient_code\":%u,\"product\":%" PRId64 "}",
        g ? "," : "", g, s->example_sums[g], s->example_codes[g], s->example_products[g]);
    fputs("]}}", file);
  }
  fputs("]}\n", file);
  if (fclose(file)) { perror(path); exit(2); }
}

static void integer_group_prepare(Transformer *t) {
  if (!combined_enabled || combined_g != 32 || t->config.dim != 3072 || GS != 64) {
    fprintf(stderr, "Integer group accumulation requires the frozen U0.32 configuration\n"); exit(2);
  }
  integer_group_profile = getenv("RUNQ_INTEGER_GROUP_OUTPUT") != NULL;
  for (int l = 0; l < 28; l++) for (int p = 0; p < 5; p++) {
    /* The same bound covers the final sum and every partial sum. */
    uint64_t bound = UINT64_C(64) * 127 * 128 * 48 * combined_stats[l][p].max_code;
    if (bound > INT64_MAX) { fprintf(stderr, "Integer accumulation bound exceeds int64\n"); exit(2); }
  }
  atexit(integer_group_write);
}

static void integer_group_matmul(float *out, QuantizedTensor *x, QuantizedTensor *w,
                                 int n, int d, int layer, int projection) {
  double accel_started=accel_profile_start();
  if (n != 3072) { fprintf(stderr, "Unexpected integer accumulation shape\n"); exit(2); }
  CombinedStats *c = &combined_stats[layer][projection];
  IntegerGroupStats *s = &integer_group_stats[layer][projection];
  for (int g = 0; g < n / GS; g++)
    if (x->s[g] != c->input_scale) { fprintf(stderr, "Input scale drift\n"); exit(2); }
  const uint32_t *coefficients[]={combined_codes[layer][projection]};
  const int64_t *dots = accel_compute(x->q,8,w->q,n,d,coefficients,1,64,NULL,0,NULL,NULL);
  uint64_t token = s->calls++;
  for (int row = 0; row < d; row++) {
    int64_t total = 0;
    float reference = 0;
    if(!integer_group_profile && !(projection>=3 && token==2 && row==0)) {
      total=accel_totals64[row];
    } else
    for (int j = 0; j < n; j += GS) {
      int32_t sum = 0;
      int offset = row * n + j;
      /* Select one group coefficient, multiply once and add in group order. Preserve the
       * full product until the row boundary. */
      sum = (int32_t)dots[(size_t)row * (n / 64) + j / 64];
      uint32_t code = combined_codes[layer][projection][offset / GS];
      int64_t product = (int64_t)sum * (int64_t)code;
      total += product;
      if (projection >= 3 && token == 2 && row == 0) {
        F18Stats *e = &f18_stats[layer][projection-3];
        e->sums[j/GS] = sum; e->coefficients[j/GS] = code;
        if (!j) for (int i=0;i<2;i++) { e->inputs[i]=x->q[i]; e->weights[i]=w->q[i]; }
      }
      if (integer_group_profile) {
        reference += combined_value(sum, code, 32);
        int32_t absolute_sum = sum < 0 ? -sum : sum;
        int64_t absolute_product = product < 0 ? -product : product;
        int64_t absolute_prefix = total < 0 ? -total : total;
        s->groups++;
        if (absolute_sum > s->max_group_sum) s->max_group_sum = absolute_sum;
        if (absolute_product > s->max_product) s->max_product = absolute_product;
        if (absolute_prefix > s->max_prefix) s->max_prefix = absolute_prefix;
        if (!token && !row) {
          int g = j / GS;
          s->example_sums[g] = sum; s->example_codes[g] = code; s->example_products[g] = product;
        }
      }
    }
    out[row] = projection >= 3 ? f18_output(total, layer, projection-3, token, row) : qk_output(total, layer, projection, row);
    if (integer_group_profile) {
      if (!s->outputs || total < s->min_total) s->min_total = total;
      if (!s->outputs || total > s->max_total) s->max_total = total;
      s->outputs++;
      full_error_observe(&s->output, fabs((double)out[row] - reference), token, row, -1, out[row], reference);
      if (!token && !row) {
        s->example_total = total; s->example_reference = reference; s->example_output = out[row];
      }
    }
  }
  accel_profile_end(1,accel_started);
}
#endif

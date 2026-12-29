/* Narrow the W1 and W3 row sums onto their own layer grids. The gate uses both code
 * arrays and both fractions; do not infer formats from the float mirror. */

#ifndef RUNQ_FFN_OUTPUT18_H
#define RUNQ_FFN_OUTPUT18_H
#include "silu19.h"

/* Experiment 18 changes only the W1/W3 output boundary after the U0.32 sum. */
typedef struct {
  uint64_t n, clips[3];
  int64_t low, high, example_total, example_code;
  double error_sum[3], error_max[3], exact_error_max[3];
  int32_t sums[48];
  uint32_t coefficients[48];
  int8_t inputs[2], weights[2];
} F18Stats;
static F18Stats f18_stats[28][2];
static int f18_fraction[28][2][3], f18_mode = -1, f18_ready, f18_has_table;
static const int f18_bits[3] = {16, 24, 32};
static FILE *f18_sample;

static int64_t f18_round(int64_t value, int shift) {
  if (!shift) return value;
  uint64_t magnitude = value < 0 ? (uint64_t)(-(value + 1)) + 1 : (uint64_t)value;
  uint64_t result = (magnitude + (UINT64_C(1) << (shift - 1))) >> shift;
  return value < 0 ? -(int64_t)result : (int64_t)result;
}

static void f18_finish(void) {
  if (f18_sample && fclose(f18_sample)) { perror("F18 sample"); exit(2); }
  const char *path = getenv("RUNQ_F18_OUTPUT");
  if (!path) return;
  FILE *f = fopen(path, "w");
  if (!f) { perror(path); exit(2); }
  fputs("{\"rows\":[", f);
  for (int l = 0; l < 28; l++) for (int p = 0; p < 2; p++) {
    F18Stats *s = &f18_stats[l][p];
    fprintf(f, "%s{\"layer\":%d,\"projection\":\"W%d\",\"n\":%" PRIu64
      ",\"low\":\"%" PRId64 "\",\"high\":\"%" PRId64 "\",\"candidates\":[",
      l || p ? "," : "", l, p ? 3 : 1, s->n, s->low, s->high);
    for (int b = 0; b < 3; b++) fprintf(f,
      "%s{\"bits\":%d,\"f\":%d,\"clips\":%" PRIu64 ",\"error_sum\":%.17g,\"error_max\":%.17g,\"exact_error_max\":%.17g}",
      b ? "," : "", f18_bits[b], f18_fraction[l][p][b], s->clips[b], s->error_sum[b], s->error_max[b], s->exact_error_max[b]);
    fprintf(f, "],\"example\":{\"pos\":2,\"row\":0,\"total\":\"%" PRId64
      "\",\"code\":\"%" PRId64 "\",\"input_codes\":[%d,%d],\"weight_codes\":[%d,%d],\"groups\":[",
      s->example_total, s->example_code, s->inputs[0], s->inputs[1], s->weights[0], s->weights[1]);
    for (int g = 0; g < 48; g++) fprintf(f, "%s[%d,%u]", g ? "," : "", s->sums[g], s->coefficients[g]);
    fputs("]}}", f);
  }
  fputs("]}\n", f);
  if (fclose(f)) { perror(path); exit(2); }
}

static void f18_prepare(void) {
  if (f18_ready) return;
  f18_ready = 1;
  const char *mode = getenv("RUNQ_F18_MODE"), *table = getenv("RUNQ_F18_FORMAT");
  f18_mode = mode ? atoi(mode) : -1;
  if (f18_mode < -1 || f18_mode > 2) { fprintf(stderr, "Invalid F18 mode\n"); exit(2); }
  if (table) {
    f18_has_table = 1;
    FILE *f = fopen(table, "r");
    if (!f) { perror(table); exit(2); }
    for (int l = 0; l < 28; l++) for (int p = 0; p < 2; p++) {
      int ll, pp, *v = f18_fraction[l][p];
      if (fscanf(f, "%d %d %d %d %d", &ll, &pp, v, v+1, v+2) != 5 || ll != l || pp != p) exit(2);
      for (int b = 0; b < 3; b++) if (v[b] < 0 || v[b] > 32 || v[b] >= f18_bits[b]) exit(2);
    }
    fclose(f);
  } else if (f18_mode != -1) { fprintf(stderr, "F18 format required\n"); exit(2); }
  const char *sample = getenv("RUNQ_F18_SAMPLE");
  if (sample && !(f18_sample = fopen(sample, "wb"))) { perror(sample); exit(2); }
  atexit(f18_finish);
}

static float f18_output(int64_t total, int layer, int projection, uint64_t pos, int row) {
  f18_prepare();
  F18Stats *s = &f18_stats[layer][projection];
  if (!s->n || total < s->low) s->low = total;
  if (!s->n || total > s->high) s->high = total;
  s->n++;
  float reference = ldexpf((float)total, -32), output = reference;
  if (f18_has_table) for (int b = 0; b < 3; b++) {
    int f = f18_fraction[layer][projection][b];
    int64_t code = f18_round(total, 32-f);
    int64_t lo = -(INT64_C(1) << (f18_bits[b]-1)), hi = -lo-1;
    if (code < lo || code > hi) s->clips[b]++;
    int64_t stored = code < lo ? lo : code > hi ? hi : code;
    float restored = ldexpf((float)stored, -f);
    if (!accel_compact()) {
      double exact = ldexp((double)stored, -f);
      double error = fabs((double)restored-reference);
      s->error_sum[b] += error;
      if (error > s->error_max[b]) s->error_max[b] = error;
      error = fabs(exact-ldexp((double)total, -32));
      if (error > s->exact_error_max[b]) s->exact_error_max[b] = error;
    }
    if (b == f18_mode) {
      output = restored;
      s19_inputs[projection][row] = (int32_t)stored;
      if (pos == 2 && row == 0) s->example_code = stored;
    }
  }
  if (pos == 2 && row == 0) s->example_total = total;
  /* Deterministic 64-element sample, never a full hidden-state dump. */
  if (f18_sample && row % 128 == 0 && fwrite(&output, sizeof output, 1, f18_sample) != 1) exit(2);
  return output;
}
#endif

/* Narrow Q and K after their group reductions. Their fractions can differ. Preserve
 * both codes until the paired rotary step; V bypasses rotation. */

#ifndef RUNQ_QK_FIXED_OUTPUT_H
#define RUNQ_QK_FIXED_OUTPUT_H

#include "../diagnostics/combined_scale_full_rows.h"

typedef struct {
  uint64_t count, clipped;
  int64_t minimum, maximum, example_s, example_code;
  float example_reference, example_output;
  double quant_max;
  FullErrorDistribution error;
} QKOutputStats;

static QKOutputStats qk_stats[28][2];
static int16_t qk_codes[2][3072];
static int qk_bits, qk_fraction[28][2];
static const char *qk_profile;

/* Round the magnitude, then restore its sign: ties are away from zero. */
static int64_t qk_round(int64_t s, int shift) {
  if (!shift) return s;
  uint64_t magnitude = s < 0 ? (uint64_t)(-(s + 1)) + 1 : (uint64_t)s;
  uint64_t code = (magnitude + (UINT64_C(1) << (shift - 1))) >> shift;
  return s < 0 ? -(int64_t)code : (int64_t)code;
}

static void qk_write(void) {
  FILE *file = fopen(qk_profile, "w");
  if (!file) { perror(qk_profile); exit(2); }
  fprintf(file, "{\"bits\":%d,\"rows\":[", qk_bits);
  for (int l = 0; l < 28; l++) for (int p = 0; p < 2; p++) {
    QKOutputStats *s = &qk_stats[l][p];
    fprintf(file, "%s{\"layer\":%d,\"projection\":\"%s\",\"fractional\":%d,"
      "\"count\":%" PRIu64 ",\"clipped\":%" PRIu64 ",\"min_s\":%" PRId64 ","
      "\"max_s\":%" PRId64 ",\"quant_max\":%.17g,"
      "\"example\":{\"s\":%" PRId64 ",\"code\":%" PRId64 ","
      "\"reference\":%.17g,\"output\":%.17g},\"error\":",
      l || p ? "," : "", l, p ? "Wk" : "Wq", qk_fraction[l][p],
      s->count, s->clipped, s->minimum, s->maximum, s->quant_max,
      s->example_s, s->example_code, s->example_reference, s->example_output);
    full_error_write(file, &s->error);
    fputc('}', file);
  }
  fputs("]}\n", file);
  fclose(file);
}

static void qk_prepare(void) {
  const char *bits = getenv("RUNQ_QK_BITS"), *path = getenv("RUNQ_QK_TABLE");
  qk_bits = bits ? atoi(bits) : 0;
  if (qk_bits != 0 && qk_bits != 16 && qk_bits != 24 && qk_bits != 32) exit(2);
  if (qk_bits) {
    FILE *file = path ? fopen(path, "r") : NULL;
    if (!file) { fprintf(stderr, "Missing frozen Q/K table\n"); exit(2); }
    for (int l = 0; l < 28; l++) for (int p = 0; p < 2; p++) {
      int a, b, f;
      if (fscanf(file, "%d,%d,%d\n", &a, &b, &f) != 3 || a != l || b != p ||
          f < 0 || f > 32 || f > qk_bits - 1) exit(2);
      qk_fraction[l][p] = f;
    }
    if (fgetc(file) != EOF) exit(2);
    fclose(file);
  }
  qk_profile = getenv("RUNQ_QK_OUTPUT");
  if (qk_profile && *qk_profile) atexit(qk_write);
}

static float qk_output(int64_t total, int layer, int projection, int row) {
  if(projection==2){kv24_raw[1][row]=total;kv24_fraction[1]=32;}
  float reference = ldexpf((float)total, -32);
  if (projection > 1) return reference;
  int64_t code = total;
  float output = reference;
  int clipped = 0;
  double quant_error = 0;
  if (qk_bits) {
    int f = qk_fraction[layer][projection];
    code = qk_round(total, 32 - f);
    int64_t lower = -(INT64_C(1) << (qk_bits - 1));
    int64_t upper = (INT64_C(1) << (qk_bits - 1)) - 1;
    if (code < lower) { code = lower; clipped = 1; }
    if (code > upper) { code = upper; clipped = 1; }
    output = ldexpf((float)code, -f);
    quant_error = fabs(ldexp((double)code, -f) - ldexp((double)total, -32));
  }
  if (qk_profile && *qk_profile) {
    QKOutputStats *s = &qk_stats[layer][projection];
    if (!s->count) {
      s->minimum = s->maximum = total;
      s->example_s = total; s->example_code = code;
      s->example_reference = reference; s->example_output = output;
    }
    if (total < s->minimum) s->minimum = total;
    if (total > s->maximum) s->maximum = total;
    if (quant_error > s->quant_max) s->quant_max = quant_error;
    int rows = projection ? 1024 : 3072;
    full_error_observe(&s->error, fabs((double)output - reference),
      s->count / rows, row, -1, output, reference);
    s->count++; s->clipped += clipped;
  }
  if (qk_bits == 16) qk_codes[projection][row] = (int16_t)code;
  return output;
}
#endif

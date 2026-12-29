/* Optional exploratory K/V range probe. This file neither recalibrates the selected
 * configuration nor updates its cache tables. */

#ifndef RUNQ_KV_RECALIBRATION_PROBE_H
#define RUNQ_KV_RECALIBRATION_PROBE_H
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

typedef struct {
  uint64_t count, outside;
  float scale;
  double min, max, max_abs, max_error, error_sum, error_sumsq;
} KVRecalibrationStat;
static KVRecalibrationStat kv_recalibration_stats[28][2];

static void kv_recalibration_add(int layer, int tensor, float value, float scale) {
  KVRecalibrationStat *s = &kv_recalibration_stats[layer][tensor];
  if (!isfinite(value)) { fprintf(stderr, "Nonfinite KV input\n"); exit(2); }
  if (!s->count || value < s->min) s->min = value;
  if (!s->count || value > s->max) s->max = value;
  s->count++;
  s->scale = scale;
  if (fabs(value) > s->max_abs) s->max_abs = fabs(value);
  if (scale > 0) {
    float code = roundf(value / scale);
    if (!isfinite(code)) { fprintf(stderr, "Nonfinite KV code\n"); exit(2); }
    if (code < -127 || code > 127) s->outside++;
    if (code < -127) code = -127;
    if (code > 127) code = 127;
    double error = fabs((double)(code * scale) - value);
    if (error > s->max_error) s->max_error = error;
    s->error_sum += error;
    s->error_sumsq += error * error;
  }
}

static void kv_recalibration_write(void) {
  const char *path = getenv("RUNQ_KV_RECALIBRATION_OUTPUT");
  if (!path) return;
  FILE *f = fopen(path, "w");
  if (!f) { perror(path); exit(2); }
  fprintf(f, "{\"sites\":[");
  for (int l = 0; l < 28; l++) for (int t = 0; t < 2; t++) {
    KVRecalibrationStat *s = &kv_recalibration_stats[l][t];
    fprintf(f, "%s{\"layer\":%d,\"tensor\":\"%s\",\"count\":%llu,"
      "\"outside\":%llu,\"scale\":%.17g,\"min\":%.17g,\"max\":%.17g,"
      "\"max_abs\":%.17g,\"max_error\":%.17g,\"error_sum\":%.17g,\"error_sumsq\":%.17g}",
      l || t ? "," : "", l, t ? "V" : "K", (unsigned long long)s->count,
      (unsigned long long)s->outside, s->scale, s->min, s->max, s->max_abs,
      s->max_error, s->error_sum, s->error_sumsq);
  }
  fprintf(f, "]}\n");
  if (fclose(f)) { perror(path); exit(2); }
}
#endif

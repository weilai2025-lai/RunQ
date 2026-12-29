/* Optional trace for comparing the normalization sequence. Do not connect diagnostic
 * errors to a following projection. */

#ifndef RUNQ_RMSNORM_SEQUENCE_PROBE_H
#define RUNQ_RMSNORM_SEQUENCE_PROBE_H
#include <string.h>

typedef struct {
  uint64_t count, outside, arithmetic_outside;
  double min, max, max_abs, stored_min, stored_max, max_error, error_sum, error_sumsq;
} RmsSequenceStat;
static RmsSequenceStat rprobe_stats[28][2][8];
static const char *rprobe_stages[] = {"input", "square", "sum_squares", "mean_square", "inv_rms", "weight", "normalized", "output"};
static int rprobe_layer, rprobe_site, rprobe_size, rprobe_position;
static float rprobe_samples[8][8];
static FILE *rprobe_sample_file;

static void rprobe_check(int stage, long double raw, long double step,
                         long double min, long double max) {
  if (step <= 0) return;
  long double code = roundl(raw / step);
  if (!isfinite(code)) { fprintf(stderr, "Nonfinite RMSNorm code\n"); exit(2); }
  if (code < roundl(min / step) || code > roundl(max / step))
    rprobe_stats[rprobe_layer][rprobe_site][stage].arithmetic_outside++;
}

static void rprobe_add(int stage, int index, long double raw, float stored,
                       long double step, long double min, long double max) {
  RmsSequenceStat *s = &rprobe_stats[rprobe_layer][rprobe_site][stage];
  if (!isfinite(raw) || !isfinite(stored)) { fprintf(stderr, "Nonfinite RMSNorm value\n"); exit(2); }
  if (!s->count || raw < s->min) s->min = raw;
  if (!s->count || raw > s->max) s->max = raw;
  if (!s->count || stored < s->stored_min) s->stored_min = stored;
  if (!s->count || stored > s->stored_max) s->stored_max = stored;
  if (fabsl(raw) > s->max_abs) s->max_abs = fabsl(raw);
  if (step > 0) {
    long double code = roundl(raw / step);
    if (code < roundl(min / step) || code > roundl(max / step)) s->outside++;
  }
  double error = fabs((double)stored - (double)raw);
  if (error > s->max_error) s->max_error = error;
  s->error_sum += error;
  s->error_sumsq += error * error;
  s->count++;
  for (int lane = 0; lane < 8; lane++)
    if (index < 0 || index == lane * (rprobe_size - 1) / 7)
      rprobe_samples[stage][lane] = stored;
}

static float rprobe_fixed(int stage, int index, float raw, float step, float min, float max) {
  float value = fixedq_value(raw, step, min, max);
  rprobe_add(stage, index, raw, value, step, min, max);
  return value;
}

static void rprobe_finish(void) {
  const char *path = getenv("RUNQ_RMS_SAMPLE_OUTPUT");
  if (!path) return;
  if (!rprobe_sample_file) rprobe_sample_file = fopen(path, "wb");
  if (!rprobe_sample_file) { perror(path); exit(2); }
  int32_t header[4] = {rprobe_position, rprobe_layer, rprobe_site, rprobe_size};
  if (fwrite(header, sizeof(header), 1, rprobe_sample_file) != 1 ||
      fwrite(rprobe_samples, sizeof(rprobe_samples), 1, rprobe_sample_file) != 1) {
    perror(path); exit(2);
  }
}

static void rprobe_write(void) {
  if (rprobe_sample_file && fclose(rprobe_sample_file)) { perror("RMSNorm samples"); exit(2); }
  const char *path = getenv("RUNQ_RMS_SEQUENCE_OUTPUT");
  if (!path) return;
  FILE *f = fopen(path, "w");
  if (!f) { perror(path); exit(2); }
  fprintf(f, "{\"stages\":[");
  for (int l = 0; l < 28; l++) for (int t = 0; t < 2; t++) for (int k = 0; k < 8; k++) {
    RmsSequenceStat *s = &rprobe_stats[l][t][k];
    fprintf(f, "%s{\"layer\":%d,\"site\":\"%s\",\"stage\":\"%s\",\"count\":%llu,"
      "\"outside\":%llu,\"arithmetic_outside\":%llu,\"min\":%.17g,\"max\":%.17g,"
      "\"max_abs\":%.17g,\"stored_min\":%.17g,\"stored_max\":%.17g,"
      "\"max_error\":%.17g,\"error_sum\":%.17g,\"error_sumsq\":%.17g}",
      l || t || k ? "," : "", l, t ? "ffn" : "att", rprobe_stages[k],
      (unsigned long long)s->count, (unsigned long long)s->outside,
      (unsigned long long)s->arithmetic_outside, s->min, s->max, s->max_abs,
      s->stored_min, s->stored_max, s->max_error, s->error_sum, s->error_sumsq);
  }
  fprintf(f, "]}\n");
  if (fclose(f)) { perror(path); exit(2); }
}
#endif

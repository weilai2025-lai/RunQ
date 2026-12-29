/* Optional historical projection trace. This probe describes a comparison and is not
 * a mandatory datapath stage. */

#ifndef BLOCK2_SEQUENCE_PROBE_H
#define BLOCK2_SEQUENCE_PROBE_H

typedef struct {
  uint64_t count, outside, edge, histogram[255];
  double min, max, max_abs, max_dynamic_scale, error_sum, error_sumsq, max_error;
} BProbe;
static BProbe bprobe_rows[28][2];

static void bprobe_add(int layer, int site, const float *x, const int8_t *codes,
                       const float *scales, int n, int is_static, float scale) {
  if (!getenv("RUNQ_BLOCK2_SEQUENCE_OUTPUT")) return;
  BProbe *p = &bprobe_rows[layer][site];
  for (int group = 0; group < n / 64; group++)
    if (scales[group] > p->max_dynamic_scale)
      p->max_dynamic_scale = scales[group];
  for (int i = 0; i < n; i++) {
    double value = x[i], absolute = fabs(value);
    if (!p->count || value < p->min) p->min = value;
    if (!p->count || value > p->max) p->max = value;
    if (absolute > p->max_abs) p->max_abs = absolute;
    if (is_static) {
      double requested = roundf(x[i] / scale);
      if (requested < -127 || requested > 127) p->outside++;
    }
    if (codes[i] == -128) {
      fprintf(stderr, "Unexpected code -128 in symmetric input quantizer\n");
      exit(2);
    }
    p->histogram[(int)codes[i] + 127]++;
    if (codes[i] == 127 || codes[i] == -127) p->edge++;
    float reconstructed = codes[i] * scales[i / 64];
    double error = fabs(value - (double)reconstructed);
    p->error_sum += error;
    p->error_sumsq += error * error;
    if (error > p->max_error) p->max_error = error;
    p->count++;
  }
}

static void bprobe_write(void) {
  const char *path = getenv("RUNQ_BLOCK2_SEQUENCE_OUTPUT");
  if (!path) return;
  FILE *f = fopen(path, "w");
  if (!f) { perror(path); exit(2); }
  fputs("{\"rows\":[", f);
  for (int layer = 0; layer < 28; layer++) for (int site = 0; site < 2; site++) {
    BProbe *p = &bprobe_rows[layer][site];
    if (layer || site) fputc(',', f);
    fprintf(f, "{\"layer\":%d,\"site\":\"%s\",\"count\":%llu,"
        "\"outside\":%llu,\"edge\":%llu,\"min\":%.17g,\"max\":%.17g,"
        "\"max_abs\":%.17g,\"max_dynamic_scale\":%.17g,\"error_sum\":%.17g,"
        "\"error_sumsq\":%.17g,\"max_error\":%.17g,\"histogram\":[",
        layer, site ? "ffn" : "att", (unsigned long long)p->count,
        (unsigned long long)p->outside, (unsigned long long)p->edge,
        p->min, p->max, p->max_abs, p->max_dynamic_scale, p->error_sum,
        p->error_sumsq, p->max_error);
    for (int i = 0; i < 255; i++)
      fprintf(f, "%s%llu", i ? "," : "", (unsigned long long)p->histogram[i]);
    fputs("]}", f);
  }
  fputs("]}\n", f);
  if (fclose(f)) { perror(path); exit(2); }
}
#endif

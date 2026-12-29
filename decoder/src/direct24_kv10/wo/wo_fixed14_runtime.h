/* Select the correct field of each coefficient pair. Accumulate scaled group sums in
 * the wide carrier, retaining the fraction for residual alignment. The reference sum
 * is a diagnostic only. Keep the signed 24-bit weighted-V code and its fraction.
 * Bypass the int8 encoder; select c.direct (U0.24) for the int8 weight groups. */

#ifndef RUNQ_WO_FIXED14_RUNTIME_H
#define RUNQ_WO_FIXED14_RUNTIME_H

#include "wo_fixed14_math.h"
#include <stdlib.h>
#include <string.h>

enum { WO14_LAYERS = 28, WO14_DIM = 3072, WO14_GROUPS = 48 };
typedef struct { uint64_t direct, int8; } Wo14Coefficient;
typedef struct { uint64_t count, overflow; double error_sum, error_max; } Wo14Stats;
static Wo14Coefficient *wo14_coefficients;
static Wo14Stats wo14_stats[WO14_LAYERS];
static int wo14_mode;
static const char *wo14_output;

static void wo14_write_stats(void) {
  FILE *f = fopen(wo14_output, "w"); if (!f) abort();
  fputs("{\"rows\":[", f);
  for (int l = 0; l < WO14_LAYERS; l++) {
    Wo14Stats *s = &wo14_stats[l];
    fprintf(f, "%s{\"layer\":%d,\"count\":%llu,\"overflow\":%llu,\"error_sum\":%.17g,\"error_max\":%.17g}",
      l ? "," : "", l, (unsigned long long)s->count,
      (unsigned long long)s->overflow, s->error_sum, s->error_max);
  }
  fputs("]}\n", f); if (fclose(f)) abort();
}

/* This export is a separate offline invocation, not a per-token operation. */
static void wo14_export(Transformer *t, const char *path) {
  if (!wo13_enabled || t->config.n_layers != WO14_LAYERS || t->config.dim != WO14_DIM) abort();
  FILE *f = fopen(path, "wb"); if (!f) abort();
  const char magic[8] = {'W','O','1','4','U','4','8',1};
  if (fwrite(magic, 1, sizeof(magic), f) != sizeof(magic)) abort();
  for (int l = 0; l < WO14_LAYERS; l++) {
    QuantizedTensor *w = t->weights.wo + l;
    for (int i = 0; i < WO14_DIM * WO14_GROUPS; i++) {
      Wo14Coefficient c;
      double scale = (double)w->s[i];
      if (!wo14_encode_scale(scale, &c.direct) ||
          !wo14_encode_scale(scale * (double)wo13_formats[l].scale, &c.int8)) {
        fprintf(stderr, "Wo scale outside U0.24: layer=%d group=%d\n", l, i); abort();
      }
      if (fwrite(&c, sizeof(c), 1, f) != 1) abort();
    }
  }
  if (fclose(f)) abort();
}

static void wo14_prepare(Transformer *t) {
  const char *export_path = getenv("RUNQ_WO14_EXPORT");
  if (export_path) { wo14_export(t, export_path); exit(0); }
  const char *mode = getenv("RUNQ_WO14_MODE"); if (!mode) return;
  if (!strcmp(mode, "static")) wo14_mode = 1;
  else if (!strcmp(mode, "direct24")) wo14_mode = 2;
  else abort();
  if (wo14_mode == 1 && !wo13_enabled) abort();
  const char *path = getenv("RUNQ_WO14_TABLE"); if (!path) abort();
  FILE *f = fopen(path, "rb"); if (!f) abort();
  char magic[8]; const char expected[8] = {'W','O','1','4','U','4','8',1};
  /* The file signature is historical. Each record has two 64-bit slots. Only the field
   * selected for this edition contributes to the sum. */
  if (fread(magic, 1, 8, f) != 8 || memcmp(magic, expected, 8)) abort();
  size_t count = (size_t)WO14_LAYERS * WO14_DIM * WO14_GROUPS;
  wo14_coefficients = malloc(count * sizeof(*wo14_coefficients)); if (!wo14_coefficients) abort();
  if (fread(wo14_coefficients, sizeof(*wo14_coefficients), count, f) != count || fgetc(f) != EOF) abort();
  if (fclose(f)) abort();
  wo14_output = getenv("RUNQ_WO14_OUTPUT"); if (wo14_output) atexit(wo14_write_stats);
}

static void wo14_matmul(float *out, QuantizedTensor *x, QuantizedTensor *w, int layer) {
  double accel_started=accel_profile_start();
  const unsigned input_fraction = wo14_mode == 2 ? wv_formats[layer].fraction : 0;
  const unsigned group_bits = wo14_mode == 2 ? 38 : 22;
  const unsigned total_bits = wo14_mode == 2 ? 68 : 52;
  if (wo14_mode == 2) for (int k=0;k<WO14_DIM;k++)
    if (wo13_codes[k] < -8388608 || wo13_codes[k] > 8388607) abort();
  const int64_t *dots = wo14_mode == 2
    ? accel_dots(wo13_codes,32,w->q,WO14_DIM,WO14_DIM)
    : accel_dots(x->q,8,w->q,WO14_DIM,WO14_DIM);
  Wo14Stats *stats = &wo14_stats[layer];
  for (int i = 0; i < WO14_DIM; i++) {
    __int128 total = 0;
    float reference = 0.0f;
    for (int g = 0; g < WO14_GROUPS; g++) {
      int64_t sum = 0; int j = g * 64;
      sum = dots[(size_t)i * WO14_GROUPS + g];
      /* Use row-major order within the layer. Do not multiply each of the 64 products by a
       * scale separately. */
      Wo14Coefficient c = wo14_coefficients[((size_t)layer * WO14_DIM + i) * WO14_GROUPS + g];
      uint64_t coefficient = wo14_mode == 2 ? c.direct : c.int8;
      if (coefficient >= WO14_COEFF_LIMIT || !wo14_fits_signed(sum, group_bits)) { stats->overflow++; abort(); }
      total += (__int128)sum * (__int128)coefficient;
      if (!wo14_fits_signed(total, total_bits)) { stats->overflow++; abort(); }
      /* The reference path does not update the integer accumulator. */
      if (wo14_output) {
        float weight_scale = w->s[i * WO14_GROUPS + g];
        if (wo14_mode == 2) reference += ldexpf((float)sum, -(int)input_fraction) * weight_scale;
        else reference += ((float)sum) * weight_scale * x->s[g];
      }
    }
    res15_t[i]=total; res15_ft=WO14_FRACTION + input_fraction; out[i]=res15_b?0.0f:wo14_to_float(total,res15_ft);
    if (!isfinite(out[i])) { stats->overflow++; abort(); }
    if (wo14_output) {
      double error = fabs((double)out[i] - (double)reference);
      stats->count++; stats->error_sum += error;
      if (error > stats->error_max) stats->error_max = error;
    }
  }
  accel_profile_end(3,accel_started);
}
#endif

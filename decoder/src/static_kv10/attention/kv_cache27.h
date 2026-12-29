/* The writer uses a separate scale per layer and plane (K=0, V=1). Round the product
 * with the reciprocal and saturate symmetrically. Only kv27_selected feeds the cache;
 * the other widths in the probe are observations. This edition uses KV10: signed
 * codes from -511 to 511 in int16_t host containers. */

#ifndef RUNQ_KV_CACHE27_H
#define RUNQ_KV_CACHE27_H
#include <assert.h>
#include <stdint.h>
#include <inttypes.h>
#include <stdlib.h>
#include <stdio.h>
#include <math.h>
#include <limits.h>

typedef __int128 KV27Wide;
static int64_t kv27_round(int64_t raw, uint64_t c, int shift) {
  assert(shift >= 0 && shift <= 120 && c < (UINT64_C(1) << 24));
  KV27Wide p = (KV27Wide)raw * c, a = p < 0 ? -p : p;
  if (shift) a = (a + ((KV27Wide)1 << (shift - 1))) >> shift;
  assert(a <= INT64_MAX);
  return p < 0 ? -(int64_t)a : (int64_t)a;
}
static int16_t kv27_clamp(int64_t q, int limit) {
  return (int16_t)(q > limit ? limit : q < -limit ? -limit : q);
}

#ifndef KV27_KERNEL_ONLY
typedef struct { uint64_t c; int f; float scale; } KV27Format;
typedef struct {
  uint64_t n, clips[4], source_outside[4], ideal_different[4], hash;
  double error_sum[4], error_max[4], minimum, maximum;
  int raw_f, present, pos, index;
  int64_t raw, requested[4];
  int code[4];
} KV27Stats;
/* Preserve the producer interface; the actual cache consumer now uses int16_t. */
static int64_t kv24_raw[2][1024];
static int kv24_fraction[2], kv24_mode = 1;
static int16_t kv24_codes[2][1024];
static int kv27_bits, kv27_selected, kv27_ready;
static const int kv27_widths[4] = {8, 10, 12, 16};
static KV27Format kv27_formats[28][2][4];
static KV27Stats kv27_stats[28][2];
static const char *kv27_output;

static void kv27_flush(void) {
  if (!kv27_output) return;
  FILE *f = fopen(kv27_output, "w"); if (!f) exit(2);
  fprintf(f, "{\"bits\":%d,\"rows\":[", kv27_bits);
  for (int l = 0; l < 28; l++) for (int p = 0; p < 2; p++) {
    KV27Stats *s = &kv27_stats[l][p];
    fprintf(f, "%s{\"layer\":%d,\"signal\":\"%s\",\"n\":%"PRIu64",\"raw_f\":%d,\"minimum\":%.17g,\"maximum\":%.17g,\"hash\":\"%016"PRIx64"\",\"candidates\":[", l || p ? "," : "", l, p ? "V" : "K", s->n, s->raw_f, s->minimum, s->maximum, s->hash);
    for (int b = 0; b < 4; b++) {
      KV27Format *fmt = &kv27_formats[l][p][b];
      fprintf(f, "%s{\"bits\":%d,\"scale\":%.17g,\"c\":%"PRIu64",\"f\":%d,\"clips\":%"PRIu64",\"source_outside\":%"PRIu64",\"ideal_different\":%"PRIu64",\"error_sum\":%.17g,\"error_max\":%.17g,\"requested\":%"PRId64",\"code\":%d}", b ? "," : "", kv27_widths[b], (double)fmt->scale, fmt->c, fmt->f, s->clips[b], s->source_outside[b], s->ideal_different[b], s->error_sum[b], s->error_max[b], s->requested[b], s->code[b]);
    }
    fprintf(f, "],\"example\":{\"present\":%d,\"pos\":%d,\"index\":%d,\"raw\":%"PRId64"}}", s->present, s->pos, s->index, s->raw);
  }
  fputs("]}\n", f); if (fclose(f)) exit(2);
}
static void kv27_prepare(void) {
  if (kv27_ready) return;
  kv27_ready = 1;
  const char *b = getenv("RUNQ_KV27_BITS"); kv27_bits = b ? atoi(b) : 8;
  kv27_selected = -1;
  for (int k = 0; k < 4; k++) if (kv27_widths[k] == kv27_bits) kv27_selected = k;
  assert(kv27_selected >= 0);
  const char *path = getenv("RUNQ_KV27_TABLE"); FILE *f = path ? fopen(path, "r") : NULL;
  if (!f) { fprintf(stderr, "Missing KV27 formats\n"); exit(2); }
  for (int l = 0; l < 28; l++) for (int p = 0; p < 2; p++) for (int k = 0; k < 4; k++) {
    int a, t, w, frac; uint64_t c; float scale;
    assert(fscanf(f, "%d,%d,%d,%d,%"SCNu64",%f\n", &a, &t, &w, &frac, &c, &scale) == 6);
    assert(a == l && t == p && w == kv27_widths[k] && frac >= 0 && frac <= 63 && c < (UINT64_C(1) << 24) && scale > 0);
    kv27_formats[l][p][k] = (KV27Format){c, frac, scale};
  }
  assert(fgetc(f) == EOF); fclose(f);
  kv27_output = getenv("RUNQ_KV27_OUTPUT"); atexit(kv27_flush);
}
static float kv24_write(int l, int pos, int i, int p, float old_value, float scale, int qmax) {
  (void)old_value;
  kv27_prepare();
  KV27Format *fmt = &kv27_formats[l][p][kv27_selected];
  assert(scale == fmt->scale && qmax == (1 << (kv27_bits - 1)) - 1);
  /* Keep the raw input fraction and the reciprocal fraction until this single rounding
   * point. */
  int64_t raw = kv24_raw[p][i]; int f = kv24_fraction[p];
  int64_t requested = kv27_round(raw, fmt->c, f + fmt->f);
  int16_t code = kv27_clamp(requested, qmax); kv24_codes[p][i] = code;
  /* The selected store is complete. The sweep below only collects comparison
   * statistics. */
  if (kv27_output) {
    KV27Stats *s = &kv27_stats[l][p]; double value = ldexp((double)raw, -f);
    if (!s->n || value < s->minimum) s->minimum = value;
    if (!s->n || value > s->maximum) s->maximum = value;
    s->n++; s->raw_f = f;
    s->hash = (s->hash ^ (uint16_t)code) * UINT64_C(1099511628211);
    int example = !s->present || (pos == 2 && i == 0);
    for (int k = 0; k < 4; k++) {
      KV27Format *g = &kv27_formats[l][p][k]; int limit = (1 << (kv27_widths[k] - 1)) - 1;
      int64_t q = kv27_round(raw, g->c, f + g->f); int16_t v = kv27_clamp(q, limit);
      double error = fabs(v * (double)g->scale - value);
      s->clips[k] += q < -limit || q > limit;
      s->source_outside[k] += fabs(value) > limit * (double)g->scale;
      s->ideal_different[k] += v != kv27_clamp(llround(value / g->scale), limit);
      s->error_sum[k] += error; if (error > s->error_max[k]) s->error_max[k] = error;
      if (example) { s->requested[k] = q; s->code[k] = v; }
    }
    if (example) { s->present = 1; s->pos = pos; s->index = i; s->raw = raw; }
  }
  return (float)code * scale;
}
#endif
#endif

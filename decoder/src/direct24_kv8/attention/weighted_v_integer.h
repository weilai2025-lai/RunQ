/* Read cached V at the same positions used for K. The per-layer V factor converts the
 * probability-code products to a signed 24-bit result. This grid is the input to Wo. */

#ifndef RUNQ_WEIGHTED_V_INTEGER_H
#define RUNQ_WEIGHTED_V_INTEGER_H
#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

typedef __int128 WVWide;
static int64_t wv_round(WVWide x, int shift) {
  if (shift < 0 || shift > 120) abort();
  WVWide a = x < 0 ? -x : x;
  if (shift) a = (a + ((WVWide)1 << (shift - 1))) >> shift;
  return (int64_t)(x < 0 ? -a : a);
}
static int64_t wv_reduce(const uint32_t *w, const int16_t *v, int n, int stride) {
  int64_t d = 0;
  for (int t = 0; t < n; t++) d += (int64_t)w[t] * v[t * stride];
  return d;
}

#ifndef WEIGHTED_V_KERNEL_ONLY
typedef struct { int fraction, scale_fraction; uint32_t factor; float scale; } WVFormat;
typedef struct {
  uint64_t count, outside, cache_checks, cache_mismatches, bins[32];
  int64_t product_max, prefix_max, code_min, code_max;
  double minimum, maximum, error_sum, error_max;
  int max_pos, max_head, max_index;
  float max_ref, max_out;
  WVWide scaled_max;
} WVStats;
typedef struct {
  int present; uint32_t w[3]; int16_t v[3]; float vr[3], wr[3], products[3], sums[3];
  int64_t dot, code; WVWide scaled; float output;
} WVExample;
static int wv_bits, wv_seq_len;
static const char *wv_output;
static int16_t *wv_cache;
static WVFormat wv_formats[28];
static WVStats wv_stats[28];
static WVExample wv_examples[28];

static void wv_print_wide(FILE *f, WVWide x) {
  char b[64]; int n = 0; if (x < 0) { fputc('-', f); x = -x; }
  do { b[n++] = '0' + x % 10; x /= 10; } while (x);
  while (n) fputc(b[--n], f);
}
static void wv_store(int l, int pos, int i, float value, float scale, int qmax, float reconstructed) {
  if (!wv_bits && !wv_output) return;
  float q = kv24_mode ? kv24_codes[1][i] : roundf(value / scale);
  if (q > qmax) q = qmax;
  if (q < -qmax) q = -qmax;
  wv_cache[((size_t)l * wv_seq_len + pos) * 1024 + i] = (int16_t)q;
  wv_formats[l].scale = scale;
  if (wv_output) {
    wv_stats[l].cache_checks++;
    if ((float)(int16_t)q * scale != reconstructed) wv_stats[l].cache_mismatches++;
  }
}
#include "weighted_v_tile.h"
static void wv_apply(float *out, const float *att, const float *cache, int l, int head, int pos) {
  double accel_started=accel_profile_start();
  WVStats *s = &wv_stats[l]; WVFormat *f = &wv_formats[l];
  const int16_t *v = wv_cache + ((size_t)l * wv_seq_len) * 1024 + (head / 3) * 128;
  const uint32_t *weights = weighted_v_weight_codes[head];
  for (int i = 0; i < 128; i++) {
    int64_t dot = 0; float reference = 0;
    int example = wv_output && pos == 2 && head == 0 && i == 0 && !wv_examples[l].present;
    WVExample *e = &wv_examples[l];
    if (wv_work[head].ready) {
      WVWork *work = &wv_work[head];
      dot = work->dot[i]; reference = work->reference[i];
      if (wv_output) {
        if (work->product_max[i] > s->product_max) s->product_max = work->product_max[i];
        if (work->prefix_max[i] > s->prefix_max) s->prefix_max = work->prefix_max[i];
        s->outside += work->outside[i];
        if (example) {
          float prefix = 0;
          for (int t = 0; t < 3; t++) {
            float product = att[t] * cache[t * 1024 + i]; prefix += product;
            e->w[t] = weights[t]; e->v[t] = v[t * 1024 + i]; e->wr[t] = att[t];
            e->vr[t] = cache[t * 1024 + i]; e->products[t] = product; e->sums[t] = prefix;
          }
        }
      }
    } else {
    for (int t = 0; t <= pos; t++) {
      int64_t product = (int64_t)weights[t] * v[t * 1024 + i];
      dot += product;
      if (wv_output) {
        float p = att[t] * cache[t * 1024 + i];
        reference += p;
        if (llabs(product) > s->product_max) s->product_max = llabs(product);
        if (llabs(dot) > s->prefix_max) s->prefix_max = llabs(dot);
        if (product < -((int64_t)1 << (31 + kv27_bits)) || product >= ((int64_t)1 << (31 + kv27_bits)) ||
            dot < -((int64_t)1 << (43 + kv27_bits)) || dot >= ((int64_t)1 << (43 + kv27_bits))) s->outside++;
        if (example) { e->w[t] = weights[t]; e->v[t] = v[t * 1024 + i]; e->wr[t] = att[t];
          e->vr[t] = cache[t * 1024 + i]; e->products[t] = p; e->sums[t] = reference; }
      }
    }
    }
    WVWide scaled = (WVWide)dot * f->factor;
    int64_t code = wv_bits ? wv_round(scaled, 30 + f->scale_fraction - f->fraction) : 0;
    if (wv_bits) {
      int64_t low = -((int64_t)1 << (wv_bits - 1)), high = -low - 1;
      if (code < low || code > high) { s->outside++; code = code < low ? low : high; }
      wo13_codes[head*128+i]=(int32_t)code;
      out[i] = ldexpf((float)code, -f->fraction);
    }
    if (!wv_output) continue;
    float candidate = wv_bits ? out[i] : reference;
    if (!s->count || reference < s->minimum) s->minimum = reference;
    if (!s->count || reference > s->maximum) s->maximum = reference;
    if (!s->count || code < s->code_min) s->code_min = code;
    if (!s->count || code > s->code_max) s->code_max = code;
    WVWide magnitude = scaled < 0 ? -scaled : scaled;
    if (magnitude > s->scaled_max) s->scaled_max = magnitude;
    if (magnitude >= ((WVWide)1 << (75 + kv27_bits))) s->outside++;
    double error = fabs((double)candidate - reference);
    int bin = error == 0 ? 0 : (int)floor(log2(error)) + 31;
    if (bin < 1 && error) bin = 1; if (bin > 31) bin = 31;
    s->bins[bin]++; s->count++; s->error_sum += error;
    if (error > s->error_max) { s->error_max = error; s->max_pos = pos; s->max_head = head;
      s->max_index = i; s->max_ref = reference; s->max_out = candidate; }
    if (example) { e->present = 1; e->dot = dot; e->scaled = scaled; e->code = code; e->output = candidate; }
  }
  wv_work[head].ready = 0;
  accel_profile_end(5,accel_started);
}
static void wv_write(void) {
  FILE *f = fopen(wv_output, "w"); if (!f) exit(2);
  fprintf(f, "{\"bits\":%d,\"rows\":[", wv_bits);
  for (int l = 0; l < 28; l++) {
    WVStats *s = &wv_stats[l]; WVFormat *fmt = &wv_formats[l];
    fprintf(f, "%s{\"layer\":%d,\"count\":%" PRIu64 ",\"outside\":%" PRIu64 ",\"cache_checks\":%" PRIu64 ",\"cache_mismatches\":%" PRIu64 ",\"scale\":%.17g,\"minimum\":%.17g,\"maximum\":%.17g,\"error_sum\":%.17g,\"error_max\":%.17g,\"product_max\":%" PRId64 ",\"prefix_max\":%" PRId64 ",\"code_min\":%" PRId64 ",\"code_max\":%" PRId64 ",\"scaled_max\":\"",
      l ? "," : "", l, s->count, s->outside, s->cache_checks, s->cache_mismatches,
      (double)fmt->scale, s->minimum, s->maximum, s->error_sum, s->error_max,
      s->product_max, s->prefix_max, s->code_min, s->code_max);
    wv_print_wide(f, s->scaled_max);
    fprintf(f, "\",\"maximum_location\":{\"pos\":%d,\"head\":%d,\"index\":%d,\"reference\":%.17g,\"candidate\":%.17g},\"bins\":[", s->max_pos, s->max_head, s->max_index, (double)s->max_ref, (double)s->max_out);
    for (int b = 0; b < 32; b++) fprintf(f, "%s%" PRIu64, b ? "," : "", s->bins[b]);
    fputs("]}", f);
  }
  fputs("],\"examples\":[", f);
  for (int l = 0; l < 28; l++) {
    WVExample *e = &wv_examples[l];
    fprintf(f, "%s{\"layer\":%d,\"present\":%d,\"dot\":%" PRId64 ",\"code\":%" PRId64 ",\"output\":%.17g,\"scaled\":\"", l ? "," : "", l, e->present, e->dot, e->code, (double)e->output);
    wv_print_wide(f, e->scaled); fputs("\",\"terms\":[", f);
    for (int t = 0; t < 3; t++) fprintf(f, "%s{\"pos\":%d,\"weight_code\":%" PRIu32 ",\"v_code\":%d,\"weight_fp32\":%.17g,\"v_fp32\":%.17g,\"product_fp32\":%.17g,\"prefix_fp32\":%.17g}",
        t ? "," : "", t, e->w[t], e->v[t], (double)e->wr[t], (double)e->vr[t], (double)e->products[t], (double)e->sums[t]);
    fputs("]}", f);
  }
  fputs("]}\n", f); fclose(f);
}
static void wv_prepare(int seq_len) {
  const char *b = getenv("RUNQ_WEIGHTED_V_BITS"); wv_bits = b ? atoi(b) : 0;
  wv_output = getenv("RUNQ_WEIGHTED_V_OUTPUT");
  if (!wv_bits && !wv_output) return;
  if (seq_len > 8192 || (wv_bits && wv_bits != 16 && wv_bits != 24 && wv_bits != 32) || !softmax_integer_enabled) exit(2);
  wv_seq_len = seq_len; wv_cache = calloc((size_t)28 * seq_len * 1024, sizeof(int16_t));
  if (!wv_cache) exit(2);
  if (wv_bits) {
    const char *path = getenv("RUNQ_WEIGHTED_V_TABLE"); FILE *f = path ? fopen(path, "r") : NULL;
    if (!f) exit(2); char line[256]; if (!fgets(line, sizeof(line), f)) exit(2);
    for (int l = 0; l < 28; l++) { int layer; WVFormat *fmt = &wv_formats[l];
      if (!fgets(line, sizeof(line), f) || sscanf(line, "%d,%d,%d,%" SCNu32 ",%f", &layer, &fmt->fraction, &fmt->scale_fraction, &fmt->factor, &fmt->scale) != 5 || layer != l || fmt->fraction < 0 || fmt->fraction >= wv_bits || fmt->scale_fraction < 0 || fmt->scale_fraction > 60 || !fmt->factor || 30 + fmt->scale_fraction - fmt->fraction < 0) exit(2);
    }
    fclose(f);
  }
  if (wv_output) atexit(wv_write);
}
#endif
#endif

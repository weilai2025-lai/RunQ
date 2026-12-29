/* Join adjacent Q and K lanes with the position-indexed sine and cosine codes. The
 * rotated Q is consumed now, rotated K is appended to the cache, and V never enters
 * the rotation. */

#ifndef RUNQ_ROPE_INTEGER_H
#define RUNQ_ROPE_INTEGER_H

#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROPE_POSITIONS 8192
#define ROPE_PAIRS 64
#define ROPE_VALUES (ROPE_POSITIONS * ROPE_PAIRS * 2)

typedef struct { int64_t ac, bs, as, bc, even, odd; } RopeProducts;

/* Q/K are signed16; coefficients are bounded by 2^(bits-2), including +1. */
static RopeProducts rope_products(int16_t a, int16_t b, int32_t c, int32_t s, int bits) {
  RopeProducts r;
  if (bits == 16) {
    int32_t ac = (int32_t)a * c, bs = (int32_t)b * s;
    int32_t as = (int32_t)a * s, bc = (int32_t)b * c;
    int32_t even = ac - bs, odd = as + bc;
    r = (RopeProducts){ac, bs, as, bc, even, odd};
  } else {
    r.ac = (int64_t)a * c; r.bs = (int64_t)b * s;
    r.as = (int64_t)a * s; r.bc = (int64_t)b * c;
    r.even = r.ac - r.bs; r.odd = r.as + r.bc;
  }
  return r;
}

#ifndef ROPE_KERNEL_ONLY
typedef struct {
  uint64_t count, outside, positions;
  int64_t min_code, max_code, max_product;
  int example_pos, example_index;
  int16_t a, b;
  int32_t c, s;
  float ref_c, ref_s, reference[2], output[2];
  RopeProducts example;
  FullErrorDistribution error;
} RopeStats;

static int rope_bits;
static int32_t rope_lut[ROPE_VALUES];
static float rope_reference[ROPE_VALUES];
static RopeStats rope_stats[28][2];
static const char *rope_profile;

static uint32_t rope_read_word(FILE *file, int bytes) {
  uint32_t v = 0;
  for (int i = 0; i < bytes; i++) {
    int byte = fgetc(file);
    if (byte == EOF) { fprintf(stderr, "Truncated RoPE LUT\n"); exit(2); }
    v |= (uint32_t)byte << (i * 8);
  }
  return v;
}

static void rope_write(void) {
  FILE *file = fopen(rope_profile, "w");
  if (!file) { perror(rope_profile); exit(2); }
  fprintf(file, "{\"coefficient_bits\":%d,\"rows\":[", rope_bits);
  for (int l = 0; l < 28; l++) for (int p = 0; p < 2; p++) {
    RopeStats *r = &rope_stats[l][p];
    RopeProducts *e = &r->example;
    fprintf(file, "%s{\"layer\":%d,\"projection\":\"%s\",\"fractional\":%d,"
      "\"count\":%" PRIu64 ",\"outside\":%" PRIu64 ",\"max_position\":%" PRIu64 ","
      "\"min_code\":%" PRId64 ",\"max_code\":%" PRId64 ",\"max_product\":%" PRId64 ","
      "\"example\":{\"pos\":%d,\"index\":%d,\"a\":%d,\"b\":%d,\"c\":%d,\"s\":%d,"
      "\"ref_c\":%.17g,\"ref_s\":%.17g,\"ac\":%" PRId64 ",\"bs\":%" PRId64 ","
      "\"as\":%" PRId64 ",\"bc\":%" PRId64 ",\"even\":%" PRId64 ",\"odd\":%" PRId64 ","
      "\"reference\":[%.17g,%.17g],\"output\":[%.17g,%.17g]},\"error\":",
      l || p ? "," : "", l, p ? "Wk" : "Wq", qk_fraction[l][p], r->count, r->outside,
      r->positions, r->min_code, r->max_code, r->max_product,
      r->example_pos, r->example_index, r->a, r->b, r->c, r->s, r->ref_c, r->ref_s,
      e->ac, e->bs, e->as, e->bc, e->even, e->odd,
      r->reference[0], r->reference[1], r->output[0], r->output[1]);
    full_error_write(file, &r->error);
    fputc('}', file);
  }
  fputs("]}\n", file);
  if (fclose(file)) exit(2);
}

static void rope_prepare(void) {
  const char *setting = getenv("RUNQ_ROPE_BITS");
  rope_bits = setting ? atoi(setting) : 0;
  if (!rope_bits) return;
  if ((rope_bits != 16 && rope_bits != 24 && rope_bits != 32) || qk_bits != 16) exit(2);
  const char *path = getenv("RUNQ_ROPE_LUT");
  FILE *file = path ? fopen(path, "rb") : NULL;
  if (!file) { fprintf(stderr, "Missing frozen RoPE LUT\n"); exit(2); }
  int64_t limit = INT64_C(1) << (rope_bits - 2);
  for (int i = 0; i < ROPE_VALUES; i++) {
    uint32_t raw = rope_read_word(file, rope_bits / 8);
    int64_t value = raw;
    if (raw & (UINT32_C(1) << (rope_bits - 1))) value -= INT64_C(1) << rope_bits;
    if (value < -limit || value > limit) { fprintf(stderr, "Invalid RoPE coefficient\n"); exit(2); }
    rope_lut[i] = (int32_t)value;
  }
  if (fgetc(file) != EOF) exit(2);
  fclose(file);
  rope_profile = getenv("RUNQ_ROPE_OUTPUT");
  if (rope_profile && *rope_profile) {
    path = getenv("RUNQ_ROPE_REFERENCE");
    file = path ? fopen(path, "rb") : NULL;
    if (!file) exit(2);
    for (int i = 0; i < ROPE_VALUES; i++) {
      uint32_t raw = rope_read_word(file, 4);
      memcpy(&rope_reference[i], &raw, 4);
      if (!isfinite(rope_reference[i]) || fabsf(rope_reference[i]) > 1) exit(2);
    }
    if (fgetc(file) != EOF) exit(2);
    fclose(file);
    atexit(rope_write);
  }
}

static void rope_rotate(float *q, float *k, int dim, int kv_dim, int head_size, int pos, int layer) {
  if (head_size != 128 || dim != 3072 || kv_dim != 1024 || pos < 0 || pos >= ROPE_POSITIONS) {
    fprintf(stderr, "RoPE dimensions or position outside frozen contract\n"); exit(2);
  }
  for (int p = 0; p < 2; p++) {
    float *vec = p ? k : q;
    int rows = p ? kv_dim : dim, f = qk_fraction[layer][p], shift = f + rope_bits - 2;
    RopeStats *stats = &rope_stats[layer][p];
    for (int i = 0; i < rows; i += 2) {
      int index = i % head_size, address = pos * ROPE_PAIRS + (index >> 1);
      int32_t c = rope_lut[2*address], s = rope_lut[2*address+1];
      int16_t a = qk_codes[p][i], b = qk_codes[p][i+1];
      RopeProducts r = rope_products(a, b, c, s, rope_bits);
      if(p){kv24_raw[0][i]=r.even;kv24_raw[0][i+1]=r.odd;kv24_fraction[0]=shift;}
      /* The only reconstruction on the candidate RoPE path is after rotation. */
      float out0 = ldexpf((float)r.even, -shift), out1 = ldexpf((float)r.odd, -shift);
      if (!p) {
        attention_capture_q(layer, i, r.even, shift, out0);
        attention_capture_q(layer, i+1, r.odd, shift, out1);
      }
      if (rope_profile && *rope_profile) {
        float va = ldexpf((float)a, -f), vb = ldexpf((float)b, -f);
        float rc = rope_reference[2*address], rs = rope_reference[2*address+1];
        float ac = va*rc, bs = vb*rs, as = va*rs, bc = vb*rc;
        float reference[2] = {ac-bs, as+bc}, output[2] = {out0, out1};
        int64_t codes[2] = {r.even, r.odd};
        if (!stats->count || (pos == 1 && i == 2)) {
          stats->a=a; stats->b=b; stats->c=c; stats->s=s; stats->ref_c=rc; stats->ref_s=rs;
          stats->example=r; stats->example_pos=pos; stats->example_index=i;
          memcpy(stats->reference,reference,sizeof(reference)); memcpy(stats->output,output,sizeof(output));
        }
        int64_t product_max = llabs(r.ac);
        if (llabs(r.bs)>product_max) product_max=llabs(r.bs);
        if (llabs(r.as)>product_max) product_max=llabs(r.as);
        if (llabs(r.bc)>product_max) product_max=llabs(r.bc);
        if (product_max>stats->max_product) stats->max_product=product_max;
        int64_t lower=-(INT64_C(1)<<(rope_bits+15)), upper=-lower-1;
        for (int j=0;j<2;j++) {
          if (!stats->count || codes[j]<stats->min_code) stats->min_code=codes[j];
          if (!stats->count || codes[j]>stats->max_code) stats->max_code=codes[j];
          stats->outside += codes[j]<lower || codes[j]>upper;
          full_error_observe(&stats->error, fabs((double)output[j]-reference[j]),pos,i+j,index>>1,output[j],reference[j]);
          stats->count++;
        }
        if ((uint64_t)pos>stats->positions) stats->positions=pos;
      }
      vec[i]=out0; vec[i+1]=out1;
    }
  }
}
#endif
#endif

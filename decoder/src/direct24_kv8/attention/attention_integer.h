/* Capture the rotated Q and the selected K codes. Read positions 0 through pos, form
 * one dot per location, and rescale onto the score grid consumed by Softmax. Floating
 * samples track local error. */

#ifndef RUNQ_ATTENTION_INTEGER_H
#define RUNQ_ATTENTION_INTEGER_H

#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef __int128 AttentionWide;
typedef unsigned __int128 AttentionUnsigned;

static AttentionWide attention_round(AttentionWide value, int shift) {
  if (shift < -32 || shift > 120) { fprintf(stderr, "Invalid attention shift\n"); exit(2); }
  AttentionUnsigned magnitude = value < 0 ? (AttentionUnsigned)(-value) : (AttentionUnsigned)value;
  if (shift > 0) magnitude = (magnitude + ((AttentionUnsigned)1 << (shift - 1))) >> shift;
  else if (shift < 0) magnitude <<= -shift;
  return value < 0 ? -(AttentionWide)magnitude : (AttentionWide)magnitude;
}

static int64_t attention_narrow(AttentionWide code, int bits, uint64_t *outside) {
  int64_t lower = -(INT64_C(1) << (bits - 1));
  int64_t upper = (INT64_C(1) << (bits - 1)) - 1;
  if (code < lower) { if (outside) (*outside)++; return lower; }
  if (code > upper) { if (outside) (*outside)++; return upper; }
  return (int64_t)code;
}

static void attention_wide_json(FILE *file, AttentionWide value) {
  char digits[64]; int n = 0;
  AttentionUnsigned magnitude = value < 0 ? (AttentionUnsigned)(-value) : (AttentionUnsigned)value;
  fputc('"', file);
  if (value < 0) fputc('-', file);
  do { digits[n++] = (char)('0' + magnitude % 10); magnitude /= 10; } while (magnitude);
  while (n) fputc(digits[--n], file);
  fputc('"', file);
}

#ifndef ATTENTION_INTEGER_KERNEL_ONLY
typedef struct {
  int q_fraction, score_fraction;
  uint32_t factor;
  float k_scale, score_scale;
} AttentionFormat;

typedef struct {
  uint64_t q_count, q_outside;
  int raw_fraction;
  int64_t raw_min, raw_max, q_min, q_max;
  FullErrorDistribution q_error;
} AttentionQStats;

typedef struct {
  uint64_t count, score_outside;
  float reference_min, reference_max, output_min, output_max;
  int64_t product_max, prefix_max, dot_min, dot_max, output_code_min, output_code_max;
  FullErrorDistribution error;
} AttentionScoreStats;

typedef struct {
  int present, pos, key_pos, head;
  int64_t raw_q[128], q[128], dot, score_code;
  int16_t k[128];
  float q_fp32[128], k_fp32[128], products_fp32[128], prefixes_fp32[128];
  float reference, output;
  AttentionWide scaled_product;
} AttentionExample;

static int attention_bits, attention_observe, attention_seq_len;
static const char *attention_profile;
static AttentionFormat attention_formats[28];
static AttentionQStats attention_q_stats[28];
static AttentionScoreStats attention_stats[28][24];
static AttentionExample attention_examples[28];
static int64_t attention_raw_q[3072], attention_q_codes[3072];
static int16_t *attention_k_codes;
static uint64_t attention_cache_checks, attention_cache_mismatches;

static void attention_capture_q(int layer, int index, int64_t raw, int fraction, float reference) {
  if (!attention_bits && !attention_observe) return;
  AttentionQStats *stats = &attention_q_stats[layer];
  attention_raw_q[index] = raw;
  int64_t code = raw;
  if (attention_bits) code = attention_narrow(attention_round(raw, fraction - attention_formats[layer].q_fraction),
                                             attention_bits, &stats->q_outside);
  attention_q_codes[index] = code;
  if (!attention_observe) return;
  if (!stats->q_count || raw < stats->raw_min) stats->raw_min = raw;
  if (!stats->q_count || raw > stats->raw_max) stats->raw_max = raw;
  if (!stats->q_count || code < stats->q_min) stats->q_min = code;
  if (!stats->q_count || code > stats->q_max) stats->q_max = code;
  stats->q_count++; stats->raw_fraction = fraction;
  float candidate = attention_bits ? ldexpf((float)code, -attention_formats[layer].q_fraction) : reference;
  full_error_observe(&stats->q_error, fabs((double)candidate - reference), stats->q_count / 3072, index, -1, candidate, reference);
}

static void attention_store_k(int layer, int pos, int index, float value, float scale, int qmax, float reconstructed) {
  if (!attention_bits && !attention_observe) return;
  float code = kv24_mode ? kv24_codes[0][index] : roundf(value / scale);
  if (code > qmax) code = (float)qmax;
  if (code < -qmax) code = (float)-qmax;
  attention_k_codes[((size_t)layer * attention_seq_len + pos) * 1024 + index] = (int16_t)code;
  if (attention_observe) {
    attention_cache_checks++;
    if ((float)(int16_t)code * scale != reconstructed) attention_cache_mismatches++;
  }
}

static float local_score_finish(const float *q, const float *k, int layer, int head, int pos, int key_pos, float reference, int64_t dot, int64_t product_max, int64_t prefix_max) {
  AttentionFormat *fmt = &attention_formats[layer];
  AttentionScoreStats *stats = &attention_stats[layer][head];
  int64_t score_code = 0;
  AttentionWide scaled_product = 0;
  float output = reference;
  const int16_t *codes = attention_k_codes + ((size_t)layer * attention_seq_len + key_pos) * 1024 + (head / 3) * 128;
  const int64_t *qc = attention_q_codes + head * 128;
  if (attention_bits) {
    scaled_product = (AttentionWide)dot * fmt->factor;
    score_code = attention_narrow(attention_round(scaled_product, fmt->q_fraction + 32 - fmt->score_fraction),
                                  32, &stats->score_outside);
    softmax_score_codes[head][key_pos] = (int32_t)score_code;
    if (!softmax_integer_enabled || attention_observe)
      output = ldexpf((float)score_code, -fmt->score_fraction);
  }
  if (!attention_observe) return output;
  if (!stats->count || reference < stats->reference_min) stats->reference_min = reference;
  if (!stats->count || reference > stats->reference_max) stats->reference_max = reference;
  if (!stats->count || output < stats->output_min) stats->output_min = output;
  if (!stats->count || output > stats->output_max) stats->output_max = output;
  if (!stats->count || dot < stats->dot_min) stats->dot_min = dot;
  if (!stats->count || dot > stats->dot_max) stats->dot_max = dot;
  if (!stats->count || score_code < stats->output_code_min) stats->output_code_min = score_code;
  if (!stats->count || score_code > stats->output_code_max) stats->output_code_max = score_code;
  if (product_max > stats->product_max) stats->product_max = product_max;
  if (prefix_max > stats->prefix_max) stats->prefix_max = prefix_max;
  stats->count++;
  full_error_observe(&stats->error, fabs((double)output - reference), pos, head, key_pos, output, reference);
  AttentionExample *example = &attention_examples[layer];
  if (head == 0 && pos == 1 && key_pos == 0) {
    example->present = 1; example->pos = pos; example->key_pos = key_pos; example->head = head;
    example->dot = dot; example->score_code = score_code; example->scaled_product = scaled_product;
    example->reference = reference; example->output = output;
    float prefix = 0;
    for (int i = 0; i < 128; i++) {
      example->raw_q[i] = attention_raw_q[i]; example->q[i] = qc[i]; example->k[i] = codes[i];
      example->q_fp32[i] = q[i]; example->k_fp32[i] = k[i];
      float product = q[i] * k[i]; prefix += product;
      example->products_fp32[i] = product; example->prefixes_fp32[i] = prefix;
    }
  }
  return output;
}

static float attention_integer_score(const float *q, const float *k, int layer, int head, int pos, int key_pos, float reference) {
  AttentionFormat *fmt = &attention_formats[layer];
  AttentionScoreStats *stats = &attention_stats[layer][head];
  int64_t dot = 0, product_max = 0, prefix_max = 0, score_code = 0;
  AttentionWide scaled_product = 0;
  float output = reference;
  const int16_t *codes = attention_k_codes + ((size_t)layer * attention_seq_len + key_pos) * 1024 + (head / 3) * 128;
  const int64_t *qc = attention_q_codes + head * 128;
  if (attention_bits) {
    for (int i = 0; i < 128; i++) {
      int64_t product = qc[i] * (int64_t)codes[i];
      dot += product;
      if (llabs(product) > product_max) product_max = llabs(product);
      if (llabs(dot) > prefix_max) prefix_max = llabs(dot);
    }
    scaled_product = (AttentionWide)dot * fmt->factor;
    score_code = attention_narrow(attention_round(scaled_product, fmt->q_fraction + 32 - fmt->score_fraction),
                                  32, &stats->score_outside);
    softmax_score_codes[head][key_pos] = (int32_t)score_code;
    if (!softmax_integer_enabled || attention_observe)
      output = ldexpf((float)score_code, -fmt->score_fraction);
  }
  if (!attention_observe) return output;
  if (!stats->count || reference < stats->reference_min) stats->reference_min = reference;
  if (!stats->count || reference > stats->reference_max) stats->reference_max = reference;
  if (!stats->count || output < stats->output_min) stats->output_min = output;
  if (!stats->count || output > stats->output_max) stats->output_max = output;
  if (!stats->count || dot < stats->dot_min) stats->dot_min = dot;
  if (!stats->count || dot > stats->dot_max) stats->dot_max = dot;
  if (!stats->count || score_code < stats->output_code_min) stats->output_code_min = score_code;
  if (!stats->count || score_code > stats->output_code_max) stats->output_code_max = score_code;
  if (product_max > stats->product_max) stats->product_max = product_max;
  if (prefix_max > stats->prefix_max) stats->prefix_max = prefix_max;
  stats->count++;
  full_error_observe(&stats->error, fabs((double)output - reference), pos, head, key_pos, output, reference);
  AttentionExample *example = &attention_examples[layer];
  if (head == 0 && pos == 1 && key_pos == 0) {
    example->present = 1; example->pos = pos; example->key_pos = key_pos; example->head = head;
    example->dot = dot; example->score_code = score_code; example->scaled_product = scaled_product;
    example->reference = reference; example->output = output;
    float prefix = 0;
    for (int i = 0; i < 128; i++) {
      example->raw_q[i] = attention_raw_q[i]; example->q[i] = qc[i]; example->k[i] = codes[i];
      example->q_fp32[i] = q[i]; example->k_fp32[i] = k[i];
      float product = q[i] * k[i]; prefix += product;
      example->products_fp32[i] = product; example->prefixes_fp32[i] = prefix;
    }
  }
  return output;
}

static void attention_write(void) {
  FILE *file = fopen(attention_profile, "w");
  if (!file) { perror(attention_profile); exit(2); }
  fprintf(file, "{\"bits\":%d,\"cache_checks\":%" PRIu64 ",\"cache_mismatches\":%" PRIu64 ",\"q_rows\":[",
          attention_bits, attention_cache_checks, attention_cache_mismatches);
  for (int l = 0; l < 28; l++) {
    AttentionQStats *s = &attention_q_stats[l];
    fprintf(file, "%s{\"layer\":%d,\"count\":%" PRIu64 ",\"outside\":%" PRIu64 ",\"raw_fraction\":%d,"
      "\"raw_min\":%" PRId64 ",\"raw_max\":%" PRId64 ",\"q_min\":%" PRId64 ",\"q_max\":%" PRId64 ",\"error\":",
      l ? "," : "", l, s->q_count, s->q_outside, s->raw_fraction, s->raw_min, s->raw_max, s->q_min, s->q_max);
    full_error_write(file, &s->q_error); fputc('}', file);
  }
  fputs("],\"rows\":[", file);
  for (int l = 0; l < 28; l++) for (int h = 0; h < 24; h++) {
    AttentionScoreStats *s = &attention_stats[l][h];
    fprintf(file, "%s{\"layer\":%d,\"head\":%d,\"count\":%" PRIu64 ",\"outside\":%" PRIu64
      ",\"reference_min\":%.17g,\"reference_max\":%.17g,\"output_min\":%.17g,\"output_max\":%.17g,"
      "\"product_max\":%" PRId64 ",\"prefix_max\":%" PRId64 ",\"dot_min\":%" PRId64 ",\"dot_max\":%" PRId64
      ",\"output_code_min\":%" PRId64 ",\"output_code_max\":%" PRId64 ",\"error\":",
      l || h ? "," : "", l, h, s->count, s->score_outside, s->reference_min, s->reference_max,
      s->output_min, s->output_max, s->product_max, s->prefix_max, s->dot_min, s->dot_max,
      s->output_code_min, s->output_code_max);
    full_error_write(file, &s->error); fputc('}', file);
  }
  fputs("],\"examples\":[", file);
  for (int l = 0; l < 28; l++) {
    AttentionExample *e = &attention_examples[l];
    fprintf(file, "%s{\"layer\":%d,\"present\":%d,\"pos\":%d,\"key_pos\":%d,\"head\":%d,"
      "\"dot\":%" PRId64 ",\"score_code\":%" PRId64 ",\"reference\":%.17g,\"output\":%.17g,\"scaled_product\":",
      l ? "," : "", l, e->present, e->pos, e->key_pos, e->head, e->dot, e->score_code, e->reference, e->output);
    attention_wide_json(file, e->scaled_product);
    fputs(",\"terms\":[", file);
    for (int i = 0; i < 128; i++) fprintf(file,
      "%s{\"index\":%d,\"raw_q\":%" PRId64 ",\"q\":%" PRId64 ",\"k\":%d,\"q_fp32\":%.17g,"
      "\"k_fp32\":%.17g,\"product_fp32\":%.17g,\"prefix_fp32\":%.17g}",
      i ? "," : "", i, e->raw_q[i], e->q[i], e->k[i], e->q_fp32[i], e->k_fp32[i],
      e->products_fp32[i], e->prefixes_fp32[i]);
    fputs("]}", file);
  }
  fputs("]}\n", file);
  if (fclose(file)) exit(2);
}

static void attention_prepare(int layers, int seq_len, int kv_dim) {
  const char *bits = getenv("RUNQ_ATTENTION_INTEGER_BITS");
  attention_bits = bits ? atoi(bits) : 0;
  attention_profile = getenv("RUNQ_ATTENTION_INTEGER_OUTPUT");
  attention_observe = attention_profile && *attention_profile;
  if (!attention_bits && !attention_observe) return;
  if (layers != 28 || kv_dim != 1024 || seq_len > 8192 ||
      (attention_bits && attention_bits != 16 && attention_bits != 24 && attention_bits != 32)) exit(2);
  attention_seq_len = seq_len;
  attention_k_codes = calloc((size_t)layers * seq_len * kv_dim, sizeof(int16_t));
  if (!attention_k_codes) { perror("attention int8 K cache"); exit(2); }
  if (attention_bits) {
    const char *path = getenv("RUNQ_ATTENTION_INTEGER_TABLE");
    FILE *file = path ? fopen(path, "r") : NULL;
    if (!file) { fprintf(stderr, "Missing attention format table\n"); exit(2); }
    char line[256]; if (!fgets(line, sizeof(line), file)) exit(2);
    for (int l = 0; l < 28; l++) {
      AttentionFormat *f = &attention_formats[l]; int layer;
      if (!fgets(line, sizeof(line), file) || sscanf(line, "%d,%d,%d,%" SCNu32 ",%f,%f",
          &layer, &f->q_fraction, &f->score_fraction, &f->factor, &f->k_scale, &f->score_scale) != 6 ||
          layer != l || f->q_fraction < 0 || f->q_fraction >= attention_bits ||
          f->score_fraction < 0 || f->score_fraction > 31 || !f->factor) exit(2);
    }
    if (fgetc(file) != EOF) exit(2);
    fclose(file);
  }
  if (attention_observe) atexit(attention_write);
}
#endif
#endif

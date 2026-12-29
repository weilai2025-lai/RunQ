/* Normalize the hidden vector after layer 27, using the final site table rather than
 * a layer table. The classifier consumes the integer output plane. */

#ifndef RUNQ_FINAL_RMSNORM25_H
#define RUNQ_FINAL_RMSNORM25_H
#include <stdint.h>
#include <inttypes.h>
#include <string.h>

/* Included after interlayer23_path.h. Only f25_integer feeds candidate output. */
enum { F25_INPUT, F25_SQUARE, F25_SUM, F25_MEAN, F25_INV,
       F25_WEIGHT, F25_NORM, F25_OUTPUT, F25_STAGES };
static const char *f25_names[] = {"input", "square", "sum_squares", "mean_square",
  "inv_rms", "weight", "normalized", "output"};
typedef struct { int bits, f, uns; int64_t lo, hi; } F25Format;
typedef struct {
  uint64_t n, clips;
  double min, max, max_abs, error_sum, error_sumsq, error_max;
  double reference_sumsq, candidate_sumsq, dot;
} F25Stat;
static F25Format f25_formats[F25_STAGES];
static F25Stat f25_stats[F25_STAGES];
static int64_t f25_code[F25_STAGES][3072], f25_weight[3072];
static uint64_t f25_epsilon, f25_calls, f25_poison_checks, f25_source_hash;
static uint64_t f25_output_hash, f25_reference_mismatch;
static int f25_ready, f25_mode, f25_observe, f25_poison;
static FILE *f25_samples;
static int f25_example_present, f25_example_f;
static int64_t f25_example_source, f25_example_codes[8];
static float f25_example_ref[8];
static __int128 f25_align(__int128 v, int from, int to);
static int64_t f25_example_sum_check;

static void f25_print_i128(FILE *f, __int128 value) {
  char buf[48]; int n = 0;
  unsigned __int128 a = value < 0 ? (unsigned __int128)-value : (unsigned __int128)value;
  do { buf[n++] = '0' + a % 10; a /= 10; } while (a);
  fputc('"',f); if (value < 0) fputc('-',f);
  while (n) fputc(buf[--n],f);
  fputc('"',f);
}

static void f25_write_example(FILE *f) {
  fprintf(f, ",\"worked_example\":{\"present\":%s", f25_example_present ? "true" : "false");
  if (f25_example_present) {
    int64_t *q = f25_example_codes;
    uint64_t m = (uint64_t)q[F25_MEAN];
    int leading = floor_log2_u64(m), exponent = leading - f25_formats[F25_MEAN].f;
    uint64_t one = UINT64_C(1)<<leading, remainder = m-one;
    uint64_t index = remainder * (uint64_t)RMSNORM_RTL.lut_entries / one;
    __int128 mean_raw = (__int128)q[F25_SUM] * RMSNORM_RTL.reciprocal_code;
    fprintf(f, ",\"pos\":2,\"index\":0,\"source_f\":%d,\"source_code\":\"%"PRId64"\",\"codes\":[",
            f25_example_f,f25_example_source);
    for(int k=0;k<8;k++) fprintf(f,"%s\"%"PRId64"\"",k?",":"",q[k]);
    fputs("],\"fp32\":[",f);
    for(int k=0;k<8;k++) fprintf(f,"%s%.17g",k?",":"",(double)f25_example_ref[k]);
    fputs("],\"square_raw\":",f); f25_print_i128(f,(__int128)q[0]*q[0]);
    fputs(",\"mean_raw\":",f); f25_print_i128(f,mean_raw);
    fputs(",\"mean_before_epsilon\":",f);
    f25_print_i128(f,f25_align(mean_raw,f25_formats[2].f+RMSNORM_RTL.reciprocal_fractional_bits,f25_formats[3].f));
    fputs(",\"normalized_raw\":",f); f25_print_i128(f,(__int128)q[0]*q[4]);
    fputs(",\"output_raw\":",f); f25_print_i128(f,(__int128)q[6]*q[5]);
    fprintf(f,",\"epsilon_code\":\"%"PRIu64"\",\"reciprocal_code\":\"%"PRIu64"\","
        "\"reciprocal_f\":%d,\"leading_bit\":%d,\"exponent\":%d,\"leading_one\":\"%"PRIu64"\","
        "\"remainder\":\"%"PRIu64"\",\"lut_index\":%"PRIu64",\"lut_code\":\"%"PRIu64"\","
        "\"lut_f\":%d,\"inv_sqrt2_code\":\"%"PRIu64"\",\"half_exponent\":%d,\"output_shift\":%d,"
        "\"sum_check_terms\":3072,\"sum_check_value\":\"%"PRId64"\"",
        f25_epsilon,(uint64_t)RMSNORM_RTL.reciprocal_code,RMSNORM_RTL.reciprocal_fractional_bits,
        leading,exponent,one,remainder,index,(uint64_t)RMSNORM_RTL.lut[index],RMSNORM_RTL.lut_fractional_bits,
        (uint64_t)RMSNORM_RTL.inv_sqrt2_code,floor_divide_by_two(exponent),
        f25_formats[4].f-RMSNORM_RTL.lut_fractional_bits-floor_divide_by_two(exponent),f25_example_sum_check);
  }
  fputc('}',f);
}

static __int128 f25_align(__int128 v, int from, int to) {
  int shift = from - to;
  if (shift < -63 || shift > 126) abort();
  unsigned __int128 a = v < 0 ? (unsigned __int128)(-v) : (unsigned __int128)v;
  if (shift > 0) a = (a + ((unsigned __int128)1 << (shift - 1))) >> shift;
  else {
    if (a > (((unsigned __int128)1 << 126) - 1) >> -shift) abort();
    a <<= -shift;
  }
  return v < 0 ? -(__int128)a : (__int128)a;
}

static int64_t f25_quant(__int128 raw, int from, int stage) {
  F25Format *f = &f25_formats[stage];
  __int128 q = f25_align(raw, from, f->f);
  if (q < f->lo) { f25_stats[stage].clips++; return f->lo; }
  if (q > f->hi) { f25_stats[stage].clips++; return f->hi; }
  return (int64_t)q;
}

static void f25_set_format(int stage, int bits, int f, int uns) {
  if (stage < 0 || stage >= 8 || bits < 2 || bits > 52 || f < -32 || f > 60 ||
      uns != (stage == F25_SQUARE || stage == F25_SUM || stage == F25_MEAN || stage == F25_INV)) abort();
  F25Format *p = &f25_formats[stage];
  p->bits = bits; p->f = f; p->uns = uns;
  p->lo = uns ? 0 : -(INT64_C(1) << (bits - 1));
  p->hi = uns ? (INT64_C(1) << bits) - 1 : -p->lo - 1;
}

/* All data-dependent operations here are integer. Weights/epsilon are offline codes. */
static void f25_integer(const int64_t *input, int source_f) {
  int64_t sum = 0;
  for (int j = 0; j < 3072; j++) {
    int64_t x = f25_quant(input[j], source_f, F25_INPUT);
    f25_code[F25_INPUT][j] = x;
    int64_t square = f25_quant((__int128)x * x, 2 * f25_formats[F25_INPUT].f, F25_SQUARE);
    f25_code[F25_SQUARE][j] = square;
    __int128 aligned = f25_align(square, f25_formats[F25_SQUARE].f, f25_formats[F25_SUM].f);
    sum = f25_quant((__int128)sum + aligned, f25_formats[F25_SUM].f, F25_SUM);
  }
  f25_code[F25_SUM][0] = sum;
  int64_t mean = f25_quant((__int128)sum * RMSNORM_RTL.reciprocal_code,
      f25_formats[F25_SUM].f + RMSNORM_RTL.reciprocal_fractional_bits, F25_MEAN);
  mean = f25_quant((__int128)mean + f25_epsilon, f25_formats[F25_MEAN].f, F25_MEAN);
  f25_code[F25_MEAN][0] = mean;
  /* <=52 mean bits keep the inherited LUT-index multiplication in uint64. */
  int64_t inv = rmsnorm_rtl_rsqrt((uint64_t)mean, f25_formats[F25_MEAN].f,
                                 f25_formats[F25_INV].f, INT64_MAX);
  inv = f25_quant(inv, f25_formats[F25_INV].f, F25_INV);
  f25_code[F25_INV][0] = inv;
  for (int j = 0; j < 3072; j++) {
    int64_t norm = f25_quant((__int128)f25_code[F25_INPUT][j] * inv,
        f25_formats[F25_INPUT].f + f25_formats[F25_INV].f, F25_NORM);
    f25_code[F25_NORM][j] = norm;
    f25_code[F25_WEIGHT][j] = f25_weight[j];
    f25_code[F25_OUTPUT][j] = f25_quant((__int128)norm * f25_weight[j],
        f25_formats[F25_NORM].f + f25_formats[F25_WEIGHT].f, F25_OUTPUT);
  }
}

static uint64_t f25_hash(uint64_t h, const void *ptr, size_t n) {
  const unsigned char *p = ptr;
  for (size_t i = 0; i < n; i++) h = (h ^ p[i]) * UINT64_C(1099511628211);
  return h;
}

static void f25_add(int k, double ref, double candidate) {
  if (!isfinite(ref) || !isfinite(candidate)) abort();
  F25Stat *s = &f25_stats[k];
  if (!s->n || ref < s->min) s->min = ref;
  if (!s->n || ref > s->max) s->max = ref;
  if (fabs(ref) > s->max_abs) s->max_abs = fabs(ref);
  double e = fabs(candidate - ref);
  s->error_sum += e; s->error_sumsq += e * e;
  if (e > s->error_max) s->error_max = e;
  s->reference_sumsq += ref * ref;
  s->candidate_sumsq += candidate * candidate;
  s->dot += ref * candidate; s->n++;
}

static void f25_finish(void) {
  if (f25_samples && fclose(f25_samples)) abort();
  const char *path = getenv("RUNQ_F25_OUTPUT");
  if (!path) return;
  FILE *f = fopen(path, "w"); if (!f) abort();
  fprintf(f, "{\"schema_version\":1,\"mode\":%d,\"calls\":%"PRIu64
      ",\"poison_checks\":%"PRIu64",\"reference_mismatch\":%"PRIu64
      ",\"source_hash\":\"%016"PRIx64"\",\"output_hash\":\"%016"PRIx64"\",\"stages\":[",
      f25_mode, f25_calls, f25_poison_checks, f25_reference_mismatch, f25_source_hash, f25_output_hash);
  for (int k = 0; k < 8; k++) {
    F25Stat *s = &f25_stats[k];
    fprintf(f, "%s{\"stage\":\"%s\",\"n\":%"PRIu64",\"clips\":%"PRIu64
      ",\"min\":%.17g,\"max\":%.17g,\"max_abs\":%.17g,\"error_sum\":%.17g,"
      "\"error_sumsq\":%.17g,\"error_max\":%.17g,\"reference_sumsq\":%.17g,"
      "\"candidate_sumsq\":%.17g,\"dot\":%.17g}", k ? "," : "", f25_names[k],
      s->n, s->clips, s->min, s->max, s->max_abs, s->error_sum, s->error_sumsq,
      s->error_max, s->reference_sumsq, s->candidate_sumsq, s->dot);
  }
  fputc(']', f); f25_write_example(f); fputs("}\n", f); if (fclose(f)) abort();
}

static void f25_prepare(void) {
  if (f25_ready) return;
  f25_ready = 1;
  const char *mode = getenv("RUNQ_F25_MODE");
  f25_mode = mode ? atoi(mode) : 0;
  f25_observe = getenv("RUNQ_F25_OBSERVE") && atoi(getenv("RUNQ_F25_OBSERVE"));
  f25_poison = getenv("RUNQ_F25_POISON") && atoi(getenv("RUNQ_F25_POISON"));
  if (f25_mode < 0 || f25_mode > 1 || (!f25_mode && f25_poison)) abort();
  if (f25_mode) {
    const char *path = getenv("RUNQ_F25_TABLE"); if (!path) abort();
    FILE *f = fopen(path, "r"); if (!f) abort();
    for (int k = 0; k < 8; k++) {
      int stage, bits, frac, uns;
      if (fscanf(f, "%d,%d,%d,%d\n", &stage, &bits, &frac, &uns) != 4 || stage != k) abort();
      f25_set_format(k, bits, frac, uns);
    }
    if (fscanf(f, "%"SCNu64"\n", &f25_epsilon) != 1 || !f25_epsilon) abort();
    for (int j = 0; j < 3072; j++) {
      if (fscanf(f, "%"SCNd64"\n", &f25_weight[j]) != 1 ||
          f25_weight[j] < f25_formats[F25_WEIGHT].lo ||
          f25_weight[j] > f25_formats[F25_WEIGHT].hi) abort();
    }
    char tail; if (fscanf(f, " %c", &tail) != EOF || fclose(f)) abort();
  }
  const char *sample = getenv("RUNQ_F25_SAMPLE");
  if (sample) { f25_samples = fopen(sample, "w"); if (!f25_samples) abort(); }
  atexit(f25_finish);
}

static void f25_final(float *x, float *weight, int dim, int pos) {
  f25_prepare();
  if (dim != 3072 || !i23_mode || i23_source_layer != 27 || i23_source_pos != pos ||
      r22_bits != 40 || r22_mask != 3 || TRACE.enabled || QKV_PROFILE.enabled ||
      FINAL_RMSNORM_COMPUTEQ.enabled || CLASSIFIER_FIXEDQ.enabled ||
      RMSNORM_RTL.reciprocal_size != 3072 || RMSNORM_RTL.lut_entries != 256) abort();
  int fs = r22_rows[27][1].f;
  if (fs != 21) abort();
  f25_source_hash = f25_hash(f25_source_hash, i23_next, sizeof(i23_next));
  float ref[8][3072];
  if (f25_observe) {
    float ss = 0;
    for (int j = 0; j < dim; j++) {
      ref[F25_INPUT][j] = ldexpf((float)i23_next[j], -fs);
      ref[F25_SQUARE][j] = ref[F25_INPUT][j] * ref[F25_INPUT][j];
      ss += ref[F25_SQUARE][j];
      if (memcmp(x+j, &ref[F25_INPUT][j], sizeof(float))) f25_reference_mismatch++;
    }
    ref[F25_SUM][0] = ss;
    ss /= dim; ss += 1e-5f;
    ref[F25_MEAN][0] = ss;
    ss = 1.0f / sqrtf(ss); ref[F25_INV][0] = ss;
    for (int j = 0; j < dim; j++) {
      ref[F25_WEIGHT][j] = weight[j];
      ref[F25_NORM][j] = ss * ref[F25_INPUT][j];
      ref[F25_OUTPUT][j] = weight[j] * ref[F25_NORM][j];
    }
  }
  if (f25_mode) {
    if (f25_poison) for (int j = 0; j < dim; j++) x[j] = NAN;
    f25_integer(i23_next, fs);
    for (int j = 0; j < dim; j++) {
      if (f25_poison) { if (!isnan(x[j])) abort(); f25_poison_checks++; }
      /* The sole reconstruction consumed by unchanged classifier quantize(). */
      x[j] = (float)ldexp((double)f25_code[F25_OUTPUT][j], -f25_formats[F25_OUTPUT].f);
    }
  } else {
    final_rmsnorm_computeq(x, x, weight, dim);
    if (f25_observe) for (int j = 0; j < dim; j++)
      if (memcmp(x+j, &ref[F25_OUTPUT][j], sizeof(float))) f25_reference_mismatch++;
  }
  f25_output_hash = f25_hash(f25_output_hash, x, dim * sizeof(float));
  if (f25_observe) {
    if (f25_mode && pos == 2 && !f25_example_present) {
      f25_example_present=1; f25_example_f=fs; f25_example_source=i23_next[0];
      for(int k=0;k<8;k++) { f25_example_codes[k]=f25_code[k][0]; f25_example_ref[k]=ref[k][0]; }
      __int128 sum=0;
      for(int j=0;j<3072;j++) {
        sum+=f25_align(f25_code[F25_SQUARE][j],f25_formats[F25_SQUARE].f,f25_formats[F25_SUM].f);
        if(sum>f25_formats[F25_SUM].hi)sum=f25_formats[F25_SUM].hi;
      }
      if(sum!=f25_code[F25_SUM][0])abort();
      f25_example_sum_check=(int64_t)sum;
    }
    if (f25_samples) fprintf(f25_samples, "{\"pos\":%d,\"source_f\":%d,\"reference\":[", pos, fs);
    for (int k = 0; k < 8; k++) {
      int scalar = k >= F25_SUM && k <= F25_INV;
      for (int j = 0; j < (scalar ? 1 : dim); j++) {
        double v = f25_mode ? ldexp((double)f25_code[k][j], -f25_formats[k].f) : ref[k][j];
        f25_add(k, ref[k][j], v);
      }
      if (f25_samples) {
        fprintf(f25_samples, "%s[", k ? "," : "");
        for (int a = 0; a < (scalar ? 1 : 8); a++)
          fprintf(f25_samples, "%s%.17g", a ? "," : "", (double)ref[k][scalar ? 0 : a * 3071 / 7]);
        fputc(']', f25_samples);
      }
    }
    if (f25_samples) {
      fputs("],\"candidate\":[", f25_samples);
      for (int k = 0; k < 8; k++) {
        int scalar = k >= F25_SUM && k <= F25_INV;
        fprintf(f25_samples, "%s[", k ? "," : "");
        for (int a = 0; a < (scalar ? 1 : 8); a++) {
          int j = scalar ? 0 : a * 3071 / 7;
          double v = f25_mode ? ldexp((double)f25_code[k][j], -f25_formats[k].f) : ref[k][j];
          fprintf(f25_samples, "%s%.17g", a ? "," : "", v);
        }
        fputc(']', f25_samples);
      }
      fputs("]}\n", f25_samples);
    }
  }
  f25_calls++;
}
#endif

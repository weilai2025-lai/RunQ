/* Collect per-row diagnostic errors against local reference values. This histogram is
 * not the selected coefficient table. */

#ifndef RUNQ_COMBINED_SCALE_FULL_ROWS_H
#define RUNQ_COMBINED_SCALE_FULL_ROWS_H

#include <string.h>

#define FULL_ERROR_MIN_EXP (-149)
#define FULL_ERROR_BINS 278

typedef struct {
  uint64_t count, zero, bins[FULL_ERROR_BINS];
  double sum, sum_squares, maximum;
  uint64_t token;
  int row, group;
  float fixed, reference;
} FullErrorDistribution;

typedef struct {
  uint64_t calls;
  int output_rows, groups_per_row;
  FullErrorDistribution group, output;
} FullRowStats;

static FullRowStats full_row_stats[28][5];

static void full_error_observe(FullErrorDistribution *s, double error,
                               uint64_t token, int row, int group,
                               float fixed, float reference) {
  if (!isfinite(error) || error < 0) {
    fprintf(stderr, "Invalid full-row error\n"); exit(2);
  }
  if (!s->count || error > s->maximum) {
    s->maximum = error; s->token = token; s->row = row; s->group = group;
    s->fixed = fixed; s->reference = reference;
  }
  s->count++; s->sum += error; s->sum_squares += error * error;
  if (!error) { s->zero++; return; }
  /* A difference between finite FP32 values fits these binary-exponent bins. */
  uint64_t bits;
  memcpy(&bits, &error, sizeof(bits));
  int exponent = (int)((bits >> 52) & 2047) - 1023;
  int bin = exponent - FULL_ERROR_MIN_EXP;
  if (bin < 0 || bin >= FULL_ERROR_BINS) {
    fprintf(stderr, "Full-row error outside histogram bounds\n"); exit(2);
  }
  s->bins[bin]++;
}

static void full_error_write(FILE *file, FullErrorDistribution *s) {
  fprintf(file, "{\"count\":%" PRIu64 ",\"zero\":%" PRIu64 ","
    "\"sum_abs\":%.17g,\"sum_squares\":%.17g,\"max_abs\":%.17g,"
    "\"maximum\":{\"token\":%" PRIu64 ",\"row\":%d,\"group\":%d,"
    "\"fixed\":%.17g,\"reference\":%.17g},\"min_exponent\":%d,\"bins\":[",
    s->count, s->zero, s->sum, s->sum_squares, s->maximum,
    s->token, s->row, s->group, s->fixed, s->reference, FULL_ERROR_MIN_EXP);
  for (int i = 0; i < FULL_ERROR_BINS; i++)
    fprintf(file, "%s%" PRIu64, i ? "," : "", s->bins[i]);
  fputs("]}", file);
}

static void full_rows_write(FILE *file, FullRowStats *s) {
  fprintf(file, ",\"tokens\":%" PRIu64 ",\"output_rows\":%d,\"groups_per_row\":%d,"
    "\"group_error_distribution\":", s->calls, s->output_rows, s->groups_per_row);
  full_error_write(file, &s->group);
  fputs(",\"output_error_distribution\":", file);
  full_error_write(file, &s->output);
}

#endif

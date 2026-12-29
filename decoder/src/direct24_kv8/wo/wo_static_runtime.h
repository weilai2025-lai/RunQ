/* The static encoder loads a reciprocal per layer, then converts weighted-V lanes to
 * int8. The direct branch skips the conversion even when a reciprocal file is bound.
 * Keep the signed 24-bit weighted-V code and its fraction. Bypass the int8 encoder;
 * select c.direct (U0.24) for the int8 weight groups. */

#ifndef RUNQ_WO_STATIC_RUNTIME_H
#define RUNQ_WO_STATIC_RUNTIME_H
#include "wo_static_encoder.h"

typedef struct {float scale; uint32_t reciprocal; unsigned fraction;} Wo13Format;
typedef struct {
  uint64_t count, outside, mismatch, bins[32];
  double min, max, error_sum, error_max, dynamic_error_sum;
  int example_present, example_pos, example_index;
  int32_t example_y;
  int64_t example_requested;
} Wo13Stats;
static Wo13Format wo13_formats[28];
static Wo13Stats wo13_stats[28];
static int wo13_enabled;
static const char *wo13_output;

static void wo13_quantize(QuantizedTensor *qx, float *x, int layer, int pos) {
  Wo13Format *f = &wo13_formats[layer];
  Wo13Stats *s = &wo13_stats[layer];
  int8_t dynamic_codes[3072]; float dynamic_scales[48];
  QuantizedTensor dynamic = {.q=dynamic_codes, .s=dynamic_scales};
  if (wo13_output) quantize(&dynamic, x, 3072);
  for (int j=0; j<48; j++) qx->s[j] = f->scale;
  for (int i=0; i<3072; i++) {
    int64_t requested = wo_static_requested(wo13_codes[i], wv_formats[layer].fraction,
                                           f->reciprocal, f->fraction);
    qx->q[i] = wo_static_clamp(requested);
    if (!wo13_output) continue;
    s->outside += requested < -127 || requested > 127;
    int64_t reference = (int64_t)roundf(x[i]/f->scale);
    s->mismatch += qx->q[i] != wo_static_clamp(reference);
    double restored = (double)qx->q[i]*f->scale;
    double error = fabs(restored-x[i]);
    if (!s->count || x[i]<s->min) s->min=x[i];
    if (!s->count || x[i]>s->max) s->max=x[i];
    s->error_sum += error;
    s->dynamic_error_sum += fabs((double)dynamic_codes[i]*dynamic_scales[i/64]-x[i]);
    if (error>s->error_max) s->error_max=error;
    int bin = error ? (int)floor(log2(error))+31 : 0;
    if (error && bin<1) bin=1; if (bin>31) bin=31;
    s->bins[bin]++; s->count++;
    if (!s->example_present && pos==2 && i==0) {
      s->example_present=1; s->example_pos=pos; s->example_index=i;
      s->example_y=wo13_codes[i]; s->example_requested=requested;
    }
  }
}
static void wo13_write(void) {
  FILE *f=fopen(wo13_output,"w"); if(!f) abort();
  fputs("{\"rows\":[",f);
  for(int l=0;l<28;l++) {
    Wo13Stats *s=&wo13_stats[l];
    fprintf(f,"%s{\"layer\":%d,\"count\":%llu,\"outside\":%llu,\"mismatch\":%llu,\"min\":%.17g,\"max\":%.17g,\"error_sum\":%.17g,\"error_max\":%.17g,\"dynamic_error_sum\":%.17g,\"example_y\":%d,\"example_requested\":%lld,\"bins\":[",
      l?",":"",l,(unsigned long long)s->count,(unsigned long long)s->outside,
      (unsigned long long)s->mismatch,s->min,s->max,s->error_sum,s->error_max,
      s->dynamic_error_sum,s->example_y,(long long)s->example_requested);
    for(int b=0;b<32;b++) fprintf(f,"%s%llu",b?",":"",(unsigned long long)s->bins[b]);
    fputs("]}",f);
  }
  fputs("]}\n",f);if(fclose(f)) abort();
}
static void wo13_prepare(void) {
  const char *path=getenv("RUNQ_WO_STATIC_TABLE"); if(!path) return;
  FILE *f=fopen(path,"r"); if(!f) abort(); char line[256];
  if(!fgets(line,sizeof(line),f)) abort();
  for(int l=0;l<28;l++) {
    int layer; Wo13Format *p=&wo13_formats[l];
    if(!fgets(line,sizeof(line),f) || sscanf(line,"%d,%f,%u,%u",&layer,&p->scale,&p->reciprocal,&p->fraction)!=4 || layer!=l || !(p->scale>0) || !p->reciprocal || p->fraction>31) abort();
  }
  fclose(f); wo13_enabled=1;wo13_output=getenv("RUNQ_WO_STATIC_OUTPUT");
  if(wo13_output) atexit(wo13_write);
}
#endif

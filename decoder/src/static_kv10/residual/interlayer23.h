/* Register the result of the second residual with its grid and producer identity. The
 * next layer needs a wide skip operand as well as a narrow normalization input. */

#ifndef RUNQ_INTERLAYER23_H
#define RUNQ_INTERLAYER23_H
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

/* Floating values below are diagnostics only; integer buffers feed inference. */
static int i23_mode, i23_active, i23_ready, i23_source_layer=-1, i23_source_pos=-1;
static int64_t i23_next[3072],i23_skip[3072],i23_skip_witness[3072];
static int16_t i23_rms[3072];
static FILE*i23_sample;
typedef struct {
  uint64_t n,rms_clips,skip_clips,rms_different,skip_different,checks,mismatch;
  int fs,fr,fx,have,pos,index;
  double low,high,float_max,rms_error_sum,rms_error_max,skip_error_sum,skip_error_max;
  int64_t source,rms_raw,rms,skip_raw,skip,old_rms,old_skip;
  double old_float;
} I23Stats;
static I23Stats i23_rows[28];

static int64_t i23_align(int64_t code,int from,int to) {
  int shift=from-to;if(shift>62||shift< -48)abort();
  __int128 a=code<0?-(__int128)code:(__int128)code;
  if(shift>0)a=(a+((__int128)1<<(shift-1)))>>shift;
  else a*=((__int128)1<<(-shift));
  if(a>INT64_MAX)abort();return code<0?-(int64_t)a:(int64_t)a;
}
static int64_t i23_clip(int64_t code,int bits,uint64_t*count) {
  int64_t lo=-(INT64_C(1)<<(bits-1)),hi=-lo-1;
  if(code<lo){++*count;return lo;}if(code>hi){++*count;return hi;}return code;
}
static void i23_finish(void) {
  if(i23_sample&&fclose(i23_sample))abort();
  const char*path=getenv("RUNQ_I23_OUTPUT");if(!path)return;
  FILE*f=fopen(path,"w");if(!f)abort();fprintf(f,"{\"mode\":%d,\"rows\":[",i23_mode);
  for(int l=1;l<28;l++){
    I23Stats*s=&i23_rows[l];
    fprintf(f,"%s{\"layer\":%d,\"source_layer\":%d,\"fs\":%d,\"fr\":%d,\"fx\":%d,\"n\":%"PRIu64",\"rms_clips\":%"PRIu64",\"skip_clips\":%"PRIu64",\"rms_different\":%"PRIu64",\"skip_different\":%"PRIu64",\"checks\":%"PRIu64",\"mismatch\":%"PRIu64",\"low\":%.17g,\"high\":%.17g,\"float_max\":%.17g,\"rms_error_sum\":%.17g,\"rms_error_max\":%.17g,\"skip_error_sum\":%.17g,\"skip_error_max\":%.17g,\"example\":{\"present\":%s,\"pos\":%d,\"index\":%d,\"source\":\"%"PRId64"\",\"rms_raw\":\"%"PRId64"\",\"rms\":\"%"PRId64"\",\"skip_raw\":\"%"PRId64"\",\"skip\":\"%"PRId64"\",\"old_rms\":\"%"PRId64"\",\"old_skip\":\"%"PRId64"\",\"old_float\":%.17g}}",
      l>1?",":"",l,l-1,s->fs,s->fr,s->fx,s->n,s->rms_clips,s->skip_clips,s->rms_different,s->skip_different,s->checks,s->mismatch,s->low,s->high,s->float_max,s->rms_error_sum,s->rms_error_max,s->skip_error_sum,s->skip_error_max,s->have?"true":"false",s->pos,s->index,s->source,s->rms_raw,s->rms,s->skip_raw,s->skip,s->old_rms,s->old_skip,s->old_float);
  }fputs("]}\n",f);if(fclose(f))abort();
}
static void i23_prepare(void) {
  if(i23_ready)return;i23_ready=1;
  const char*v=getenv("RUNQ_I23_MODE");i23_mode=v?atoi(v):0;
  if(i23_mode<0||i23_mode>1)abort();
  const char*p=getenv("RUNQ_I23_SAMPLE");if(p){i23_sample=fopen(p,"w");if(!i23_sample)abort();}
  atexit(i23_finish);
}
static float i23_leave(int64_t code,int f,int l,int pos,int index) {
  i23_next[index]=code;i23_source_layer=l;i23_source_pos=pos;
  /* NaN poisons the obsolete inter-layer float slots, exposing accidental reads. */
  if(i23_mode&&l<27)return NAN;
  return ldexpf((float)code,-f);
}
static int64_t i23_skip_read(int l,int index) {
  I23Stats*s=&i23_rows[l];s->checks++;
  s->mismatch+=i23_skip[index]!=i23_skip_witness[index];
  return i23_skip[index];
}
#endif

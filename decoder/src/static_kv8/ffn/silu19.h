/* Index and interpolate the SiLU table using W1, then combine with W3. Carry the
 * product grid to the W2 input instead of treating the interpolated value as an
 * unscaled integer. */

#ifndef RUNQ_SILU19_H
#define RUNQ_SILU19_H
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define S19_COUNT 4
typedef struct {
  int grid, bits, fraction, output_bits, length, output_fraction[28];
  int32_t *table;
} S19Config;
typedef struct {
  uint64_t n, outside[S19_COUNT], clipped[S19_COUNT][2];
  double low[4], high[4], errors[S19_COUNT][2], maximum[S19_COUNT][2];
  uint64_t bins[S19_COUNT][2][9];
  int32_t example_a, example_b;
  int fa, fb;
  double reference[4];
  int64_t example[S19_COUNT][7];
} S19Stats;
static int32_t s19_inputs[2][8192];
static int32_t w20_inputs[8192];
static S19Config s19_config[S19_COUNT];
static S19Stats s19_stats[28];
static int s19_ready, s19_mode=-1, s19_bound, s19_has_table;
static FILE *s19_sample;

/* Round magnitude, then restore sign: nearest integer, ties away from zero. */
static int64_t s19_round(int64_t value, int shift) {
  if (shift <= 0) return value * (INT64_C(1) << -shift);
  uint64_t magnitude=value<0 ? (uint64_t)(-(value+1))+1 : (uint64_t)value;
  uint64_t result=(magnitude+(UINT64_C(1)<<(shift-1)))>>shift;
  return value<0 ? -(int64_t)result : (int64_t)result;
}
static int64_t s19_clip(int64_t x, int bits, uint64_t *outside) {
  int64_t lo=-(INT64_C(1)<<(bits-1)), hi=-lo-1;
  if (x<lo) { (*outside)++; return lo; }
  if (x>hi) { (*outside)++; return hi; }
  return x;
}
static void s19_finish(void) {
  if (s19_sample && fclose(s19_sample)) exit(2);
  const char *path=getenv("RUNQ_S19_OUTPUT"); if (!path) return;
  FILE *f=fopen(path,"w"); if (!f) {perror(path);exit(2);}
  fputs("{\"rows\":[",f);
  for (int l=0;l<28;l++) {
    S19Stats *s=&s19_stats[l];
    fprintf(f,"%s{\"layer\":%d,\"n\":%"PRIu64",\"fa\":%d,\"fb\":%d,\"low\":[",l?",":"",l,s->n,s->fa,s->fb);
    for(int j=0;j<4;j++) fprintf(f,"%s%.17g",j?",":"",s->low[j]);
    fputs("],\"high\":[",f);
    for(int j=0;j<4;j++) fprintf(f,"%s%.17g",j?",":"",s->high[j]);
    fputs("],\"candidates\":[",f);
    for(int k=0;k<S19_COUNT;k++) {
      fprintf(f,"%s{\"outside\":%"PRIu64",\"stages\":[",k?",":"",s->outside[k]);
      for(int j=0;j<2;j++) {
        fprintf(f,"%s{\"clips\":%"PRIu64",\"error_sum\":%.17g,\"max\":%.17g,\"hist\":[",j?",":"",s->clipped[k][j],s->errors[k][j],s->maximum[k][j]);
        for(int b=0;b<9;b++) fprintf(f,"%s%"PRIu64,b?",":"",s->bins[k][j][b]);
        fputs("]}",f);
      }
      fputs("],\"example\":[",f);
      for(int j=0;j<7;j++) fprintf(f,"%s\"%"PRId64"\"",j?",":"",s->example[k][j]);
      fputs("]}",f);
    }
    fprintf(f,"],\"example_a\":%d,\"example_b\":%d,\"reference\":[%.17g,%.17g,%.17g,%.17g]}",s->example_a,s->example_b,s->reference[0],s->reference[1],s->reference[2],s->reference[3]);
  }
  fputs("]}\n",f); if(fclose(f))exit(2);
}
static uint32_t s19_read(FILE *f) { uint32_t v; if(fread(&v,4,1,f)!=1)exit(2);return v; }
static void s19_prepare(void) {
  if(s19_ready)return; s19_ready=1;
  const char *mode=getenv("RUNQ_S19_MODE"),*path=getenv("RUNQ_S19_TABLE");
  s19_mode=mode?atoi(mode):-1;
  if(s19_mode < -1 || s19_mode>=S19_COUNT)exit(2);
  if(path) {
    FILE *f=fopen(path,"rb");if(!f){perror(path);exit(2);}
    if(s19_read(f)!=0x53313931)exit(2);
    s19_bound=(int)s19_read(f); if(s19_bound<1 || s19_bound>1024)exit(2);
    for(int k=0;k<S19_COUNT;k++) {
      S19Config *c=&s19_config[k];
      c->grid=s19_read(f);c->bits=s19_read(f);c->fraction=s19_read(f);c->output_bits=s19_read(f);c->length=s19_read(f);
      if(c->grid>12 || c->bits>32 || c->fraction>=c->bits || c->output_bits>32 || c->length!=2*s19_bound*(1<<c->grid)+1)exit(2);
      for(int l=0;l<28;l++) {c->output_fraction[l]=s19_read(f);if(c->output_fraction[l]>=c->output_bits)exit(2);}
      c->table=malloc((size_t)c->length*4);if(!c->table || fread(c->table,4,c->length,f)!=(size_t)c->length)exit(2);
    }
    if(fgetc(f)!=EOF)exit(2);fclose(f);s19_has_table=1;
  } else if(s19_mode!=-1)exit(2);
  const char *sample=getenv("RUNQ_S19_SAMPLE");
  if(sample && !(s19_sample=fopen(sample,"wb")))exit(2);
  atexit(s19_finish);
}
static int64_t s19_lookup(int32_t a, int fa, S19Config *c, uint64_t *outside, int64_t *detail) {
  int shift=fa-c->grid;
  if(shift<0 || shift>30 || fa>30)exit(2);
  int64_t upper=(int64_t)s19_bound<<fa, x=a;
  if(x < -upper || x > upper) {(*outside)++; x=x < -upper ? -upper : upper;}
  uint64_t relative=(uint64_t)(x+upper), address=relative>>shift;
  uint64_t offset=relative&((UINT64_C(1)<<shift)-1);
  int64_t left=c->table[address], right=address+1<(uint64_t)c->length?c->table[address+1]:left;
  int64_t correction=s19_round((right-left)*(int64_t)offset,shift);
  detail[0]=(int64_t)address;detail[1]=(int64_t)offset;detail[2]=left;detail[3]=right;detail[4]=left+correction;
  return left+correction;
}
static float s19_apply(float a, float b, int fa, int fb, int l, int pos, int index) {
  s19_prepare();
  /* The reference preserves Experiment 18's FP32 operation order. */
  float exponential=expf(-a), sigmoid=1.0f/(1.0f+exponential);
  float silu=a*sigmoid, product=silu*b;
  S19Stats *s=&s19_stats[l]; double values[]={a,b,silu,product};
  for(int j=0;j<4;j++) {if(!s->n || values[j]<s->low[j])s->low[j]=values[j];if(!s->n || values[j]>s->high[j])s->high[j]=values[j];}
  s->n++;s->fa=fa;s->fb=fb;
  int32_t ac=s19_inputs[0][index],bc=s19_inputs[1][index];
  float output=product, silu_output=silu;
  if(pos==2 && index==0) {s->example_a=ac;s->example_b=bc;s->reference[0]=exponential;s->reference[1]=sigmoid;s->reference[2]=silu;s->reference[3]=product;}
  if(s19_has_table) for(int k=0;k<S19_COUNT;k++) {
    S19Config *c=&s19_config[k];int64_t detail[7];
    int64_t sc=s19_lookup(ac,fa,c,&s->outside[k],detail);
    sc=s19_clip(sc,c->bits,&s->clipped[k][0]);
    int64_t full=sc*(int64_t)bc;
    int64_t pc=s19_round(full,c->fraction+fb-c->output_fraction[l]);
    pc=s19_clip(pc,c->output_bits,&s->clipped[k][1]);
    float sv=ldexpf((float)sc,-c->fraction),pv=ldexpf((float)pc,-c->output_fraction[l]);
    double error[]={fabs((double)sv-silu),fabs((double)pv-product)};
    const double edges[]={0,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2};
    for(int j=0;j<2;j++) {
      s->errors[k][j]+=error[j];if(error[j]>s->maximum[k][j])s->maximum[k][j]=error[j];
      int bin=0;while(bin<8 && error[j]>edges[bin])bin++;s->bins[k][j][bin]++;
    }
    detail[5]=full;detail[6]=pc;
    if(pos==2 && index==0)for(int j=0;j<7;j++)s->example[k][j]=detail[j];
    if(k==s19_mode) {output=pv;silu_output=sv;w20_inputs[index]=(int32_t)pc;}
  }
  if(s19_sample && index%512==0) {
    float sample[]={silu_output,output};if(fwrite(sample,4,2,s19_sample)!=2)exit(2);
  }
  return output;
}
#endif

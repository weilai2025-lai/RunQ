#ifndef RUNQ_KV_WRITE24_H
#define RUNQ_KV_WRITE24_H
#include <stdint.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <limits.h>

typedef __int128 KV24Wide;
static int64_t kv24_round(int64_t raw, uint64_t coefficient, int shift) {
  if (shift < 0 || shift > 120 || coefficient >= (UINT64_C(1)<<48)) abort();
  KV24Wide p=(KV24Wide)raw*coefficient, a=p<0?-p:p;
  if (shift) a=(a+((KV24Wide)1<<(shift-1)))>>shift;
  if (a>INT64_MAX) abort();
  return p<0?-(int64_t)a:(int64_t)a;
}
static int8_t kv24_clamp(int64_t q) { return q>127?127:q<-127?-127:(int8_t)q; }

#ifndef KV24_KERNEL_ONLY
typedef struct { uint64_t c; int f; } KV24Coefficient;
typedef struct {
  uint64_t n, different[3], ideal_different[3], clips[3], old_clips, bins[255], versus32[3], output_hash;
  double error_sum[3],error_max[3],minimum,maximum;
  int raw_f, present, pos, index, old_code, code;
  int64_t raw, requested;
  float old_value, old_division;
  int diff_present, diff_pos, diff_index, diff_old, diff_code;
  int64_t diff_raw;
} KV24Stats;
static int64_t kv24_raw[2][1024];
static int kv24_fraction[2],kv24_mode,kv24_ready;
static int kv24_selected;
static int8_t kv24_codes[2][1024];
static KV24Coefficient kv24_coeff[28][2][3];
static float kv24_scales[28][2];
static KV24Stats kv24_stats[28][2];
static const char *kv24_output;
static FILE *kv24_sample;

static void kv24_flush(void) {
  if (kv24_sample) fclose(kv24_sample);
  if (!kv24_output) return;
  FILE *f=fopen(kv24_output,"w");if(!f)exit(2);
  fprintf(f,"{\"mode\":%d,\"rows\":[",kv24_mode);
  for(int l=0;l<28;l++)for(int p=0;p<2;p++) {
    KV24Stats *s=&kv24_stats[l][p];
    fprintf(f,"%s{\"layer\":%d,\"signal\":\"%s\",\"n\":%"PRIu64",\"raw_f\":%d,\"scale\":%.17g,\"minimum\":%.17g,\"maximum\":%.17g,\"old_clips\":%"PRIu64",\"candidates\":[",l||p?",":"",l,p?"V":"K",s->n,s->raw_f,(double)kv24_scales[l][p],s->minimum,s->maximum,s->old_clips);
    for(int b=0;b<3;b++)fprintf(f,"%s{\"bits\":%d,\"c\":%"PRIu64",\"f\":%d,\"different\":%"PRIu64",\"ideal_different\":%"PRIu64",\"clips\":%"PRIu64",\"error_sum\":%.17g,\"error_max\":%.17g}",b?",":"",16+8*b,kv24_coeff[l][p][b].c,kv24_coeff[l][p][b].f,s->different[b],s->ideal_different[b],s->clips[b],s->error_sum[b],s->error_max[b]);
    fprintf(f,"],\"example\":{\"present\":%d,\"pos\":%d,\"index\":%d,\"raw\":%"PRId64",\"old_value\":%.17g,\"old_division\":%.17g,\"old_code\":%d,\"requested\":%"PRId64",\"code\":%d},\"first_difference\":{\"present\":%d,\"pos\":%d,\"index\":%d,\"raw\":%"PRId64",\"old_code\":%d,\"code\":%d},\"bins\":[",s->present,s->pos,s->index,s->raw,(double)s->old_value,(double)s->old_division,s->old_code,s->requested,s->code,s->diff_present,s->diff_pos,s->diff_index,s->diff_raw,s->diff_old,s->diff_code);
    for(int i=0;i<255;i++)fprintf(f,"%s%"PRIu64,i?",":"",s->bins[i]);
    fprintf(f,"],\"versus32\":[%"PRIu64",%"PRIu64",%"PRIu64"],\"output_hash\":\"%016"PRIx64"\"}",s->versus32[0],s->versus32[1],s->versus32[2],s->output_hash);
  }
  fputs("]}\n",f);if(fclose(f))exit(2);
}
static void kv24_prepare(void) {
  if(kv24_ready)return;kv24_ready=1;
  const char *m=getenv("RUNQ_KV24_MODE");kv24_mode=m?atoi(m):0;
  if(kv24_mode!=0&&kv24_mode!=1)abort();
  const char *width=getenv("RUNQ_KV24_BITS");
  int bits=width?atoi(width):32;
  if(bits!=16&&bits!=24&&bits!=32)abort();
  kv24_selected=(bits-16)/8;
  const char *path=getenv("RUNQ_KV24_TABLE");FILE *f=path?fopen(path,"r"):NULL;
  if(!f){fprintf(stderr,"Missing KV24 coefficient table\n");exit(2);}
  for(int l=0;l<28;l++)for(int p=0;p<2;p++)for(int b=0;b<3;b++) {
    int a,t,w,g;uint64_t c;float scale;
    if(fscanf(f,"%d,%d,%d,%d,%"SCNu64",%f\n",&a,&t,&w,&g,&c,&scale)!=6||a!=l||t!=p||w!=16+b*8||g<0||g>63||c>=(UINT64_C(1)<<w)||!(scale>0))exit(2);
    kv24_coeff[l][p][b]=(KV24Coefficient){c,g};kv24_scales[l][p]=scale;
  }
  if(fgetc(f)!=EOF)exit(2);fclose(f);
  kv24_output=getenv("RUNQ_KV24_OUTPUT");path=getenv("RUNQ_KV24_SAMPLE");
  if(path){kv24_sample=fopen(path,"w");if(!kv24_sample)exit(2);}
  atexit(kv24_flush);
}
static float kv24_write(int l,int pos,int i,int p,float old_value,float scale,int qmax) {
  kv24_prepare();if(qmax!=127||scale!=kv24_scales[l][p])abort();
  int64_t raw=kv24_raw[p][i];int f=kv24_fraction[p];
  KV24Coefficient c=kv24_coeff[l][p][kv24_selected];
  int64_t requested=kv24_round(raw,c.c,f+c.f);
  int8_t candidate=kv24_clamp(requested);
  // The float reference is diagnostic only when the integer writer is enabled.
  float div=0,old_requested=0;int8_t old=0;
  if(!kv24_mode||kv24_output){div=old_value/scale;old_requested=roundf(div);old=old_requested>127?127:old_requested<-127?-127:(int8_t)old_requested;}
  int8_t selected=kv24_mode?candidate:old;kv24_codes[p][i]=selected;
  if(kv24_output){
    KV24Stats *s=&kv24_stats[l][p];double value=ldexp((double)raw,-f),ideal=value/(double)scale;
    if(!s->n||value<s->minimum)s->minimum=value;if(!s->n||value>s->maximum)s->maximum=value;
    s->n++;s->raw_f=f;s->old_clips+=old_requested>127||old_requested<-127;
    int8_t ideal_code=kv24_clamp(llround(ideal));
    int8_t code32=kv24_clamp(kv24_round(raw,kv24_coeff[l][p][2].c,f+kv24_coeff[l][p][2].f));
    s->output_hash=(s->output_hash^(uint8_t)selected)*UINT64_C(1099511628211);
    for(int b=0;b<3;b++){
      KV24Coefficient k=kv24_coeff[l][p][b];int64_t q=kv24_round(raw,k.c,f+k.f);
      int8_t code=kv24_clamp(q);double err=fabs(ldexp((double)raw*(double)k.c,-f-k.f)-ideal);
      s->versus32[b]+=code!=code32;
      s->different[b]+=code!=old;s->ideal_different[b]+=code!=ideal_code;s->clips[b]+=q>127||q<-127;
      s->error_sum[b]+=err;if(err>s->error_max[b])s->error_max[b]=err;
    }
    s->bins[(int)selected+127]++;
    if(!s->present||(pos==2&&i==0)){s->present=1;s->pos=pos;s->index=i;s->raw=raw;s->old_value=old_value;s->old_division=div;s->old_code=old;s->requested=requested;s->code=candidate;}
    if(!s->diff_present&&candidate!=old){s->diff_present=1;s->diff_pos=pos;s->diff_index=i;s->diff_raw=raw;s->diff_old=old;s->diff_code=candidate;}
  }
  if(kv24_sample&&i%64==0)fprintf(kv24_sample,"%d,%d,%d,%d,%d\n",l,pos,p,i,(int)selected);
  return (float)selected*scale;
}
#endif
#endif

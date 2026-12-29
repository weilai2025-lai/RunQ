/* Read W2 and residual formats. The historical r21_apply path is bypassed when the
 * consolidated second addition is active. */

#ifndef RUNQ_FFN_RESIDUAL21_H
#define RUNQ_FFN_RESIDUAL21_H
#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static const int r21_bits[3]={16,24,32};
static int r21_mode=-1,r21_ready,r21_configured,r21_fraction[28][3];
static FILE *r21_sample;
typedef struct {
  uint64_t n,clips[3][3],hist[3][9],interface_diff[3];
  double low[3],high[3],error_sum[3],error_max[3],fp32_max[3];
  int fh,fz,have;
  int64_t h,z,a[3],b[3],sum[3],output[3];
  double reference,previous;
} R21Stats;
static R21Stats r21_stats[28];

/* Integer rescaling: signed ties round away from zero; left shifts use multiplication. */
static int64_t r21_align(int64_t code,int from,int to) {
  int shift=from-to;
  if(shift < -31 || shift > 62){fprintf(stderr,"R21 invalid alignment\n");exit(2);}
  if(shift<=0)return code*(INT64_C(1)<<(-shift));
  uint64_t magnitude=code<0?(uint64_t)(-(code+1))+1:(uint64_t)code;
  magnitude=(magnitude+(UINT64_C(1)<<(shift-1)))>>shift;
  return code<0?-(int64_t)magnitude:(int64_t)magnitude;
}
static int64_t r21_clip(int64_t value,int bits,uint64_t *count) {
  int64_t low=-(INT64_C(1)<<(bits-1)),high=-low-1;
  if(value<low){(*count)++;return low;}
  if(value>high){(*count)++;return high;}
  return value;
}
static void r21_finish(void) {
  if(r21_sample && fclose(r21_sample))exit(2);
  const char *path=getenv("RUNQ_R21_OUTPUT");if(!path)return;
  FILE*f=fopen(path,"w");if(!f){perror(path);exit(2);}
  fputs("{\"rows\":[",f);
  for(int l=0;l<28;l++) {
    R21Stats*s=r21_stats+l;
    fprintf(f,"%s{\"layer\":%d,\"n\":%"PRIu64",\"fh\":%d,\"fz\":%d,\"low\":[%.17g,%.17g,%.17g],\"high\":[%.17g,%.17g,%.17g],\"example\":{\"pos\":2,\"index\":0,\"present\":%s,\"h\":\"%"PRId64"\",\"z\":\"%"PRId64"\",\"reference\":%.17g,\"previous\":%.17g},\"candidates\":[",l?",":"",l,s->n,s->fh,s->fz,s->low[0],s->low[1],s->low[2],s->high[0],s->high[1],s->high[2],s->have?"true":"false",s->h,s->z,s->reference,s->previous);
    for(int k=0;k<3;k++) {
      fprintf(f,"%s{\"bits\":%d,\"f\":%d,\"clips\":[%"PRIu64",%"PRIu64",%"PRIu64"],\"error_sum\":%.17g,\"max\":%.17g,\"fp32_max\":%.17g,\"interface_different\":%"PRIu64",\"a\":\"%"PRId64"\",\"b\":\"%"PRId64"\",\"sum\":\"%"PRId64"\",\"code\":\"%"PRId64"\",\"hist\":[",k?",":"",r21_bits[k],r21_fraction[l][k],s->clips[k][0],s->clips[k][1],s->clips[k][2],s->error_sum[k],s->error_max[k],s->fp32_max[k],s->interface_diff[k],s->a[k],s->b[k],s->sum[k],s->output[k]);
      for(int j=0;j<9;j++)fprintf(f,"%s%"PRIu64,j?",":"",s->hist[k][j]);
      fputs("]}",f);
    }
    fputs("]}",f);
  }
  fputs("]}\n",f);if(fclose(f))exit(2);
}
static void r21_prepare(void) {
  if(r21_ready)return;r21_ready=1;
  const char *mode=getenv("RUNQ_R21_MODE"),*format=getenv("RUNQ_R21_FORMAT"),*sample=getenv("RUNQ_R21_SAMPLE");
  r21_mode=mode?atoi(mode):-1;if(r21_mode < -1 || r21_mode>2)exit(2);
  if(format) {
    FILE*f=fopen(format,"r");if(!f)exit(2);
    for(int l=0;l<28;l++){int ll;if(fscanf(f,"%d %d %d %d",&ll,&r21_fraction[l][0],&r21_fraction[l][1],&r21_fraction[l][2])!=4 || ll!=l)exit(2);for(int k=0;k<3;k++)if(r21_fraction[l][k]<0 || r21_fraction[l][k]>=r21_bits[k])exit(2);}
    fclose(f);r21_configured=1;
  }
  if(r21_mode>=0 && !format)exit(2);
  if(sample && !(r21_sample=fopen(sample,"wb")))exit(2);
  atexit(r21_finish);
}
#ifndef R21_MATH_ONLY
static float r21_apply(const float*slot,float previous_z,int l,int pos,int index) {
  r21_prepare();
  if(RESIDUAL_ADDQ.enabled || w20_mode!=7 || res15_b!=32)abort();
  int32_t h=h17_read(slot),z=w20_outputs[index];
  int fh=res15_f[l],fz=w20_fraction[l][1];
  /* The FP32 calculation is an observer/reference only when a candidate is active. */
  float previous=h17_skip(slot,l,index)+previous_z;
  double values[3]={ldexp((double)h,-fh),ldexp((double)z,-fz),0};values[2]=values[0]+values[1];
  R21Stats*s=r21_stats+l;s->fh=fh;s->fz=fz;
  for(int j=0;j<3;j++){if(!s->n || values[j]<s->low[j])s->low[j]=values[j];if(!s->n || values[j]>s->high[j])s->high[j]=values[j];}
  s->n++;int example=pos==2 && index==0;float out=previous;
  if(example){s->have=1;s->h=h;s->z=z;s->reference=values[2];s->previous=previous;}
  if(r21_configured)for(int k=0;k<3;k++) {
    int f=r21_fraction[l][k],bits=r21_bits[k];
    int64_t a=r21_clip(r21_align(h,fh,f),bits,s->clips[k]);
    int64_t b=r21_clip(r21_align(z,fz,f),bits,s->clips[k]+1);
    int64_t sum=a+b,code=r21_clip(sum,bits,s->clips[k]+2);
    double value=ldexp((double)code,-f),error=fabs(value-values[2]);
    float converted=ldexpf((float)code,-f);double delta=fabs((double)converted-previous);
    s->error_sum[k]+=error;if(error>s->error_max[k])s->error_max[k]=error;
    if(delta>s->fp32_max[k])s->fp32_max[k]=delta;s->interface_diff[k]+=converted!=previous;
    const double edges[]={0,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2};int bin=0;while(bin<8 && error>edges[bin])bin++;s->hist[k][bin]++;
    if(example){s->a[k]=a;s->b[k]=b;s->sum[k]=sum;s->output[k]=code;}
    if(k==r21_mode)out=converted;
  }
  if(r21_sample && index%48==0 && fwrite(&out,sizeof(out),1,r21_sample)!=1)exit(2);
  return out;
}
#endif
#endif

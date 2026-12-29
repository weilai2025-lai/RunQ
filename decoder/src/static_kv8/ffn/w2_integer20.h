/* Map the gated lanes back to the model dimension. Use the shared W2 coefficient file
 * and this branch’s W2 format, then expose w20_outputs to the second residual. */

#ifndef RUNQ_W2_INTEGER20_H
#define RUNQ_W2_INTEGER20_H
#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

static int32_t w20_outputs[3072];
static const int w20_bits[3]={16,24,32};
static int w20_mode=-1, w20_ready, w20_fraction[28][3], w20_formats;
static uint32_t *w20_coefficients[3];
typedef struct {
  uint64_t n, clips[9], hist[9][9];
  double low,high,input_max,old_sum,old_max,err_sum[9],err_max[9],fp32_max[9];
  int fp; int64_t group_max;
  int32_t input[64]; int8_t weight[64];
  int64_t groups[128], example_code[9]; uint32_t coefficients[3][128];
  double scales[128], reference, previous;
  __int128 totals[3];
} W20Stats;
static W20Stats w20_stats[28];

static __int128 w20_round(__int128 value,int shift) {
  if(shift<0 || shift>120) {fprintf(stderr,"W20 invalid shift\n");exit(2);}
  if(!shift)return value;
  unsigned __int128 a=value<0?(unsigned __int128)(-(value+1))+1:(unsigned __int128)value;
  a=(a+((unsigned __int128)1<<(shift-1)))>>shift;
  return value<0?-(__int128)a:(__int128)a;
}
static int64_t w20_clip(__int128 value,int bits,uint64_t *count) {
  int64_t lo=-(INT64_C(1)<<(bits-1)),hi=-lo-1;
  if(value<lo){(*count)++;return lo;}
  if(value>hi){(*count)++;return hi;}
  return (int64_t)value;
}
static void w20_decimal(FILE *f,__int128 x) {
  char b[48];int n=0;unsigned __int128 u=x<0?(unsigned __int128)(-(x+1))+1:(unsigned __int128)x;
  if(x<0)fputc('-',f);
  do{b[n++]=(char)('0'+u%10);u/=10;}while(u);
  while(n)fputc(b[--n],f);
}
static void w20_finish(void) {
  const char *path=getenv("RUNQ_W20_OUTPUT");if(!path)return;
  FILE *f=fopen(path,"w");if(!f){perror(path);exit(2);}
  fputs("{\"rows\":[",f);
  for(int l=0;l<28;l++) {
    W20Stats *s=w20_stats+l;
    fprintf(f,"%s{\"layer\":%d,\"n\":%"PRIu64",\"fp\":%d,\"low\":%.17g,\"high\":%.17g,\"input_max\":%.17g,\"group_max\":\"%"PRId64"\",\"old_sum\":%.17g,\"old_max\":%.17g,\"candidates\":[",l?",":"",l,s->n,s->fp,s->low,s->high,s->input_max,s->group_max,s->old_sum,s->old_max);
    for(int k=0;k<9;k++) {
      fprintf(f,"%s{\"coefficient_bits\":%d,\"bits\":%d,\"f\":%d,\"clips\":%"PRIu64",\"error_sum\":%.17g,\"max\":%.17g,\"fp32_max\":%.17g,\"hist\":[",k?",":"",w20_bits[k/3],w20_bits[k%3],w20_fraction[l][k%3],s->clips[k],s->err_sum[k],s->err_max[k],s->fp32_max[k]);
      for(int b=0;b<9;b++)fprintf(f,"%s%"PRIu64,b?",":"",s->hist[k][b]);
      fprintf(f,"],\"code\":\"%"PRId64"\"}",s->example_code[k]);
    }
    fprintf(f,"],\"example\":{\"pos\":2,\"row\":0,\"reference\":%.17g,\"previous\":%.17g,\"inputs\":[",s->reference,s->previous);
    for(int i=0;i<64;i++)fprintf(f,"%s%d",i?",":"",s->input[i]);
    fputs("],\"weights\":[",f);for(int i=0;i<64;i++)fprintf(f,"%s%d",i?",":"",s->weight[i]);
    fputs("],\"groups\":[",f);
    for(int g=0;g<128;g++)fprintf(f,"%s[\"%"PRId64"\",%.17g,%u,%u,%u]",g?",":"",s->groups[g],s->scales[g],s->coefficients[0][g],s->coefficients[1][g],s->coefficients[2][g]);
    fputs("],\"totals\":[",f);for(int k=0;k<3;k++){fputs(k?",\"":"\"",f);w20_decimal(f,s->totals[k]);fputc('"',f);}fputs("]}}",f);
  }
  fputs("]}\n",f);if(fclose(f))exit(2);
}
static void w20_prepare(void) {
  if(w20_ready)return;w20_ready=1;
  const char *mode=getenv("RUNQ_W20_MODE"),*table=getenv("RUNQ_W20_COEFFICIENTS"),*format=getenv("RUNQ_W20_FORMAT");
  w20_mode=mode?atoi(mode):-1;if(w20_mode < -1 || w20_mode>8)exit(2);
  if(table) {
    FILE*f=fopen(table,"rb");if(!f){perror(table);exit(2);}uint32_t magic;
    if(fread(&magic,4,1,f)!=1 || magic!=0x57323031)exit(2);
    size_t n=(size_t)28*3072*128;
    for(int k=0;k<3;k++){w20_coefficients[k]=malloc(n*4);if(!w20_coefficients[k] || fread(w20_coefficients[k],4,n,f)!=n)exit(2);}
    if(fgetc(f)!=EOF)exit(2);fclose(f);
  }
  if(format){FILE*f=fopen(format,"r");if(!f)exit(2);for(int l=0;l<28;l++){int ll;if(fscanf(f,"%d %d %d %d",&ll,&w20_fraction[l][0],&w20_fraction[l][1],&w20_fraction[l][2])!=4 || ll!=l)exit(2);}fclose(f);w20_formats=1;}
  if(w20_mode>=0 && (!table || !format))exit(2);
  atexit(w20_finish);
}
#ifndef W20_MATH_ONLY
/* Diagnostic FP32/FP64 values never feed the selected integer path. */
static void w20_matmul(float*out,float*input,QuantizedTensor*q,QuantizedTensor*w,int l,int pos) {
  double accel_started=accel_profile_start();
  w20_prepare();
  int compact=accel_compact();
  if(compact && w20_mode<0)abort();
  if(!compact){quantize(q,input,8192);matmul(out,q,w,8192,3072);}
  const uint32_t *coefficients[3]={0};
  for(int k=0;k<3;k++)if(w20_coefficients[k])coefficients[k]=w20_coefficients[k]+(size_t)l*3072*128;
  const int64_t *dots=accel_compute(w20_inputs,32,w->q,8192,3072,
    coefficients,w20_coefficients[0]?3:0,128,compact?NULL:w->s,
    s19_config[s19_mode].output_fraction[l],NULL,NULL);
  W20Stats*s=w20_stats+l;int fp=s19_config[s19_mode].output_fraction[l];s->fp=fp;
  for(int i=0;i<8192;i++){double a=fabs(ldexp((double)w20_inputs[i],-fp));if(a>s->input_max)s->input_max=a;}
  for(int row=0;row<3072;row++) {
    double reference=compact?0:accel_references[row];
    __int128 total[3]={accel_totals128[row][0],accel_totals128[row][1],accel_totals128[row][2]};
    float old=compact?0:out[row];int example=pos==2 && row==0;
    for(int g=0;g<128;g++) {
      int64_t d=0;size_t start=(size_t)row*8192+g*64;
      d=dots[(size_t)row*128+g];
      if(llabs(d)>s->group_max)s->group_max=llabs(d);
      float scale=w->s[row*128+g];
      if(example){s->groups[g]=d;s->scales[g]=scale;if(!g)for(int i=0;i<64;i++){s->input[i]=w20_inputs[i];s->weight[i]=w->q[i];}}
      if(w20_coefficients[0])for(int k=0;k<3;k++) {
        uint32_t c=w20_coefficients[k][((size_t)l*3072+row)*128+g];
        if(example)s->coefficients[k][g]=c;
      }
    }
    if(!compact){
    if(!s->n || reference<s->low)s->low=reference;if(!s->n || reference>s->high)s->high=reference;
    double old_error=fabs((double)old-reference);s->old_sum+=old_error;if(old_error>s->old_max)s->old_max=old_error;
    }
    s->n++;
    if(example){s->reference=reference;s->previous=old;for(int k=0;k<3;k++)s->totals[k]=total[k];}
    if(w20_formats)for(int k=0;k<9;k++) {
      int f=w20_fraction[l][k%3];int64_t code=w20_clip(w20_round(total[k/3],fp+w20_bits[k/3]-f),w20_bits[k%3],s->clips+k);
      float output=ldexpf((float)code,-f);
      if(!compact){
        double reconstructed=ldexp((double)code,-f),error=fabs(reconstructed-reference);
        s->err_sum[k]+=error;if(error>s->err_max[k])s->err_max[k]=error;
        double e=fabs((double)output-reference);if(e>s->fp32_max[k])s->fp32_max[k]=e;
        const double edges[]={0,1e-8,1e-7,1e-6,1e-5,1e-4,1e-3,1e-2};int bin=0;while(bin<8 && error>edges[bin])bin++;s->hist[k][bin]++;
      }
      if(example)s->example_code[k]=code;
      if(k==w20_mode){w20_outputs[row]=(int32_t)code;out[row]=output;}
    }
  }
  accel_profile_end(2,accel_started);
}
#endif
#endif

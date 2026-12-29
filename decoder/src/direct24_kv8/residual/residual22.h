/* The first sum merges the skip with Wo; the second merges that retained sum with W2.
 * Align each operand onto the destination grid before the saturating add. The 64-bit
 * C carrier is not the logical hardware width. */

#ifndef RUNQ_RESIDUAL22_H
#define RUNQ_RESIDUAL22_H
#include <stdint.h>
#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>

/* The logical 40/48-bit signals use int64_t containers, not float slots. */
static int r22_ready, r22_bits=40, r22_mask=3;
static int64_t r22_h[3072], r22_witness[3072];
typedef struct {
  uint64_t n,clips[3],rms_clips,skip_checks,skip_mismatch;
  double low[3],high[3],error_sum,error_max;
  int f,bits,rf,have,overflow_pos,overflow_index;
  int64_t raw_a,raw_b,a,b,sum,code,source_h,source_z;
  __int128 source_t;
  int source_fa,source_fb;
  double source_x;
} R22Stats;
static R22Stats r22_rows[28][2];
static int64_t r22_align(int64_t v,int from,int to) {
  int shift=from-to;
  if(shift < -48 || shift > 62)abort();
  __int128 magnitude=v<0?-(__int128)v:(__int128)v;
  if(shift>0)magnitude=(magnitude+((__int128)1<<(shift-1)))>>shift;
  else magnitude*=((__int128)1<<(-shift));
  if(magnitude>INT64_MAX)abort();
  return v<0?-(int64_t)magnitude:(int64_t)magnitude;
}
static int64_t r22_clip(int64_t v,int bits,uint64_t *count) {
  int64_t lo=-(INT64_C(1)<<(bits-1)),hi=-lo-1;
  if(v<lo){++*count;return lo;}if(v>hi){++*count;return hi;}return v;
}
static int64_t r22_add(R22Stats*s,int64_t a,int64_t b,double reference,int pos,int index) {
  double values[]={ldexp((double)a,-s->f),ldexp((double)b,-s->f),0};values[2]=values[0]+values[1];
  for(int i=0;i<3;i++){if(!s->n||values[i]<s->low[i])s->low[i]=values[i];if(!s->n||values[i]>s->high[i])s->high[i]=values[i];}
  uint64_t before=s->clips[0]+s->clips[1]+s->clips[2];
  int64_t aa=r22_clip(a,s->bits,s->clips),bb=r22_clip(b,s->bits,s->clips+1);
  int64_t sum=aa+bb,code=r22_clip(sum,s->bits,s->clips+2);
  if(!before && s->clips[0]+s->clips[1]+s->clips[2]){s->overflow_pos=pos;s->overflow_index=index;}
  double error=fabs(ldexp((double)code,-s->f)-reference);s->error_sum+=error;if(error>s->error_max)s->error_max=error;
  if(pos==2&&index==0){s->have=1;s->raw_a=a;s->raw_b=b;s->a=aa;s->b=bb;s->sum=sum;s->code=code;}
  s->n++;return code;
}
static void r22_finish(void) {
  const char *path=getenv("RUNQ_R22_OUTPUT");if(!path)return;
  FILE*f=fopen(path,"w");if(!f)abort();fputs("{\"rows\":[",f);
  for(int l=0;l<28;l++)for(int site=0;site<2;site++){
    R22Stats*s=&r22_rows[l][site];
    fprintf(f,"%s{\"layer\":%d,\"site\":%d,\"bits\":%d,\"f\":%d,\"rf\":%d,\"n\":%"PRIu64",\"clips\":[%"PRIu64",%"PRIu64",%"PRIu64"],\"rms_clips\":%"PRIu64",\"skip_checks\":%"PRIu64",\"skip_mismatch\":%"PRIu64",\"low\":[%.17g,%.17g,%.17g],\"high\":[%.17g,%.17g,%.17g],\"error_sum\":%.17g,\"error_max\":%.17g,\"first_overflow\":[%d,%d],\"example\":{\"present\":%s,\"pos\":2,\"index\":0,\"raw_a\":\"%"PRId64"\",\"raw_b\":\"%"PRId64"\",\"a\":\"%"PRId64"\",\"b\":\"%"PRId64"\",\"sum\":\"%"PRId64"\",\"code\":\"%"PRId64"\",\"source_h\":\"%"PRId64"\",\"source_z\":\"%"PRId64"\",\"source_fa\":%d,\"source_fb\":%d,\"source_x\":%.17g,\"source_t\":",
      l||site?",":"",l,site,s->bits,s->f,s->rf,s->n,s->clips[0],s->clips[1],s->clips[2],s->rms_clips,s->skip_checks,s->skip_mismatch,s->low[0],s->low[1],s->low[2],s->high[0],s->high[1],s->high[2],s->error_sum,s->error_max,s->overflow_pos,s->overflow_index,s->have?"true":"false",s->raw_a,s->raw_b,s->a,s->b,s->sum,s->code,s->source_h,s->source_z,s->source_fa,s->source_fb,s->source_x);
    res15_dec(f,s->source_t);fputs("}}",f);
  }fputs("]}\n",f);if(fclose(f))abort();
}
static void r22_prepare(void) {
  if(r22_ready)return;r22_ready=1;
  const char*b=getenv("RUNQ_R22_BITS"),*m=getenv("RUNQ_R22_MASK");
  r22_bits=b?atoi(b):40;r22_mask=m?atoi(m):3;
  if((r22_bits!=32&&r22_bits!=40&&r22_bits!=48)||r22_mask<0||r22_mask>3)abort();
  r21_prepare();if(r21_mode!=2)abort();
  for(int l=0;l<28;l++)for(int site=0;site<2;site++){
    R22Stats*s=&r22_rows[l][site];s->bits=(r22_mask&(1<<site))?r22_bits:32;
    s->f=site?r21_fraction[l][2]:res15_f[l];s->overflow_pos=s->overflow_index=-1;
  }atexit(r22_finish);
}
#ifndef R22_MATH_ONLY
static void r22_first(float*x,int dim,int l,int pos) {
  r22_prepare();
  if(!r22_mask){h17_first(x,dim,l,pos);return;}
  RmsnormComputeQuantState*s=rmsnorm_computeq_state_for_block("ffn_rmsnorm_compute",0);
  if(!s||!s->enabled||!RMSNORM_RTL.enabled||dim!=3072||res15_b!=32||TRACE.enabled)abort();
  int f=res15_f[l],rf=fixedq_fractional_bits(s->input_step[l]);
  if(s->scale_shift[l]||f-rf!=16)abort();
  R22Stats*r=&r22_rows[l][0];r->rf=rf;
  for(int j=0;j<dim;j++){
    int64_t a=l?(i23_mode?i23_skip_read(l,j):llround(ldexp((double)x[j],f))):((r22_mask&1)?emb_skip_unclipped[j]:emb_skip[j]);
    int64_t b=res15_align(res15_t[j],res15_ft-f);
    double xv=l&&!i23_mode?(double)x[j]:ldexp((double)a,-f);
    r22_h[j]=r22_add(r,a,b,xv+ldexp((double)res15_t[j],-res15_ft),pos,j);
    r22_witness[j]=r22_h[j];
    int64_t q=r22_align(r22_h[j],f,rf);h17_rms[j]=(int16_t)r22_clip(q,16,&r->rms_clips);
    if(pos==2&&j==0){r->source_x=xv;r->source_t=res15_t[j];r->source_fa=f;r->source_fb=res15_ft;}
  }h17_active=1;
}
/* Use the saved first sum again, not its already narrowed RMSNorm input. */
static float r22_second(const float*slot,float previous_z,int l,int pos,int index) {
  r22_prepare();if(!r22_mask)return r21_apply(slot,previous_z,l,pos,index);
  if(RESIDUAL_ADDQ.enabled||w20_mode!=7)abort();
  int64_t h=r22_h[index],z=w20_outputs[index];int fh=res15_f[l],fz=w20_fraction[l][1];
  R22Stats*s=&r22_rows[l][1];s->skip_checks++;s->skip_mismatch+=h!=r22_witness[index];
  int64_t a=r22_align(h,fh,s->f),b=r22_align(z,fz,s->f);
  int64_t code=r22_add(s,a,b,ldexp((double)h,-fh)+ldexp((double)z,-fz),pos,index);
  if(pos==2&&index==0){s->source_h=h;s->source_z=z;s->source_fa=fh;s->source_fb=fz;}
  return i23_leave(code,s->f,l,pos,index);
}
#endif
#endif

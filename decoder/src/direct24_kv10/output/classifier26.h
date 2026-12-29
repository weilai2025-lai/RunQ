/* Consume the final normalized codes and the Q8 vocabulary rows. Use the classifier
 * coefficients for each group and keep the implemented tie order. Output is consumed
 * by the greedy token selector. */

#ifndef RUNQ_CLASSIFIER26_H
#define RUNQ_CLASSIFIER26_H
#include <assert.h>

static int c26_mode, c26_observe, c26_poison, c26_ready, c26_next;
static uint32_t *c26_coeff[3];
static const int c26_widths[3] = {16,24,32};
static uint64_t c26_calls, c26_n, c26_clips, c26_input_hash = 1469598103934665603ULL;
static uint64_t c26_score_hash[3] = {1469598103934665603ULL,1469598103934665603ULL,1469598103934665603ULL};
static uint64_t c26_top_changes[3], c26_old_changes[3], c26_poison_checks;
static double c26_error_max[3], c26_error_sum[3], c26_old_max[3], c26_old_sum[3];
static double c26_reference_min = 1e300, c26_reference_max = -1e300;
static double c26_scale_min = 1e300, c26_scale_max;
static int64_t c26_dot_min = INT64_MAX, c26_dot_max = INT64_MIN;
static __int128 c26_total_max[3], c26_product_max[3];
static int c26_example_present, c26_example_f, c26_example_bits;
static int32_t c26_example_input[64];
static int8_t c26_example_weight[64];
static int64_t c26_example_d[48];
static float c26_example_scales[48];
static uint32_t c26_example_c[3][48];
static __int128 c26_example_t[3];
static double c26_example_ref, c26_example_old;

static void c26_decimal(FILE *f, __int128 x) {
    char s[48]; int n=0; unsigned __int128 a=x<0?(unsigned __int128)(-x):(unsigned __int128)x;
    do { s[n++]=(char)('0'+a%10); a/=10; } while(a);
    fputc('"',f); if(x<0)fputc('-',f); while(n)fputc(s[--n],f); fputc('"',f);
}
static __int128 c26_abs(__int128 x) { return x<0?-x:x; }
static int64_t c26_dot(const int32_t *x, const int8_t *w) {
    int64_t d=0;
    for(int k=0;k<64;k++) d+=(int64_t)x[k]*w[k];
    return d;
}
static void c26_report(void) {
    const char *path=getenv("RUNQ_C26_OUTPUT"); if(!path || !c26_mode)return;
    FILE *f=fopen(path,"w"); if(!f){perror(path);exit(1);}
    fprintf(f,"{\"calls\":%llu,\"n\":%llu,\"clips\":%llu,\"poison_checks\":%llu,\"input_hash\":\"%llu\",\"dot_min\":%lld,\"dot_max\":%lld,\"reference_min\":%.17g,\"reference_max\":%.17g,\"scale_min\":%.17g,\"scale_max\":%.17g,\"candidates\":[",
      (unsigned long long)c26_calls,(unsigned long long)c26_n,(unsigned long long)c26_clips,(unsigned long long)c26_poison_checks,(unsigned long long)c26_input_hash,
      (long long)(c26_calls?c26_dot_min:0),(long long)(c26_calls?c26_dot_max:0),c26_observe?c26_reference_min:0,c26_observe?c26_reference_max:0,c26_scale_min,c26_scale_max);
    for(int b=0;b<3;b++){
      if(b)fputc(',',f);
      fprintf(f,"{\"bits\":%d,\"max_error\":%.17g,\"mean_error\":%.17g,\"vs25_max\":%.17g,\"vs25_mean\":%.17g,\"top1_vs_reference\":%llu,\"top1_vs25\":%llu,\"score_hash\":\"%llu\",\"max_product_code\":",c26_widths[b],c26_error_max[b],c26_n?c26_error_sum[b]/c26_n:0,c26_old_max[b],c26_n?c26_old_sum[b]/c26_n:0,(unsigned long long)c26_top_changes[b],(unsigned long long)c26_old_changes[b],(unsigned long long)c26_score_hash[b]);
      c26_decimal(f,c26_product_max[b]);fputs(",\"max_total_code\":",f);c26_decimal(f,c26_total_max[b]);fputc('}',f);
    }
    fprintf(f,"],\"example\":{\"present\":%s,\"pos\":2,\"vocabulary_row\":0,\"input_bits\":%d,\"input_f\":%d,\"reference\":%.17g,\"experiment25\":%.17g,\"input_codes\":[",c26_example_present?"true":"false",c26_example_bits,c26_example_f,c26_example_ref,c26_example_old);
    for(int k=0;k<64;k++)fprintf(f,"%s%d",k?",":"",c26_example_input[k]);
    fputs("],\"weight_codes\":[",f);for(int k=0;k<64;k++)fprintf(f,"%s%d",k?",":"",c26_example_weight[k]);
    fputs("],\"groups\":[",f);
    for(int g=0;g<48;g++)fprintf(f,"%s{\"d\":%lld,\"scale\":%.17g,\"c\":[%u,%u,%u]}",g?",":"",(long long)c26_example_d[g],(double)c26_example_scales[g],c26_example_c[0][g],c26_example_c[1][g],c26_example_c[2][g]);
    fputs("],\"totals\":[",f);for(int b=0;b<3;b++){if(b)fputc(',',f);c26_decimal(f,c26_example_t[b]);}
    fputs("]}}\n",f);fclose(f);
}
static int c26_enabled(void) {
    if(c26_ready)return c26_mode;
    c26_ready=1;
    c26_mode=getenv("RUNQ_C26_BITS")?atoi(getenv("RUNQ_C26_BITS")):0;
    c26_observe=getenv("RUNQ_C26_OBSERVE")?atoi(getenv("RUNQ_C26_OBSERVE")):0;
    c26_poison=getenv("RUNQ_C26_POISON")?atoi(getenv("RUNQ_C26_POISON")):0;
    if(!c26_mode)return 0;
    assert(c26_mode==16 || c26_mode==24 || c26_mode==32);
    const char *path=getenv("RUNQ_C26_TABLE"); assert(path);
    FILE *f=fopen(path,"rb");if(!f){perror(path);exit(1);}
    uint32_t h[4];assert(fread(h,4,4,f)==4);
    assert(h[0]==0x43323631 && h[1]==128256 && h[2]==48 && h[3]==3);
    size_t n=(size_t)h[1]*h[2];
    for(int b=0;b<3;b++){
      c26_coeff[b]=malloc(n*4);assert(c26_coeff[b]);
      assert(fread(c26_coeff[b],4,n,f)==n);
    }
    assert(fgetc(f)==EOF);fclose(f);atexit(c26_report);return c26_mode;
}
static void c26_classifier(float *logits, QuantizedTensor *w, int dim, int vocab, int pos) {
  double accel_started=accel_profile_start();
    assert(c26_mode && f25_mode && GS==64 && dim==3072 && vocab==128256);
    int32_t input[3072]; int bits=f25_formats[F25_OUTPUT].bits, frac=f25_formats[F25_OUTPUT].f;
    assert(bits<=24 && bits>=16);
    for(int k=0;k<dim;k++){
      int64_t a=f25_code[F25_OUTPUT][k];
      assert(a>=-(INT64_C(1)<<(bits-1)) && a<(INT64_C(1)<<(bits-1)));
      input[k]=(int32_t)a;
    }
    c26_input_hash=f25_hash(c26_input_hash,input,sizeof(input));
    int top[3]={0,0,0}, ref_top=0, old_top=0;
    __int128 best[3]={0,0,0}; double ref_best=-1e300;
    if(c26_observe)for(int row=1;row<vocab;row++)if(logits[row]>logits[old_top])old_top=row;
    const int64_t *dots=accel_dots(input,32,w->q,dim,vocab);
    int selected=(c26_mode-16)/8;
    for(int row=0;row<vocab;row++){
      __int128 totals[3]={0,0,0}; double reference=0;
      int example=(pos==2 && row==0 && !c26_example_present);
      for(int g=0;g<48;g++){
        size_t gi=(size_t)row*48+g;
        int64_t d=dots[gi];
        if(d<c26_dot_min)c26_dot_min=d;if(d>c26_dot_max)c26_dot_max=d;
        assert(d>=-(INT64_C(1)<<(bits+13)) && d<(INT64_C(1)<<(bits+13)));
        for(int b=0;b<3;b++)if(c26_observe || b==selected){
          __int128 product=(__int128)d*c26_coeff[b][gi];
          totals[b]+=product;
          if(c26_abs(product)>c26_product_max[b])c26_product_max[b]=c26_abs(product);
          if(example)c26_example_c[b][g]=c26_coeff[b][gi];
        }
        if(c26_observe)reference+=(double)d*(double)w->s[gi];
        if(c26_calls==0){double s=w->s[gi];if(s<c26_scale_min)c26_scale_min=s;if(s>c26_scale_max)c26_scale_max=s;}
        if(example){c26_example_d[g]=d;c26_example_scales[g]=w->s[gi];}
      }
      if(c26_observe){reference=ldexp(reference,-frac);if(reference>ref_best){ref_best=reference;ref_top=row;}
        if(reference<c26_reference_min)c26_reference_min=reference;if(reference>c26_reference_max)c26_reference_max=reference;}
      for(int b=0;b<3;b++)if(c26_observe || b==selected){
        __int128 bound=(__int128)1<<(bits+20+c26_widths[b]-1);
        /* Compare before converting to float. A tie keeps the earliest vocabulary ID. */
        if(totals[b]<-bound || totals[b]>=bound)c26_clips++;
        if(row==0 || totals[b]>best[b]){best[b]=totals[b];top[b]=row;}
        if(c26_abs(totals[b])>c26_total_max[b])c26_total_max[b]=c26_abs(totals[b]);
        c26_score_hash[b]=f25_hash(c26_score_hash[b],&totals[b],sizeof(totals[b]));
        if(c26_observe){
          double score=ldexp((double)totals[b],-frac-c26_widths[b]);
          double e=fabs(score-reference),old=fabs(score-logits[row]);
          c26_error_sum[b]+=e;if(e>c26_error_max[b])c26_error_max[b]=e;
          c26_old_sum[b]+=old;if(old>c26_old_max[b])c26_old_max[b]=old;
        }
        if(example)c26_example_t[b]=totals[b];
      }
      if(example){c26_example_present=1;c26_example_f=frac;c26_example_bits=bits;c26_example_ref=reference;c26_example_old=c26_observe?logits[row]:0;
        memcpy(c26_example_input,input,sizeof(c26_example_input));memcpy(c26_example_weight,w->q,64);}
      /* Float logits are diagnostics only; the sampler reads c26_next. */
      logits[row]=c26_poison?NAN:(float)ldexp((double)totals[selected],-frac-c26_mode);
      if(c26_poison)c26_poison_checks++;
    }
    c26_next=top[selected];c26_calls++;c26_n+=vocab;
    if(c26_observe)for(int b=0;b<3;b++){c26_top_changes[b]+=(top[b]!=ref_top);c26_old_changes[b]+=(top[b]!=old_top);}
    assert(!c26_clips);
  accel_profile_end(4,accel_started);
}
#endif

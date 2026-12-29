/* Earlier direct-input comparison only. The integrated direct path uses wo14_matmul
 * and its own coefficient plane. */

#ifndef RUNQ_WO_DIRECT24_PROBE_H
#define RUNQ_WO_DIRECT24_PROBE_H

/* Inputs retain experiment 12's per-layer binary point. Each weight group
   has its own scale, so scaling occurs before combining different groups. */
typedef struct { unsigned long long outputs, overflow; double abs_sum, max_abs; } WoDirectStats;
static WoDirectStats wo_direct_stats[28];
static const char *wo_direct_output;

static void wo_direct_matmul(float *out, QuantizedTensor *w, int n, int d, int layer) {
  const unsigned fraction = wv_formats[layer].fraction;
  WoDirectStats *s = &wo_direct_stats[layer];
  if (n != 3072 || n % 64 || fraction > 23) abort();
  for (int i=0; i<d; i++) {
    float value=0.0f;
    double reference=0.0;
    for (int j=0; j<n; j+=64) {
      int64_t sum=0;
      for (int k=0; k<64; k++) {
        int32_t q=wo13_codes[j+k];
        if (q < -8388608 || q > 8388607) abort();
        sum+=(int64_t)q*(int64_t)w->q[i*n+j+k];
      }
      if (sum < -(INT64_C(1)<<37) || sum > ((INT64_C(1)<<37)-1)) s->overflow++;
      float scale=w->s[(i*n+j)/64];
      value += ldexpf((float)sum,-(int)fraction)*scale;
      if (wo_direct_output) reference += ldexp((double)sum,-(int)fraction)*(double)scale;
    }
    out[i]=value;
    if (wo_direct_output) {
      double error=fabs((double)value-reference);
      s->outputs++;s->abs_sum+=error;if(error>s->max_abs)s->max_abs=error;
    }
  }
}

static void wo_direct_write(void) {
  FILE *f=fopen(wo_direct_output,"w");if(!f)abort();
  fputs("{\"rows\":[",f);
  for(int l=0;l<28;l++){
    WoDirectStats *s=&wo_direct_stats[l];
    fprintf(f,"%s{\"layer\":%d,\"outputs\":%llu,\"overflow\":%llu,\"abs_sum\":%.17g,\"max_abs\":%.17g}",
      l?",":"",l,s->outputs,s->overflow,s->abs_sum,s->max_abs);
  }
  fputs("]}\n",f);if(fclose(f))abort();
}

static void wo_direct_prepare(void) {
  wo_direct_output=getenv("RUNQ_WO_DIRECT_OUTPUT");
  if(wo_direct_output)atexit(wo_direct_write);
}
#endif

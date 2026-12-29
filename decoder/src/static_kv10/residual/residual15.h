/* Hold the wide Wo result and its fraction. Align the operand before addition; the
 * active sum and its limit are in residual22.h. */

#ifndef RUNQ_RESIDUAL15_H
#define RUNQ_RESIDUAL15_H
/* Connects the 14 accumulator and the unmodified skip, element for element. */
static __int128 res15_t[3072];
static int res15_ft, res15_b, res15_f[28];
typedef struct {
  uint64_t n, outside[3];
  double peak[3], esum, emax;
  float sample_x, sample_ref;
  int64_t sample_a, sample_b, sample_s;
  __int128 sample_t;
  int ft;
} Res15Layer;
static Res15Layer res15_rows[28];
static const char *res15_log;

static void res15_dec(FILE *f, __int128 t) {
  char buf[50]; int i=sizeof(buf);
  unsigned __int128 u=t<0?(unsigned __int128)-t:(unsigned __int128)t;
  buf[--i]=0; do { buf[--i]='0'+u%10; u/=10; } while(u);
  if(t<0) buf[--i]='-';
  fprintf(f,"\"%s\"",buf+i);
}
static void res15_write(void) {
  FILE *f=fopen(res15_log,"w"); if(!f) abort();
  fputs("[",f);
  for(int l=0;l<28;l++){
    Res15Layer *s=&res15_rows[l];
    fprintf(f,"%s{\"layer\":%d,\"n\":%llu,\"peak\":[%.17g,%.17g,%.17g],\"outside\":[%llu,%llu,%llu],\"error_sum\":%.17g,\"error_max\":%.17g,\"sample\":{\"x\":%.17g,\"wo_fraction\":%d,\"T\":",l?",":"",l,(unsigned long long)s->n,s->peak[0],s->peak[1],s->peak[2],(unsigned long long)s->outside[0],(unsigned long long)s->outside[1],(unsigned long long)s->outside[2],s->esum,s->emax,s->sample_x,s->ft);
    res15_dec(f,s->sample_t);
    fprintf(f,",\"x_code\":%lld,\"wo_code\":%lld,\"sum_code\":%lld,\"ref\":%.17g}}",(long long)s->sample_a,(long long)s->sample_b,(long long)s->sample_s,s->sample_ref);
  }
  fputs("]\n",f); if(fclose(f))abort();
}
static void res15_prepare(void) {
  const char *p=getenv("RUNQ_RES15_FORMAT");
  if(p){
    FILE *f=fopen(p,"r"); if(!f || fscanf(f,"%d",&res15_b)!=1 || (res15_b!=16&&res15_b!=24&&res15_b!=32))abort();
    for(int l=0;l<28;l++) if(fscanf(f,"%d",res15_f+l)!=1||res15_f[l]<0||res15_f[l]>=res15_b)abort();
    fclose(f);
  }
  res15_log=getenv("RUNQ_RES15_STATS"); if(res15_log)atexit(res15_write);
}
static int64_t res15_align(__int128 t,int shift) {
  __int128 a=t<0?-t:t;
  a=shift>0?(a+((__int128)1<<(shift-1)))>>shift:a<<(-shift);
  if(a>INT64_MAX)abort();
  return t<0?-(int64_t)a:(int64_t)a;
}
static float res15_add(float x,int i,int l) {
  Res15Layer *s=res15_rows+l;
  double wo=ldexp((double)res15_t[i],-res15_ft);
  float ref=0;
  if(res15_log || !res15_b)
    ref=x+ldexpf((float)res15_t[i],-res15_ft);
  int64_t a=0,b=0,z=0;
  float result=ref;
  if(res15_b){
    int f=res15_f[l];
    int64_t low=-(INT64_C(1)<<(res15_b-1)),high=-low-1;
    a=llround(ldexp((double)x,f)); b=res15_align(res15_t[i],res15_ft-f);
    int64_t *lanes[]={&a,&b,&z};
    for(int k=0;k<3;k++){
      if(k==2)z=a+b;
      if(*lanes[k]<low||*lanes[k]>high){
        s->outside[k]++; *lanes[k]=*lanes[k]<low?low:high;
      }
    }
    result=ldexpf((float)z,-f);
  }
  if(res15_log){
    double vals[]={fabs(x),fabs(wo),fabs((double)x+wo)};
    for(int k=0;k<3;k++)if(vals[k]>s->peak[k])s->peak[k]=vals[k];
    double err=fabs((double)result-ref);s->esum+=err;if(err>s->emax)s->emax=err;
    if(!s->n){s->sample_x=x;s->ft=res15_ft;s->sample_t=res15_t[i];s->sample_a=a;s->sample_b=b;s->sample_s=z;s->sample_ref=ref;}
    s->n++;
  }
  return result;
}
#endif

/* Define the FFN normalization input and the earlier skip path. With mask 3 the
 * active first residual is r22_first; its output fills h17_rms. */

/* The activation slot holds h as an int32 until the W2 result is ready. */
static int16_t h17_rms[3072];
static int32_t h17_witness[3072]; /* diagnostic reads only */
static int h17_active;
static FILE *h17_probe;
typedef struct {
    uint64_t n,diff,delta,max_delta,clip,a_clip,b_clip,h_clip,skip_n,skip_diff;
    int64_t low,high,qlow,qhigh,h,q,old;
    int pos,index,have,diff_sample,f,rf;
} H17Row;
static H17Row h17_rows[28];
static int32_t h17_clip(int64_t v) {return v<INT32_MIN?INT32_MIN:v>INT32_MAX?INT32_MAX:(int32_t)v;}
static int32_t h17_read(const float *p){int32_t v;memcpy(&v,p,sizeof(v));return v;}
static void h17_prepare(void){
    const char *path=getenv("RUNQ_H17_PROBE");
    if(path && !(h17_probe=fopen(path,"w")))abort();
}
static void h17_finish(void){
    if(!h17_probe)return;
    for(int l=0;l<28;l++){H17Row r=h17_rows[l];
        fprintf(h17_probe,"%d %llu %llu %llu %llu %llu %llu %llu %llu %llu %llu %lld %lld %lld %lld %lld %lld %lld %d %d %d %d\n",
          l,r.n,r.diff,r.delta,r.max_delta,r.clip,r.a_clip,r.b_clip,r.h_clip,r.skip_n,r.skip_diff,
          (long long)r.low,(long long)r.high,(long long)r.qlow,(long long)r.qhigh,(long long)r.h,(long long)r.q,(long long)r.old,r.pos,r.index,r.f,r.rf);
    }if(fclose(h17_probe))abort();
}
static void h17_first(float *x,int dim,int l,int pos){
    RmsnormComputeQuantState *s=rmsnorm_computeq_state_for_block("ffn_rmsnorm_compute",0);
    if(!s || !s->enabled || !RMSNORM_RTL.enabled || dim!=3072 || res15_b!=32 || TRACE.enabled)abort();
    int f=res15_f[l],rf=fixedq_fractional_bits(s->input_step[l]),sh=s->scale_shift[l];
    if(sh || f-rf!=16 || llround(s->input_min[l]/s->input_step[l])!=INT16_MIN ||
        llround(s->input_max[l]/s->input_step[l])!=INT16_MAX)abort();
    H17Row *r=h17_rows+l;
    for(int j=0;j<dim;j++){
        int64_t a=l?llround(ldexp((double)x[j],f)):emb_skip[j];
        int64_t b=res15_align(res15_t[j],res15_ft-f);
        int64_t sum=(int64_t)h17_clip(a)+h17_clip(b);
        int32_t h=h17_clip(sum); memcpy(x+j,&h,sizeof(h));
        int64_t raw=res15_align(h,f-rf);
        int16_t q=raw<INT16_MIN?INT16_MIN:raw>INT16_MAX?INT16_MAX:(int16_t)raw;
        h17_rms[j]=q;
        if(h17_probe){
            int64_t old=fixedq_code_from_float(ldexpf((float)h,-f),s->input_step[l],s->input_min[l],s->input_max[l]);
            uint64_t d=llabs((int64_t)q-old);
            if(!r->n||h<r->low)r->low=h;if(!r->n||h>r->high)r->high=h;
            if(!r->n||q<r->qlow)r->qlow=q;if(!r->n||q>r->qhigh)r->qhigh=q;
            r->n++;r->diff+=d!=0;r->delta+=d;if(d>r->max_delta)r->max_delta=d;
            r->clip+=q!=raw;r->a_clip+=a!=h17_clip(a);r->b_clip+=b!=h17_clip(b);r->h_clip+=h!=sum;
            h17_witness[j]=h;
            if(!r->have || (d && !r->diff_sample) || (!r->diff_sample && !r->h && h)){
                r->have=1;r->diff_sample=d!=0;r->h=h;r->q=q;r->old=old;r->f=f;r->rf=rf;r->pos=pos;r->index=j;
            }
        }
    }
    h17_active=1;
}
static float h17_skip(const float *slot,int l,int j){
    int32_t h=h17_read(slot);
    if(h17_probe){h17_rows[l].skip_n++;h17_rows[l].skip_diff+=h!=h17_witness[j];}
    return ldexpf((float)h,-res15_f[l]);
}

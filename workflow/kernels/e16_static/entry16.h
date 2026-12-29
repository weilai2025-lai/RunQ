/* x's original 32-bit storage holds signed fixed-point codes until the add. */
static int16_t e16_rms[3072];
static int e16_active;
static const char *e16_log;
typedef struct {
    uint64_t n, different, abs_sum, max_diff, entry_clip, rms_clip, skip_diff, sum_clip, wo_clip;
    int f, rf, preshift, index, pos;
    double x;
    int64_t a, old, now;
    int sampled, found_difference;
} E16Row;
static E16Row e16_rows[28];
static int32_t e16_read(const float *slot) {
    int32_t a; memcpy(&a,slot,sizeof(a)); return a;
}
static void e16_enter(float *x,int size,int layer,int pos) {
    RmsnormComputeQuantState *s=rmsnorm_computeq_state_for_block("att_rmsnorm_compute",0);
    if (!s || !s->enabled || !RMSNORM_RTL.enabled || size!=3072 || res15_b!=32) abort();
    int f=res15_f[layer], rf=fixedq_fractional_bits(s->input_step[layer]), sh=s->scale_shift[layer];
    if (rf<0 || f-rf+sh<0 || f-rf+sh>62) abort();
    int64_t lo=llround(s->input_min[layer]/s->input_step[layer]), hi=llround(s->input_max[layer]/s->input_step[layer]);
    if(lo<INT16_MIN || hi>INT16_MAX)abort();
    E16Row *r=e16_rows+layer;
    for(int j=0;j<size;j++){
        float input=x[j];int64_t raw=llround(ldexp((double)input,f));
        int32_t code=raw<INT32_MIN?INT32_MIN:raw>INT32_MAX?INT32_MAX:(int32_t)raw;
        memcpy(x+j,&code,sizeof(code));
        int64_t aligned=res15_align(code,f-rf+sh);
        e16_rms[j]=aligned<lo?lo:aligned>hi?hi:aligned;
        if(e16_log){
            int64_t old=fixedq_code_from_float(ldexpf(input,-sh),s->input_step[layer],s->input_min[layer],s->input_max[layer]);
            uint64_t d=llabs(e16_rms[j]-old);
            r->n++; r->different+=d!=0;r->abs_sum+=d;if(d>r->max_diff)r->max_diff=d;
            r->entry_clip+=raw!=code;r->rms_clip+=aligned!=e16_rms[j];
            r->skip_diff+=e16_read(x+j)!=(raw<INT32_MIN?INT32_MIN:raw>INT32_MAX?INT32_MAX:raw);
            if(!r->sampled || (d&&!r->found_difference)){
                r->sampled=1;r->found_difference=d!=0;r->pos=pos;r->index=j;r->x=input;
                r->a=code;r->old=old;r->now=e16_rms[j];r->f=f;r->rf=rf;r->preshift=sh;
            }
        }
    }
    e16_active=1;
}
static float e16_add(const float *slot,int j,int l) {
    const int f=res15_f[l];int64_t a=e16_read(slot),b=res15_align(res15_t[j],res15_ft-f);
    if(b<INT32_MIN||b>INT32_MAX){e16_rows[l].wo_clip++;b=b<0?INT32_MIN:INT32_MAX;}
    int64_t z=a+b;
    if(z<INT32_MIN||z>INT32_MAX){e16_rows[l].sum_clip++;z=z<0?INT32_MIN:INT32_MAX;}
    return ldexpf((float)z,-f);
}
static void e16_write(void){
    FILE *f=fopen(e16_log,"w");if(!f)abort();fputs("[",f);
    for(int l=0;l<28;l++){
        E16Row r=e16_rows[l];
        fprintf(f,"%s{\"layer\":%d,\"n\":%llu,\"different\":%llu,\"abs_sum\":%llu,\"max_diff\":%llu,\"entry_clip\":%llu,\"rms_clip\":%llu,\"skip_diff\":%llu,\"sum_clip\":%llu,\"wo_clip\":%llu,\"sample\":{\"pos\":%d,\"index\":%d,\"x\":%.17g,\"code\":%lld,\"old\":%lld,\"now\":%lld,\"f\":%d,\"rf\":%d,\"pre\":%d}}",
        l?",":"",l,r.n,r.different,r.abs_sum,r.max_diff,r.entry_clip,r.rms_clip,r.skip_diff,r.sum_clip,r.wo_clip,r.pos,r.index,r.x,r.a,r.old,r.now,r.f,r.rf,r.preshift);
    }
    fputs("]\n",f);if(fclose(f))abort();
}

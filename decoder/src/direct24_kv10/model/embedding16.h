/* Read the vocabulary row selected by the input ID. Produce the narrow RMS input and
 * the separate residual operand from the same product, not by rounding one into the
 * other. */

/* Layer 0 only: two independent nearest-rounding operations on one exact product. */
static uint64_t *emb_scale;
static int emb_f, emb_active;
static int16_t emb_rms[3072];
static int32_t emb_skip[3072];
static int64_t emb_skip_unclipped[3072];
static unsigned long long emb_n, emb_rd, emb_sd, emb_rm, emb_sm, emb_rc, emb_sc, emb_wc, emb_hc;
static const char *emb_log;
static FILE *emb_trace;

static void emb_finish(void) {
    if (emb_trace) {
        fprintf(emb_trace,"total %llu %llu %llu %llu %llu %llu %llu %llu %llu\n",
            emb_n,emb_rd,emb_sd,emb_rm,emb_sm,emb_rc,emb_sc,emb_wc,emb_hc);
        fclose(emb_trace);
    }
    free(emb_scale);
}
static void emb_load(int vocab,int dim) {
    if (dim!=3072 || GS!=64) abort();
    const char *path=getenv("RUNQ_EMB16_COEFFICIENTS");
    FILE *fp=path?fopen(path,"rb"):NULL;
    uint32_t header[4];size_t count=(size_t)vocab*dim/GS;
    if(!fp || fread(header,sizeof *header,4,fp)!=4 || header[0]!=0x454d4231 ||
       header[1]!=count || header[2]<31 || header[2]>48 || header[3]!=64)abort();
    emb_f=header[2];emb_scale=malloc(count*sizeof *emb_scale);
    if(!emb_scale || fread(emb_scale,sizeof *emb_scale,count,fp)!=count || fgetc(fp)!=EOF)abort();
    fclose(fp);emb_log=getenv("RUNQ_EMB16_TRACE");
    if(emb_log && !(emb_trace=fopen(emb_log,"w")))abort();
    atexit(emb_finish);
}
static int64_t emb_round(int64_t p,int shift) {
    if(!shift)return p;
    int64_t a=p<0?-p:p;
    a=(a+(INT64_C(1)<<(shift-1)))>>shift;
    return p<0?-a:a;
}
static void emb_token(QuantizedTensor *qt,int tok,int pos) {
    size_t base=(size_t)tok*3072;
    for(int j=0;j<3072;j++){
        size_t k=base+j;
        int q=qt->q[k];int64_t c=emb_scale[k/64], p=q*c;
        int64_t a=emb_round(p,emb_f-15),b=emb_round(p,emb_f-31);
        emb_rc+=a<INT16_MIN||a>INT16_MAX; emb_sc+=b<INT32_MIN||b>INT32_MAX;
        emb_rms[j]=a<INT16_MIN?INT16_MIN:a>INT16_MAX?INT16_MAX:a;
        emb_skip_unclipped[j]=b;
        emb_skip[j]=b<INT32_MIN?INT32_MIN:b>INT32_MAX?INT32_MAX:b;
        if(emb_trace){
            float origin=(float)q*qt->s[k/64]; /* Isolated Experiment 15 observer. */
            int64_t ra=llround(ldexp((double)origin,15)),rb=llround(ldexp((double)origin,31));
            ra=ra<INT16_MIN?INT16_MIN:ra>INT16_MAX?INT16_MAX:ra;
            rb=rb<INT32_MIN?INT32_MIN:rb>INT32_MAX?INT32_MAX:rb;
            unsigned long long da=llabs(emb_rms[j]-ra),db=llabs(emb_skip[j]-rb);
            if(!emb_n || (da&&!emb_rd) || (db&&!emb_sd) || (pos==2&&j==0))
                fprintf(emb_trace,"sample %d %d %d %d %.17g %lld %lld %d %d %lld %lld\n",
                    tok,pos,j,q,(double)qt->s[k/64],(long long)c,(long long)p,emb_rms[j],emb_skip[j],(long long)ra,(long long)rb);
            emb_n++;emb_rd+=da!=0;emb_sd+=db!=0;if(da>emb_rm)emb_rm=da;if(db>emb_sm)emb_sm=db;
        }
    }
    emb_active=1;
}

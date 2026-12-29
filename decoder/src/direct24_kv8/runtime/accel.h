/* Dispatch independent dot products over rows. Preserve order within each group and
 * in the following reduction. CPU threading is not a requirement for an RTL
 * multiplier count. */

#ifndef RUNQ28_ACCEL_H
#define RUNQ28_ACCEL_H
#include <dispatch/dispatch.h>
#include <stdint.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(RUNQ_ACCEL_NEON_DOT32) && defined(__aarch64__)
#include <arm_neon.h>
#endif

/* Scheduling only: workers own complete, independent output rows. Within each
 * row, groups retain their original accumulation order. Diagnostic reductions
 * across rows and output quantizers remain in the serial caller. Optional
 * floating-point calculations reproduce existing diagnostic references only;
 * they do not replace the selected fixed-point path.
 * The scratch buffers are reused; even the classifier needs less than 64 MiB.
 * Calls are synchronous and must not be nested or invoked concurrently. */
typedef struct {
    const void *input;
    const int8_t *weights;
    int64_t *sums;
    int columns, rows, input_bits, chunks;
    const uint32_t *coefficients[3];
    int coefficient_count, total_bits, input_fraction;
    const float *weight_scales, *input_scales;
    int64_t *totals64;
    __int128 (*totals128)[3];
    double *references;
    float *float_outputs;
} AccelDots;
static int accel_threads;
static int accel_skip_classifier;
static int accel_compact(void) {
    static int ready, enabled;
    if(!ready){
        ready=1;const char *s=getenv("RUNQ_ACCEL_COMPACT");
        enabled=s&&!strcmp(s,"1");
        if(enabled&&(getenv("RUNQ_F18_OUTPUT")||getenv("RUNQ_W20_OUTPUT"))){
            fprintf(stderr,"compact mode cannot supply full F18/W20 error diagnostics\n");exit(2);
        }
    }
    return enabled;
}
static int64_t *accel_buffer;
static size_t accel_capacity;
static int64_t *accel_totals64;
static __int128 (*accel_totals128)[3];
static double *accel_references;
static size_t accel_row_capacity;

static double accel_now(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}
static double accel_profile_seconds[7];
static uint64_t accel_profile_calls[7];
static void accel_profile_report(void) {
    const char *names[]={"matmul_reference","QKV_W1_W3","W2_including_reference",
                         "Wo","classifier","weighted_V", "attention_heads"};
    for(int i=0;i<7;i++) fprintf(stderr,"ACCEL_PROFILE %s %.6f %llu\n",
      names[i],accel_profile_seconds[i],(unsigned long long)accel_profile_calls[i]);
}
static double accel_profile_start(void) {
    static int ready,enabled;
    if(!ready){ready=1;enabled=getenv("RUNQ_ACCEL_PROFILE")!=NULL;
        if(enabled)atexit(accel_profile_report);}
    return enabled?accel_now():0;
}
static void accel_profile_end(int index,double start) {
    if(start){accel_profile_seconds[index]+=accel_now()-start;accel_profile_calls[index]++;}
}
static int accel_thread_count(void) {
    if (!accel_threads) {
        const char *s = getenv("RUNQ_ACCEL_THREADS");
        char *end = NULL;
        long n = s ? strtol(s, &end, 10) : 1;
        if ((s && (!*s || *end)) || n < 1 || n > 14) abort();
        accel_threads = (int)n;
    }
    return accel_threads;
}
static inline int64_t accel_dot32_64(const int32_t *x, const int8_t *w) {
#if defined(RUNQ_ACCEL_NEON_DOT32) && defined(__aarch64__)
    /* Widen before multiplying, never truncate to a 32-bit product. Even
     * 64 worst-case int32-by-int8 products have magnitude <= 2^44, so the
     * vector lanes and their final sum fit exactly in int64. Regrouping these
     * integer additions changes no bits: no rounding or saturation happens
     * inside this 64-item group. Scale application and group order are unchanged. */
    int64x2_t a=vdupq_n_s64(0),b=a,c=a,d=a;
    for(int k=0;k<64;k+=8){
        int16x8_t weights=vmovl_s8(vld1_s8(w+k));
        int32x4_t low=vmovl_s16(vget_low_s16(weights));
        int32x4_t high=vmovl_s16(vget_high_s16(weights));
        int32x4_t first=vld1q_s32(x+k),second=vld1q_s32(x+k+4);
        a=vmlal_s32(a,vget_low_s32(first),vget_low_s32(low));
        b=vmlal_s32(b,vget_high_s32(first),vget_high_s32(low));
        c=vmlal_s32(c,vget_low_s32(second),vget_low_s32(high));
        d=vmlal_s32(d,vget_high_s32(second),vget_high_s32(high));
    }
    return vaddvq_s64(vaddq_s64(vaddq_s64(a,b),vaddq_s64(c,d)));
#else
    int64_t sum=0;
    for(int k=0;k<64;k++)sum+=(int64_t)x[k]*(int64_t)w[k];
    return sum;
#endif
}
static void accel_dot_chunk(void *opaque, size_t chunk) {
    AccelDots *job = opaque;
    int first = (int)((int64_t)job->rows * chunk / job->chunks);
    int end = (int)((int64_t)job->rows * (chunk + 1) / job->chunks);
    int groups = job->columns / 64;
    for (int row = first; row < end; row++) {
        int64_t total64=0;
        __int128 total128[3]={0,0,0};
        double reference=0;
        float float_value=0;
        for (int g = 0; g < groups; g++) {
            size_t gi = (size_t)row * groups + g;
            const int8_t *w = job->weights + gi * 64;
            int64_t sum = 0;
            if (job->input_bits == 8) {
                const int8_t *x = (const int8_t *)job->input + g * 64;
                /* All 64 signed-int8 products fit within signed 32 bits. */
                int32x4_t z = vdupq_n_s32(0);
                for (int k=0;k<64;k+=16)
                    z=vdotq_s32(z,vld1q_s8(x+k),vld1q_s8(w+k));
                sum=vaddvq_s32(z);
            } else {
                const int32_t *x = (const int32_t *)job->input + g * 64;
                sum=accel_dot32_64(x,w);
            }
            job->sums[gi] = sum;
            if(job->total_bits==64)
                total64+=sum*(int64_t)job->coefficients[0][gi];
            if(job->total_bits==128)
                for(int c=0;c<job->coefficient_count;c++)
                    total128[c]+=(__int128)sum*job->coefficients[c][gi];
            if(job->references)
                reference+=ldexp((double)sum,-job->input_fraction)*(double)job->weight_scales[gi];
            if(job->float_outputs)
                float_value+=((float)(int32_t)sum)*job->weight_scales[gi]*job->input_scales[g];
        }
        if(job->totals64)job->totals64[row]=total64;
        if(job->totals128)for(int c=0;c<3;c++)job->totals128[row][c]=total128[c];
        if(job->references)job->references[row]=reference;
        if(job->float_outputs)job->float_outputs[row]=float_value;
    }
}
static const int64_t *accel_compute(const void *input, int input_bits,
                                const int8_t *weights, int columns, int rows,
                                const uint32_t *const *coefficients, int coefficient_count,
                                int total_bits, const float *weight_scales,
                                int input_fraction, const float *input_scales,
                                float *float_outputs) {
    if (columns <= 0 || columns % 64 || rows <= 0 ||
        (input_bits != 8 && input_bits != 32)) abort();
    size_t count = (size_t)rows * (columns / 64);
    if (count > accel_capacity) {
        int64_t *new_buffer = realloc(accel_buffer, count * sizeof(int64_t));
        if (!new_buffer) abort();
        accel_buffer = new_buffer;
        accel_capacity = count;
    }
    if((size_t)rows>accel_row_capacity){
        accel_totals64=realloc(accel_totals64,(size_t)rows*sizeof(*accel_totals64));
        accel_totals128=realloc(accel_totals128,(size_t)rows*sizeof(*accel_totals128));
        accel_references=realloc(accel_references,(size_t)rows*sizeof(*accel_references));
        if(!accel_totals64||!accel_totals128||!accel_references)abort();
        accel_row_capacity=(size_t)rows;
    }
    AccelDots job = {.input=input,.weights=weights,.sums=accel_buffer,
        .columns=columns,.rows=rows,.input_bits=input_bits,.chunks=accel_thread_count(),
        .coefficient_count=coefficient_count,.total_bits=total_bits,
        .input_fraction=input_fraction,.weight_scales=weight_scales,.input_scales=input_scales,
        .totals64=total_bits==64?accel_totals64:NULL,
        .totals128=total_bits==128?accel_totals128:NULL,
        .references=weight_scales&&!float_outputs?accel_references:NULL,
        .float_outputs=float_outputs};
    for(int c=0;c<coefficient_count;c++)job.coefficients[c]=coefficients[c];
    if (job.chunks == 1) accel_dot_chunk(&job, 0);
    else dispatch_apply_f((size_t)job.chunks,
            dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0),
            &job, accel_dot_chunk);
    return accel_buffer;
}
static const int64_t *accel_dots(const void *input, int input_bits,
                                const int8_t *weights, int columns, int rows) {
    return accel_compute(input,input_bits,weights,columns,rows,NULL,0,0,NULL,0,NULL,NULL);
}
#endif

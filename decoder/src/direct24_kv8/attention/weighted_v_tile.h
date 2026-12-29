/* Tile the reduction across value lanes while preserving position order for every
 * lane. Commit each head result to the correct slice of the Wo input. */

#ifndef RUNQ_ACCEL_WEIGHTED_V_TILE_H
#define RUNQ_ACCEL_WEIGHTED_V_TILE_H
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
  int ready;
  int64_t dot[128], product_max[128], prefix_max[128];
  uint64_t outside[128];
  float reference[128];
} WVWork;
static WVWork wv_work[24];

/* Visit contiguous elements at each position instead of rereading a strided
 * cache 128 times. Every output still sees t=0,1,... in exactly that order.
 * No rounding, saturation or fixed-point format changes happen here.
 * At <=8192 positions, even uint32 weights times signed int16 values sum
 * within int64. The narrower experiment bounds are checked independently.
 */
static void wv_original(WVWork *work, const uint32_t *weights,
    const int16_t *codes, const float *att, const float *cache,
    int count, int observe, int kv_bits) {
  if (count < 1 || count > 8192 || kv_bits < 8 || kv_bits > 16) abort();
  memset(work, 0, sizeof(*work));
  for (int t = 0; t < count; t++) {
    const int16_t *v = codes + t * 1024;
    const float *values = cache + t * 1024;
    for (int i = 0; i < 128; i++) {
      int64_t product = (int64_t)weights[t] * v[i];
      work->dot[i] += product;
      if (observe) {
        float p = att[t] * values[i];
        work->reference[i] += p;
        if (llabs(product) > work->product_max[i]) work->product_max[i] = llabs(product);
        if (llabs(work->dot[i]) > work->prefix_max[i]) work->prefix_max[i] = llabs(work->dot[i]);
        if (product < -((int64_t)1 << (31 + kv_bits)) || product >= ((int64_t)1 << (31 + kv_bits)) ||
            work->dot[i] < -((int64_t)1 << (43 + kv_bits)) || work->dot[i] >= ((int64_t)1 << (43 + kv_bits))) work->outside[i]++;
      }
    }
  }
  work->ready = 1;
}
static void wv_accel_reduce(WVWork *work, const uint32_t *weights,
    const int16_t *codes, const float *att, const float *cache,
    int count, int observe, int kv_bits) {
  if(count<1 || count>8192 || kv_bits<8 || kv_bits>16) abort();
  if(!observe) return wv_original(work,weights,codes,att,cache,count,observe,kv_bits);
  memset(work,0,sizeof(*work));
  for(int j=0;j<count;j+=32) {
    int limit=j+32<count?j+32:count;
    for(int i=0;i<128;i+=8){
      int64x2_t dot[4],ma[4],mp[4];
      for(int k=0;k<4;k++){
        dot[k]=vld1q_s64(work->dot+i+2*k);
        ma[k]=vld1q_s64(work->product_max+i+2*k);
        mp[k]=vld1q_s64(work->prefix_max+i+2*k);
      }
      float32x4_t r0=vld1q_f32(work->reference+i), r1=vld1q_f32(work->reference+i+4);
      for(int t=j;t<limit;t++){
        // Softmax emits at most 2^30. Every product and sum fits int64.
        if(weights[t]>INT32_MAX) return wv_original(work,weights,codes,att,cache,count,observe,kv_bits);
        int off=t*1024+i;
        int16x8_t v=vld1q_s16(codes+off);
        int32x4_t lo=vmovl_s16(vget_low_s16(v)),hi=vmovl_s16(vget_high_s16(v));
        int32x2_t w=vdup_n_s32((int32_t)weights[t]);
        int64x2_t p[4]={vmull_s32(vget_low_s32(lo),w),vmull_s32(vget_high_s32(lo),w),
                        vmull_s32(vget_low_s32(hi),w),vmull_s32(vget_high_s32(hi),w)};
        for(int k=0;k<4;k++){
          dot[k]=vaddq_s64(dot[k],p[k]);
          int64x2_t a=vabsq_s64(p[k]),b=vabsq_s64(dot[k]);
          ma[k]=vbslq_s64(vcgtq_s64(a,ma[k]),a,ma[k]);
          mp[k]=vbslq_s64(vcgtq_s64(b,mp[k]),b,mp[k]);
        }
        float32x4_t a=vmulq_n_f32(vld1q_f32(cache+off),att[t]);
        float32x4_t b=vmulq_n_f32(vld1q_f32(cache+off+4),att[t]);
        r0=vaddq_f32(r0,a); r1=vaddq_f32(r1,b);
      }
      for(int k=0;k<4;k++){
        vst1q_s64(work->dot+i+2*k,dot[k]);
        vst1q_s64(work->product_max+i+2*k,ma[k]);
        vst1q_s64(work->prefix_max+i+2*k,mp[k]);
      }
      vst1q_f32(work->reference+i,r0); vst1q_f32(work->reference+i+4,r1);
    }
  }
  for(int i=0;i<128;i++)
    if(work->product_max[i]>=(INT64_C(1)<<(31+kv_bits)) || work->prefix_max[i]>=(INT64_C(1)<<(43+kv_bits)))
      return wv_original(work,weights,codes,att,cache,count,observe,kv_bits);
  work->ready=1;
}

#endif

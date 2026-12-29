/* The current query addresses earlier K rows. Head h reads KV head h/3. Compute
 * scores, normalize the prefix, then combine V. Parallel work must finish before Wo
 * consumes the joined vector. */

/* Scheduling-only acceleration of the frozen integer Attention path.
 * Independent heads have disjoint score/softmax statistics. Weighted-V's
 * shared layer statistics are committed later, in the original head order.
 * Each individual dot product and FP32 diagnostic keeps its original order.
 */
typedef struct {
  int layer, pos, seq_len, chunks;
  const float *q, *keys, *values;
  float *att;
} AccelAttentionJob;

static void accel_attention_chunk(void *context, size_t chunk) {
  AccelAttentionJob *job = context;
  int begin = 24 * chunk / job->chunks;
  int end = 24 * (chunk + 1) / job->chunks;
  for (int h = begin; h < end; h++) {
    /* Each group of three query heads shares one KV head. KV storage advances by 1024
     * elements per position. */
    const float *q = job->q + h * 128;
    float *att = job->att + h * job->seq_len;
    float factor = 1.0f / sqrtf(128);

    int t=0;
    if(attention_bits==24 && attention_observe){
      const int64_t *qc=attention_q_codes+h*128;
      const int16_t *base=attention_k_codes+(size_t)job->layer*attention_seq_len*1024+(h/3)*128;
      const float *kb=job->keys+(h/3)*128;
      for(;t+3<=job->pos;t+=4){
        int64_t dots[4]={0}, ma[4]={0}, mp[4]={0};
        float refs[4]={0};
        for(int i=0;i<128;i++){
          #pragma clang loop unroll(full)
          for(int j=0;j<4;j++){
            int index=(t+j)*1024+i;
            int64_t prod=qc[i]*(int64_t)base[index];
            dots[j]+=prod;
            if(llabs(prod)>ma[j])ma[j]=llabs(prod);
            if(llabs(dots[j])>mp[j])mp[j]=llabs(dots[j]);
            float p=q[i]*kb[index]; refs[j]+=p;
          }
        }
        for(int j=0;j<4;j++)
          att[t+j]=local_score_finish(q,kb+(t+j)*1024,job->layer,h,job->pos,t+j,refs[j]*factor,
                                      dots[j],ma[j],mp[j]);
      }
    }
    for (;t <= job->pos; t++) {
      const float *k = job->keys + t * 1024 + (h / 3) * 128;
      float reference = 0;
      if (attention_observe) {
        for (int i = 0; i < 128; i++) {
          float product = q[i] * k[i];
          reference += product;
        }
        reference *= factor;
      }
      att[t] = attention_integer_score(q, k, job->layer, h, job->pos, t, reference);
    }
    soft_apply(att, job->pos + 1, job->layer, h);
    const int16_t *codes = wv_cache + (size_t)job->layer * wv_seq_len * 1024 + (h / 3) * 128;
    wv_accel_reduce(&wv_work[h], weighted_v_weight_codes[h], codes, att,
                    job->values + (h / 3) * 128, job->pos + 1,
                    wv_output != NULL, kv27_bits);
  }
}

static void accel_attention_heads(float *out, float *att, const float *q,
    const float *keys, const float *values, int layer, int pos, int seq_len) {
  AccelAttentionJob job = {layer, pos, seq_len, accel_thread_count(), q, keys, values, att};
  /* Initialize profiling on the caller, never from simultaneous workers. */
  double started = accel_profile_start();
  if (job.chunks == 1) accel_attention_chunk(&job, 0);
  else dispatch_apply_f(job.chunks,
      dispatch_get_global_queue(DISPATCH_QUEUE_PRIORITY_DEFAULT, 0),
      &job, accel_attention_chunk);
  /* The workers have joined. Shared reductions retain head/index ordering. */
  for (int h = 0; h < 24; h++)
    wv_apply(out + h * 128, att + h * seq_len, values + (h / 3) * 128, layer, h, pos);
  accel_profile_end(6, started);
}

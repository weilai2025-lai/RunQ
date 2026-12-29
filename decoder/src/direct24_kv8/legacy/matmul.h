/* Reference matrix routines. The active QKV and W1/W3 kernels are in
 * projection/integer_group_sum.h. */

void matmul(float *xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
  double accel_started=accel_profile_start();
  if(GS!=64)abort();
  accel_compute(x->q,8,w->q,n,d,NULL,0,0,w->s,0,x->s,xout);
  accel_profile_end(0,accel_started);
}

QKVMatmulStats matmul_qkv_profiled(float *xout, QuantizedTensor *x,
                                   QuantizedTensor *w, int n, int d) {
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows) {
    fprintf(stderr, "malloc failed for QKV matmul profile rows\n");
    exit(EXIT_FAILURE);
  }

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    TraceStats acc_stats = trace_empty_stats();
    TraceStats scale_product_stats = trace_empty_stats();
    TraceStats group_value_stats = trace_empty_stats();
    TraceStats w_scale_stats = trace_empty_stats();
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      int32_t stored_ival = qkv_accumulator_store_apply(ival);
      float weight_scale = w->s[(in + j) / GS];
      float input_scale = x->s[j / GS];
      float scale_product = weight_scale * input_scale;
      float group_value = ((float)stored_ival) * scale_product;
      trace_stats_add(&acc_stats, (float)stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      val += group_value;
      ival = 0;
    }

    xout[i] = val;
    acc_rows[i] = acc_stats;
    scale_product_rows[i] = scale_product_stats;
    group_value_rows[i] = group_value_stats;
    w_scale_rows[i] = w_scale_stats;
  }

  QKVMatmulStats stats = qkv_matmul_empty_stats();
  stats.acc = trace_stats_combine(acc_rows, d);
  stats.scale_product = trace_stats_combine(scale_product_rows, d);
  stats.group_value = trace_stats_combine(group_value_rows, d);
  stats.output = trace_stats_from_vector(xout, d);
  stats.w_scale = trace_stats_combine(w_scale_rows, d);

  free(acc_rows);
  free(scale_product_rows);
  free(group_value_rows);
  free(w_scale_rows);
  return stats;
}


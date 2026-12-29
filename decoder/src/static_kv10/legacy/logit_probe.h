/* Legacy vocabulary projection and profiling. The selected output path is in
 * output/classifier26.h. */

void matmul_classifier_fixedq(float *xout, QuantizedTensor *x,
                              QuantizedTensor *w, int n, int d) {
  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      float stored_ival =
          classifier_fixedq_apply((float)ival, CLASSIFIER_ACCUMULATOR);
      val += stored_ival * w->s[(in + j) / GS] * x->s[j / GS];
      ival = 0;
    }

    xout[i] = classifier_fixedq_apply(val, CLASSIFIER_OUTPUT);
  }
}

QKVMatmulStats matmul_classifier_fixedq_profiled(float *xout,
                                                 QuantizedTensor *x,
                                                 QuantizedTensor *w, int n,
                                                 int d) {
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows) {
    fprintf(stderr, "malloc failed for classifier fixed quant profile rows\n");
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
      float stored_ival =
          classifier_fixedq_apply((float)ival, CLASSIFIER_ACCUMULATOR);
      float weight_scale = w->s[(in + j) / GS];
      float input_scale = x->s[j / GS];
      float scale_product = weight_scale * input_scale;
      float group_value = stored_ival * scale_product;
      trace_stats_add(&acc_stats, stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      val += group_value;
      ival = 0;
    }

    xout[i] = classifier_fixedq_apply(val, CLASSIFIER_OUTPUT);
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


/* Optional accumulator and bridge experiments. These routines are not the final
 * group-sum datapath. */

void matmul_qkv_accumulator_store(float *xout, QuantizedTensor *x,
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
      int32_t stored_ival = qkv_accumulator_store_apply(ival);
      val += ((float)stored_ival) * w->s[(in + j) / GS] * x->s[j / GS];
      ival = 0;
    }

    xout[i] = val;
  }
}

void matmul_qkv_fixed_bridge(float *xout, QuantizedTensor *x,
                             QuantizedTensor *w, int n, int d, int layer,
                             int projection) {
  QKVFixedFormat group_fmt =
      QKV_FIXED_BRIDGE.group_value[projection][layer];
  QKVFixedFormat output_fmt = QKV_FIXED_BRIDGE.output[projection][layer];

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    float fixed_group_sum = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      int32_t stored_ival = qkv_accumulator_store_apply(ival);
      float scale_product = w->s[(in + j) / GS] * x->s[j / GS];
      float group_value = ((float)stored_ival) * scale_product;
      fixed_group_sum += qkv_fixed_bridge_apply(group_value, group_fmt);
      ival = 0;
    }

    xout[i] = qkv_fixed_bridge_apply(fixed_group_sum, output_fmt);
  }
}

QKVMatmulStats matmul_qkv_fixed_bridge_profiled(float *xout,
                                                QuantizedTensor *x,
                                                QuantizedTensor *w, int n,
                                                int d, int layer,
                                                int projection) {
  QKVFixedFormat group_fmt =
      QKV_FIXED_BRIDGE.group_value[projection][layer];
  QKVFixedFormat output_fmt = QKV_FIXED_BRIDGE.output[projection][layer];
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *float_output_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *fixed_output_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_error_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *from_group_error_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *output_error_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows ||
      !float_output_rows || !fixed_output_rows || !group_error_rows ||
      !from_group_error_rows || !output_error_rows) {
    fprintf(stderr, "malloc failed for QKV fixed bridge profile rows\n");
    exit(EXIT_FAILURE);
  }

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    TraceStats acc_stats = trace_empty_stats();
    TraceStats scale_product_stats = trace_empty_stats();
    TraceStats group_value_stats = trace_empty_stats();
    TraceStats w_scale_stats = trace_empty_stats();
    TraceStats float_output_stats = trace_empty_stats();
    TraceStats fixed_output_stats = trace_empty_stats();
    TraceStats group_error_stats = trace_empty_stats();
    TraceStats from_group_error_stats = trace_empty_stats();
    TraceStats output_error_stats = trace_empty_stats();
    float val = 0.0f;
    float fixed_group_sum = 0.0f;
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
      float fixed_group_value = qkv_fixed_bridge_apply(group_value, group_fmt);
      trace_stats_add(&acc_stats, (float)stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      trace_stats_add(&group_error_stats, fabsf(fixed_group_value - group_value));
      val += group_value;
      fixed_group_sum += fixed_group_value;
      ival = 0;
    }

    float fixed_output = qkv_fixed_bridge_apply(fixed_group_sum, output_fmt);
    trace_stats_add(&float_output_stats, val);
    trace_stats_add(&fixed_output_stats, fixed_output);
    trace_stats_add(&from_group_error_stats, fabsf(fixed_group_sum - val));
    trace_stats_add(&output_error_stats, fabsf(fixed_output - val));
    xout[i] = fixed_output;

    acc_rows[i] = acc_stats;
    scale_product_rows[i] = scale_product_stats;
    group_value_rows[i] = group_value_stats;
    w_scale_rows[i] = w_scale_stats;
    float_output_rows[i] = float_output_stats;
    fixed_output_rows[i] = fixed_output_stats;
    group_error_rows[i] = group_error_stats;
    from_group_error_rows[i] = from_group_error_stats;
    output_error_rows[i] = output_error_stats;
  }

  QKVMatmulStats stats = qkv_matmul_empty_stats();
  stats.acc = trace_stats_combine(acc_rows, d);
  stats.scale_product = trace_stats_combine(scale_product_rows, d);
  stats.group_value = trace_stats_combine(group_value_rows, d);
  stats.w_scale = trace_stats_combine(w_scale_rows, d);
  stats.float_output_reference = trace_stats_combine(float_output_rows, d);
  stats.fixed_output = trace_stats_combine(fixed_output_rows, d);
  stats.output = stats.fixed_output;
  stats.group_value_fixed_error_abs = trace_stats_combine(group_error_rows, d);
  stats.output_from_group_fixed_error_abs =
      trace_stats_combine(from_group_error_rows, d);
  stats.output_fixed_error_abs = trace_stats_combine(output_error_rows, d);

  free(acc_rows);
  free(scale_product_rows);
  free(group_value_rows);
  free(w_scale_rows);
  free(float_output_rows);
  free(fixed_output_rows);
  free(group_error_rows);
  free(from_group_error_rows);
  free(output_error_rows);
  return stats;
}


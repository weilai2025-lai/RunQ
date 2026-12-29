/* Reduce optional trace values to counts and extrema. These accumulators are
 * host-side observations, not tensor state. */

static uint64_t trace_hash_bytes(uint64_t hash, const unsigned char *bytes,
                                 int n) {
  for (int i = 0; i < n; i++) {
    hash ^= (uint64_t)bytes[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

static TraceStats trace_empty_stats(void) {
  TraceStats st;
  st.n = 0;
  st.sum = 0.0;
  st.sumsq = 0.0;
  st.min = INFINITY;
  st.max = -INFINITY;
  st.max_abs = 0.0f;
  st.hash = 1469598103934665603ull;
  return st;
}

static void trace_stats_add(TraceStats *st, float value) {
  st->n++;
  st->sum += value;
  st->sumsq += (double)value * (double)value;
  if (value < st->min)
    st->min = value;
  if (value > st->max)
    st->max = value;
  float abs_value = fabsf(value);
  if (abs_value > st->max_abs)
    st->max_abs = abs_value;
  uint32_t bits;
  memcpy(&bits, &value, sizeof(uint32_t));
  st->hash = trace_hash_bytes(st->hash, (unsigned char *)&bits, sizeof(bits));
}

static TraceStats trace_stats_from_vector(float *values, int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    trace_stats_add(&st, values[i]);
  }
  return st;
}

static TraceStats trace_stats_from_scalar(float value) {
  TraceStats st = trace_empty_stats();
  trace_stats_add(&st, value);
  return st;
}

static TraceStats trace_stats_combine(TraceStats *stats, int nstats) {
  TraceStats out = trace_empty_stats();
  for (int i = 0; i < nstats; i++) {
    TraceStats *st = &stats[i];
    if (st->n == 0)
      continue;
    out.n += st->n;
    out.sum += st->sum;
    out.sumsq += st->sumsq;
    if (st->min < out.min)
      out.min = st->min;
    if (st->max > out.max)
      out.max = st->max;
    if (st->max_abs > out.max_abs)
      out.max_abs = st->max_abs;
    out.hash = trace_hash_bytes(out.hash, (unsigned char *)&st->hash,
                                sizeof(st->hash));
  }
  return out;
}

static TraceStats trace_attention_stats(float *att, int n_heads, int seq_len,
                                        int valid_len, double *entropy,
                                        float *max_prob, int *peak_t) {
  TraceStats st = trace_empty_stats();
  double entropy_sum = 0.0;
  *max_prob = -INFINITY;
  *peak_t = 0;
  for (int h = 0; h < n_heads; h++) {
    float *row = att + h * seq_len;
    double head_entropy = 0.0;
    for (int t = 0; t < valid_len; t++) {
      float p = row[t];
      trace_stats_add(&st, p);
      if (p > *max_prob) {
        *max_prob = p;
        *peak_t = t;
      }
      if (p > 0.0f) {
        head_entropy -= (double)p * log((double)p);
      }
    }
    entropy_sum += head_entropy;
  }
  *entropy = n_heads > 0 ? entropy_sum / n_heads : 0.0;
  return st;
}

static TraceTopK trace_topk_from_logits(float *logits, int n, int k) {
  TraceTopK topk;
  topk.k = k > TRACE_TOPK_MAX ? TRACE_TOPK_MAX : k;
  for (int i = 0; i < TRACE_TOPK_MAX; i++) {
    topk.ids[i] = -1;
    topk.values[i] = -INFINITY;
  }
  for (int i = 0; i < n; i++) {
    float value = logits[i];
    for (int j = 0; j < topk.k; j++) {
      if (value > topk.values[j]) {
        for (int m = topk.k - 1; m > j; m--) {
          topk.values[m] = topk.values[m - 1];
          topk.ids[m] = topk.ids[m - 1];
        }
        topk.values[j] = value;
        topk.ids[j] = i;
        break;
      }
    }
  }
  return topk;
}

static TraceStats trace_stats_from_topk_values(TraceTopK topk) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < topk.k; i++) {
    trace_stats_add(&st, topk.values[i]);
  }
  return st;
}

static void trace_reset_record(int step, int token) {
  TRACE.step = step;
  TRACE.token = token;
  TRACE.has_layer = 0;
  TRACE.q = trace_empty_stats();
  TRACE.k = trace_empty_stats();
  TRACE.v = trace_empty_stats();
  TRACE.xb_attention_rmsnorm = trace_empty_stats();
  TRACE.att_scores = trace_empty_stats();
  TRACE.att_weights = trace_empty_stats();
  TRACE.weighted_sum = trace_empty_stats();
  TRACE.xb2_attention_projected = trace_empty_stats();
  TRACE.x_after_attention_residual = trace_empty_stats();
  TRACE.xb_ffn_projected = trace_empty_stats();
  TRACE.x_after_layer = trace_empty_stats();
  TRACE.x_after_final_rmsnorm = trace_empty_stats();
  TRACE.logits = trace_empty_stats();
  TRACE.att_entropy = 0.0;
  TRACE.att_max_prob = 0.0f;
  TRACE.att_peak_t = 0;
  for (int i = 0; i < TRACE_MAX_HEADS; i++) {
    TRACE.att_score_heads[i] = trace_empty_stats();
  }
}

static void trace_print_stats(FILE *file, const char *name, TraceStats st,
                              int *need_comma) {
  if (*need_comma)
    fprintf(file, ",");
  double mean = st.n > 0 ? st.sum / st.n : 0.0;
  double rms = st.n > 0 ? sqrt(st.sumsq / st.n) : 0.0;
  double var = st.n > 0 ? st.sumsq / st.n - mean * mean : 0.0;
  if (var < 0.0 && var > -1e-12)
    var = 0.0;
  double std = var > 0.0 ? sqrt(var) : 0.0;
  fprintf(file,
          "\"%s\":{\"n\":%d,\"mean\":%.9g,\"std\":%.9g,\"rms\":%.9g,"
          "\"min\":%.9g,\"max\":%.9g,\"max_abs\":%.9g,\"hash\":\"%016" PRIx64
          "\"}",
          name, st.n, mean, std, rms, st.n > 0 ? st.min : 0.0f,
          st.n > 0 ? st.max : 0.0f, st.max_abs, st.hash);
  *need_comma = 1;
}

static TraceStats trace_stats_from_int8_vector(int8_t *values, int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    trace_stats_add(&st, (float)values[i]);
  }
  return st;
}

static int trace_count_int8_abs_value(int8_t *values, int n, int target_abs) {
  int count = 0;
  for (int i = 0; i < n; i++) {
    int value = values[i];
    if (value < 0) {
      value = -value;
    }
    if (value == target_abs) {
      count++;
    }
  }
  return count;
}

static QKVMatmulStats qkv_matmul_empty_stats(void) {
  QKVMatmulStats stats;
  stats.acc = trace_empty_stats();
  stats.scale_product = trace_empty_stats();
  stats.group_value = trace_empty_stats();
  stats.output = trace_empty_stats();
  stats.w_scale = trace_empty_stats();
  stats.float_output_reference = trace_empty_stats();
  stats.fixed_output = trace_empty_stats();
  stats.group_value_fixed_error_abs = trace_empty_stats();
  stats.output_from_group_fixed_error_abs = trace_empty_stats();
  stats.output_fixed_error_abs = trace_empty_stats();
  return stats;
}

static FullPathStats full_path_empty_stats(void) {
  FullPathStats stats;
  stats.token_embedding_output = trace_empty_stats();
  stats.initial_hidden_state = trace_empty_stats();
  stats.hidden_before_attention_rmsnorm = trace_empty_stats();
  stats.hidden_after_attention_residual = trace_empty_stats();
  stats.hidden_before_ffn_rmsnorm = trace_empty_stats();
  stats.hidden_after_ffn_residual = trace_empty_stats();
  stats.rope_cos_factor = trace_empty_stats();
  stats.rope_sin_factor = trace_empty_stats();
  stats.q_even_times_cos = trace_empty_stats();
  stats.q_odd_times_sin = trace_empty_stats();
  stats.q_even_times_sin = trace_empty_stats();
  stats.q_odd_times_cos = trace_empty_stats();
  stats.k_even_times_cos = trace_empty_stats();
  stats.k_odd_times_sin = trace_empty_stats();
  stats.k_even_times_sin = trace_empty_stats();
  stats.k_odd_times_cos = trace_empty_stats();
  stats.attention_q_element = trace_empty_stats();
  stats.attention_k_element = trace_empty_stats();
  stats.attention_qk_product = trace_empty_stats();
  stats.attention_dot_accumulator = trace_empty_stats();
  stats.attention_scale_factor = trace_empty_stats();
  stats.attention_score_output = trace_empty_stats();
  stats.softmax_score_row = trace_empty_stats();
  stats.softmax_row_max = trace_empty_stats();
  stats.softmax_shifted_score = trace_empty_stats();
  stats.softmax_exp_input = trace_empty_stats();
  stats.softmax_exp_output = trace_empty_stats();
  stats.softmax_sum_exp = trace_empty_stats();
  stats.softmax_reciprocal_sum = trace_empty_stats();
  stats.softmax_probability_output = trace_empty_stats();
  stats.weighted_attention_probability = trace_empty_stats();
  stats.weighted_v_cache_value = trace_empty_stats();
  stats.weighted_probability_times_v = trace_empty_stats();
  stats.weighted_sum_accumulator = trace_empty_stats();
  stats.weighted_sum_output = trace_empty_stats();
  stats.attention_output_before_wo = trace_empty_stats();
  stats.wo_input_scale = trace_empty_stats();
  stats.wo_input_int8_code = trace_empty_stats();
  stats.wo_accumulator = trace_empty_stats();
  stats.wo_output = trace_empty_stats();
  stats.attention_residual_operand_a = trace_empty_stats();
  stats.attention_residual_operand_b = trace_empty_stats();
  stats.attention_residual_output = trace_empty_stats();
  stats.ffn_w1_accumulator = trace_empty_stats();
  stats.ffn_w1_output = trace_empty_stats();
  stats.ffn_w3_accumulator = trace_empty_stats();
  stats.ffn_w3_output = trace_empty_stats();
  stats.ffn_silu_input = trace_empty_stats();
  stats.ffn_silu_sigmoid = trace_empty_stats();
  stats.ffn_silu_output = trace_empty_stats();
  stats.ffn_silu_times_w3_product = trace_empty_stats();
  stats.ffn_w2_input = trace_empty_stats();
  stats.ffn_w2_accumulator = trace_empty_stats();
  stats.ffn_w2_output = trace_empty_stats();
  stats.ffn_residual_operand_a = trace_empty_stats();
  stats.ffn_residual_operand_b = trace_empty_stats();
  stats.ffn_residual_output = trace_empty_stats();
  return stats;
}

static FinalPathStats final_path_empty_stats(void) {
  FinalPathStats stats;
  stats.final_rmsnorm_input = trace_empty_stats();
  stats.final_rmsnorm_square = trace_empty_stats();
  stats.final_rmsnorm_sum_squares = trace_empty_stats();
  stats.final_rmsnorm_mean_square = trace_empty_stats();
  stats.final_rmsnorm_inv_rms = trace_empty_stats();
  stats.final_rmsnorm_weight = trace_empty_stats();
  stats.final_rmsnorm_normalized = trace_empty_stats();
  stats.final_rmsnorm_output = trace_empty_stats();
  stats.classifier_input_scale = trace_empty_stats();
  stats.classifier_input_int8_code = trace_empty_stats();
  stats.classifier_weight_scale = trace_empty_stats();
  stats.classifier_scale_product = trace_empty_stats();
  stats.classifier_group_value = trace_empty_stats();
  stats.classifier_accumulator = trace_empty_stats();
  stats.classifier_output = trace_empty_stats();
  stats.logits = trace_empty_stats();
  stats.topk_logits = trace_empty_stats();
  stats.top1_token = trace_empty_stats();
  stats.logit_gap = trace_empty_stats();
  return stats;
}

static SoftmaxProfileStats softmax_profile_empty_stats(void) {
  SoftmaxProfileStats stats;
  stats.score_row = trace_empty_stats();
  stats.row_max = trace_empty_stats();
  stats.shifted_score = trace_empty_stats();
  stats.exp_input = trace_empty_stats();
  stats.exp_output = trace_empty_stats();
  stats.sum_exp = trace_empty_stats();
  stats.reciprocal_sum = trace_empty_stats();
  stats.probability_output = trace_empty_stats();
  return stats;
}


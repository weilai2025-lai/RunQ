/* Floating reference and optional local softmax probes. The integer path reads score
 * codes in attention/softmax_integer.h. */

void softmax(float *x, int size) {
  // find max value (for numerical stability)
  float max_val = x[0];
  for (int i = 1; i < size; i++) {
    if (x[i] > max_val) {
      max_val = x[i];
    }
  }
  // exp and sum
  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    x[i] = expf(x[i] - max_val);
    sum += x[i];
  }
  // normalize
  for (int i = 0; i < size; i++) {
    x[i] /= sum;
  }
}

SoftmaxProfileStats softmax_attention_apply(float *x, int size, int layer,
                                             int collect_stats) {
  SoftmaxProfileStats stats = softmax_profile_empty_stats();
  if (collect_stats) {
    stats.score_row = trace_stats_from_vector(x, size);
  }
  float max_val = x[0];
  for (int i = 1; i < size; i++) {
    if (x[i] > max_val) {
      max_val = x[i];
    }
  }
  max_val = softmax_fixedq_apply(max_val, layer, SOFTMAX_ROW_MAX);
  if (collect_stats) {
    trace_stats_add(&stats.row_max, max_val);
  }

  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    float shifted = x[i] - max_val;
    shifted = softmax_fixedq_apply(shifted, layer, SOFTMAX_SHIFTED_SCORE);
    float exp_value = expf(shifted);
    exp_value = softmax_fixedq_apply(exp_value, layer, SOFTMAX_EXP_OUTPUT);
    if (collect_stats) {
      trace_stats_add(&stats.shifted_score, shifted);
      trace_stats_add(&stats.exp_input, shifted);
      trace_stats_add(&stats.exp_output, exp_value);
    }
    x[i] = exp_value;
    sum += exp_value;
  }
  sum = softmax_fixedq_apply(sum, layer, SOFTMAX_SUM_EXP);
  if (collect_stats) {
    trace_stats_add(&stats.sum_exp, sum);
  }

  float reciprocal_sum = 1.0f / sum;
  reciprocal_sum =
      softmax_fixedq_apply(reciprocal_sum, layer, SOFTMAX_RECIPROCAL_SUM);
  if (collect_stats) {
    trace_stats_add(&stats.reciprocal_sum, reciprocal_sum);
  }
  for (int i = 0; i < size; i++) {
    x[i] *= reciprocal_sum;
    x[i] = softmax_fixedq_apply(x[i], layer, SOFTMAX_PROBABILITY_OUTPUT);
    if (collect_stats) {
      trace_stats_add(&stats.probability_output, x[i]);
    }
  }
  return stats;
}

SoftmaxProfileStats softmax_profiled(float *x, int size) {
  return softmax_attention_apply(x, size, -1, 1);
}


/* Allocate and clear auxiliary head statistics. They are not the attention score
 * buffer. */
    // multihead attention. iterate over all heads
    int profile_heads =
        p->n_heads < TRACE_MAX_HEADS ? p->n_heads : TRACE_MAX_HEADS;
    TraceStats attention_q_element_heads[TRACE_MAX_HEADS];
    TraceStats attention_k_element_heads[TRACE_MAX_HEADS];
    TraceStats attention_qk_product_heads[TRACE_MAX_HEADS];
    TraceStats attention_dot_accumulator_heads[TRACE_MAX_HEADS];
    TraceStats attention_scale_factor_heads[TRACE_MAX_HEADS];
    TraceStats attention_score_output_heads[TRACE_MAX_HEADS];
    TraceStats softmax_score_row_heads[TRACE_MAX_HEADS];
    TraceStats softmax_row_max_heads[TRACE_MAX_HEADS];
    TraceStats softmax_shifted_score_heads[TRACE_MAX_HEADS];
    TraceStats softmax_exp_input_heads[TRACE_MAX_HEADS];
    TraceStats softmax_exp_output_heads[TRACE_MAX_HEADS];
    TraceStats softmax_sum_exp_heads[TRACE_MAX_HEADS];
    TraceStats softmax_reciprocal_sum_heads[TRACE_MAX_HEADS];
    TraceStats softmax_probability_output_heads[TRACE_MAX_HEADS];
    TraceStats weighted_attention_probability_heads[TRACE_MAX_HEADS];
    TraceStats weighted_v_cache_value_heads[TRACE_MAX_HEADS];
    TraceStats weighted_probability_times_v_heads[TRACE_MAX_HEADS];
    TraceStats weighted_sum_accumulator_heads[TRACE_MAX_HEADS];
    TraceStats weighted_sum_output_heads[TRACE_MAX_HEADS];
    for (int i = 0; i < TRACE_MAX_HEADS; i++) {
      attention_q_element_heads[i] = trace_empty_stats();
      attention_k_element_heads[i] = trace_empty_stats();
      attention_qk_product_heads[i] = trace_empty_stats();
      attention_dot_accumulator_heads[i] = trace_empty_stats();
      attention_scale_factor_heads[i] = trace_empty_stats();
      attention_score_output_heads[i] = trace_empty_stats();
      softmax_score_row_heads[i] = trace_empty_stats();
      softmax_row_max_heads[i] = trace_empty_stats();
      softmax_shifted_score_heads[i] = trace_empty_stats();
      softmax_exp_input_heads[i] = trace_empty_stats();
      softmax_exp_output_heads[i] = trace_empty_stats();
      softmax_sum_exp_heads[i] = trace_empty_stats();
      softmax_reciprocal_sum_heads[i] = trace_empty_stats();
      softmax_probability_output_heads[i] = trace_empty_stats();
      weighted_attention_probability_heads[i] = trace_empty_stats();
      weighted_v_cache_value_heads[i] = trace_empty_stats();
      weighted_probability_times_v_heads[i] = trace_empty_stats();
      weighted_sum_accumulator_heads[i] = trace_empty_stats();
      weighted_sum_output_heads[i] = trace_empty_stats();
    }

/* Merge optional per-head statistics and capture the vector before Wo. */
    if (QKV_PROFILE.enabled) {
      full_stats.attention_q_element =
          trace_stats_combine(attention_q_element_heads, profile_heads);
      full_stats.attention_k_element =
          trace_stats_combine(attention_k_element_heads, profile_heads);
      full_stats.attention_qk_product =
          trace_stats_combine(attention_qk_product_heads, profile_heads);
      full_stats.attention_dot_accumulator =
          trace_stats_combine(attention_dot_accumulator_heads, profile_heads);
      full_stats.attention_scale_factor =
          trace_stats_combine(attention_scale_factor_heads, profile_heads);
      full_stats.attention_score_output =
          trace_stats_combine(attention_score_output_heads, profile_heads);
      full_stats.softmax_score_row =
          trace_stats_combine(softmax_score_row_heads, profile_heads);
      full_stats.softmax_row_max =
          trace_stats_combine(softmax_row_max_heads, profile_heads);
      full_stats.softmax_shifted_score =
          trace_stats_combine(softmax_shifted_score_heads, profile_heads);
      full_stats.softmax_exp_input =
          trace_stats_combine(softmax_exp_input_heads, profile_heads);
      full_stats.softmax_exp_output =
          trace_stats_combine(softmax_exp_output_heads, profile_heads);
      full_stats.softmax_sum_exp =
          trace_stats_combine(softmax_sum_exp_heads, profile_heads);
      full_stats.softmax_reciprocal_sum =
          trace_stats_combine(softmax_reciprocal_sum_heads, profile_heads);
      full_stats.softmax_probability_output =
          trace_stats_combine(softmax_probability_output_heads, profile_heads);
      full_stats.weighted_attention_probability = trace_stats_combine(
          weighted_attention_probability_heads, profile_heads);
      full_stats.weighted_v_cache_value =
          trace_stats_combine(weighted_v_cache_value_heads, profile_heads);
      full_stats.weighted_probability_times_v = trace_stats_combine(
          weighted_probability_times_v_heads, profile_heads);
      full_stats.weighted_sum_accumulator =
          trace_stats_combine(weighted_sum_accumulator_heads, profile_heads);
      full_stats.weighted_sum_output =
          trace_stats_combine(weighted_sum_output_heads, profile_heads);
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.att_scores =
          trace_stats_combine(TRACE.att_score_heads, p->n_heads);
      TRACE.att_weights =
          trace_attention_stats(s->att, p->n_heads, p->seq_len, pos + 1,
                                &TRACE.att_entropy, &TRACE.att_max_prob,
                                &TRACE.att_peak_t);
      TRACE.weighted_sum = trace_stats_from_vector(s->xb, dim);
    }

    if (QKV_PROFILE.enabled) {
      full_stats.attention_output_before_wo =
          trace_stats_from_vector(s->xb, dim);
    }


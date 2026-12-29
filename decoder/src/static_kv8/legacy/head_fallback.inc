/* Serial or profiled implementation for configurations outside the selected parallel
 * head conditions. */
    int h;
#pragma omp parallel for private(h)
    for (h = 0; h < p->n_heads; h++) {
      TraceStats attention_q_element_stats = trace_empty_stats();
      TraceStats attention_k_element_stats = trace_empty_stats();
      TraceStats attention_qk_product_stats = trace_empty_stats();
      TraceStats attention_dot_accumulator_stats = trace_empty_stats();
      TraceStats attention_scale_factor_stats = trace_empty_stats();
      TraceStats attention_score_output_stats = trace_empty_stats();
      TraceStats weighted_attention_probability_stats = trace_empty_stats();
      TraceStats weighted_v_cache_value_stats = trace_empty_stats();
      TraceStats weighted_probability_times_v_stats = trace_empty_stats();
      TraceStats weighted_sum_accumulator_stats = trace_empty_stats();
      TraceStats weighted_sum_output_stats = trace_empty_stats();
      // get the query vector for this head
      float *q = s->q + h * head_size;
      // attention scores for this head
      float *att = s->att + h * p->seq_len;
      float score_scale = 1.0f / sqrtf(head_size);
      score_scale = attention_score_fixedq_apply(
          score_scale, l, ATTENTION_SCORE_SCALE_FACTOR);
      // iterate over all timesteps, including the current one
      for (int t = 0; t <= pos; t++) {
        // get the key vector for this head and at this timestep
        float *k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        // calculate the attention score as the dot product of q and k
        float score = 0.0f;
        if (!attention_bits || attention_observe) {
        for (int i = 0; i < head_size; i++) {
          float q_value = attention_score_fixedq_apply(
              q[i], l, ATTENTION_SCORE_Q_ELEMENT);
          float k_value = attention_score_fixedq_apply(
              k[i], l, ATTENTION_SCORE_K_ELEMENT);
          float product = q_value * k_value;
          product = attention_score_fixedq_apply(
              product, l, ATTENTION_SCORE_QK_PRODUCT);
          if (QKV_PROFILE.enabled && h < profile_heads) {
            trace_stats_add(&attention_q_element_stats, q_value);
            trace_stats_add(&attention_k_element_stats, k_value);
            trace_stats_add(&attention_qk_product_stats, product);
          }
          score = attention_score_fixedq_apply(
              score + product, l, ATTENTION_SCORE_DOT_ACCUMULATOR);
        }
        if (QKV_PROFILE.enabled && h < profile_heads) {
          trace_stats_add(&attention_dot_accumulator_stats, score);
          trace_stats_add(&attention_scale_factor_stats, score_scale);
        }
        score *= score_scale;
        score = attention_score_fixedq_apply(score, l, ATTENTION_SCORE_OUTPUT);
        if (QKV_PROFILE.enabled && h < profile_heads) {
          trace_stats_add(&attention_score_output_stats, score);
        }
        }
        if (attention_bits || attention_observe)
          score = attention_integer_score(q, k, l, h, pos, t, score);
        // save the score to the attention buffer
        att[t] = score;
      }

      if (TRACE.enabled && l == TRACE.layer && h < TRACE_MAX_HEADS) {
        TRACE.att_score_heads[h] = trace_stats_from_vector(att, pos + 1);
      }

      // softmax the scores to get attention weights, from 0..pos inclusively
      if (QKV_PROFILE.enabled && h < profile_heads) {
        SoftmaxProfileStats softmax_stats =
            softmax_attention_apply(att, pos + 1, l, 1);
        softmax_score_row_heads[h] = softmax_stats.score_row;
        softmax_row_max_heads[h] = softmax_stats.row_max;
        softmax_shifted_score_heads[h] = softmax_stats.shifted_score;
        softmax_exp_input_heads[h] = softmax_stats.exp_input;
        softmax_exp_output_heads[h] = softmax_stats.exp_output;
        softmax_sum_exp_heads[h] = softmax_stats.sum_exp;
        softmax_reciprocal_sum_heads[h] = softmax_stats.reciprocal_sum;
        softmax_probability_output_heads[h] =
            softmax_stats.probability_output;
      } else if (SOFTMAX_FIXEDQ.enabled) {
        (void)softmax_attention_apply(att, pos + 1, l, 0);
      } else {
        soft_apply(att, pos + 1, l, h);
      }

      // weighted sum of the values, store back into xb
      float *xb = s->xb + h * head_size;
      if (!wv_bits) {
      memset(xb, 0, head_size * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        // get the value vector for this head and at this timestep
        float *v =
            s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        // get the attention weight for this timestep
        float a = att[t];
        if (QKV_PROFILE.enabled && h < profile_heads) {
          trace_stats_add(&weighted_attention_probability_stats, a);
        }
        // accumulate the weighted value into xb
        for (int i = 0; i < head_size; i++) {
          float product = a * v[i];
          product = weighted_sum_fixedq_apply(
              product, l, WEIGHTED_SUM_PROBABILITY_TIMES_V);
          xb[i] += product;
          xb[i] =
              weighted_sum_fixedq_apply(xb[i], l, WEIGHTED_SUM_ACCUMULATOR);
          if (QKV_PROFILE.enabled && h < profile_heads) {
            trace_stats_add(&weighted_v_cache_value_stats, v[i]);
            trace_stats_add(&weighted_probability_times_v_stats, product);
            trace_stats_add(&weighted_sum_accumulator_stats, xb[i]);
          }
        }
      }
      }
      if (wv_bits || wv_output) wv_apply(xb, att, s->value_cache + loff + (h / kv_mul) * head_size, l, h, pos);
      if (WEIGHTED_SUM_FIXEDQ.enabled) {
        for (int i = 0; i < head_size; i++) {
          xb[i] = weighted_sum_fixedq_apply(xb[i], l, WEIGHTED_SUM_OUTPUT);
        }
      }
      if (QKV_PROFILE.enabled && h < profile_heads) {
        weighted_sum_output_stats = trace_stats_from_vector(xb, head_size);
        attention_q_element_heads[h] = attention_q_element_stats;
        attention_k_element_heads[h] = attention_k_element_stats;
        attention_qk_product_heads[h] = attention_qk_product_stats;
        attention_dot_accumulator_heads[h] = attention_dot_accumulator_stats;
        attention_scale_factor_heads[h] = attention_scale_factor_stats;
        attention_score_output_heads[h] = attention_score_output_stats;
        weighted_attention_probability_heads[h] =
            weighted_attention_probability_stats;
        weighted_v_cache_value_heads[h] = weighted_v_cache_value_stats;
        weighted_probability_times_v_heads[h] =
            weighted_probability_times_v_stats;
        weighted_sum_accumulator_heads[h] = weighted_sum_accumulator_stats;
        weighted_sum_output_heads[h] = weighted_sum_output_stats;
      }
    }


/* Serialize optional layer and vocabulary records. Nothing in this output is read as
 * the next token. */

static void qkv_profile_write_record(int step, int token, int layer,
                                     TraceStats xb_stats,
                                     TraceStats xq_scale_stats,
                                     TraceStats xq_q_stats,
                                     int xq_sat_count,
                                     int xq_preclamp_overflow_count,
                                     TraceStats dynamic_xq_scale_stats,
                                     TraceStats dynamic_xq_q_stats,
                                     int dynamic_xq_sat_count,
                                     TraceStats static_dequant_error_abs,
                                     TraceStats dynamic_dequant_error_abs,
                                     TraceStats static_vs_dynamic_dequant_abs,
                                     QKVMatmulStats q_stats,
                                     QKVMatmulStats k_stats,
                                     QKVMatmulStats v_stats,
                                     TraceStats q_after_rope,
                                     TraceStats k_after_rope,
                                     TraceStats ffn_xb_stats,
                                     TraceStats ffn_xq_scale_stats,
                                     TraceStats ffn_xq_q_stats,
                                     int ffn_xq_sat_count,
                                     int ffn_xq_preclamp_overflow_count,
                                     TraceStats ffn_dynamic_xq_scale_stats,
                                     TraceStats ffn_dynamic_xq_q_stats,
                                     int ffn_dynamic_xq_sat_count,
                                     TraceStats ffn_static_dequant_error_abs,
                                     TraceStats ffn_dynamic_dequant_error_abs,
                                     TraceStats ffn_static_vs_dynamic_dequant_abs,
                                     FullPathStats full_path_stats) {
  if (!QKV_PROFILE.enabled || QKV_PROFILE.file == NULL) {
    return;
  }
  FILE *file = QKV_PROFILE.file;
  fprintf(file,
          "{\"prompt_id\":\"%s\",\"step\":%d,\"pos\":%d,\"token\":%d,"
          "\"layer\":%d,\"xq_saturation_abs127\":%d,"
          "\"xq_preclamp_overflow_count\":%d,",
          QKV_PROFILE.prompt_id, step, step, token, layer, xq_sat_count,
          xq_preclamp_overflow_count);
  if (QKV_STATIC_INPUT.enabled) {
    fprintf(file, "\"dynamic_xq_saturation_abs127\":%d,",
            dynamic_xq_sat_count);
  }
  fprintf(file,
          "\"ffn_xq_saturation_abs127\":%d,"
          "\"ffn_xq_preclamp_overflow_count\":%d,",
          ffn_xq_sat_count, ffn_xq_preclamp_overflow_count);
  if (FFN_STATIC_INPUT.enabled) {
    fprintf(file, "\"ffn_dynamic_xq_saturation_abs127\":%d,",
            ffn_dynamic_xq_sat_count);
  }
  fprintf(file, "\"stats\":{");
  int need_comma = 0;
  trace_print_stats(file, "token_embedding_output",
                    full_path_stats.token_embedding_output, &need_comma);
  trace_print_stats(file, "initial_hidden_state",
                    full_path_stats.initial_hidden_state, &need_comma);
  trace_print_stats(file, "hidden_before_attention_rmsnorm",
                    full_path_stats.hidden_before_attention_rmsnorm,
                    &need_comma);
  trace_print_stats(file, "hidden_after_attention_residual",
                    full_path_stats.hidden_after_attention_residual,
                    &need_comma);
  trace_print_stats(file, "hidden_before_ffn_rmsnorm",
                    full_path_stats.hidden_before_ffn_rmsnorm, &need_comma);
  trace_print_stats(file, "hidden_after_ffn_residual",
                    full_path_stats.hidden_after_ffn_residual, &need_comma);
  trace_print_stats(file, "xb_rmsnorm_output", xb_stats, &need_comma);
  trace_print_stats(file, "xq_scale", xq_scale_stats, &need_comma);
  trace_print_stats(file, "xq_q_int8", xq_q_stats, &need_comma);
  if (QKV_STATIC_INPUT.enabled) {
    trace_print_stats(file, "dynamic_xq_scale_reference",
                      dynamic_xq_scale_stats, &need_comma);
    trace_print_stats(file, "dynamic_xq_q_int8_reference",
                      dynamic_xq_q_stats, &need_comma);
    trace_print_stats(file, "static_xq_dequant_error_abs",
                      static_dequant_error_abs, &need_comma);
    trace_print_stats(file, "dynamic_xq_dequant_error_abs",
                      dynamic_dequant_error_abs, &need_comma);
    trace_print_stats(file, "static_vs_dynamic_dequant_abs",
                      static_vs_dynamic_dequant_abs, &need_comma);
  }
  trace_print_stats(file, "q_w_scale", q_stats.w_scale, &need_comma);
  trace_print_stats(file, "k_w_scale", k_stats.w_scale, &need_comma);
  trace_print_stats(file, "v_w_scale", v_stats.w_scale, &need_comma);
  trace_print_stats(file, "q_scale_product", q_stats.scale_product,
                    &need_comma);
  trace_print_stats(file, "k_scale_product", k_stats.scale_product,
                    &need_comma);
  trace_print_stats(file, "v_scale_product", v_stats.scale_product,
                    &need_comma);
  trace_print_stats(file, "q_acc_int32_group", q_stats.acc, &need_comma);
  trace_print_stats(file, "k_acc_int32_group", k_stats.acc, &need_comma);
  trace_print_stats(file, "v_acc_int32_group", v_stats.acc, &need_comma);
  trace_print_stats(file, "q_group_value_float", q_stats.group_value,
                    &need_comma);
  trace_print_stats(file, "k_group_value_float", k_stats.group_value,
                    &need_comma);
  trace_print_stats(file, "v_group_value_float", v_stats.group_value,
                    &need_comma);
  trace_print_stats(file, "q_output_pre_rope", q_stats.output, &need_comma);
  trace_print_stats(file, "k_output_pre_rope", k_stats.output, &need_comma);
  trace_print_stats(file, "v_output", v_stats.output, &need_comma);
  if (QKV_FIXED_BRIDGE.enabled) {
    trace_print_stats(file, "q_output_pre_rope_float_reference",
                      q_stats.float_output_reference, &need_comma);
    trace_print_stats(file, "k_output_pre_rope_float_reference",
                      k_stats.float_output_reference, &need_comma);
    trace_print_stats(file, "v_output_float_reference",
                      v_stats.float_output_reference, &need_comma);
    trace_print_stats(file, "q_group_value_fixed16_error_abs",
                      q_stats.group_value_fixed_error_abs, &need_comma);
    trace_print_stats(file, "k_group_value_fixed16_error_abs",
                      k_stats.group_value_fixed_error_abs, &need_comma);
    trace_print_stats(file, "v_group_value_fixed16_error_abs",
                      v_stats.group_value_fixed_error_abs, &need_comma);
    trace_print_stats(file, "q_output_from_group_fixed16_error_abs",
                      q_stats.output_from_group_fixed_error_abs, &need_comma);
    trace_print_stats(file, "k_output_from_group_fixed16_error_abs",
                      k_stats.output_from_group_fixed_error_abs, &need_comma);
    trace_print_stats(file, "v_output_from_group_fixed16_error_abs",
                      v_stats.output_from_group_fixed_error_abs, &need_comma);
    trace_print_stats(file, "q_output_fixed16_error_abs",
                      q_stats.output_fixed_error_abs, &need_comma);
    trace_print_stats(file, "k_output_fixed16_error_abs",
                      k_stats.output_fixed_error_abs, &need_comma);
    trace_print_stats(file, "v_output_fixed16_error_abs",
                      v_stats.output_fixed_error_abs, &need_comma);
  }
  trace_print_stats(file, "q_after_rope", q_after_rope, &need_comma);
  trace_print_stats(file, "k_after_rope", k_after_rope, &need_comma);
  trace_print_stats(file, "ffn_xb_rmsnorm_output", ffn_xb_stats, &need_comma);
  trace_print_stats(file, "ffn_xq_scale", ffn_xq_scale_stats, &need_comma);
  trace_print_stats(file, "ffn_xq_q_int8", ffn_xq_q_stats, &need_comma);
  if (FFN_STATIC_INPUT.enabled) {
    trace_print_stats(file, "ffn_dynamic_xq_scale_reference",
                      ffn_dynamic_xq_scale_stats, &need_comma);
    trace_print_stats(file, "ffn_dynamic_xq_q_int8_reference",
                      ffn_dynamic_xq_q_stats, &need_comma);
    trace_print_stats(file, "ffn_static_xq_dequant_error_abs",
                      ffn_static_dequant_error_abs, &need_comma);
    trace_print_stats(file, "ffn_dynamic_xq_dequant_error_abs",
                      ffn_dynamic_dequant_error_abs, &need_comma);
    trace_print_stats(file, "ffn_static_vs_dynamic_dequant_abs",
                      ffn_static_vs_dynamic_dequant_abs, &need_comma);
  }
  trace_print_stats(file, "rope_cos_factor", full_path_stats.rope_cos_factor,
                    &need_comma);
  trace_print_stats(file, "rope_sin_factor", full_path_stats.rope_sin_factor,
                    &need_comma);
  trace_print_stats(file, "q_even_times_cos", full_path_stats.q_even_times_cos,
                    &need_comma);
  trace_print_stats(file, "q_odd_times_sin", full_path_stats.q_odd_times_sin,
                    &need_comma);
  trace_print_stats(file, "q_even_times_sin", full_path_stats.q_even_times_sin,
                    &need_comma);
  trace_print_stats(file, "q_odd_times_cos", full_path_stats.q_odd_times_cos,
                    &need_comma);
  trace_print_stats(file, "k_even_times_cos", full_path_stats.k_even_times_cos,
                    &need_comma);
  trace_print_stats(file, "k_odd_times_sin", full_path_stats.k_odd_times_sin,
                    &need_comma);
  trace_print_stats(file, "k_even_times_sin", full_path_stats.k_even_times_sin,
                    &need_comma);
  trace_print_stats(file, "k_odd_times_cos", full_path_stats.k_odd_times_cos,
                    &need_comma);
  trace_print_stats(file, "attention_q_element",
                    full_path_stats.attention_q_element, &need_comma);
  trace_print_stats(file, "attention_k_element",
                    full_path_stats.attention_k_element, &need_comma);
  trace_print_stats(file, "attention_qk_product",
                    full_path_stats.attention_qk_product, &need_comma);
  trace_print_stats(file, "attention_dot_accumulator",
                    full_path_stats.attention_dot_accumulator, &need_comma);
  trace_print_stats(file, "attention_scale_factor",
                    full_path_stats.attention_scale_factor, &need_comma);
  trace_print_stats(file, "attention_score_output",
                    full_path_stats.attention_score_output, &need_comma);
  trace_print_stats(file, "softmax_score_row",
                    full_path_stats.softmax_score_row, &need_comma);
  trace_print_stats(file, "softmax_row_max", full_path_stats.softmax_row_max,
                    &need_comma);
  trace_print_stats(file, "softmax_shifted_score",
                    full_path_stats.softmax_shifted_score, &need_comma);
  trace_print_stats(file, "softmax_exp_input",
                    full_path_stats.softmax_exp_input, &need_comma);
  trace_print_stats(file, "softmax_exp_output",
                    full_path_stats.softmax_exp_output, &need_comma);
  trace_print_stats(file, "softmax_sum_exp", full_path_stats.softmax_sum_exp,
                    &need_comma);
  trace_print_stats(file, "softmax_reciprocal_sum",
                    full_path_stats.softmax_reciprocal_sum, &need_comma);
  trace_print_stats(file, "softmax_probability_output",
                    full_path_stats.softmax_probability_output, &need_comma);
  trace_print_stats(file, "weighted_attention_probability",
                    full_path_stats.weighted_attention_probability,
                    &need_comma);
  trace_print_stats(file, "weighted_v_cache_value",
                    full_path_stats.weighted_v_cache_value, &need_comma);
  trace_print_stats(file, "weighted_probability_times_v",
                    full_path_stats.weighted_probability_times_v,
                    &need_comma);
  trace_print_stats(file, "weighted_sum_accumulator",
                    full_path_stats.weighted_sum_accumulator, &need_comma);
  trace_print_stats(file, "weighted_sum_output",
                    full_path_stats.weighted_sum_output, &need_comma);
  trace_print_stats(file, "attention_output_before_wo",
                    full_path_stats.attention_output_before_wo, &need_comma);
  trace_print_stats(file, "wo_input_scale", full_path_stats.wo_input_scale,
                    &need_comma);
  trace_print_stats(file, "wo_input_int8_code",
                    full_path_stats.wo_input_int8_code, &need_comma);
  trace_print_stats(file, "wo_accumulator", full_path_stats.wo_accumulator,
                    &need_comma);
  trace_print_stats(file, "wo_output", full_path_stats.wo_output, &need_comma);
  trace_print_stats(file, "attention_residual_operand_a",
                    full_path_stats.attention_residual_operand_a,
                    &need_comma);
  trace_print_stats(file, "attention_residual_operand_b",
                    full_path_stats.attention_residual_operand_b,
                    &need_comma);
  trace_print_stats(file, "attention_residual_output",
                    full_path_stats.attention_residual_output, &need_comma);
  trace_print_stats(file, "ffn_w1_accumulator",
                    full_path_stats.ffn_w1_accumulator, &need_comma);
  trace_print_stats(file, "ffn_w1_output", full_path_stats.ffn_w1_output,
                    &need_comma);
  trace_print_stats(file, "ffn_w3_accumulator",
                    full_path_stats.ffn_w3_accumulator, &need_comma);
  trace_print_stats(file, "ffn_w3_output", full_path_stats.ffn_w3_output,
                    &need_comma);
  trace_print_stats(file, "ffn_silu_input", full_path_stats.ffn_silu_input,
                    &need_comma);
  trace_print_stats(file, "ffn_silu_sigmoid",
                    full_path_stats.ffn_silu_sigmoid, &need_comma);
  trace_print_stats(file, "ffn_silu_output", full_path_stats.ffn_silu_output,
                    &need_comma);
  trace_print_stats(file, "ffn_silu_times_w3_product",
                    full_path_stats.ffn_silu_times_w3_product, &need_comma);
  trace_print_stats(file, "ffn_w2_input", full_path_stats.ffn_w2_input,
                    &need_comma);
  trace_print_stats(file, "ffn_w2_accumulator",
                    full_path_stats.ffn_w2_accumulator, &need_comma);
  trace_print_stats(file, "ffn_w2_output", full_path_stats.ffn_w2_output,
                    &need_comma);
  trace_print_stats(file, "ffn_residual_operand_a",
                    full_path_stats.ffn_residual_operand_a, &need_comma);
  trace_print_stats(file, "ffn_residual_operand_b",
                    full_path_stats.ffn_residual_operand_b, &need_comma);
  trace_print_stats(file, "ffn_residual_output",
                    full_path_stats.ffn_residual_output, &need_comma);
  fprintf(file, "}}\n");
}

static void qkv_profile_write_final_record(int step, int token,
                                           FinalPathStats stats,
                                           int classifier_sat_count) {
  if (!QKV_PROFILE.enabled || QKV_PROFILE.file == NULL) {
    return;
  }
  FILE *file = QKV_PROFILE.file;
  fprintf(file,
          "{\"prompt_id\":\"%s\",\"step\":%d,\"pos\":%d,\"token\":%d,"
          "\"layer\":-1,\"record_type\":\"final_classifier\","
          "\"classifier_xq_saturation_abs127\":%d,\"stats\":{",
          QKV_PROFILE.prompt_id, step, step, token, classifier_sat_count);
  int need_comma = 0;
  trace_print_stats(file, "final_rmsnorm_input", stats.final_rmsnorm_input,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_square", stats.final_rmsnorm_square,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_sum_squares",
                    stats.final_rmsnorm_sum_squares, &need_comma);
  trace_print_stats(file, "final_rmsnorm_mean_square",
                    stats.final_rmsnorm_mean_square, &need_comma);
  trace_print_stats(file, "final_rmsnorm_inv_rms", stats.final_rmsnorm_inv_rms,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_weight", stats.final_rmsnorm_weight,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_normalized",
                    stats.final_rmsnorm_normalized, &need_comma);
  trace_print_stats(file, "final_rmsnorm_output", stats.final_rmsnorm_output,
                    &need_comma);
  trace_print_stats(file, "classifier_input_scale", stats.classifier_input_scale,
                    &need_comma);
  trace_print_stats(file, "classifier_input_int8_code",
                    stats.classifier_input_int8_code, &need_comma);
  trace_print_stats(file, "classifier_weight_scale",
                    stats.classifier_weight_scale, &need_comma);
  trace_print_stats(file, "classifier_scale_product",
                    stats.classifier_scale_product, &need_comma);
  trace_print_stats(file, "classifier_group_value",
                    stats.classifier_group_value, &need_comma);
  trace_print_stats(file, "classifier_accumulator",
                    stats.classifier_accumulator, &need_comma);
  trace_print_stats(file, "classifier_output", stats.classifier_output,
                    &need_comma);
  trace_print_stats(file, "logits", stats.logits, &need_comma);
  trace_print_stats(file, "topk_logits", stats.topk_logits, &need_comma);
  trace_print_stats(file, "top1_token", stats.top1_token, &need_comma);
  trace_print_stats(file, "logit_gap", stats.logit_gap, &need_comma);
  fprintf(file, "}}\n");
}

static void trace_write_record(float *logits, int vocab_size) {
  if (!TRACE.enabled || TRACE.file == NULL)
    return;
  TRACE.logits = trace_stats_from_vector(logits, vocab_size);
  TRACE.logits_topk = trace_topk_from_logits(logits, vocab_size, TRACE.topk);

  FILE *file = TRACE.file;
  fprintf(file,
          "{\"step\":%d,\"pos\":%d,\"token\":%d,\"layer\":%d,"
          "\"has_layer\":%d,",
          TRACE.step, TRACE.step, TRACE.token, TRACE.layer, TRACE.has_layer);

  fprintf(file, "\"logits_topk\":[");
  for (int i = 0; i < TRACE.logits_topk.k; i++) {
    if (i)
      fprintf(file, ",");
    fprintf(file, "{\"id\":%d,\"value\":%.9g}", TRACE.logits_topk.ids[i],
            TRACE.logits_topk.values[i]);
  }
  fprintf(file, "],");

  fprintf(file,
          "\"attention\":{\"entropy\":%.9g,\"max_prob\":%.9g,\"peak_t\":%d},",
          TRACE.att_entropy, TRACE.att_max_prob, TRACE.att_peak_t);

  fprintf(file, "\"stats\":{");
  int need_comma = 0;
  trace_print_stats(file, "q", TRACE.q, &need_comma);
  trace_print_stats(file, "k", TRACE.k, &need_comma);
  trace_print_stats(file, "v", TRACE.v, &need_comma);
  trace_print_stats(file, "xb_attention_rmsnorm", TRACE.xb_attention_rmsnorm,
                    &need_comma);
  trace_print_stats(file, "att_scores", TRACE.att_scores, &need_comma);
  trace_print_stats(file, "att_weights", TRACE.att_weights, &need_comma);
  trace_print_stats(file, "weighted_sum", TRACE.weighted_sum, &need_comma);
  trace_print_stats(file, "xb2_attention_projected",
                    TRACE.xb2_attention_projected, &need_comma);
  trace_print_stats(file, "x_after_attention_residual",
                    TRACE.x_after_attention_residual, &need_comma);
  trace_print_stats(file, "xb_ffn_projected", TRACE.xb_ffn_projected,
                    &need_comma);
  trace_print_stats(file, "x_after_layer", TRACE.x_after_layer, &need_comma);
  trace_print_stats(file, "x_after_final_rmsnorm",
                    TRACE.x_after_final_rmsnorm, &need_comma);
  trace_print_stats(file, "logits", TRACE.logits, &need_comma);
  fprintf(file, "}}\n");
  fflush(file);
}


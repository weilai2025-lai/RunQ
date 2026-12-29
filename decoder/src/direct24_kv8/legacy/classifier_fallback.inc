/* Reference-only vocabulary scores when observation is requested or the integer
 * classifier is disabled. */
  // classifier into logits
  quantize(&s->xq, x, dim);
  if (QKV_PROFILE.enabled) {
    final_stats.classifier_input_scale =
        trace_stats_from_vector(s->xq.s, dim / GS);
    final_stats.classifier_input_int8_code =
        trace_stats_from_int8_vector(s->xq.q, dim);
    classifier_sat_count = trace_count_int8_abs_value(s->xq.q, dim, 127);
    QKVMatmulStats classifier_stats = CLASSIFIER_FIXEDQ.enabled
                                          ? matmul_classifier_fixedq_profiled(
                                                s->logits, &s->xq, w->wcls,
                                                dim, p->vocab_size)
                                          : matmul_qkv_profiled(
                                                s->logits, &s->xq, w->wcls,
                                                dim, p->vocab_size);
    final_stats.classifier_weight_scale = classifier_stats.w_scale;
    final_stats.classifier_scale_product = classifier_stats.scale_product;
    final_stats.classifier_group_value = classifier_stats.group_value;
    final_stats.classifier_accumulator = classifier_stats.acc;
    final_stats.classifier_output = classifier_stats.output;
  } else if (CLASSIFIER_FIXEDQ.enabled) {
    matmul_classifier_fixedq(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
  } else {
    matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
  }


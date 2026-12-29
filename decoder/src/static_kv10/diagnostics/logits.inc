/* Trace and top-k comparison for observation only. The selected code uses c26_next. */
  if (QKV_PROFILE.enabled) {
    final_stats.logits = trace_stats_from_vector(s->logits, p->vocab_size);
    TraceTopK topk = trace_topk_from_logits(s->logits, p->vocab_size, 5);
    final_stats.topk_logits = trace_stats_from_topk_values(topk);
    if (topk.k > 0) {
      final_stats.top1_token = trace_stats_from_scalar((float)topk.ids[0]);
    }
    if (topk.k > 1) {
      final_stats.logit_gap =
          trace_stats_from_scalar(topk.values[0] - topk.values[1]);
    }
    qkv_profile_write_final_record(pos, token, final_stats,
                                   classifier_sat_count);
  }
  if (TRACE.enabled) {
    trace_write_record(s->logits, p->vocab_size);
  }

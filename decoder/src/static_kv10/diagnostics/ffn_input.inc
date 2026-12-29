/* Optional FFN input records. */
    if (QKV_PROFILE.enabled) {
      ffn_xq_scale_stats = trace_stats_from_vector(s->xq.s, dim / GS);
      ffn_xq_q_stats = trace_stats_from_int8_vector(s->xq.q, dim);
      ffn_xq_sat_count = trace_count_int8_abs_value(s->xq.q, dim, 127);
    }

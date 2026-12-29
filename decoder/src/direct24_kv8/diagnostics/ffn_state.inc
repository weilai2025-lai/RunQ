/* Input comparison buffers for the FFN. */
    TraceStats ffn_xb_stats = trace_empty_stats();
    TraceStats ffn_xq_scale_stats = trace_empty_stats();
    TraceStats ffn_xq_q_stats = trace_empty_stats();
    int ffn_xq_sat_count = 0;
    int ffn_xq_preclamp_overflow_count = 0;
    TraceStats ffn_dynamic_xq_scale_stats = trace_empty_stats();
    TraceStats ffn_dynamic_xq_q_stats = trace_empty_stats();
    int ffn_dynamic_xq_sat_count = 0;
    TraceStats ffn_static_dequant_error_abs = trace_empty_stats();
    TraceStats ffn_dynamic_dequant_error_abs = trace_empty_stats();
    TraceStats ffn_static_vs_dynamic_dequant_abs = trace_empty_stats();
    if (QKV_PROFILE.enabled) {
      ffn_xb_stats = trace_stats_from_vector(s->xb, dim);
    }

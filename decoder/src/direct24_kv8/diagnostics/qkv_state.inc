/* Scratch counters for the projection input comparison. */
    TraceStats dynamic_xq_scale_stats = trace_empty_stats();
    TraceStats dynamic_xq_q_stats = trace_empty_stats();
    int dynamic_xq_sat_count = 0;
    int xq_preclamp_overflow_count = 0;
    TraceStats static_dequant_error_abs = trace_empty_stats();
    TraceStats dynamic_dequant_error_abs = trace_empty_stats();
    TraceStats static_vs_dynamic_dequant_abs = trace_empty_stats();

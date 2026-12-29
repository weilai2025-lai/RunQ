/* Initialize projection comparison counters. */
    QKVMatmulStats qkv_q_stats = qkv_matmul_empty_stats();
    QKVMatmulStats qkv_k_stats = qkv_matmul_empty_stats();
    QKVMatmulStats qkv_v_stats = qkv_matmul_empty_stats();
    QKVMatmulStats wo_stats = qkv_matmul_empty_stats();
    QKVMatmulStats ffn_w1_stats = qkv_matmul_empty_stats();
    QKVMatmulStats ffn_w3_stats = qkv_matmul_empty_stats();
    QKVMatmulStats ffn_w2_stats = qkv_matmul_empty_stats();
    TraceStats qkv_xb_stats = trace_empty_stats();
    TraceStats qkv_xq_scale_stats = trace_empty_stats();
    TraceStats qkv_xq_q_stats = trace_empty_stats();
    TraceStats qkv_q_after_rope_stats = trace_empty_stats();
    TraceStats qkv_k_after_rope_stats = trace_empty_stats();
    int qkv_xq_sat_count = 0;

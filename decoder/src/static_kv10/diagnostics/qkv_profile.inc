/* Handle the historical QKV profile. */
      qkv_xb_stats = trace_stats_from_vector(s->xb, dim);
      qkv_xq_scale_stats = trace_stats_from_vector(s->xq.s, dim / GS);
      qkv_xq_q_stats = trace_stats_from_int8_vector(s->xq.q, dim);
      qkv_xq_sat_count = trace_count_int8_abs_value(s->xq.q, dim, 127);
      if (QKV_FIXED_BRIDGE.enabled) {
        qkv_q_stats = matmul_qkv_fixed_bridge_profiled(
            s->q, &s->xq, w->wq + l, dim, dim, l, 0);
        qkv_k_stats = matmul_qkv_fixed_bridge_profiled(
            s->k, &s->xq, w->wk + l, dim, kv_dim, l, 1);
        qkv_v_stats = matmul_qkv_fixed_bridge_profiled(
            s->v, &s->xq, w->wv + l, dim, kv_dim, l, 2);
      } else {
        qkv_q_stats = matmul_qkv_profiled(s->q, &s->xq, w->wq + l, dim, dim);
        qkv_k_stats =
            matmul_qkv_profiled(s->k, &s->xq, w->wk + l, dim, kv_dim);
        qkv_v_stats =
            matmul_qkv_profiled(s->v, &s->xq, w->wv + l, dim, kv_dim);
      }

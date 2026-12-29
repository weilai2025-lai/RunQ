/* Record projected vectors for the optional trace. */
    if (QKV_PROFILE.enabled) {
      qkv_q_after_rope_stats = trace_stats_from_vector(s->q, dim);
      qkv_k_after_rope_stats = trace_stats_from_vector(s->k, kv_dim);
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.has_layer = 1;
      TRACE.q = trace_stats_from_vector(s->q, dim);
      TRACE.k = trace_stats_from_vector(s->k, kv_dim);
      TRACE.v = trace_stats_from_vector(s->v, kv_dim);
    }


/* Record optional Wo output statistics. */
    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.xb2_attention_projected = trace_stats_from_vector(s->xb2, dim);
    }

    if (QKV_PROFILE.enabled) {
      full_stats.attention_residual_operand_a = trace_stats_from_vector(x, dim);
      full_stats.attention_residual_operand_b =
          trace_stats_from_vector(s->xb2, dim);
    }


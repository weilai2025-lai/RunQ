/* Capture projection statistics without changing the residual operands. */
    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.xb_ffn_projected = trace_stats_from_vector(s->xb, dim);
    }

    if (QKV_PROFILE.enabled) {
      full_stats.ffn_residual_operand_a = trace_stats_from_vector(x, dim);
      full_stats.ffn_residual_operand_b = trace_stats_from_vector(s->xb, dim);
    }


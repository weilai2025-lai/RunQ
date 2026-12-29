/* Optional first residual diagnostics. */
    if (QKV_PROFILE.enabled) {
      full_stats.attention_residual_output = trace_stats_from_vector(x, dim);
      full_stats.hidden_after_attention_residual =
          full_stats.attention_residual_output;
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.x_after_attention_residual = trace_stats_from_vector(x, dim);
    }


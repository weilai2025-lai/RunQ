/* Optional trace of the first normalization. */
    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.has_layer = 1;
      TRACE.xb_attention_rmsnorm = trace_stats_from_vector(s->xb, dim);
    }


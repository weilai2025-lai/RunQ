/* Historical FFN profiling branch, not the selected pair of integer projections. */
      if (FFN_FIXEDQ.enabled) {
        ffn_w1_stats = matmul_ffn_fixedq_profiled(
            s->hb, &s->xq, w->w1 + l, dim, hidden_dim, l,
            FFN_W1_ACCUMULATOR, FFN_W1_OUTPUT);
        ffn_w3_stats = matmul_ffn_fixedq_profiled(
            s->hb2, &s->xq, w->w3 + l, dim, hidden_dim, l,
            FFN_W3_ACCUMULATOR, FFN_W3_OUTPUT);
      } else {
        ffn_w1_stats = matmul_qkv_profiled(s->hb, &s->xq, w->w1 + l, dim,
                                           hidden_dim);
        ffn_w3_stats = matmul_qkv_profiled(s->hb2, &s->xq, w->w3 + l, dim,
                                           hidden_dim);
      }
      full_stats.ffn_w1_accumulator = ffn_w1_stats.acc;
      full_stats.ffn_w1_output = ffn_w1_stats.output;
      full_stats.ffn_w3_accumulator = ffn_w3_stats.acc;
      full_stats.ffn_w3_output = ffn_w3_stats.output;

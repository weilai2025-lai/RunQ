/* The selected path uses rope_rotate. This older trigonometric implementation is only
 * a fallback. */
    // RoPE relative positional encoding: complex-valued rotate q and k in each
    // head
    for (int i = 0; i < dim; i += 2) {
      int head_dim = i % head_size;
      float freq = 1.0f / powf(500000.0f, head_dim / (float)head_size);
      float val = pos * freq;
      float fcr = cosf(val);
      float fci = sinf(val);
      if (ROPE_FIXEDQ.enabled) {
        fcr = rope_fixedq_apply(fcr, l, ROPE_COS_FACTOR);
        fci = rope_fixedq_apply(fci, l, ROPE_SIN_FACTOR);
      }
      if (QKV_PROFILE.enabled) {
        trace_stats_add(&full_stats.rope_cos_factor, fcr);
        trace_stats_add(&full_stats.rope_sin_factor, fci);
      }
      int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
      for (int v = 0; v < rotn; v++) {
        float *vec =
            v == 0 ? s->q : s->k; // the vector to rotate (query or key)
        float v0 = vec[i];
        float v1 = vec[i + 1];
        if (ROPE_FIXEDQ.enabled) {
          RopeFixedStage input_stage = v == 0 ? ROPE_Q_BEFORE : ROPE_K_BEFORE;
          v0 = rope_fixedq_apply(v0, l, input_stage);
          v1 = rope_fixedq_apply(v1, l, input_stage);
        }
        float even_times_cos = v0 * fcr;
        float odd_times_sin = v1 * fci;
        float even_times_sin = v0 * fci;
        float odd_times_cos = v1 * fcr;
        if (ROPE_FIXEDQ.enabled) {
          if (v == 0) {
            even_times_cos =
                rope_fixedq_apply(even_times_cos, l, ROPE_Q_EVEN_COS);
            odd_times_sin =
                rope_fixedq_apply(odd_times_sin, l, ROPE_Q_ODD_SIN);
            even_times_sin =
                rope_fixedq_apply(even_times_sin, l, ROPE_Q_EVEN_SIN);
            odd_times_cos =
                rope_fixedq_apply(odd_times_cos, l, ROPE_Q_ODD_COS);
          } else {
            even_times_cos =
                rope_fixedq_apply(even_times_cos, l, ROPE_K_EVEN_COS);
            odd_times_sin =
                rope_fixedq_apply(odd_times_sin, l, ROPE_K_ODD_SIN);
            even_times_sin =
                rope_fixedq_apply(even_times_sin, l, ROPE_K_EVEN_SIN);
            odd_times_cos =
                rope_fixedq_apply(odd_times_cos, l, ROPE_K_ODD_COS);
          }
        }
        if (QKV_PROFILE.enabled) {
          if (v == 0) {
            trace_stats_add(&full_stats.q_even_times_cos, even_times_cos);
            trace_stats_add(&full_stats.q_odd_times_sin, odd_times_sin);
            trace_stats_add(&full_stats.q_even_times_sin, even_times_sin);
            trace_stats_add(&full_stats.q_odd_times_cos, odd_times_cos);
          } else {
            trace_stats_add(&full_stats.k_even_times_cos, even_times_cos);
            trace_stats_add(&full_stats.k_odd_times_sin, odd_times_sin);
            trace_stats_add(&full_stats.k_even_times_sin, even_times_sin);
            trace_stats_add(&full_stats.k_odd_times_cos, odd_times_cos);
          }
        }
        float out0 = even_times_cos - odd_times_sin;
        float out1 = even_times_sin + odd_times_cos;
        if (ROPE_FIXEDQ.enabled) {
          RopeFixedStage output_stage = v == 0 ? ROPE_Q_AFTER : ROPE_K_AFTER;
          out0 = rope_fixedq_apply(out0, l, output_stage);
          out1 = rope_fixedq_apply(out1, l, output_stage);
        }
        vec[i] = out0;
        vec[i + 1] = out1;
      }
    }

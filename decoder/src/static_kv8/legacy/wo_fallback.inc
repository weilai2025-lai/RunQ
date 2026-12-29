/* The selected edition sets wo14_mode before the first layer, so these early paths
 * are not active. */
    // final matmul to get the output of the attention
    if (wo13_enabled) {
      wo13_quantize(&s->xq,s->xb,l,pos);
    } else if (WO_STATIC_INPUT.enabled) {
      wo_quantize_static_input(&s->xq, s->xb, dim, l);
    } else {
      quantize(&s->xq, s->xb, dim);
    }
    if (QKV_PROFILE.enabled) {
      full_stats.wo_input_scale = trace_stats_from_vector(s->xq.s, dim / GS);
      full_stats.wo_input_int8_code =
          trace_stats_from_int8_vector(s->xq.q, dim);
      if (WO_FIXEDQ.enabled) {
        wo_stats =
            matmul_wo_fixedq_profiled(s->xb2, &s->xq, w->wo + l, dim, dim, l);
      } else {
        wo_stats = matmul_qkv_profiled(s->xb2, &s->xq, w->wo + l, dim, dim);
      }
      full_stats.wo_accumulator = wo_stats.acc;
      full_stats.wo_output = wo_stats.output;
    } else if (WO_FIXEDQ.enabled) {
      matmul_wo_fixedq(s->xb2, &s->xq, w->wo + l, dim, dim, l);
    } else {
      matmul(s->xb2, &s->xq, w->wo + l, dim, dim);
    }


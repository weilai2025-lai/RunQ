/* Diagnostic comparison for FFN activation codes. */
        quantize(&s->xq, s->xb, dim);
        int groups = dim / GS;
        int8_t *dynamic_q_ref = malloc((size_t)dim * sizeof(int8_t));
        float *dynamic_s_ref = malloc((size_t)groups * sizeof(float));
        if (dynamic_q_ref == NULL || dynamic_s_ref == NULL) {
          fprintf(stderr, "malloc failed for FFN dynamic quantize reference\n");
          exit(EXIT_FAILURE);
        }
        memcpy(dynamic_q_ref, s->xq.q, (size_t)dim * sizeof(int8_t));
        memcpy(dynamic_s_ref, s->xq.s, (size_t)groups * sizeof(float));
        ffn_dynamic_xq_scale_stats =
            trace_stats_from_vector(dynamic_s_ref, groups);
        ffn_dynamic_xq_q_stats =
            trace_stats_from_int8_vector(dynamic_q_ref, dim);
        ffn_dynamic_xq_sat_count =
            trace_count_int8_abs_value(dynamic_q_ref, dim, 127);
        ffn_dynamic_dequant_error_abs =
            qkv_dequant_error_stats(&s->xq, s->xb, dim);

        ffn_xq_preclamp_overflow_count = count_static_preclamp_overflow(
            s->xb, dim, FFN_STATIC_INPUT.scale[l]);
        ffn_quantize_static_input(&s->xq, s->xb, dim, l);
        ffn_static_dequant_error_abs =
            qkv_dequant_error_stats(&s->xq, s->xb, dim);
        ffn_static_vs_dynamic_dequant_abs =
            qkv_dequant_diff_stats(dynamic_q_ref, dynamic_s_ref, &s->xq, dim);

        free(dynamic_q_ref);
        free(dynamic_s_ref);

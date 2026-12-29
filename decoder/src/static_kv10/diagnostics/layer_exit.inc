/* Optional per-layer output report. No data returns from this report to the next
 * layer. */
    if (QKV_PROFILE.enabled) {
      full_stats.ffn_residual_output = trace_stats_from_vector(x, dim);
      full_stats.hidden_after_ffn_residual = full_stats.ffn_residual_output;
      qkv_profile_write_record(
          pos, token, l, qkv_xb_stats, qkv_xq_scale_stats, qkv_xq_q_stats,
          qkv_xq_sat_count, xq_preclamp_overflow_count,
          dynamic_xq_scale_stats, dynamic_xq_q_stats, dynamic_xq_sat_count,
          static_dequant_error_abs,
          dynamic_dequant_error_abs, static_vs_dynamic_dequant_abs,
          qkv_q_stats, qkv_k_stats, qkv_v_stats, qkv_q_after_rope_stats,
          qkv_k_after_rope_stats, ffn_xb_stats, ffn_xq_scale_stats,
          ffn_xq_q_stats, ffn_xq_sat_count,
          ffn_xq_preclamp_overflow_count, ffn_dynamic_xq_scale_stats,
          ffn_dynamic_xq_q_stats, ffn_dynamic_xq_sat_count,
          ffn_static_dequant_error_abs, ffn_dynamic_dequant_error_abs,
          ffn_static_vs_dynamic_dequant_abs, full_stats);
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.x_after_layer = trace_stats_from_vector(x, dim);
    }

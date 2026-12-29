/* Record the pre-normalization reference state when requested. */
    FullPathStats full_stats = full_path_empty_stats();
    if (QKV_PROFILE.enabled) {
      full_stats.token_embedding_output = token_embedding_stats;
      full_stats.initial_hidden_state = token_embedding_stats;
      full_stats.hidden_before_attention_rmsnorm =
          trace_stats_from_vector(x, dim);
    }


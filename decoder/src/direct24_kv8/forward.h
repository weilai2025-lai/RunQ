/* One call consumes one token at pos. Update all layer caches before the next
 * position. The same layer loop serves prompt positions and generated tokens. */

float *forward(Transformer *transformer, int token, int pos) {

  // a few convenience variables
  Config *p = &transformer->config;
  TransformerWeights *w = &transformer->weights;
  RunState *s = &transformer->state;
  float *x = s->x;
  int dim = p->dim;
  int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
  int kv_mul =
      p->n_heads /
      p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
  int hidden_dim = p->hidden_dim;
  int head_size = dim / p->n_heads;

  /* 01 / Embedding. Read one row. emb_rms and the wide skip signal are two views of its
   * product. */
  // copy the token embedding into x
  if(QKV_PROFILE.enabled || !RMSNORM_RTL.enabled || res15_b!=32 || res15_f[0]!=31)abort();
  emb_token(w->q_tokens,token,pos);
  TraceStats token_embedding_stats = trace_empty_stats();
  if (QKV_PROFILE.enabled) {
    token_embedding_stats = trace_stats_from_vector(x, dim);
  }

  // forward all the layers
  for (int l = 0; l < p->n_layers; l++) {
#include "diagnostics/layer_entry.inc"
    /* 02 / Layer entry. Layer zero consumes the embedding. Later layers consume i23_next. */
    i23_enter(x,l,pos,dim);
    // attention rmsnorm
    rmsnorm_computeq(s->xb, x, w->rms_att_weight + l * dim, dim,
                     "att_rmsnorm_compute", l);
    emb_active=0;i23_active=0;
    act_fakeq_vector("att_rmsnorm", l, s->xb, dim);
#include "diagnostics/pre_qkv.inc"
    /* 03 / Projection input. Use the captured RMSNorm output and the layer reciprocal. */
    // qkv matmuls for this position. When QKV_STATIC_INPUT is enabled, only
    // this activation quantization point uses the configured per-layer scale.
#include "diagnostics/qkv_state.inc"
    if (QKV_STATIC_INPUT.enabled) {
      if (QKV_PROFILE.enabled) {
#include "diagnostics/input_comparison.inc"
      } else {
        qkv_quantize_static_input(&s->xq, s->xb, dim, l);
      }
    } else {
      quantize(&s->xq, s->xb, dim);
    }
#include "diagnostics/qkv_counters.inc"
    if (QKV_PROFILE.enabled) {
#include "diagnostics/qkv_profile.inc"
    } else if (QKV_FIXED_BRIDGE.enabled) {
      matmul_qkv_fixed_bridge(s->q, &s->xq, w->wq + l, dim, dim, l, 0);
      matmul_qkv_fixed_bridge(s->k, &s->xq, w->wk + l, dim, kv_dim, l, 1);
      matmul_qkv_fixed_bridge(s->v, &s->xq, w->wv + l, dim, kv_dim, l, 2);
    } else if (QKV_ACCUMULATOR_STORE.enabled) {
      matmul_qkv_accumulator_store(s->q, &s->xq, w->wq + l, dim, dim);
      matmul_qkv_accumulator_store(s->k, &s->xq, w->wk + l, dim, kv_dim);
      matmul_qkv_accumulator_store(s->v, &s->xq, w->wv + l, dim, kv_dim);
    } else {
      /* 04 / Q, K, V. One encoded input feeds three matrices. Each row has 48 groups of 64. */
      integer_group_matmul(s->q, &s->xq, w->wq + l, dim, dim, l, 0);
      integer_group_matmul(s->k, &s->xq, w->wk + l, dim, kv_dim, l, 1);
      integer_group_matmul(s->v, &s->xq, w->wv + l, dim, kv_dim, l, 2);
    }

    /* 05 / Position. Rotate Q and K at pos before appending K. V is not rotated. */
    if (rope_bits) {
      rope_rotate(s->q, s->k, dim, kv_dim, head_size, pos, l);
    } else {
#include "legacy/rotation_fallback.inc"

    }

#include "diagnostics/post_rotation.inc"
    /* 06 / Cache write. Plane 0 is K and plane 1 is V. The integer stores are
     * attention_k_codes and wv_cache, not their float mirrors. */
    // save key,value at this time step (pos) to our kv cache
    int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
    float *key_cache_row = s->key_cache + loff + pos * kv_dim;
    float *value_cache_row = s->value_cache + loff + pos * kv_dim;
    if (KV_FAKEQ.enabled) {
      float k_scale = KV_FAKEQ.k_scale[l];
      float v_scale = KV_FAKEQ.v_scale[l];
      for (int i = 0; i < kv_dim; i++) {
        key_cache_row[i] =
            kv24_write(l,pos,i,0,s->k[i],k_scale,KV_FAKEQ.qmax);
        attention_store_k(l, pos, i, s->k[i], k_scale, KV_FAKEQ.qmax, key_cache_row[i]);
        value_cache_row[i] =
            kv24_write(l,pos,i,1,s->v[i],v_scale,KV_FAKEQ.qmax);
        wv_store(l, pos, i, s->v[i], v_scale, KV_FAKEQ.qmax, value_cache_row[i]);
      }
    } else {
      memcpy(key_cache_row, s->k, kv_dim * sizeof(*key_cache_row));
      memcpy(value_cache_row, s->v, kv_dim * sizeof(*value_cache_row));
    }

#include "diagnostics/head_state.inc"
    /* 07 / Attention. Read only positions 0..pos. The head worker computes QK scores,
     * Softmax codes and the V reduction in this order. */
    if (attention_bits && softmax_integer_enabled && wv_bits &&
        !TRACE.enabled && !QKV_PROFILE.enabled && !ATTENTION_SCORE_FIXEDQ.enabled &&
        !SOFTMAX_FIXEDQ.enabled && !WEIGHTED_SUM_FIXEDQ.enabled &&
        p->n_heads == 24 && head_size == 128 && kv_dim == 1024 && kv_mul == 3) {
      accel_attention_heads(s->xb, s->att, s->q, s->key_cache + loff,
          s->value_cache + loff, l, pos, p->seq_len);
    } else {
#include "legacy/head_fallback.inc"
    }

#include "diagnostics/head_report.inc"
    /* 08 / Wo. Keep the signed 24-bit weighted-V code and its fraction. Bypass the int8
     * encoder; select c.direct (U0.24) for the int8 weight groups. */
    if (wo14_mode) {
      if (wo14_mode == 1) wo13_quantize(&s->xq, s->xb, l, pos);
      wo14_matmul(s->xb2, &s->xq, w->wo + l, l);
    } else if (getenv("RUNQ_WO_DIRECT24")) {
      wo_direct_matmul(s->xb2, w->wo + l, dim, dim, l);
    } else {
#include "legacy/wo_fallback.inc"
    }

#include "diagnostics/post_wo.inc"
    /* 09 / First residual. Preserve the wide sum for the later addition; pass a separate
     * aligned code to FFN normalization. */
    // residual connection back into x
    r22_first(x,dim,l,pos);

#include "diagnostics/post_first_add.inc"
    /* 10 / Second RMSNorm. This site has its own table and a separate input reciprocal. */
    // ffn rmsnorm
    if (QKV_PROFILE.enabled) {
      full_stats.hidden_before_ffn_rmsnorm = trace_stats_from_vector(x, dim);
    }
    rmsnorm_computeq(s->xb, x, w->rms_ffn_weight + l * dim, dim,
                     "ffn_rmsnorm_compute", l);
    h17_active=0;

    // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
    // first calculate self.w1(x) and self.w3(x)
#include "diagnostics/ffn_state.inc"
    if (FFN_STATIC_INPUT.enabled) {
      if (QKV_PROFILE.enabled) {
#include "diagnostics/ffn_comparison.inc"
      } else {
        ffn_quantize_static_input(&s->xq, s->xb, dim, l);
      }
    } else {
      quantize(&s->xq, s->xb, dim);
    }
#include "diagnostics/ffn_input.inc"
    if (QKV_PROFILE.enabled) {
#include "diagnostics/ffn_profile.inc"
    } else if (FFN_FIXEDQ.enabled) {
      matmul_ffn_fixedq(s->hb, &s->xq, w->w1 + l, dim, hidden_dim, l,
                        FFN_W1_ACCUMULATOR, FFN_W1_OUTPUT);
      matmul_ffn_fixedq(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim, l,
                        FFN_W3_ACCUMULATOR, FFN_W3_OUTPUT);
    } else {
      /* 11 / Feed-forward expansion. The same encoded vector feeds W1 and W3, each on its
       * own output grid. */
      integer_group_matmul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim, l, 3);
      integer_group_matmul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim, l, 4);
    }

    /* 12 / Gate and projection. Combine SiLU(W1) with W3 before W2 reduces the hidden
     * width back to 3072. */
    // Fixed-point SiLU/gating consumes the saved W1/W3 integer codes.
    if (FFN_FIXEDQ.enabled || QKV_PROFILE.enabled || hidden_dim != 8192 || f18_mode != 1) {
      fprintf(stderr, "S19 requires the frozen Experiment 18 path\n"); exit(2);
    }
    for (int i = 0; i < hidden_dim; i++) {
      s->hb[i] = s19_apply(s->hb[i], s->hb2[i], f18_fraction[l][0][1],
          f18_fraction[l][1][1], l, pos, i);
    }

    w20_matmul(s->xb, s->hb, &s->hq, w->w2+l, l, pos);

#include "diagnostics/post_w2.inc"
    /* 13 / Second residual. Add W2 to the saved first sum. The next layer reads i23_next,
     * not the trace. */
    // residual connection
    for (int i = 0; i < dim; i++) {
      x[i] = r22_second(x+i, s->xb[i], l, pos, i);
    }

#include "diagnostics/layer_exit.inc"
  }

  /* 14 / Final normalization. Run once after all 28 layers. An intermediate prompt
   * position needs no prediction. */
  // final rmsnorm
  FinalPathStats final_stats = final_path_empty_stats();
  f25_final(x, w->rms_final_weight, dim, pos);

  if (TRACE.enabled) {
    TRACE.x_after_final_rmsnorm = trace_stats_from_vector(x, dim);
  }

  /* Skipping is permitted only at teacher-forced intermediate prompt
   * positions. Final RMSNorm and all Transformer/KV work still run. */
  if (accel_skip_classifier) {
    if (!c26_enabled() || c26_observe || QKV_PROFILE.enabled || TRACE.enabled) {
      fprintf(stderr,"classifier skipping requires selected integer path and compact probes\n");
      exit(2);
    }
    return s->logits;
  }
  int classifier_sat_count = 0;
  if (!c26_enabled() || c26_observe) {
#include "legacy/classifier_fallback.inc"
  }
  /* 15 / Classifier. Compare integer vocabulary totals. The sampler uses c26_next, not
   * the float logit mirror. */
  if (c26_mode) c26_classifier(s->logits, w->wcls, dim, p->vocab_size, pos);
#include "diagnostics/logits.inc"
  return s->logits;
}


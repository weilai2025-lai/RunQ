/* Optional local quantization probes. Do not copy these reference comparisons into
 * the integer datapath. */

static float qkv_fixed_bridge_apply(float value, QKVFixedFormat fmt) {
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float residual_addq_apply(float a, float b, int layer, int is_ffn) {
  if (!RESIDUAL_ADDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS) {
    return a + b;
  }
  QKVFixedFormat fmt =
      is_ffn ? RESIDUAL_ADDQ.ffn[layer] : RESIDUAL_ADDQ.attention[layer];
  if (!fmt.valid) {
    return a + b;
  }
  float aq = fixedq_value(a, fmt.step, fmt.clamp_min, fmt.clamp_max);
  float bq = fixedq_value(b, fmt.step, fmt.clamp_min, fmt.clamp_max);
  return fixedq_value(aq + bq, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float rope_fixedq_apply(float value, int layer, RopeFixedStage stage) {
  if (!ROPE_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= ROPE_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!rope_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = ROPE_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float attention_score_fixedq_apply(float value, int layer,
                                          AttentionScoreFixedStage stage) {
  if (!ATTENTION_SCORE_FIXEDQ.enabled || layer < 0 ||
      layer >= ACT_FAKEQ_MAX_LAYERS || stage < 0 ||
      stage >= ATTENTION_SCORE_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!attention_score_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = ATTENTION_SCORE_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float softmax_fixedq_apply(float value, int layer,
                                  SoftmaxFixedStage stage) {
  if (!SOFTMAX_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= SOFTMAX_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!softmax_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = SOFTMAX_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float weighted_sum_fixedq_apply(float value, int layer,
                                       WeightedSumFixedStage stage) {
  if (!WEIGHTED_SUM_FIXEDQ.enabled || layer < 0 ||
      layer >= ACT_FAKEQ_MAX_LAYERS || stage < 0 ||
      stage >= WEIGHTED_SUM_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!weighted_sum_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = WEIGHTED_SUM_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float wo_fixedq_apply(float value, int layer, WoFixedStage stage) {
  if (!WO_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= WO_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!wo_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = WO_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float ffn_fixedq_apply(float value, int layer, FfnFixedStage stage) {
  if (!FFN_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= FFN_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!ffn_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = FFN_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float classifier_fixedq_apply(float value, ClassifierFixedStage stage) {
  if (!CLASSIFIER_FIXEDQ.enabled || stage < 0 ||
      stage >= CLASSIFIER_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!classifier_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = CLASSIFIER_FIXEDQ.stage[stage];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static void qkv_accumulator_store_set_bits(int bits) {
  if (bits < 2 || bits > 30) {
    fprintf(stderr, "invalid QKV accumulator storage bits: %d\n", bits);
    exit(EXIT_FAILURE);
  }
  int64_t min64 = -(1LL << (bits - 1));
  int64_t max64 = (1LL << (bits - 1)) - 1;
  QKV_ACCUMULATOR_STORE.enabled = 1;
  QKV_ACCUMULATOR_STORE.bits = bits;
  QKV_ACCUMULATOR_STORE.min = (int32_t)min64;
  QKV_ACCUMULATOR_STORE.max = (int32_t)max64;
}

static int32_t qkv_accumulator_store_apply(int32_t value) {
  if (!QKV_ACCUMULATOR_STORE.enabled) {
    return value;
  }
  if (value > QKV_ACCUMULATOR_STORE.max) {
    return QKV_ACCUMULATOR_STORE.max;
  }
  if (value < QKV_ACCUMULATOR_STORE.min) {
    return QKV_ACCUMULATOR_STORE.min;
  }
  return value;
}


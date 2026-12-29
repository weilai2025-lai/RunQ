/* Old per-stage format sweep, not the probability LUT datapath. */

static void softmax_fixedq_init(void) {
  SOFTMAX_FIXEDQ.enabled = 0;
  SOFTMAX_FIXEDQ.loaded_rows = 0;
  SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT;
  for (int stage = 0; stage < SOFTMAX_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      SOFTMAX_FIXEDQ.stage[stage][layer].valid = 0;
      SOFTMAX_FIXEDQ.stage[stage][layer].step = 0.0f;
      SOFTMAX_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      SOFTMAX_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void softmax_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "probability_output") == 0 ||
      strcmp(mode, "output") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT;
  } else if (strcmp(mode, "all") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "row_max") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_ROW_MAX;
  } else if (strcmp(mode, "shifted_score") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_SHIFTED_SCORE;
  } else if (strcmp(mode, "exp_output") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_EXP_OUTPUT;
  } else if (strcmp(mode, "sum_exp") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_SUM_EXP;
  } else if (strcmp(mode, "reciprocal_sum") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_RECIPROCAL_SUM;
  } else {
    fprintf(stderr,
            "invalid Softmax fixed quant mode: %s "
            "(use all|row_max|shifted_score|exp_output|sum_exp|"
            "reciprocal_sum|probability_output)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int softmax_fixedq_stage_enabled(SoftmaxFixedStage stage) {
  switch (stage) {
  case SOFTMAX_ROW_MAX:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_ROW_MAX) != 0;
  case SOFTMAX_SHIFTED_SCORE:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_SHIFTED_SCORE) != 0;
  case SOFTMAX_EXP_OUTPUT:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_EXP_OUTPUT) != 0;
  case SOFTMAX_SUM_EXP:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_SUM_EXP) != 0;
  case SOFTMAX_RECIPROCAL_SUM:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_RECIPROCAL_SUM) != 0;
  case SOFTMAX_PROBABILITY_OUTPUT:
    return (SOFTMAX_FIXEDQ.mode_mask &
            SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int softmax_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "row_max") == 0)
    return SOFTMAX_ROW_MAX;
  if (strcmp(stage, "shifted_score") == 0)
    return SOFTMAX_SHIFTED_SCORE;
  if (strcmp(stage, "exp_output") == 0)
    return SOFTMAX_EXP_OUTPUT;
  if (strcmp(stage, "sum_exp") == 0)
    return SOFTMAX_SUM_EXP;
  if (strcmp(stage, "reciprocal_sum") == 0)
    return SOFTMAX_RECIPROCAL_SUM;
  if (strcmp(stage, "probability_output") == 0)
    return SOFTMAX_PROBABILITY_OUTPUT;
  return -1;
}

static int softmax_fixedq_stage_is_unsigned(SoftmaxFixedStage stage) {
  switch (stage) {
  case SOFTMAX_EXP_OUTPUT:
  case SOFTMAX_SUM_EXP:
  case SOFTMAX_RECIPROCAL_SUM:
  case SOFTMAX_PROBABILITY_OUTPUT:
    return 1;
  default:
    return 0;
  }
}

static void softmax_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open softmax fixed quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for softmax fixed quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  softmax_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty softmax fixed quant table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *stage = strtok(line, ",");
    char *layer_text = strtok(NULL, ",");
    char *integer_bits_text = strtok(NULL, ",");
    char *fractional_bits_text = strtok(NULL, ",");
    (void)strtok(NULL, ",\n\r"); // q_format
    if (stage == NULL || layer_text == NULL || integer_bits_text == NULL ||
        fractional_bits_text == NULL) {
      continue;
    }
    int stage_index = softmax_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid softmax fixed quant row: %s layer %d\n", stage,
              layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    SoftmaxFixedStage fixed_stage = (SoftmaxFixedStage)stage_index;
    if (softmax_fixedq_stage_is_unsigned(fixed_stage)) {
      SOFTMAX_FIXEDQ.stage[stage_index][layer] =
          unsigned_fixed_format_from_bits(integer_bits, fractional_bits);
    } else {
      SOFTMAX_FIXEDQ.stage[stage_index][layer] =
          qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    }
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr, "softmax fixed quant table loaded no usable rows: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  SOFTMAX_FIXEDQ.enabled = 1;
  SOFTMAX_FIXEDQ.loaded_rows = loaded;
}

static void softmax_fixedq_validate_loaded_rows(int n_layers) {
  if (!SOFTMAX_FIXEDQ.enabled) {
    return;
  }
  int missing = 0;
  int first_missing_stage = -1;
  int first_missing_layer = -1;
  for (int stage = 0; stage < SOFTMAX_FIXEDQ_STAGE_COUNT; stage++) {
    if (!softmax_fixedq_stage_enabled((SoftmaxFixedStage)stage)) {
      continue;
    }
    for (int layer = 0; layer < n_layers; layer++) {
      if (!SOFTMAX_FIXEDQ.stage[stage][layer].valid) {
        missing++;
        if (first_missing_stage < 0) {
          first_missing_stage = stage;
          first_missing_layer = layer;
        }
      }
    }
  }
  if (missing > 0) {
    fprintf(stderr,
            "softmax fixed quant table is missing %d required rows for the "
            "selected mode (first missing stage %d layer %d)\n",
            missing, first_missing_stage, first_missing_layer);
    exit(EXIT_FAILURE);
  }
}


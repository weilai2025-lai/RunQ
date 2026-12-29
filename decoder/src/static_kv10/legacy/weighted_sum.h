/* Earlier fake-quantization table for value aggregation. The integrated path retains
 * signed weighted-V codes. */

static void weighted_sum_fixedq_init(void) {
  WEIGHTED_SUM_FIXEDQ.enabled = 0;
  WEIGHTED_SUM_FIXEDQ.loaded_rows = 0;
  WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < WEIGHTED_SUM_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].valid = 0;
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].step = 0.0f;
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void weighted_sum_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "products") == 0 ||
             strcmp(mode, "product") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_PRODUCTS;
  } else if (strcmp(mode, "accumulator") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR;
  } else if (strcmp(mode, "output") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "accumulator_output") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask =
        WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR |
        WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "products_accumulator_output") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ALL;
  } else {
    fprintf(stderr,
            "invalid weighted-sum fixed quant mode: %s "
            "(use all|products|accumulator|output|accumulator_output|"
            "products_accumulator_output)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int weighted_sum_fixedq_stage_enabled(WeightedSumFixedStage stage) {
  switch (stage) {
  case WEIGHTED_SUM_PROBABILITY_TIMES_V:
    return (WEIGHTED_SUM_FIXEDQ.mode_mask &
            WEIGHTED_SUM_FIXEDQ_MODE_PRODUCTS) != 0;
  case WEIGHTED_SUM_ACCUMULATOR:
    return (WEIGHTED_SUM_FIXEDQ.mode_mask &
            WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR) != 0;
  case WEIGHTED_SUM_OUTPUT:
    return (WEIGHTED_SUM_FIXEDQ.mode_mask &
            WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int weighted_sum_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "probability_times_v") == 0)
    return WEIGHTED_SUM_PROBABILITY_TIMES_V;
  if (strcmp(stage, "sum_accumulator") == 0)
    return WEIGHTED_SUM_ACCUMULATOR;
  if (strcmp(stage, "sum_output") == 0)
    return WEIGHTED_SUM_OUTPUT;
  return -1;
}

static void weighted_sum_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open weighted-sum fixed quant table: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for weighted-sum table: %d\n", n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  weighted_sum_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty weighted-sum fixed quant table: %s\n", path);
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
    int stage_index = weighted_sum_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid weighted-sum fixed quant row: %s layer %d\n",
              stage, layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    WEIGHTED_SUM_FIXEDQ.stage[stage_index][layer] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr, "weighted-sum fixed quant table loaded no usable rows: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  WEIGHTED_SUM_FIXEDQ.enabled = 1;
  WEIGHTED_SUM_FIXEDQ.loaded_rows = loaded;
}

static void weighted_sum_fixedq_validate_loaded_rows(int n_layers) {
  if (!WEIGHTED_SUM_FIXEDQ.enabled) {
    return;
  }
  int missing = 0;
  int first_missing_stage = -1;
  int first_missing_layer = -1;
  for (int stage = 0; stage < WEIGHTED_SUM_FIXEDQ_STAGE_COUNT; stage++) {
    if (!weighted_sum_fixedq_stage_enabled((WeightedSumFixedStage)stage)) {
      continue;
    }
    for (int layer = 0; layer < n_layers; layer++) {
      if (!WEIGHTED_SUM_FIXEDQ.stage[stage][layer].valid) {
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
            "weighted-sum fixed quant table is missing %d required rows for "
            "the selected mode (first missing stage %d layer %d)\n",
            missing, first_missing_stage, first_missing_layer);
    exit(EXIT_FAILURE);
  }
}


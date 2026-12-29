/* Earlier score-rounding experiment. See attention/attention_integer.h for the
 * deployed score codes. */

static void attention_score_fixedq_init(void) {
  ATTENTION_SCORE_FIXEDQ.enabled = 0;
  ATTENTION_SCORE_FIXEDQ.loaded_rows = 0;
  ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < ATTENTION_SCORE_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].valid = 0;
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].step = 0.0f;
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void attention_score_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "inputs") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_INPUTS;
  } else if (strcmp(mode, "products") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS;
  } else if (strcmp(mode, "accumulator") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR;
  } else if (strcmp(mode, "scale") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_SCALE;
  } else if (strcmp(mode, "output") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "accumulator_output") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR |
        ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "products_accumulator_output") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS |
        ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR |
        ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "inputs_products_scale") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_INPUTS |
        ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS |
        ATTENTION_SCORE_FIXEDQ_MODE_SCALE;
  } else {
    fprintf(stderr,
            "invalid attention score fixed quant mode: %s "
            "(use all|inputs|products|accumulator|scale|output|"
            "accumulator_output|products_accumulator_output|"
            "inputs_products_scale)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int attention_score_fixedq_stage_enabled(
    AttentionScoreFixedStage stage) {
  switch (stage) {
  case ATTENTION_SCORE_Q_ELEMENT:
  case ATTENTION_SCORE_K_ELEMENT:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_INPUTS) != 0;
  case ATTENTION_SCORE_QK_PRODUCT:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS) != 0;
  case ATTENTION_SCORE_DOT_ACCUMULATOR:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR) != 0;
  case ATTENTION_SCORE_SCALE_FACTOR:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_SCALE) != 0;
  case ATTENTION_SCORE_OUTPUT:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int attention_score_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "q_element") == 0)
    return ATTENTION_SCORE_Q_ELEMENT;
  if (strcmp(stage, "k_element") == 0)
    return ATTENTION_SCORE_K_ELEMENT;
  if (strcmp(stage, "qk_product") == 0)
    return ATTENTION_SCORE_QK_PRODUCT;
  if (strcmp(stage, "dot_accumulator") == 0)
    return ATTENTION_SCORE_DOT_ACCUMULATOR;
  if (strcmp(stage, "scale_factor") == 0)
    return ATTENTION_SCORE_SCALE_FACTOR;
  if (strcmp(stage, "score_output") == 0)
    return ATTENTION_SCORE_OUTPUT;
  return -1;
}

static void attention_score_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open attention score fixed quant table: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for attention score table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  attention_score_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty attention score fixed quant table: %s\n", path);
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
    int stage_index = attention_score_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid attention score fixed quant row: %s layer %d\n",
              stage, layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    ATTENTION_SCORE_FIXEDQ.stage[stage_index][layer] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  int expected = n_layers * ATTENTION_SCORE_FIXEDQ_STAGE_COUNT;
  if (loaded < expected) {
    fprintf(stderr,
            "attention score fixed quant table loaded %d rows, expected %d\n",
            loaded, expected);
    exit(EXIT_FAILURE);
  }
  ATTENTION_SCORE_FIXEDQ.enabled = 1;
  ATTENTION_SCORE_FIXEDQ.loaded_rows = loaded;
}


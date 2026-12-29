/* Early floating-grid rotation options. The deployed computation is in
 * attention/rope_integer.h. */

static void rope_fixedq_init(void) {
  ROPE_FIXEDQ.enabled = 0;
  ROPE_FIXEDQ.loaded_rows = 0;
  ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < ROPE_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      ROPE_FIXEDQ.stage[stage][layer].valid = 0;
      ROPE_FIXEDQ.stage[stage][layer].step = 0.0f;
      ROPE_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      ROPE_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void rope_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "inputs") == 0) {
    ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_INPUTS;
  } else if (strcmp(mode, "factors") == 0) {
    ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_FACTORS;
  } else if (strcmp(mode, "products") == 0) {
    ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_PRODUCTS;
  } else if (strcmp(mode, "outputs") == 0) {
    ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_OUTPUTS;
  } else if (strcmp(mode, "inputs_outputs") == 0) {
    ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_INPUTS | ROPE_FIXEDQ_MODE_OUTPUTS;
  } else if (strcmp(mode, "factors_products") == 0) {
    ROPE_FIXEDQ.mode_mask = ROPE_FIXEDQ_MODE_FACTORS | ROPE_FIXEDQ_MODE_PRODUCTS;
  } else {
    fprintf(stderr,
            "invalid RoPE fixed quant mode: %s "
            "(use all|inputs|factors|products|outputs|inputs_outputs|"
            "factors_products)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int rope_fixedq_stage_enabled(RopeFixedStage stage) {
  switch (stage) {
  case ROPE_Q_BEFORE:
  case ROPE_K_BEFORE:
    return (ROPE_FIXEDQ.mode_mask & ROPE_FIXEDQ_MODE_INPUTS) != 0;
  case ROPE_COS_FACTOR:
  case ROPE_SIN_FACTOR:
    return (ROPE_FIXEDQ.mode_mask & ROPE_FIXEDQ_MODE_FACTORS) != 0;
  case ROPE_Q_EVEN_COS:
  case ROPE_Q_ODD_SIN:
  case ROPE_Q_EVEN_SIN:
  case ROPE_Q_ODD_COS:
  case ROPE_K_EVEN_COS:
  case ROPE_K_ODD_SIN:
  case ROPE_K_EVEN_SIN:
  case ROPE_K_ODD_COS:
    return (ROPE_FIXEDQ.mode_mask & ROPE_FIXEDQ_MODE_PRODUCTS) != 0;
  case ROPE_Q_AFTER:
  case ROPE_K_AFTER:
    return (ROPE_FIXEDQ.mode_mask & ROPE_FIXEDQ_MODE_OUTPUTS) != 0;
  default:
    return 0;
  }
}

static int rope_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "q_before_rope") == 0)
    return ROPE_Q_BEFORE;
  if (strcmp(stage, "k_before_rope") == 0)
    return ROPE_K_BEFORE;
  if (strcmp(stage, "cos_factor") == 0)
    return ROPE_COS_FACTOR;
  if (strcmp(stage, "sin_factor") == 0)
    return ROPE_SIN_FACTOR;
  if (strcmp(stage, "q_even_times_cos") == 0)
    return ROPE_Q_EVEN_COS;
  if (strcmp(stage, "q_odd_times_sin") == 0)
    return ROPE_Q_ODD_SIN;
  if (strcmp(stage, "q_even_times_sin") == 0)
    return ROPE_Q_EVEN_SIN;
  if (strcmp(stage, "q_odd_times_cos") == 0)
    return ROPE_Q_ODD_COS;
  if (strcmp(stage, "k_even_times_cos") == 0)
    return ROPE_K_EVEN_COS;
  if (strcmp(stage, "k_odd_times_sin") == 0)
    return ROPE_K_ODD_SIN;
  if (strcmp(stage, "k_even_times_sin") == 0)
    return ROPE_K_EVEN_SIN;
  if (strcmp(stage, "k_odd_times_cos") == 0)
    return ROPE_K_ODD_COS;
  if (strcmp(stage, "q_after_rope") == 0)
    return ROPE_Q_AFTER;
  if (strcmp(stage, "k_after_rope") == 0)
    return ROPE_K_AFTER;
  return -1;
}

static void rope_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open RoPE fixed quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for RoPE fixed quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  rope_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty RoPE fixed quant table: %s\n", path);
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
    int stage_index = rope_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid RoPE fixed quant row: %s layer %d\n", stage,
              layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    ROPE_FIXEDQ.stage[stage_index][layer] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  int expected = n_layers * ROPE_FIXEDQ_STAGE_COUNT;
  if (loaded < expected) {
    fprintf(stderr, "RoPE fixed quant table loaded %d rows, expected %d\n",
            loaded, expected);
    exit(EXIT_FAILURE);
  }
  ROPE_FIXEDQ.enabled = 1;
  ROPE_FIXEDQ.loaded_rows = loaded;
}


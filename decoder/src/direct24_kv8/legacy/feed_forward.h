/* Historical FFN format sweep. The live path uses the W1/W3 plane, SiLU and W2
 * kernels in ffn/. */

static void ffn_fixedq_init(void) {
  FFN_FIXEDQ.enabled = 0;
  FFN_FIXEDQ.loaded_rows = 0;
  FFN_FIXEDQ.mode_mask = FFN_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < FFN_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      FFN_FIXEDQ.stage[stage][layer].valid = 0;
      FFN_FIXEDQ.stage[stage][layer].step = 0.0f;
      FFN_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      FFN_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void ffn_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    FFN_FIXEDQ.mode_mask = FFN_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "w1w3") == 0) {
    FFN_FIXEDQ.mode_mask = FFN_FIXEDQ_MODE_W1W3;
  } else if (strcmp(mode, "silu") == 0) {
    FFN_FIXEDQ.mode_mask = FFN_FIXEDQ_MODE_SILU;
  } else if (strcmp(mode, "w2") == 0) {
    FFN_FIXEDQ.mode_mask = FFN_FIXEDQ_MODE_W2;
  } else if (strcmp(mode, "w1w3_silu") == 0) {
    FFN_FIXEDQ.mode_mask = FFN_FIXEDQ_MODE_W1W3 | FFN_FIXEDQ_MODE_SILU;
  } else if (strcmp(mode, "silu_w2") == 0) {
    FFN_FIXEDQ.mode_mask = FFN_FIXEDQ_MODE_SILU | FFN_FIXEDQ_MODE_W2;
  } else {
    fprintf(stderr,
            "invalid FFN fixed quant mode: %s "
            "(use all|w1w3|silu|w2|w1w3_silu|silu_w2)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int ffn_fixedq_stage_enabled(FfnFixedStage stage) {
  switch (stage) {
  case FFN_W1_ACCUMULATOR:
  case FFN_W1_OUTPUT:
  case FFN_W3_ACCUMULATOR:
  case FFN_W3_OUTPUT:
    return (FFN_FIXEDQ.mode_mask & FFN_FIXEDQ_MODE_W1W3) != 0;
  case FFN_SILU_INPUT:
  case FFN_SILU_SIGMOID:
  case FFN_SILU_OUTPUT:
  case FFN_SILU_TIMES_W3_PRODUCT:
    return (FFN_FIXEDQ.mode_mask & FFN_FIXEDQ_MODE_SILU) != 0;
  case FFN_W2_INPUT:
  case FFN_W2_ACCUMULATOR:
  case FFN_W2_OUTPUT:
    return (FFN_FIXEDQ.mode_mask & FFN_FIXEDQ_MODE_W2) != 0;
  default:
    return 0;
  }
}

static int ffn_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "w1_accumulator") == 0)
    return FFN_W1_ACCUMULATOR;
  if (strcmp(stage, "w1_output") == 0)
    return FFN_W1_OUTPUT;
  if (strcmp(stage, "w3_accumulator") == 0)
    return FFN_W3_ACCUMULATOR;
  if (strcmp(stage, "w3_output") == 0)
    return FFN_W3_OUTPUT;
  if (strcmp(stage, "silu_input") == 0)
    return FFN_SILU_INPUT;
  if (strcmp(stage, "silu_sigmoid") == 0)
    return FFN_SILU_SIGMOID;
  if (strcmp(stage, "silu_output") == 0)
    return FFN_SILU_OUTPUT;
  if (strcmp(stage, "silu_times_w3_product") == 0)
    return FFN_SILU_TIMES_W3_PRODUCT;
  if (strcmp(stage, "w2_input") == 0)
    return FFN_W2_INPUT;
  if (strcmp(stage, "w2_accumulator") == 0)
    return FFN_W2_ACCUMULATOR;
  if (strcmp(stage, "w2_output") == 0)
    return FFN_W2_OUTPUT;
  return -1;
}

static void ffn_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open FFN fixed quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for FFN fixed quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  ffn_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty FFN fixed quant table: %s\n", path);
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
    int stage_index = ffn_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid FFN fixed quant row: %s layer %d\n", stage,
              layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    FFN_FIXEDQ.stage[stage_index][layer] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr, "FFN fixed quant table loaded no usable rows: %s\n", path);
    exit(EXIT_FAILURE);
  }
  FFN_FIXEDQ.enabled = 1;
  FFN_FIXEDQ.loaded_rows = loaded;
}

static void ffn_fixedq_validate_loaded_rows(int n_layers) {
  if (!FFN_FIXEDQ.enabled) {
    return;
  }
  int missing = 0;
  int first_missing_stage = -1;
  int first_missing_layer = -1;
  for (int stage = 0; stage < FFN_FIXEDQ_STAGE_COUNT; stage++) {
    if (!ffn_fixedq_stage_enabled((FfnFixedStage)stage)) {
      continue;
    }
    for (int layer = 0; layer < n_layers; layer++) {
      if (!FFN_FIXEDQ.stage[stage][layer].valid) {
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
            "FFN fixed quant table is missing %d required rows for the "
            "selected mode (first missing stage %d layer %d)\n",
            missing, first_missing_stage, first_missing_layer);
    exit(EXIT_FAILURE);
  }
}


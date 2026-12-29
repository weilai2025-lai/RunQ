/* Early projection format choices, not the U0.F group coefficients loaded by the
 * current Wo kernel. */

static void wo_fixedq_init(void) {
  WO_FIXEDQ.enabled = 0;
  WO_FIXEDQ.loaded_rows = 0;
  WO_FIXEDQ.mode_mask = WO_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < WO_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      WO_FIXEDQ.stage[stage][layer].valid = 0;
      WO_FIXEDQ.stage[stage][layer].step = 0.0f;
      WO_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      WO_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void wo_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    WO_FIXEDQ.mode_mask = WO_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "accumulator") == 0) {
    WO_FIXEDQ.mode_mask = WO_FIXEDQ_MODE_ACCUMULATOR;
  } else if (strcmp(mode, "output") == 0) {
    WO_FIXEDQ.mode_mask = WO_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "accumulator_output") == 0) {
    WO_FIXEDQ.mode_mask = WO_FIXEDQ_MODE_ALL;
  } else {
    fprintf(stderr,
            "invalid Wo fixed quant mode: %s "
            "(use all|accumulator|output|accumulator_output)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int wo_fixedq_stage_enabled(WoFixedStage stage) {
  switch (stage) {
  case WO_ACCUMULATOR:
    return (WO_FIXEDQ.mode_mask & WO_FIXEDQ_MODE_ACCUMULATOR) != 0;
  case WO_OUTPUT:
    return (WO_FIXEDQ.mode_mask & WO_FIXEDQ_MODE_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int wo_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "wo_accumulator") == 0)
    return WO_ACCUMULATOR;
  if (strcmp(stage, "wo_output") == 0)
    return WO_OUTPUT;
  return -1;
}

static void wo_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open Wo fixed quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for Wo fixed quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  wo_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty Wo fixed quant table: %s\n", path);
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
    int stage_index = wo_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid Wo fixed quant row: %s layer %d\n", stage,
              layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    WO_FIXEDQ.stage[stage_index][layer] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr, "Wo fixed quant table loaded no usable rows: %s\n", path);
    exit(EXIT_FAILURE);
  }
  WO_FIXEDQ.enabled = 1;
  WO_FIXEDQ.loaded_rows = loaded;
}

static void wo_fixedq_validate_loaded_rows(int n_layers) {
  if (!WO_FIXEDQ.enabled) {
    return;
  }
  int missing = 0;
  int first_missing_stage = -1;
  int first_missing_layer = -1;
  for (int stage = 0; stage < WO_FIXEDQ_STAGE_COUNT; stage++) {
    if (!wo_fixedq_stage_enabled((WoFixedStage)stage)) {
      continue;
    }
    for (int layer = 0; layer < n_layers; layer++) {
      if (!WO_FIXEDQ.stage[stage][layer].valid) {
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
            "Wo fixed quant table is missing %d required rows for the "
            "selected mode (first missing stage %d layer %d)\n",
            missing, first_missing_stage, first_missing_layer);
    exit(EXIT_FAILURE);
  }
}


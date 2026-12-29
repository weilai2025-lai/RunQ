/* Historical vocabulary-projection options. For the selected integer vocabulary
 * reduction, see output/classifier26.h. */

static void classifier_fixedq_init(void) {
  CLASSIFIER_FIXEDQ.enabled = 0;
  CLASSIFIER_FIXEDQ.loaded_rows = 0;
  CLASSIFIER_FIXEDQ.mode_mask = CLASSIFIER_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < CLASSIFIER_FIXEDQ_STAGE_COUNT; stage++) {
    CLASSIFIER_FIXEDQ.stage[stage].valid = 0;
    CLASSIFIER_FIXEDQ.stage[stage].step = 0.0f;
    CLASSIFIER_FIXEDQ.stage[stage].clamp_min = 0.0f;
    CLASSIFIER_FIXEDQ.stage[stage].clamp_max = 0.0f;
  }
}

static void classifier_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    CLASSIFIER_FIXEDQ.mode_mask = CLASSIFIER_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "accumulator") == 0) {
    CLASSIFIER_FIXEDQ.mode_mask = CLASSIFIER_FIXEDQ_MODE_ACCUMULATOR;
  } else if (strcmp(mode, "output") == 0) {
    CLASSIFIER_FIXEDQ.mode_mask = CLASSIFIER_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "accumulator_output") == 0) {
    CLASSIFIER_FIXEDQ.mode_mask = CLASSIFIER_FIXEDQ_MODE_ALL;
  } else {
    fprintf(stderr,
            "invalid classifier fixed quant mode: %s "
            "(use all|accumulator|output|accumulator_output)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int classifier_fixedq_stage_enabled(ClassifierFixedStage stage) {
  switch (stage) {
  case CLASSIFIER_ACCUMULATOR:
    return (CLASSIFIER_FIXEDQ.mode_mask & CLASSIFIER_FIXEDQ_MODE_ACCUMULATOR) !=
           0;
  case CLASSIFIER_OUTPUT:
    return (CLASSIFIER_FIXEDQ.mode_mask & CLASSIFIER_FIXEDQ_MODE_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int classifier_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "classifier_accumulator") == 0)
    return CLASSIFIER_ACCUMULATOR;
  if (strcmp(stage, "classifier_output") == 0)
    return CLASSIFIER_OUTPUT;
  return -1;
}

static void classifier_fixedq_load_table(const char *path) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open classifier fixed quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }

  classifier_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty classifier fixed quant table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *stage = strtok(line, ",");
    char *integer_bits_text = strtok(NULL, ",");
    char *fractional_bits_text = strtok(NULL, ",");
    (void)strtok(NULL, ",\n\r"); // q_format
    if (stage == NULL || integer_bits_text == NULL ||
        fractional_bits_text == NULL) {
      continue;
    }
    int stage_index = classifier_fixedq_stage_index(stage);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid classifier fixed quant row: %s\n", stage);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    CLASSIFIER_FIXEDQ.stage[stage_index] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr, "classifier fixed quant table loaded no usable rows: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  CLASSIFIER_FIXEDQ.enabled = 1;
  CLASSIFIER_FIXEDQ.loaded_rows = loaded;
}

static void classifier_fixedq_validate_loaded_rows(void) {
  if (!CLASSIFIER_FIXEDQ.enabled) {
    return;
  }
  int missing = 0;
  int first_missing_stage = -1;
  for (int stage = 0; stage < CLASSIFIER_FIXEDQ_STAGE_COUNT; stage++) {
    if (!classifier_fixedq_stage_enabled((ClassifierFixedStage)stage)) {
      continue;
    }
    if (!CLASSIFIER_FIXEDQ.stage[stage].valid) {
      missing++;
      if (first_missing_stage < 0) {
        first_missing_stage = stage;
      }
    }
  }
  if (missing > 0) {
    fprintf(stderr,
            "classifier fixed quant table is missing %d required rows for the "
            "selected mode (first missing stage %d)\n",
            missing, first_missing_stage);
    exit(EXIT_FAILURE);
  }
}


/* Early bridge and residual table readers. The integrated projections instead
 * accumulate scaled integer group sums. */

static int qkv_fixed_bridge_projection_index(const char *projection) {
  if (strcmp(projection, "Q") == 0) {
    return 0;
  }
  if (strcmp(projection, "K") == 0) {
    return 1;
  }
  if (strcmp(projection, "V") == 0) {
    return 2;
  }
  return -1;
}

static QKVFixedFormat qkv_fixed_bridge_format_from_bits(int integer_bits,
                                                        int fractional_bits) {
  QKVFixedFormat fmt;
  fmt.valid = 1;
  fmt.step = powf(2.0f, (float)-fractional_bits);
  fmt.clamp_min = -powf(2.0f, (float)integer_bits);
  fmt.clamp_max = powf(2.0f, (float)integer_bits) - fmt.step;
  return fmt;
}

static QKVFixedFormat unsigned_fixed_format_from_bits(int integer_bits,
                                                      int fractional_bits) {
  QKVFixedFormat fmt;
  fmt.valid = 1;
  fmt.step = powf(2.0f, (float)-fractional_bits);
  fmt.clamp_min = 0.0f;
  fmt.clamp_max = powf(2.0f, (float)integer_bits) - fmt.step;
  return fmt;
}

static void qkv_fixed_bridge_init(void) {
  QKV_FIXED_BRIDGE.enabled = 0;
  QKV_FIXED_BRIDGE.loaded_rows = 0;
  for (int proj = 0; proj < QKV_FIXED_BRIDGE_PROJECTIONS; proj++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      QKV_FIXED_BRIDGE.group_value[proj][layer].valid = 0;
      QKV_FIXED_BRIDGE.group_value[proj][layer].step = 0.0f;
      QKV_FIXED_BRIDGE.group_value[proj][layer].clamp_min = 0.0f;
      QKV_FIXED_BRIDGE.group_value[proj][layer].clamp_max = 0.0f;
      QKV_FIXED_BRIDGE.output[proj][layer].valid = 0;
      QKV_FIXED_BRIDGE.output[proj][layer].step = 0.0f;
      QKV_FIXED_BRIDGE.output[proj][layer].clamp_min = 0.0f;
      QKV_FIXED_BRIDGE.output[proj][layer].clamp_max = 0.0f;
    }
  }
}

static void qkv_fixed_bridge_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open QKV fixed bridge table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for QKV fixed bridge table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  qkv_fixed_bridge_init();
  char line[2048];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty QKV fixed bridge table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *stage = strtok(line, ",");
    char *projection = strtok(NULL, ",");
    char *layer_text = strtok(NULL, ",");
    (void)strtok(NULL, ","); // stat
    (void)strtok(NULL, ","); // records
    (void)strtok(NULL, ","); // max_abs
    (void)strtok(NULL, ","); // p99_record_max_abs
    (void)strtok(NULL, ","); // mean_rms
    (void)strtok(NULL, ","); // total_bits
    (void)strtok(NULL, ","); // format
    char *integer_bits_text = strtok(NULL, ",");
    char *fractional_bits_text = strtok(NULL, ",");
    (void)strtok(NULL, ","); // step
    (void)strtok(NULL, ","); // max_rounding_error_bound
    (void)strtok(NULL, ","); // bound
    char *fits_text = strtok(NULL, ",\n\r");

    if (stage == NULL || projection == NULL || layer_text == NULL ||
        integer_bits_text == NULL || fractional_bits_text == NULL ||
        fits_text == NULL) {
      continue;
    }
    if (strcmp(fits_text, "True") != 0 && strcmp(fits_text, "true") != 0 &&
        strcmp(fits_text, "yes") != 0) {
      fprintf(stderr, "QKV fixed bridge table contains non-fitting row\n");
      fclose(file);
      exit(EXIT_FAILURE);
    }

    int layer = atoi(layer_text);
    int proj = qkv_fixed_bridge_projection_index(projection);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (layer < 0 || layer >= n_layers || proj < 0) {
      continue;
    }
    if (integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr,
              "invalid QKV fixed bridge Q-format at layer %d projection %s\n",
              layer, projection);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    QKVFixedFormat fmt =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    if (strcmp(stage, "group_value") == 0) {
      QKV_FIXED_BRIDGE.group_value[proj][layer] = fmt;
      loaded++;
    } else if (strcmp(stage, "output") == 0) {
      QKV_FIXED_BRIDGE.output[proj][layer] = fmt;
      loaded++;
    }
  }
  fclose(file);

  int expected = n_layers * QKV_FIXED_BRIDGE_PROJECTIONS * 2;
  if (loaded < expected) {
    fprintf(stderr, "QKV fixed bridge table loaded %d rows, expected %d\n",
            loaded, expected);
    exit(EXIT_FAILURE);
  }
  QKV_FIXED_BRIDGE.enabled = 1;
  QKV_FIXED_BRIDGE.loaded_rows = loaded;
}

static void residual_addq_init(void) {
  RESIDUAL_ADDQ.enabled = 0;
  RESIDUAL_ADDQ.loaded_rows = 0;
  for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
    RESIDUAL_ADDQ.attention[layer].valid = 0;
    RESIDUAL_ADDQ.attention[layer].step = 0.0f;
    RESIDUAL_ADDQ.attention[layer].clamp_min = 0.0f;
    RESIDUAL_ADDQ.attention[layer].clamp_max = 0.0f;
    RESIDUAL_ADDQ.ffn[layer].valid = 0;
    RESIDUAL_ADDQ.ffn[layer].step = 0.0f;
    RESIDUAL_ADDQ.ffn[layer].clamp_min = 0.0f;
    RESIDUAL_ADDQ.ffn[layer].clamp_max = 0.0f;
  }
}

static void residual_addq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open residual add quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for residual add quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  residual_addq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty residual add quant table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *block = strtok(line, ",");
    char *layer_text = strtok(NULL, ",");
    char *integer_bits_text = strtok(NULL, ",");
    char *fractional_bits_text = strtok(NULL, ",");
    (void)strtok(NULL, ",\n\r"); // q_format
    if (block == NULL || layer_text == NULL || integer_bits_text == NULL ||
        fractional_bits_text == NULL) {
      continue;
    }
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (layer < 0 || layer >= n_layers || integer_bits < 0 ||
        fractional_bits < 0) {
      fprintf(stderr, "invalid residual add format row: %s layer %d\n", block,
              layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    QKVFixedFormat fmt =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    if (strcmp(block, "attention_residual") == 0) {
      RESIDUAL_ADDQ.attention[layer] = fmt;
      loaded++;
    } else if (strcmp(block, "ffn_residual") == 0) {
      RESIDUAL_ADDQ.ffn[layer] = fmt;
      loaded++;
    }
  }
  fclose(file);

  int expected = n_layers * 2;
  if (loaded < expected) {
    fprintf(stderr, "residual add quant table loaded %d rows, expected %d\n",
            loaded, expected);
    exit(EXIT_FAILURE);
  }
  RESIDUAL_ADDQ.enabled = 1;
  RESIDUAL_ADDQ.loaded_rows = loaded;
}


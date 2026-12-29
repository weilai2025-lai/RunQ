/* Read one scale per layer for QKV, FFN and the optional Wo entrance. The reciprocal
 * input encoder consumes the selected scale before the first dot product. */

static int kv_fakeq_qmax_for_bits(int bits) {
  if (bits < 2 || bits > 30) {
    return 0;
  }
  return (1 << (bits - 1)) - 1;
}

static void qkv_static_input_scale_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open QKV static input scale table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for QKV static input scale table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < ACT_FAKEQ_MAX_LAYERS; i++) {
    QKV_STATIC_INPUT.scale[i] = 0.0f;
  }

  char line[256];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty QKV static input scale table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *layer_text = strtok(line, ",");
    char *scale_text = strtok(NULL, ",\n\r");
    if (layer_text == NULL || scale_text == NULL) {
      continue;
    }
    int layer = atoi(layer_text);
    float scale = atof(scale_text);
    if (layer < 0 || layer >= n_layers) {
      continue;
    }
    if (scale <= 0.0f) {
      fprintf(stderr, "invalid QKV static input scale at layer %d: %.9g\n",
              layer, scale);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    QKV_STATIC_INPUT.scale[layer] = scale;
    loaded++;
  }
  fclose(file);

  if (loaded < n_layers) {
    fprintf(stderr,
            "QKV static input scale table loaded %d rows, expected at least "
            "%d\n",
            loaded, n_layers);
    exit(EXIT_FAILURE);
  }
  QKV_STATIC_INPUT.enabled = 1;
  QKV_STATIC_INPUT.loaded_layers = loaded;
}

static void ffn_static_input_scale_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open FFN static input scale table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for FFN static input scale table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < ACT_FAKEQ_MAX_LAYERS; i++) {
    FFN_STATIC_INPUT.scale[i] = 0.0f;
  }

  char line[256];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty FFN static input scale table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *layer_text = strtok(line, ",");
    char *scale_text = strtok(NULL, ",\n\r");
    if (layer_text == NULL || scale_text == NULL) {
      continue;
    }
    int layer = atoi(layer_text);
    float scale = atof(scale_text);
    if (layer < 0 || layer >= n_layers) {
      continue;
    }
    if (scale <= 0.0f) {
      fprintf(stderr, "invalid FFN static input scale at layer %d: %.9g\n",
              layer, scale);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    FFN_STATIC_INPUT.scale[layer] = scale;
    loaded++;
  }
  fclose(file);

  if (loaded < n_layers) {
    fprintf(stderr,
            "FFN static input scale table loaded %d rows, expected at least "
            "%d\n",
            loaded, n_layers);
    exit(EXIT_FAILURE);
  }
  FFN_STATIC_INPUT.enabled = 1;
  FFN_STATIC_INPUT.loaded_layers = loaded;
}

static void wo_static_input_scale_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open Wo static input scale table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for Wo static input scale table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < ACT_FAKEQ_MAX_LAYERS; i++) {
    WO_STATIC_INPUT.scale[i] = 0.0f;
  }

  char line[256];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty Wo static input scale table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *layer_text = strtok(line, ",");
    char *scale_text = strtok(NULL, ",\n\r");
    if (layer_text == NULL || scale_text == NULL) {
      continue;
    }
    int layer = atoi(layer_text);
    float scale = atof(scale_text);
    if (layer < 0 || layer >= n_layers) {
      continue;
    }
    if (scale <= 0.0f) {
      fprintf(stderr, "invalid Wo static input scale at layer %d: %.9g\n",
              layer, scale);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    WO_STATIC_INPUT.scale[layer] = scale;
    loaded++;
  }
  fclose(file);

  if (loaded < n_layers) {
    fprintf(stderr,
            "Wo static input scale table loaded %d rows, expected at least "
            "%d\n",
            loaded, n_layers);
    exit(EXIT_FAILURE);
  }
  WO_STATIC_INPUT.enabled = 1;
  WO_STATIC_INPUT.loaded_layers = loaded;
}


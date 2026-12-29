/* Activation probes for prior stages. Their tables are distinct from the fixed input
 * encoder used by this edition. */

static void act_fakeq_init(void) {
  ACT_FAKEQ.enabled = 0;
  ACT_FAKEQ.loaded_layers = 0;
  ACT_FAKEQ.block[0] = '\0';
  for (int i = 0; i < ACT_FAKEQ_MAX_LAYERS; i++) {
    ACT_FAKEQ.mode[i] = ACT_FAKEQ_MODE_NONE;
    ACT_FAKEQ.scale[i] = 0.0f;
    ACT_FAKEQ.qmin[i] = 0;
    ACT_FAKEQ.qmax[i] = 0;
    ACT_FAKEQ.step[i] = 0.0f;
    ACT_FAKEQ.clamp_min[i] = 0.0f;
    ACT_FAKEQ.clamp_max[i] = 0.0f;
  }
}

static void act_fakeq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open activation fake-quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for activation fake-quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  act_fakeq_init();
  char line[512];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty activation fake-quant table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *block = strtok(line, ",");
    char *layer_text = strtok(NULL, ",");
    char *mode_text = strtok(NULL, ",");
    char *bits_text = strtok(NULL, ",");
    char *scale_text = strtok(NULL, ",");
    char *qmin_text = strtok(NULL, ",");
    char *qmax_text = strtok(NULL, ",");
    char *step_text = strtok(NULL, ",");
    char *min_text = strtok(NULL, ",");
    char *max_text = strtok(NULL, ",\n\r");
    if (block == NULL || layer_text == NULL || mode_text == NULL ||
        bits_text == NULL || scale_text == NULL || qmin_text == NULL ||
        qmax_text == NULL || step_text == NULL || min_text == NULL ||
        max_text == NULL) {
      continue;
    }
    int layer = atoi(layer_text);
    if (layer < 0 || layer >= n_layers) {
      continue;
    }
    if (loaded == 0) {
      strncpy(ACT_FAKEQ.block, block, sizeof(ACT_FAKEQ.block) - 1);
      ACT_FAKEQ.block[sizeof(ACT_FAKEQ.block) - 1] = '\0';
    }
    if (strcmp(mode_text, "int") == 0) {
      ACT_FAKEQ.mode[layer] = ACT_FAKEQ_MODE_INT;
    } else if (strcmp(mode_text, "fixed") == 0) {
      ACT_FAKEQ.mode[layer] = ACT_FAKEQ_MODE_FIXED;
    } else {
      fprintf(stderr, "unknown activation fake-quant mode: %s\n", mode_text);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    ACT_FAKEQ.scale[layer] = atof(scale_text);
    ACT_FAKEQ.qmin[layer] = atoi(qmin_text);
    ACT_FAKEQ.qmax[layer] = atoi(qmax_text);
    ACT_FAKEQ.step[layer] = atof(step_text);
    ACT_FAKEQ.clamp_min[layer] = atof(min_text);
    ACT_FAKEQ.clamp_max[layer] = atof(max_text);
    loaded++;
  }
  fclose(file);

  if (loaded < n_layers) {
    fprintf(stderr,
            "activation fake-quant table loaded %d rows, expected at least %d\n",
            loaded, n_layers);
    exit(EXIT_FAILURE);
  }
  ACT_FAKEQ.enabled = 1;
  ACT_FAKEQ.loaded_layers = loaded;
}

static float act_fakeq_value(float value, int layer) {
  if (!ACT_FAKEQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS) {
    return value;
  }
  if (ACT_FAKEQ.mode[layer] == ACT_FAKEQ_MODE_INT) {
    float scale = ACT_FAKEQ.scale[layer];
    if (scale <= 0.0f) {
      return value;
    }
    float q = roundf(value / scale);
    if (q > (float)ACT_FAKEQ.qmax[layer]) {
      q = (float)ACT_FAKEQ.qmax[layer];
    } else if (q < (float)ACT_FAKEQ.qmin[layer]) {
      q = (float)ACT_FAKEQ.qmin[layer];
    }
    return q * scale;
  }
  if (ACT_FAKEQ.mode[layer] == ACT_FAKEQ_MODE_FIXED) {
    float step = ACT_FAKEQ.step[layer];
    if (step <= 0.0f) {
      return value;
    }
    float q = roundf(value / step) * step;
    if (q > ACT_FAKEQ.clamp_max[layer]) {
      q = ACT_FAKEQ.clamp_max[layer];
    } else if (q < ACT_FAKEQ.clamp_min[layer]) {
      q = ACT_FAKEQ.clamp_min[layer];
    }
    return q;
  }
  return value;
}

static void act_fakeq_vector(const char *block, int layer, float *values,
                             int n) {
  if (!ACT_FAKEQ.enabled || strcmp(ACT_FAKEQ.block, block) != 0) {
    return;
  }
  for (int i = 0; i < n; i++) {
    values[i] = act_fakeq_value(values[i], layer);
  }
}


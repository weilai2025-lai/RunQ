/* Bind the attention and FFN site independently for each layer. The inverse, gain and
 * output are not on the same grid. */

static void rmsnorm_computeq_init(void) {
  for (int block_idx = 0; block_idx < RMSNORM_COMPUTEQ_MAX_BLOCKS;
       block_idx++) {
    RmsnormComputeQuantState *state = &RMSNORM_COMPUTEQ[block_idx];
    state->enabled = 0;
    state->loaded_layers = 0;
    state->block[0] = '\0';
    for (int i = 0; i < ACT_FAKEQ_MAX_LAYERS; i++) {
      state->bits[i] = 0;
      state->scale_shift[i] = 0;
      state->input_step[i] = 0.0f;
      state->input_min[i] = 0.0f;
      state->input_max[i] = 0.0f;
      state->square_step[i] = 0.0f;
      state->square_min[i] = 0.0f;
      state->square_max[i] = 0.0f;
      state->sum_squares_step[i] = 0.0f;
      state->sum_squares_min[i] = 0.0f;
      state->sum_squares_max[i] = 0.0f;
      state->mean_square_step[i] = 0.0f;
      state->mean_square_min[i] = 0.0f;
      state->mean_square_max[i] = 0.0f;
      state->weight_step[i] = 0.0f;
      state->weight_min[i] = 0.0f;
      state->weight_max[i] = 0.0f;
      state->inv_step[i] = 0.0f;
      state->inv_min[i] = 0.0f;
      state->inv_max[i] = 0.0f;
      state->norm_step[i] = 0.0f;
      state->norm_min[i] = 0.0f;
      state->norm_max[i] = 0.0f;
      state->output_step[i] = 0.0f;
      state->output_min[i] = 0.0f;
      state->output_max[i] = 0.0f;
    }
  }
}

static RmsnormComputeQuantState *rmsnorm_computeq_state_for_block(
    const char *block, int create_if_missing) {
  for (int i = 0; i < RMSNORM_COMPUTEQ_MAX_BLOCKS; i++) {
    if (RMSNORM_COMPUTEQ[i].block[0] != '\0' &&
        strcmp(RMSNORM_COMPUTEQ[i].block, block) == 0) {
      return &RMSNORM_COMPUTEQ[i];
    }
  }
  if (!create_if_missing) {
    return NULL;
  }
  for (int i = 0; i < RMSNORM_COMPUTEQ_MAX_BLOCKS; i++) {
    if (RMSNORM_COMPUTEQ[i].block[0] == '\0') {
      strncpy(RMSNORM_COMPUTEQ[i].block, block,
              sizeof(RMSNORM_COMPUTEQ[i].block) - 1);
      RMSNORM_COMPUTEQ[i].block[sizeof(RMSNORM_COMPUTEQ[i].block) - 1] =
          '\0';
      return &RMSNORM_COMPUTEQ[i];
    }
  }
  return NULL;
}

static void rmsnorm_computeq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open RMSNorm compute-quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for RMSNorm compute-quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  rmsnorm_computeq_init();
  char line[4096];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty RMSNorm compute-quant table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }
  int has_scale_shift = strstr(line, "scale_shift") != NULL;

  int total_loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *block = strtok(line, ",");
    char *layer_text = strtok(NULL, ",");
    char *bits_text = strtok(NULL, ",");
    char *scale_shift_text = has_scale_shift ? strtok(NULL, ",") : NULL;
    char *input_step = strtok(NULL, ",");
    char *input_min = strtok(NULL, ",");
    char *input_max = strtok(NULL, ",");
    char *square_step = strtok(NULL, ",");
    char *square_min = strtok(NULL, ",");
    char *square_max = strtok(NULL, ",");
    char *sum_squares_step = strtok(NULL, ",");
    char *sum_squares_min = strtok(NULL, ",");
    char *sum_squares_max = strtok(NULL, ",");
    char *mean_square_step = strtok(NULL, ",");
    char *mean_square_min = strtok(NULL, ",");
    char *mean_square_max = strtok(NULL, ",");
    char *inv_step = strtok(NULL, ",");
    char *inv_min = strtok(NULL, ",");
    char *inv_max = strtok(NULL, ",");
    char *weight_step = strtok(NULL, ",");
    char *weight_min = strtok(NULL, ",");
    char *weight_max = strtok(NULL, ",");
    char *norm_step = strtok(NULL, ",");
    char *norm_min = strtok(NULL, ",");
    char *norm_max = strtok(NULL, ",");
    char *output_step = strtok(NULL, ",");
    char *output_min = strtok(NULL, ",");
    char *output_max = strtok(NULL, ",\n\r");
    if (block == NULL || layer_text == NULL || bits_text == NULL ||
        (has_scale_shift && scale_shift_text == NULL) ||
        input_step == NULL || input_min == NULL || input_max == NULL ||
        square_step == NULL || square_min == NULL || square_max == NULL ||
        sum_squares_step == NULL || sum_squares_min == NULL ||
        sum_squares_max == NULL || mean_square_step == NULL ||
        mean_square_min == NULL || mean_square_max == NULL ||
        inv_step == NULL || inv_min == NULL || inv_max == NULL ||
        weight_step == NULL || weight_min == NULL || weight_max == NULL ||
        norm_step == NULL || norm_min == NULL || norm_max == NULL ||
        output_step == NULL || output_min == NULL || output_max == NULL) {
      continue;
    }
    int layer = atoi(layer_text);
    if (layer < 0 || layer >= n_layers) {
      continue;
    }
    RmsnormComputeQuantState *state =
        rmsnorm_computeq_state_for_block(block, 1);
    if (state == NULL) {
      fprintf(stderr,
              "too many RMSNorm compute-quant blocks in table; max is %d\n",
              RMSNORM_COMPUTEQ_MAX_BLOCKS);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    if (state->bits[layer] == 0) {
      state->loaded_layers++;
    }
    state->bits[layer] = atoi(bits_text);
    state->scale_shift[layer] =
        scale_shift_text != NULL ? atoi(scale_shift_text) : 0;
    state->input_step[layer] = atof(input_step);
    state->input_min[layer] = atof(input_min);
    state->input_max[layer] = atof(input_max);
    state->square_step[layer] = atof(square_step);
    state->square_min[layer] = atof(square_min);
    state->square_max[layer] = atof(square_max);
    state->sum_squares_step[layer] = atof(sum_squares_step);
    state->sum_squares_min[layer] = atof(sum_squares_min);
    state->sum_squares_max[layer] = atof(sum_squares_max);
    state->mean_square_step[layer] = atof(mean_square_step);
    state->mean_square_min[layer] = atof(mean_square_min);
    state->mean_square_max[layer] = atof(mean_square_max);
    state->weight_step[layer] = atof(weight_step);
    state->weight_min[layer] = atof(weight_min);
    state->weight_max[layer] = atof(weight_max);
    state->inv_step[layer] = atof(inv_step);
    state->inv_min[layer] = atof(inv_min);
    state->inv_max[layer] = atof(inv_max);
    state->norm_step[layer] = atof(norm_step);
    state->norm_min[layer] = atof(norm_min);
    state->norm_max[layer] = atof(norm_max);
    state->output_step[layer] = atof(output_step);
    state->output_min[layer] = atof(output_min);
    state->output_max[layer] = atof(output_max);
    total_loaded++;
  }
  fclose(file);

  if (total_loaded == 0) {
    fprintf(stderr, "RMSNorm compute-quant table loaded no usable rows\n");
    exit(EXIT_FAILURE);
  }
  for (int i = 0; i < RMSNORM_COMPUTEQ_MAX_BLOCKS; i++) {
    RmsnormComputeQuantState *state = &RMSNORM_COMPUTEQ[i];
    if (state->block[0] == '\0') {
      continue;
    }
    if (state->loaded_layers < n_layers) {
      fprintf(stderr,
              "RMSNorm compute-quant table block %s loaded %d rows, "
              "expected %d\n",
              state->block, state->loaded_layers, n_layers);
      exit(EXIT_FAILURE);
    }
    state->enabled = 1;
  }
}


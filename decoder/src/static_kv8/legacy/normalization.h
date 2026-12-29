/* Floating and profiled normalization retained for the reference cases. Layer
 * normalization enters norm/rmsnorm.h; the final normalization uses
 * output/final_rmsnorm25.h. */

// ----------------------------------------------------------------------------
// neural net blocks; the dynamics of the Transformer

void rmsnorm(float *o, float *x, float *weight, int size) {
  // calculate sum of squares
  float ss = 0.0f;
  for (int j = 0; j < size; j++) {
    ss += x[j] * x[j];
  }
  ss /= size;
  ss += 1e-5f;
  ss = 1.0f / sqrtf(ss);
  // normalize and scale
  for (int j = 0; j < size; j++) {
    o[j] = weight[j] * (ss * x[j]);
  }
}

void rmsnorm_profiled(float *o, float *x, float *weight, int size,
                      FinalPathStats *stats) {
  stats->final_rmsnorm_input = trace_stats_from_vector(x, size);
  float ss = 0.0f;
  for (int j = 0; j < size; j++) {
    float square = x[j] * x[j];
    trace_stats_add(&stats->final_rmsnorm_square, square);
    ss += square;
  }
  trace_stats_add(&stats->final_rmsnorm_sum_squares, ss);
  ss /= size;
  trace_stats_add(&stats->final_rmsnorm_mean_square, ss);
  ss += 1e-5f;
  float inv_rms = 1.0f / sqrtf(ss);
  trace_stats_add(&stats->final_rmsnorm_inv_rms, inv_rms);

  for (int j = 0; j < size; j++) {
    float normalized = inv_rms * x[j];
    float out = weight[j] * normalized;
    trace_stats_add(&stats->final_rmsnorm_weight, weight[j]);
    trace_stats_add(&stats->final_rmsnorm_normalized, normalized);
    trace_stats_add(&stats->final_rmsnorm_output, out);
    o[j] = out;
  }
}

static void final_rmsnorm_computeq_init(void) {
  FINAL_RMSNORM_COMPUTEQ.enabled = 0;
  FINAL_RMSNORM_COMPUTEQ.loaded_layers = 0;
  strncpy(FINAL_RMSNORM_COMPUTEQ.block, "final_rmsnorm_compute",
          sizeof(FINAL_RMSNORM_COMPUTEQ.block) - 1);
  FINAL_RMSNORM_COMPUTEQ.block[sizeof(FINAL_RMSNORM_COMPUTEQ.block) - 1] =
      '\0';
  for (int i = 0; i < ACT_FAKEQ_MAX_LAYERS; i++) {
    FINAL_RMSNORM_COMPUTEQ.bits[i] = 0;
    FINAL_RMSNORM_COMPUTEQ.scale_shift[i] = 0;
    FINAL_RMSNORM_COMPUTEQ.input_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.input_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.input_max[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.square_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.square_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.square_max[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.sum_squares_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.sum_squares_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.sum_squares_max[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.mean_square_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.mean_square_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.mean_square_max[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.weight_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.weight_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.weight_max[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.inv_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.inv_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.inv_max[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.norm_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.norm_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.norm_max[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.output_step[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.output_min[i] = 0.0f;
    FINAL_RMSNORM_COMPUTEQ.output_max[i] = 0.0f;
  }
}

static void final_rmsnorm_computeq_load_table(const char *path) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open final RMSNorm compute-quant table: %s\n",
            path);
    exit(EXIT_FAILURE);
  }

  final_rmsnorm_computeq_init();
  char line[4096];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty final RMSNorm compute-quant table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }
  int has_scale_shift = strstr(line, "scale_shift") != NULL;

  int loaded = 0;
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
    if (strcmp(block, "final_rmsnorm_compute") != 0 || layer != 0) {
      continue;
    }
    FINAL_RMSNORM_COMPUTEQ.bits[0] = atoi(bits_text);
    FINAL_RMSNORM_COMPUTEQ.scale_shift[0] =
        scale_shift_text != NULL ? atoi(scale_shift_text) : 0;
    FINAL_RMSNORM_COMPUTEQ.input_step[0] = atof(input_step);
    FINAL_RMSNORM_COMPUTEQ.input_min[0] = atof(input_min);
    FINAL_RMSNORM_COMPUTEQ.input_max[0] = atof(input_max);
    FINAL_RMSNORM_COMPUTEQ.square_step[0] = atof(square_step);
    FINAL_RMSNORM_COMPUTEQ.square_min[0] = atof(square_min);
    FINAL_RMSNORM_COMPUTEQ.square_max[0] = atof(square_max);
    FINAL_RMSNORM_COMPUTEQ.sum_squares_step[0] = atof(sum_squares_step);
    FINAL_RMSNORM_COMPUTEQ.sum_squares_min[0] = atof(sum_squares_min);
    FINAL_RMSNORM_COMPUTEQ.sum_squares_max[0] = atof(sum_squares_max);
    FINAL_RMSNORM_COMPUTEQ.mean_square_step[0] = atof(mean_square_step);
    FINAL_RMSNORM_COMPUTEQ.mean_square_min[0] = atof(mean_square_min);
    FINAL_RMSNORM_COMPUTEQ.mean_square_max[0] = atof(mean_square_max);
    FINAL_RMSNORM_COMPUTEQ.inv_step[0] = atof(inv_step);
    FINAL_RMSNORM_COMPUTEQ.inv_min[0] = atof(inv_min);
    FINAL_RMSNORM_COMPUTEQ.inv_max[0] = atof(inv_max);
    FINAL_RMSNORM_COMPUTEQ.weight_step[0] = atof(weight_step);
    FINAL_RMSNORM_COMPUTEQ.weight_min[0] = atof(weight_min);
    FINAL_RMSNORM_COMPUTEQ.weight_max[0] = atof(weight_max);
    FINAL_RMSNORM_COMPUTEQ.norm_step[0] = atof(norm_step);
    FINAL_RMSNORM_COMPUTEQ.norm_min[0] = atof(norm_min);
    FINAL_RMSNORM_COMPUTEQ.norm_max[0] = atof(norm_max);
    FINAL_RMSNORM_COMPUTEQ.output_step[0] = atof(output_step);
    FINAL_RMSNORM_COMPUTEQ.output_min[0] = atof(output_min);
    FINAL_RMSNORM_COMPUTEQ.output_max[0] = atof(output_max);
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr,
            "final RMSNorm compute-quant table loaded no final row: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  FINAL_RMSNORM_COMPUTEQ.enabled = 1;
  FINAL_RMSNORM_COMPUTEQ.loaded_layers = loaded;
}

void final_rmsnorm_computeq(float *o, float *x, float *weight, int size) {
  if (!FINAL_RMSNORM_COMPUTEQ.enabled) {
    rmsnorm(o, x, weight, size);
    return;
  }
  RmsnormComputeQuantState *state = &FINAL_RMSNORM_COMPUTEQ;
  int layer = 0;
  float ss = 0.0f;
  int scale_shift = state->scale_shift[layer];
  for (int j = 0; j < size; j++) {
    float x_scaled = ldexpf(x[j], -scale_shift);
    float xq = fixedq_value(x_scaled, state->input_step[layer],
                            state->input_min[layer],
                            state->input_max[layer]);
    float square = fixedq_value(xq * xq, state->square_step[layer],
                                state->square_min[layer],
                                state->square_max[layer]);
    ss = fixedq_value(ss + square, state->sum_squares_step[layer],
                      state->sum_squares_min[layer],
                      state->sum_squares_max[layer]);
  }
  float mean_square = fixedq_value(ss / size, state->mean_square_step[layer],
                                   state->mean_square_min[layer],
                                   state->mean_square_max[layer]);
  float eps_scaled = ldexpf(1e-5f, -2 * scale_shift);
  ss = 1.0f / sqrtf(mean_square + eps_scaled);
  ss = fixedq_value(ss, state->inv_step[layer], state->inv_min[layer],
                    state->inv_max[layer]);

  for (int j = 0; j < size; j++) {
    float x_scaled = ldexpf(x[j], -scale_shift);
    float xq = fixedq_value(x_scaled, state->input_step[layer],
                            state->input_min[layer],
                            state->input_max[layer]);
    float normalized = fixedq_value(
        ss * xq, state->norm_step[layer], state->norm_min[layer],
        state->norm_max[layer]);
    float weightq = fixedq_value(weight[j], state->weight_step[layer],
                                 state->weight_min[layer],
                                 state->weight_max[layer]);
    o[j] = fixedq_value(weightq * normalized, state->output_step[layer],
                        state->output_min[layer], state->output_max[layer]);
  }
}

void final_rmsnorm_computeq_profiled(float *o, float *x, float *weight,
                                     int size, FinalPathStats *stats) {
  if (!FINAL_RMSNORM_COMPUTEQ.enabled) {
    rmsnorm_profiled(o, x, weight, size, stats);
    return;
  }
  RmsnormComputeQuantState *state = &FINAL_RMSNORM_COMPUTEQ;
  int layer = 0;
  stats->final_rmsnorm_input = trace_stats_from_vector(x, size);
  float ss = 0.0f;
  int scale_shift = state->scale_shift[layer];
  for (int j = 0; j < size; j++) {
    float x_scaled = ldexpf(x[j], -scale_shift);
    float xq = fixedq_value(x_scaled, state->input_step[layer],
                            state->input_min[layer],
                            state->input_max[layer]);
    float square = fixedq_value(xq * xq, state->square_step[layer],
                                state->square_min[layer],
                                state->square_max[layer]);
    trace_stats_add(&stats->final_rmsnorm_square, square);
    ss = fixedq_value(ss + square, state->sum_squares_step[layer],
                      state->sum_squares_min[layer],
                      state->sum_squares_max[layer]);
  }
  trace_stats_add(&stats->final_rmsnorm_sum_squares, ss);
  float mean_square = fixedq_value(ss / size, state->mean_square_step[layer],
                                   state->mean_square_min[layer],
                                   state->mean_square_max[layer]);
  trace_stats_add(&stats->final_rmsnorm_mean_square, mean_square);
  float eps_scaled = ldexpf(1e-5f, -2 * scale_shift);
  float inv_rms = 1.0f / sqrtf(mean_square + eps_scaled);
  inv_rms = fixedq_value(inv_rms, state->inv_step[layer],
                         state->inv_min[layer], state->inv_max[layer]);
  trace_stats_add(&stats->final_rmsnorm_inv_rms, inv_rms);

  for (int j = 0; j < size; j++) {
    float x_scaled = ldexpf(x[j], -scale_shift);
    float xq = fixedq_value(x_scaled, state->input_step[layer],
                            state->input_min[layer],
                            state->input_max[layer]);
    float normalized = fixedq_value(
        inv_rms * xq, state->norm_step[layer], state->norm_min[layer],
        state->norm_max[layer]);
    float weightq = fixedq_value(weight[j], state->weight_step[layer],
                                 state->weight_min[layer],
                                 state->weight_max[layer]);
    float out = fixedq_value(weightq * normalized, state->output_step[layer],
                             state->output_min[layer],
                             state->output_max[layer]);
    trace_stats_add(&stats->final_rmsnorm_weight, weightq);
    trace_stats_add(&stats->final_rmsnorm_normalized, normalized);
    trace_stats_add(&stats->final_rmsnorm_output, out);
    o[j] = out;
  }
}


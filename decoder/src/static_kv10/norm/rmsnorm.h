/* Each layer normalizes twice. Consume the aligned input code, square and reduce,
 * apply the inverse and gain, then capture codes for the following projection
 * encoder. */

#include "../residual/residual15.h"
#include "../residual/ffn_h17.h"
#include "../residual/interlayer23.h"
static double i23_h_value(int j,int layer);
/* The narrow lane entering RMSNorm is not the wide residual skip. Both come from the
 * same previous sum. */
static void rmsnorm_computeq_rtl(float *o, float *x, float *weight, int size,
                                 RmsnormComputeQuantState *state,
                                 int layer) {
  if (size != RMSNORM_RTL.reciprocal_size) {
    fprintf(stderr,
            "RMSNorm RTL reciprocal is configured for size %d, got %d\n",
            RMSNORM_RTL.reciprocal_size, size);
    exit(EXIT_FAILURE);
  }

  int input_fractional_bits =
      fixedq_fractional_bits(state->input_step[layer]);
  int square_fractional_bits =
      fixedq_fractional_bits(state->square_step[layer]);
  int sum_fractional_bits =
      fixedq_fractional_bits(state->sum_squares_step[layer]);
  int mean_fractional_bits =
      fixedq_fractional_bits(state->mean_square_step[layer]);
  int inv_fractional_bits = fixedq_fractional_bits(state->inv_step[layer]);
  int weight_fractional_bits =
      fixedq_fractional_bits(state->weight_step[layer]);
  int norm_fractional_bits = fixedq_fractional_bits(state->norm_step[layer]);
  int output_fractional_bits =
      fixedq_fractional_bits(state->output_step[layer]);
  if (input_fractional_bits < 0 || square_fractional_bits < 0 ||
      sum_fractional_bits < 0 || mean_fractional_bits < 0 ||
      inv_fractional_bits < 0 || weight_fractional_bits < 0 ||
      norm_fractional_bits < 0 || output_fractional_bits < 0) {
    fprintf(stderr,
            "RMSNorm RTL mode requires power-of-two Q-format steps at layer "
            "%d\n",
            layer);
    exit(EXIT_FAILURE);
  }

  uint64_t square_max_code = (uint64_t)llround(
      (double)state->square_max[layer] / state->square_step[layer]);
  uint64_t sum_max_code = (uint64_t)llround(
      (double)state->sum_squares_max[layer] /
      state->sum_squares_step[layer]);
  uint64_t mean_max_code = (uint64_t)llround(
      (double)state->mean_square_max[layer] /
      state->mean_square_step[layer]);
  int64_t inv_max_code = llround((double)state->inv_max[layer] /
                                 state->inv_step[layer]);
  int64_t norm_min_code = llround((double)state->norm_min[layer] /
                                  state->norm_step[layer]);
  int64_t norm_max_code = llround((double)state->norm_max[layer] /
                                  state->norm_step[layer]);
  int64_t output_min_code = llround((double)state->output_min[layer] /
                                    state->output_step[layer]);
  int64_t output_max_code = llround((double)state->output_max[layer] /
                                    state->output_step[layer]);

  uint64_t sum_code = 0;
  int scale_shift = state->scale_shift[layer];
  for (int j = 0; j < size; j++) {
    if(emb_active && (input_fractional_bits!=15 || scale_shift!=0))abort();
    double x_scaled = i23_active ? ldexp((double)i23_next[j],-i23_rows[layer].fs) : h17_active ? 0.0f : emb_active ? ldexpf((float)emb_rms[j],-15) : ldexpf(x[j], -scale_shift);
    int64_t input_code = i23_active ? i23_rms[j] : h17_active ? h17_rms[j] : emb_active ? emb_rms[j] : fixedq_code_from_float(
        x_scaled, state->input_step[layer], state->input_min[layer],
        state->input_max[layer]);
    unsigned __int128 square_raw =
        (unsigned __int128)((__int128)input_code * input_code);
    uint64_t square_code = rmsnorm_rtl_requantize_unsigned(
        square_raw, input_fractional_bits * 2, square_fractional_bits,
        square_max_code);
    uint64_t aligned_square = rmsnorm_rtl_requantize_unsigned(
        square_code, square_fractional_bits, sum_fractional_bits,
        sum_max_code);
    unsigned __int128 next_sum =
        (unsigned __int128)sum_code + aligned_square;
    sum_code = next_sum > sum_max_code ? sum_max_code : (uint64_t)next_sum;
  }

  unsigned __int128 mean_raw =
      (unsigned __int128)sum_code * RMSNORM_RTL.reciprocal_code;
  uint64_t mean_code = rmsnorm_rtl_requantize_unsigned(
      mean_raw,
      sum_fractional_bits + RMSNORM_RTL.reciprocal_fractional_bits,
      mean_fractional_bits, mean_max_code);
  double epsilon_scaled = ldexp(1.0e-5, -2 * scale_shift);
  uint64_t epsilon_code =
      (uint64_t)llround(ldexp(epsilon_scaled, mean_fractional_bits));
  unsigned __int128 mean_plus_epsilon =
      (unsigned __int128)mean_code + epsilon_code;
  uint64_t rsqrt_input_code = mean_plus_epsilon > mean_max_code
                                  ? mean_max_code
                                  : (uint64_t)mean_plus_epsilon;
  int64_t inv_code = rmsnorm_rtl_rsqrt(
      rsqrt_input_code, mean_fractional_bits, inv_fractional_bits,
      inv_max_code);

  for (int j = 0; j < size; j++) {
    if(emb_active && (input_fractional_bits!=15 || scale_shift!=0))abort();
    double x_scaled = i23_active ? ldexp((double)i23_next[j],-i23_rows[layer].fs) : h17_active ? 0.0f : emb_active ? ldexpf((float)emb_rms[j],-15) : ldexpf(x[j], -scale_shift);
    int64_t input_code = i23_active ? i23_rms[j] : h17_active ? h17_rms[j] : emb_active ? emb_rms[j] : fixedq_code_from_float(
        x_scaled, state->input_step[layer], state->input_min[layer],
        state->input_max[layer]);
    __int128 norm_raw = (__int128)inv_code * input_code;
    int64_t norm_code = rmsnorm_rtl_requantize_signed(
        norm_raw, inv_fractional_bits + input_fractional_bits,
        norm_fractional_bits, norm_min_code, norm_max_code);
    int64_t weight_code = fixedq_code_from_float(
        weight[j], state->weight_step[layer], state->weight_min[layer],
        state->weight_max[layer]);
    __int128 output_raw = (__int128)weight_code * norm_code;
    int64_t output_code = rmsnorm_rtl_requantize_signed(
        output_raw, weight_fractional_bits + norm_fractional_bits,
        output_fractional_bits, output_min_code, output_max_code);
    /* Publish the rounded code and its fraction to the next input encoder before leaving
     * this site. */
    encoder_capture(output_code, j, output_fractional_bits, state->block, layer, size);
    o[j] = fixedq_float_from_code(output_code, output_fractional_bits);
  }
}

void rmsnorm_computeq(float *o, float *x, float *weight, int size,
                      const char *block, int layer) {
  RmsnormComputeQuantState *state =
      rmsnorm_computeq_state_for_block(block, 0);
  if (state == NULL || !state->enabled || layer < 0 ||
      layer >= ACT_FAKEQ_MAX_LAYERS) {
    rmsnorm(o, x, weight, size);
    return;
  }
  if (RMSNORM_RTL.enabled) {
    rmsnorm_computeq_rtl(o, x, weight, size, state, layer);
    return;
  }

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


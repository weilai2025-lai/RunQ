#include "kv_recalibration_probe.h"
/* Inference for Llama-2 Transformer model in pure C, int8 quantized forward
 * pass. */

#include <ctype.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pcre.h> // for regex splits in tokenizer
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined _WIN32
#include "win.h"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
// ----------------------------------------------------------------------------
// Globals
int GS = 0; // group size global for quantization of the weights

// ----------------------------------------------------------------------------
// Lightweight trace support for teacher-forcing reproducibility experiments.

#define TRACE_MAX_HEADS 256
#define TRACE_TOPK_MAX 8
#define KV_FAKEQ_MAX_LAYERS 256
#define ACT_FAKEQ_MAX_LAYERS 256

typedef struct {
  int n;
  double sum;
  double sumsq;
  float min;
  float max;
  float max_abs;
  uint64_t hash;
} TraceStats;

typedef struct {
  int k;
  int ids[TRACE_TOPK_MAX];
  float values[TRACE_TOPK_MAX];
} TraceTopK;

typedef struct {
  int enabled;
  int layer;
  int topk;
  FILE *file;

  int step;
  int token;
  int has_layer;

  TraceStats q;
  TraceStats k;
  TraceStats v;
  TraceStats xb_attention_rmsnorm;
  TraceStats att_scores;
  TraceStats att_weights;
  TraceStats weighted_sum;
  TraceStats xb2_attention_projected;
  TraceStats x_after_attention_residual;
  TraceStats xb_ffn_projected;
  TraceStats x_after_layer;
  TraceStats x_after_final_rmsnorm;
  TraceStats logits;
  TraceTopK logits_topk;

  double att_entropy;
  float att_max_prob;
  int att_peak_t;
  TraceStats att_score_heads[TRACE_MAX_HEADS];
} TraceState;

static TraceState TRACE = {.enabled = 0, .layer = 27, .topk = 5, .file = NULL};

typedef struct {
  TraceStats acc;
  TraceStats scale_product;
  TraceStats group_value;
  TraceStats output;
  TraceStats w_scale;
  TraceStats float_output_reference;
  TraceStats fixed_output;
  TraceStats group_value_fixed_error_abs;
  TraceStats output_from_group_fixed_error_abs;
  TraceStats output_fixed_error_abs;
} QKVMatmulStats;

typedef struct {
  TraceStats token_embedding_output;
  TraceStats initial_hidden_state;
  TraceStats hidden_before_attention_rmsnorm;
  TraceStats hidden_after_attention_residual;
  TraceStats hidden_before_ffn_rmsnorm;
  TraceStats hidden_after_ffn_residual;
  TraceStats rope_cos_factor;
  TraceStats rope_sin_factor;
  TraceStats q_even_times_cos;
  TraceStats q_odd_times_sin;
  TraceStats q_even_times_sin;
  TraceStats q_odd_times_cos;
  TraceStats k_even_times_cos;
  TraceStats k_odd_times_sin;
  TraceStats k_even_times_sin;
  TraceStats k_odd_times_cos;
  TraceStats attention_q_element;
  TraceStats attention_k_element;
  TraceStats attention_qk_product;
  TraceStats attention_dot_accumulator;
  TraceStats attention_scale_factor;
  TraceStats attention_score_output;
  TraceStats softmax_score_row;
  TraceStats softmax_row_max;
  TraceStats softmax_shifted_score;
  TraceStats softmax_exp_input;
  TraceStats softmax_exp_output;
  TraceStats softmax_sum_exp;
  TraceStats softmax_reciprocal_sum;
  TraceStats softmax_probability_output;
  TraceStats weighted_attention_probability;
  TraceStats weighted_v_cache_value;
  TraceStats weighted_probability_times_v;
  TraceStats weighted_sum_accumulator;
  TraceStats weighted_sum_output;
  TraceStats attention_output_before_wo;
  TraceStats wo_input_scale;
  TraceStats wo_input_int8_code;
  TraceStats wo_accumulator;
  TraceStats wo_output;
  TraceStats attention_residual_operand_a;
  TraceStats attention_residual_operand_b;
  TraceStats attention_residual_output;
  TraceStats ffn_w1_accumulator;
  TraceStats ffn_w1_output;
  TraceStats ffn_w3_accumulator;
  TraceStats ffn_w3_output;
  TraceStats ffn_silu_input;
  TraceStats ffn_silu_sigmoid;
  TraceStats ffn_silu_output;
  TraceStats ffn_silu_times_w3_product;
  TraceStats ffn_w2_input;
  TraceStats ffn_w2_accumulator;
  TraceStats ffn_w2_output;
  TraceStats ffn_residual_operand_a;
  TraceStats ffn_residual_operand_b;
  TraceStats ffn_residual_output;
} FullPathStats;

typedef struct {
  TraceStats final_rmsnorm_input;
  TraceStats final_rmsnorm_square;
  TraceStats final_rmsnorm_sum_squares;
  TraceStats final_rmsnorm_mean_square;
  TraceStats final_rmsnorm_inv_rms;
  TraceStats final_rmsnorm_weight;
  TraceStats final_rmsnorm_normalized;
  TraceStats final_rmsnorm_output;
  TraceStats classifier_input_scale;
  TraceStats classifier_input_int8_code;
  TraceStats classifier_weight_scale;
  TraceStats classifier_scale_product;
  TraceStats classifier_group_value;
  TraceStats classifier_accumulator;
  TraceStats classifier_output;
  TraceStats logits;
  TraceStats topk_logits;
  TraceStats top1_token;
  TraceStats logit_gap;
} FinalPathStats;

typedef struct {
  TraceStats score_row;
  TraceStats row_max;
  TraceStats shifted_score;
  TraceStats exp_input;
  TraceStats exp_output;
  TraceStats sum_exp;
  TraceStats reciprocal_sum;
  TraceStats probability_output;
} SoftmaxProfileStats;

typedef struct {
  int enabled;
  FILE *file;
  char prompt_id[128];
  int step;
  int token;
} QKVProfileState;

static QKVProfileState QKV_PROFILE = {
    .enabled = 0, .file = NULL, .prompt_id = "prompt", .step = 0, .token = 0};

typedef struct {
  int enabled;
  int loaded_layers;
  float scale[ACT_FAKEQ_MAX_LAYERS];
} StaticInputScaleState;

static StaticInputScaleState QKV_STATIC_INPUT = {.enabled = 0,
                                                 .loaded_layers = 0};
static StaticInputScaleState FFN_STATIC_INPUT = {.enabled = 0,
                                                 .loaded_layers = 0};
static StaticInputScaleState WO_STATIC_INPUT = {.enabled = 0,
                                                .loaded_layers = 0};

#define QKV_FIXED_BRIDGE_PROJECTIONS 3

typedef struct {
  int valid;
  float step;
  float clamp_min;
  float clamp_max;
} QKVFixedFormat;

typedef struct {
  int enabled;
  int loaded_rows;
  QKVFixedFormat attention[ACT_FAKEQ_MAX_LAYERS];
  QKVFixedFormat ffn[ACT_FAKEQ_MAX_LAYERS];
} ResidualAddQuantState;

#define ROPE_FIXEDQ_STAGE_COUNT 14

typedef enum {
  ROPE_Q_BEFORE = 0,
  ROPE_K_BEFORE = 1,
  ROPE_COS_FACTOR = 2,
  ROPE_SIN_FACTOR = 3,
  ROPE_Q_EVEN_COS = 4,
  ROPE_Q_ODD_SIN = 5,
  ROPE_Q_EVEN_SIN = 6,
  ROPE_Q_ODD_COS = 7,
  ROPE_K_EVEN_COS = 8,
  ROPE_K_ODD_SIN = 9,
  ROPE_K_EVEN_SIN = 10,
  ROPE_K_ODD_COS = 11,
  ROPE_Q_AFTER = 12,
  ROPE_K_AFTER = 13,
} RopeFixedStage;

typedef struct {
  int enabled;
  int loaded_rows;
  int mode_mask;
  QKVFixedFormat stage[ROPE_FIXEDQ_STAGE_COUNT][ACT_FAKEQ_MAX_LAYERS];
} RopeFixedQuantState;

typedef struct {
  int enabled;
  int loaded_rows;
  QKVFixedFormat group_value[QKV_FIXED_BRIDGE_PROJECTIONS]
                            [ACT_FAKEQ_MAX_LAYERS];
  QKVFixedFormat output[QKV_FIXED_BRIDGE_PROJECTIONS][ACT_FAKEQ_MAX_LAYERS];
} QKVFixedBridgeState;

static QKVFixedBridgeState QKV_FIXED_BRIDGE = {.enabled = 0,
                                               .loaded_rows = 0};

#define ATTENTION_SCORE_FIXEDQ_STAGE_COUNT 6

typedef enum {
  ATTENTION_SCORE_Q_ELEMENT = 0,
  ATTENTION_SCORE_K_ELEMENT = 1,
  ATTENTION_SCORE_QK_PRODUCT = 2,
  ATTENTION_SCORE_DOT_ACCUMULATOR = 3,
  ATTENTION_SCORE_SCALE_FACTOR = 4,
  ATTENTION_SCORE_OUTPUT = 5,
} AttentionScoreFixedStage;

typedef struct {
  int enabled;
  int loaded_rows;
  int mode_mask;
  QKVFixedFormat stage[ATTENTION_SCORE_FIXEDQ_STAGE_COUNT]
                      [ACT_FAKEQ_MAX_LAYERS];
} AttentionScoreFixedQuantState;

#define SOFTMAX_FIXEDQ_STAGE_COUNT 6

typedef enum {
  SOFTMAX_ROW_MAX = 0,
  SOFTMAX_SHIFTED_SCORE = 1,
  SOFTMAX_EXP_OUTPUT = 2,
  SOFTMAX_SUM_EXP = 3,
  SOFTMAX_RECIPROCAL_SUM = 4,
  SOFTMAX_PROBABILITY_OUTPUT = 5,
} SoftmaxFixedStage;

typedef struct {
  int enabled;
  int loaded_rows;
  int mode_mask;
  QKVFixedFormat stage[SOFTMAX_FIXEDQ_STAGE_COUNT][ACT_FAKEQ_MAX_LAYERS];
} SoftmaxFixedQuantState;

#define WEIGHTED_SUM_FIXEDQ_STAGE_COUNT 3

typedef enum {
  WEIGHTED_SUM_PROBABILITY_TIMES_V = 0,
  WEIGHTED_SUM_ACCUMULATOR = 1,
  WEIGHTED_SUM_OUTPUT = 2,
} WeightedSumFixedStage;

typedef struct {
  int enabled;
  int loaded_rows;
  int mode_mask;
  QKVFixedFormat stage[WEIGHTED_SUM_FIXEDQ_STAGE_COUNT]
                      [ACT_FAKEQ_MAX_LAYERS];
} WeightedSumFixedQuantState;

#define WO_FIXEDQ_STAGE_COUNT 2

typedef enum {
  WO_ACCUMULATOR = 0,
  WO_OUTPUT = 1,
} WoFixedStage;

typedef struct {
  int enabled;
  int loaded_rows;
  int mode_mask;
  QKVFixedFormat stage[WO_FIXEDQ_STAGE_COUNT][ACT_FAKEQ_MAX_LAYERS];
} WoFixedQuantState;

#define FFN_FIXEDQ_STAGE_COUNT 11

typedef enum {
  FFN_W1_ACCUMULATOR = 0,
  FFN_W1_OUTPUT = 1,
  FFN_W3_ACCUMULATOR = 2,
  FFN_W3_OUTPUT = 3,
  FFN_SILU_INPUT = 4,
  FFN_SILU_SIGMOID = 5,
  FFN_SILU_OUTPUT = 6,
  FFN_SILU_TIMES_W3_PRODUCT = 7,
  FFN_W2_INPUT = 8,
  FFN_W2_ACCUMULATOR = 9,
  FFN_W2_OUTPUT = 10,
} FfnFixedStage;

typedef struct {
  int enabled;
  int loaded_rows;
  int mode_mask;
  QKVFixedFormat stage[FFN_FIXEDQ_STAGE_COUNT][ACT_FAKEQ_MAX_LAYERS];
} FfnFixedQuantState;

#define CLASSIFIER_FIXEDQ_STAGE_COUNT 2

typedef enum {
  CLASSIFIER_ACCUMULATOR = 0,
  CLASSIFIER_OUTPUT = 1,
} ClassifierFixedStage;

typedef struct {
  int enabled;
  int loaded_rows;
  int mode_mask;
  QKVFixedFormat stage[CLASSIFIER_FIXEDQ_STAGE_COUNT];
} ClassifierFixedQuantState;

static ResidualAddQuantState RESIDUAL_ADDQ = {.enabled = 0, .loaded_rows = 0};
#define ROPE_FIXEDQ_MODE_INPUTS 1
#define ROPE_FIXEDQ_MODE_FACTORS 2
#define ROPE_FIXEDQ_MODE_PRODUCTS 4
#define ROPE_FIXEDQ_MODE_OUTPUTS 8
#define ROPE_FIXEDQ_MODE_ALL                                                   \
  (ROPE_FIXEDQ_MODE_INPUTS | ROPE_FIXEDQ_MODE_FACTORS |                       \
   ROPE_FIXEDQ_MODE_PRODUCTS | ROPE_FIXEDQ_MODE_OUTPUTS)

static RopeFixedQuantState ROPE_FIXEDQ = {
    .enabled = 0, .loaded_rows = 0, .mode_mask = ROPE_FIXEDQ_MODE_ALL};

#define ATTENTION_SCORE_FIXEDQ_MODE_INPUTS 1
#define ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS 2
#define ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR 4
#define ATTENTION_SCORE_FIXEDQ_MODE_SCALE 8
#define ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT 16
#define ATTENTION_SCORE_FIXEDQ_MODE_ALL                                      \
  (ATTENTION_SCORE_FIXEDQ_MODE_INPUTS |                                      \
   ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS |                                    \
   ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR |                                 \
   ATTENTION_SCORE_FIXEDQ_MODE_SCALE | ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT)

#define SOFTMAX_FIXEDQ_MODE_ROW_MAX 1
#define SOFTMAX_FIXEDQ_MODE_SHIFTED_SCORE 2
#define SOFTMAX_FIXEDQ_MODE_EXP_OUTPUT 4
#define SOFTMAX_FIXEDQ_MODE_SUM_EXP 8
#define SOFTMAX_FIXEDQ_MODE_RECIPROCAL_SUM 16
#define SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT 32
#define SOFTMAX_FIXEDQ_MODE_ALL                                              \
  (SOFTMAX_FIXEDQ_MODE_ROW_MAX | SOFTMAX_FIXEDQ_MODE_SHIFTED_SCORE |         \
   SOFTMAX_FIXEDQ_MODE_EXP_OUTPUT | SOFTMAX_FIXEDQ_MODE_SUM_EXP |            \
   SOFTMAX_FIXEDQ_MODE_RECIPROCAL_SUM |                                      \
   SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT)

#define WEIGHTED_SUM_FIXEDQ_MODE_PRODUCTS 1
#define WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR 2
#define WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT 4
#define WEIGHTED_SUM_FIXEDQ_MODE_ALL                                         \
  (WEIGHTED_SUM_FIXEDQ_MODE_PRODUCTS |                                       \
   WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR | WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT)

#define WO_FIXEDQ_MODE_ACCUMULATOR 1
#define WO_FIXEDQ_MODE_OUTPUT 2
#define WO_FIXEDQ_MODE_ALL (WO_FIXEDQ_MODE_ACCUMULATOR | WO_FIXEDQ_MODE_OUTPUT)

#define FFN_FIXEDQ_MODE_W1W3 1
#define FFN_FIXEDQ_MODE_SILU 2
#define FFN_FIXEDQ_MODE_W2 4
#define FFN_FIXEDQ_MODE_ALL                                                 \
  (FFN_FIXEDQ_MODE_W1W3 | FFN_FIXEDQ_MODE_SILU | FFN_FIXEDQ_MODE_W2)

#define CLASSIFIER_FIXEDQ_MODE_ACCUMULATOR 1
#define CLASSIFIER_FIXEDQ_MODE_OUTPUT 2
#define CLASSIFIER_FIXEDQ_MODE_ALL                                          \
  (CLASSIFIER_FIXEDQ_MODE_ACCUMULATOR | CLASSIFIER_FIXEDQ_MODE_OUTPUT)

static AttentionScoreFixedQuantState ATTENTION_SCORE_FIXEDQ = {
    .enabled = 0,
    .loaded_rows = 0,
    .mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_ALL};

static SoftmaxFixedQuantState SOFTMAX_FIXEDQ = {
    .enabled = 0,
    .loaded_rows = 0,
    .mode_mask = SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT};

static WeightedSumFixedQuantState WEIGHTED_SUM_FIXEDQ = {
    .enabled = 0, .loaded_rows = 0, .mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ALL};

static WoFixedQuantState WO_FIXEDQ = {
    .enabled = 0, .loaded_rows = 0, .mode_mask = WO_FIXEDQ_MODE_ALL};

static FfnFixedQuantState FFN_FIXEDQ = {
    .enabled = 0, .loaded_rows = 0, .mode_mask = FFN_FIXEDQ_MODE_ALL};

static ClassifierFixedQuantState CLASSIFIER_FIXEDQ = {
    .enabled = 0,
    .loaded_rows = 0,
    .mode_mask = CLASSIFIER_FIXEDQ_MODE_ALL};

typedef struct {
  int enabled;
  int bits;
  int32_t min;
  int32_t max;
} QKVAccumulatorStoreState;

static QKVAccumulatorStoreState QKV_ACCUMULATOR_STORE = {
    .enabled = 0, .bits = 32, .min = INT32_MIN, .max = INT32_MAX};

typedef struct {
  int enabled;
  int bits;
  int qmax;
  int loaded_layers;
  float k_scale[KV_FAKEQ_MAX_LAYERS];
  float v_scale[KV_FAKEQ_MAX_LAYERS];
} KVFakeQuantState;

static KVFakeQuantState KV_FAKEQ = {.enabled = 0,
                                    .bits = 0,
                                    .qmax = 0,
                                    .loaded_layers = 0};

typedef enum {
  ACT_FAKEQ_MODE_NONE = 0,
  ACT_FAKEQ_MODE_INT = 1,
  ACT_FAKEQ_MODE_FIXED = 2,
} ActFakeQuantMode;

typedef struct {
  int enabled;
  int loaded_layers;
  char block[64];
  ActFakeQuantMode mode[ACT_FAKEQ_MAX_LAYERS];
  float scale[ACT_FAKEQ_MAX_LAYERS];
  int qmin[ACT_FAKEQ_MAX_LAYERS];
  int qmax[ACT_FAKEQ_MAX_LAYERS];
  float step[ACT_FAKEQ_MAX_LAYERS];
  float clamp_min[ACT_FAKEQ_MAX_LAYERS];
  float clamp_max[ACT_FAKEQ_MAX_LAYERS];
} ActFakeQuantState;

static ActFakeQuantState ACT_FAKEQ = {.enabled = 0,
                                      .loaded_layers = 0,
                                      .block = ""};

typedef struct {
  int enabled;
  int loaded_layers;
  char block[64];
  int bits[ACT_FAKEQ_MAX_LAYERS];
  int scale_shift[ACT_FAKEQ_MAX_LAYERS];
  float input_step[ACT_FAKEQ_MAX_LAYERS];
  float input_min[ACT_FAKEQ_MAX_LAYERS];
  float input_max[ACT_FAKEQ_MAX_LAYERS];
  float square_step[ACT_FAKEQ_MAX_LAYERS];
  float square_min[ACT_FAKEQ_MAX_LAYERS];
  float square_max[ACT_FAKEQ_MAX_LAYERS];
  float sum_squares_step[ACT_FAKEQ_MAX_LAYERS];
  float sum_squares_min[ACT_FAKEQ_MAX_LAYERS];
  float sum_squares_max[ACT_FAKEQ_MAX_LAYERS];
  float mean_square_step[ACT_FAKEQ_MAX_LAYERS];
  float mean_square_min[ACT_FAKEQ_MAX_LAYERS];
  float mean_square_max[ACT_FAKEQ_MAX_LAYERS];
  float weight_step[ACT_FAKEQ_MAX_LAYERS];
  float weight_min[ACT_FAKEQ_MAX_LAYERS];
  float weight_max[ACT_FAKEQ_MAX_LAYERS];
  float inv_step[ACT_FAKEQ_MAX_LAYERS];
  float inv_min[ACT_FAKEQ_MAX_LAYERS];
  float inv_max[ACT_FAKEQ_MAX_LAYERS];
  float norm_step[ACT_FAKEQ_MAX_LAYERS];
  float norm_min[ACT_FAKEQ_MAX_LAYERS];
  float norm_max[ACT_FAKEQ_MAX_LAYERS];
  float output_step[ACT_FAKEQ_MAX_LAYERS];
  float output_min[ACT_FAKEQ_MAX_LAYERS];
  float output_max[ACT_FAKEQ_MAX_LAYERS];
} RmsnormComputeQuantState;

#define RMSNORM_COMPUTEQ_MAX_BLOCKS 2

static RmsnormComputeQuantState
    RMSNORM_COMPUTEQ[RMSNORM_COMPUTEQ_MAX_BLOCKS] = {
        {.enabled = 0, .loaded_layers = 0, .block = ""},
        {.enabled = 0, .loaded_layers = 0, .block = ""},
};

static RmsnormComputeQuantState FINAL_RMSNORM_COMPUTEQ = {
    .enabled = 0, .loaded_layers = 0, .block = "final_rmsnorm_compute"};

#define RMSNORM_RTL_MAX_LUT_ENTRIES 4096

typedef struct {
  int enabled;
  int reciprocal_size;
  int reciprocal_bits;
  int reciprocal_fractional_bits;
  uint64_t reciprocal_code;
  int lut_address_bits;
  int lut_data_bits;
  int lut_fractional_bits;
  int lut_entries;
  uint64_t inv_sqrt2_code;
  uint64_t lut[RMSNORM_RTL_MAX_LUT_ENTRIES];
} RmsnormRtlConfig;

static RmsnormRtlConfig RMSNORM_RTL = {.enabled = 0};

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

static void attention_score_fixedq_init(void) {
  ATTENTION_SCORE_FIXEDQ.enabled = 0;
  ATTENTION_SCORE_FIXEDQ.loaded_rows = 0;
  ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < ATTENTION_SCORE_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].valid = 0;
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].step = 0.0f;
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      ATTENTION_SCORE_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void attention_score_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "inputs") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_INPUTS;
  } else if (strcmp(mode, "products") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS;
  } else if (strcmp(mode, "accumulator") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR;
  } else if (strcmp(mode, "scale") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_SCALE;
  } else if (strcmp(mode, "output") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask = ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "accumulator_output") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR |
        ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "products_accumulator_output") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS |
        ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR |
        ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "inputs_products_scale") == 0) {
    ATTENTION_SCORE_FIXEDQ.mode_mask =
        ATTENTION_SCORE_FIXEDQ_MODE_INPUTS |
        ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS |
        ATTENTION_SCORE_FIXEDQ_MODE_SCALE;
  } else {
    fprintf(stderr,
            "invalid attention score fixed quant mode: %s "
            "(use all|inputs|products|accumulator|scale|output|"
            "accumulator_output|products_accumulator_output|"
            "inputs_products_scale)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int attention_score_fixedq_stage_enabled(
    AttentionScoreFixedStage stage) {
  switch (stage) {
  case ATTENTION_SCORE_Q_ELEMENT:
  case ATTENTION_SCORE_K_ELEMENT:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_INPUTS) != 0;
  case ATTENTION_SCORE_QK_PRODUCT:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_PRODUCTS) != 0;
  case ATTENTION_SCORE_DOT_ACCUMULATOR:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_ACCUMULATOR) != 0;
  case ATTENTION_SCORE_SCALE_FACTOR:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_SCALE) != 0;
  case ATTENTION_SCORE_OUTPUT:
    return (ATTENTION_SCORE_FIXEDQ.mode_mask &
            ATTENTION_SCORE_FIXEDQ_MODE_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int attention_score_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "q_element") == 0)
    return ATTENTION_SCORE_Q_ELEMENT;
  if (strcmp(stage, "k_element") == 0)
    return ATTENTION_SCORE_K_ELEMENT;
  if (strcmp(stage, "qk_product") == 0)
    return ATTENTION_SCORE_QK_PRODUCT;
  if (strcmp(stage, "dot_accumulator") == 0)
    return ATTENTION_SCORE_DOT_ACCUMULATOR;
  if (strcmp(stage, "scale_factor") == 0)
    return ATTENTION_SCORE_SCALE_FACTOR;
  if (strcmp(stage, "score_output") == 0)
    return ATTENTION_SCORE_OUTPUT;
  return -1;
}

static void attention_score_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open attention score fixed quant table: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for attention score table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  attention_score_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty attention score fixed quant table: %s\n", path);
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
    int stage_index = attention_score_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid attention score fixed quant row: %s layer %d\n",
              stage, layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    ATTENTION_SCORE_FIXEDQ.stage[stage_index][layer] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  int expected = n_layers * ATTENTION_SCORE_FIXEDQ_STAGE_COUNT;
  if (loaded < expected) {
    fprintf(stderr,
            "attention score fixed quant table loaded %d rows, expected %d\n",
            loaded, expected);
    exit(EXIT_FAILURE);
  }
  ATTENTION_SCORE_FIXEDQ.enabled = 1;
  ATTENTION_SCORE_FIXEDQ.loaded_rows = loaded;
}

static void softmax_fixedq_init(void) {
  SOFTMAX_FIXEDQ.enabled = 0;
  SOFTMAX_FIXEDQ.loaded_rows = 0;
  SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT;
  for (int stage = 0; stage < SOFTMAX_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      SOFTMAX_FIXEDQ.stage[stage][layer].valid = 0;
      SOFTMAX_FIXEDQ.stage[stage][layer].step = 0.0f;
      SOFTMAX_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      SOFTMAX_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void softmax_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "probability_output") == 0 ||
      strcmp(mode, "output") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT;
  } else if (strcmp(mode, "all") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "row_max") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_ROW_MAX;
  } else if (strcmp(mode, "shifted_score") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_SHIFTED_SCORE;
  } else if (strcmp(mode, "exp_output") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_EXP_OUTPUT;
  } else if (strcmp(mode, "sum_exp") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_SUM_EXP;
  } else if (strcmp(mode, "reciprocal_sum") == 0) {
    SOFTMAX_FIXEDQ.mode_mask = SOFTMAX_FIXEDQ_MODE_RECIPROCAL_SUM;
  } else {
    fprintf(stderr,
            "invalid Softmax fixed quant mode: %s "
            "(use all|row_max|shifted_score|exp_output|sum_exp|"
            "reciprocal_sum|probability_output)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int softmax_fixedq_stage_enabled(SoftmaxFixedStage stage) {
  switch (stage) {
  case SOFTMAX_ROW_MAX:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_ROW_MAX) != 0;
  case SOFTMAX_SHIFTED_SCORE:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_SHIFTED_SCORE) != 0;
  case SOFTMAX_EXP_OUTPUT:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_EXP_OUTPUT) != 0;
  case SOFTMAX_SUM_EXP:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_SUM_EXP) != 0;
  case SOFTMAX_RECIPROCAL_SUM:
    return (SOFTMAX_FIXEDQ.mode_mask & SOFTMAX_FIXEDQ_MODE_RECIPROCAL_SUM) != 0;
  case SOFTMAX_PROBABILITY_OUTPUT:
    return (SOFTMAX_FIXEDQ.mode_mask &
            SOFTMAX_FIXEDQ_MODE_PROBABILITY_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int softmax_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "row_max") == 0)
    return SOFTMAX_ROW_MAX;
  if (strcmp(stage, "shifted_score") == 0)
    return SOFTMAX_SHIFTED_SCORE;
  if (strcmp(stage, "exp_output") == 0)
    return SOFTMAX_EXP_OUTPUT;
  if (strcmp(stage, "sum_exp") == 0)
    return SOFTMAX_SUM_EXP;
  if (strcmp(stage, "reciprocal_sum") == 0)
    return SOFTMAX_RECIPROCAL_SUM;
  if (strcmp(stage, "probability_output") == 0)
    return SOFTMAX_PROBABILITY_OUTPUT;
  return -1;
}

static int softmax_fixedq_stage_is_unsigned(SoftmaxFixedStage stage) {
  switch (stage) {
  case SOFTMAX_EXP_OUTPUT:
  case SOFTMAX_SUM_EXP:
  case SOFTMAX_RECIPROCAL_SUM:
  case SOFTMAX_PROBABILITY_OUTPUT:
    return 1;
  default:
    return 0;
  }
}

static void softmax_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open softmax fixed quant table: %s\n", path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for softmax fixed quant table: %d\n",
            n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  softmax_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty softmax fixed quant table: %s\n", path);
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
    int stage_index = softmax_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid softmax fixed quant row: %s layer %d\n", stage,
              layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    SoftmaxFixedStage fixed_stage = (SoftmaxFixedStage)stage_index;
    if (softmax_fixedq_stage_is_unsigned(fixed_stage)) {
      SOFTMAX_FIXEDQ.stage[stage_index][layer] =
          unsigned_fixed_format_from_bits(integer_bits, fractional_bits);
    } else {
      SOFTMAX_FIXEDQ.stage[stage_index][layer] =
          qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    }
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr, "softmax fixed quant table loaded no usable rows: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  SOFTMAX_FIXEDQ.enabled = 1;
  SOFTMAX_FIXEDQ.loaded_rows = loaded;
}

static void softmax_fixedq_validate_loaded_rows(int n_layers) {
  if (!SOFTMAX_FIXEDQ.enabled) {
    return;
  }
  int missing = 0;
  int first_missing_stage = -1;
  int first_missing_layer = -1;
  for (int stage = 0; stage < SOFTMAX_FIXEDQ_STAGE_COUNT; stage++) {
    if (!softmax_fixedq_stage_enabled((SoftmaxFixedStage)stage)) {
      continue;
    }
    for (int layer = 0; layer < n_layers; layer++) {
      if (!SOFTMAX_FIXEDQ.stage[stage][layer].valid) {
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
            "softmax fixed quant table is missing %d required rows for the "
            "selected mode (first missing stage %d layer %d)\n",
            missing, first_missing_stage, first_missing_layer);
    exit(EXIT_FAILURE);
  }
}

static void weighted_sum_fixedq_init(void) {
  WEIGHTED_SUM_FIXEDQ.enabled = 0;
  WEIGHTED_SUM_FIXEDQ.loaded_rows = 0;
  WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ALL;
  for (int stage = 0; stage < WEIGHTED_SUM_FIXEDQ_STAGE_COUNT; stage++) {
    for (int layer = 0; layer < ACT_FAKEQ_MAX_LAYERS; layer++) {
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].valid = 0;
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].step = 0.0f;
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].clamp_min = 0.0f;
      WEIGHTED_SUM_FIXEDQ.stage[stage][layer].clamp_max = 0.0f;
    }
  }
}

static void weighted_sum_fixedq_set_mode(const char *mode) {
  if (mode == NULL || strcmp(mode, "all") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ALL;
  } else if (strcmp(mode, "products") == 0 ||
             strcmp(mode, "product") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_PRODUCTS;
  } else if (strcmp(mode, "accumulator") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR;
  } else if (strcmp(mode, "output") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "accumulator_output") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask =
        WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR |
        WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT;
  } else if (strcmp(mode, "products_accumulator_output") == 0) {
    WEIGHTED_SUM_FIXEDQ.mode_mask = WEIGHTED_SUM_FIXEDQ_MODE_ALL;
  } else {
    fprintf(stderr,
            "invalid weighted-sum fixed quant mode: %s "
            "(use all|products|accumulator|output|accumulator_output|"
            "products_accumulator_output)\n",
            mode);
    exit(EXIT_FAILURE);
  }
}

static int weighted_sum_fixedq_stage_enabled(WeightedSumFixedStage stage) {
  switch (stage) {
  case WEIGHTED_SUM_PROBABILITY_TIMES_V:
    return (WEIGHTED_SUM_FIXEDQ.mode_mask &
            WEIGHTED_SUM_FIXEDQ_MODE_PRODUCTS) != 0;
  case WEIGHTED_SUM_ACCUMULATOR:
    return (WEIGHTED_SUM_FIXEDQ.mode_mask &
            WEIGHTED_SUM_FIXEDQ_MODE_ACCUMULATOR) != 0;
  case WEIGHTED_SUM_OUTPUT:
    return (WEIGHTED_SUM_FIXEDQ.mode_mask &
            WEIGHTED_SUM_FIXEDQ_MODE_OUTPUT) != 0;
  default:
    return 0;
  }
}

static int weighted_sum_fixedq_stage_index(const char *stage) {
  if (strcmp(stage, "probability_times_v") == 0)
    return WEIGHTED_SUM_PROBABILITY_TIMES_V;
  if (strcmp(stage, "sum_accumulator") == 0)
    return WEIGHTED_SUM_ACCUMULATOR;
  if (strcmp(stage, "sum_output") == 0)
    return WEIGHTED_SUM_OUTPUT;
  return -1;
}

static void weighted_sum_fixedq_load_table(const char *path, int n_layers) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open weighted-sum fixed quant table: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  if (n_layers > ACT_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for weighted-sum table: %d\n", n_layers);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  weighted_sum_fixedq_init();
  char line[1024];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty weighted-sum fixed quant table: %s\n", path);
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
    int stage_index = weighted_sum_fixedq_stage_index(stage);
    int layer = atoi(layer_text);
    int integer_bits = atoi(integer_bits_text);
    int fractional_bits = atoi(fractional_bits_text);
    if (stage_index < 0 || layer < 0 || layer >= n_layers ||
        integer_bits < 0 || fractional_bits < 0) {
      fprintf(stderr, "invalid weighted-sum fixed quant row: %s layer %d\n",
              stage, layer);
      fclose(file);
      exit(EXIT_FAILURE);
    }
    WEIGHTED_SUM_FIXEDQ.stage[stage_index][layer] =
        qkv_fixed_bridge_format_from_bits(integer_bits, fractional_bits);
    loaded++;
  }
  fclose(file);

  if (loaded <= 0) {
    fprintf(stderr, "weighted-sum fixed quant table loaded no usable rows: %s\n",
            path);
    exit(EXIT_FAILURE);
  }
  WEIGHTED_SUM_FIXEDQ.enabled = 1;
  WEIGHTED_SUM_FIXEDQ.loaded_rows = loaded;
}

static void weighted_sum_fixedq_validate_loaded_rows(int n_layers) {
  if (!WEIGHTED_SUM_FIXEDQ.enabled) {
    return;
  }
  int missing = 0;
  int first_missing_stage = -1;
  int first_missing_layer = -1;
  for (int stage = 0; stage < WEIGHTED_SUM_FIXEDQ_STAGE_COUNT; stage++) {
    if (!weighted_sum_fixedq_stage_enabled((WeightedSumFixedStage)stage)) {
      continue;
    }
    for (int layer = 0; layer < n_layers; layer++) {
      if (!WEIGHTED_SUM_FIXEDQ.stage[stage][layer].valid) {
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
            "weighted-sum fixed quant table is missing %d required rows for "
            "the selected mode (first missing stage %d layer %d)\n",
            missing, first_missing_stage, first_missing_layer);
    exit(EXIT_FAILURE);
  }
}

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

static float kv_fakeq_value(float value, float scale, int qmax) {
  if (scale <= 0.0f || qmax <= 0) {
    return value;
  }
  float q = roundf(value / scale);
  if (q > (float)qmax) {
    q = (float)qmax;
  } else if (q < (float)-qmax) {
    q = (float)-qmax;
  }
  return q * scale;
}

static float fixedq_value(float value, float step, float clamp_min,
                          float clamp_max) {
  if (step <= 0.0f) {
    return value;
  }
  float q = roundf(value / step) * step;
  if (q > clamp_max) {
    q = clamp_max;
  } else if (q < clamp_min) {
    q = clamp_min;
  }
  return q;
}

static int fixedq_fractional_bits(float step) {
  if (!(step > 0.0f)) {
    return -1;
  }
  int fractional_bits = (int)lroundf(-log2f(step));
  float expected = ldexpf(1.0f, -fractional_bits);
  if (fabsf(expected - step) > fmaxf(1.0e-12f, step * 1.0e-5f)) {
    return -1;
  }
  return fractional_bits;
}

static int64_t fixedq_code_from_float(float value, float step,
                                      float clamp_min, float clamp_max) {
  int64_t min_code = llround((double)clamp_min / (double)step);
  int64_t max_code = llround((double)clamp_max / (double)step);
  int64_t code = llround((double)value / (double)step);
  if (code < min_code) {
    return min_code;
  }
  if (code > max_code) {
    return max_code;
  }
  return code;
}

static float fixedq_float_from_code(int64_t code, int fractional_bits) {
  return (float)ldexp((double)code, -fractional_bits);
}

static __int128 round_shift_signed_away_from_zero(__int128 value,
                                                   int right_shift) {
  if (right_shift <= 0) {
    return value << (-right_shift);
  }
  __int128 magnitude = value < 0 ? -value : value;
  magnitude = (magnitude + (((__int128)1) << (right_shift - 1))) >>
              right_shift;
  return value < 0 ? -magnitude : magnitude;
}

static unsigned __int128
round_shift_unsigned_away_from_zero(unsigned __int128 value,
                                    int right_shift) {
  if (right_shift <= 0) {
    return value << (-right_shift);
  }
  return (value + (((unsigned __int128)1) << (right_shift - 1))) >>
         right_shift;
}

static int64_t rmsnorm_rtl_requantize_signed(__int128 raw_code,
                                             int raw_fractional_bits,
                                             int output_fractional_bits,
                                             int64_t min_code,
                                             int64_t max_code) {
  __int128 value = round_shift_signed_away_from_zero(
      raw_code, raw_fractional_bits - output_fractional_bits);
  if (value < min_code) {
    return min_code;
  }
  if (value > max_code) {
    return max_code;
  }
  return (int64_t)value;
}

static uint64_t rmsnorm_rtl_requantize_unsigned(
    unsigned __int128 raw_code, int raw_fractional_bits,
    int output_fractional_bits, uint64_t max_code) {
  unsigned __int128 value = round_shift_unsigned_away_from_zero(
      raw_code, raw_fractional_bits - output_fractional_bits);
  if (value > max_code) {
    return max_code;
  }
  return (uint64_t)value;
}

static int floor_divide_by_two(int value) {
  return value >= 0 ? value / 2 : -((-value + 1) / 2);
}

static int floor_log2_u64(uint64_t value) {
  if (value == 0) {
    return -1;
  }
  return 63 - __builtin_clzll(value);
}

static int64_t rmsnorm_rtl_rsqrt(uint64_t input_code,
                                 int input_fractional_bits,
                                 int output_fractional_bits,
                                 int64_t output_max_code) {
  if (input_code == 0) {
    return output_max_code;
  }

  int leading_bit = floor_log2_u64(input_code);
  int exponent = leading_bit - input_fractional_bits;
  uint64_t leading_one = UINT64_C(1) << leading_bit;
  uint64_t remainder = input_code - leading_one;
  uint64_t index = (remainder * (uint64_t)RMSNORM_RTL.lut_entries) /
                   leading_one;
  if (index >= (uint64_t)RMSNORM_RTL.lut_entries) {
    index = (uint64_t)RMSNORM_RTL.lut_entries - 1;
  }

  uint64_t normalized_code = RMSNORM_RTL.lut[index];
  if ((exponent % 2) != 0) {
    unsigned __int128 raw =
        (unsigned __int128)normalized_code * RMSNORM_RTL.inv_sqrt2_code;
    normalized_code = rmsnorm_rtl_requantize_unsigned(
        raw, RMSNORM_RTL.lut_fractional_bits * 2,
        RMSNORM_RTL.lut_fractional_bits,
        (UINT64_C(1) << RMSNORM_RTL.lut_data_bits) - 1);
  }

  int half_exponent = floor_divide_by_two(exponent);
  int output_shift = output_fractional_bits -
                     RMSNORM_RTL.lut_fractional_bits - half_exponent;
  unsigned __int128 output_code = normalized_code;
  if (output_shift >= 0) {
    output_code <<= output_shift;
  } else {
    output_code = round_shift_unsigned_away_from_zero(
        output_code, -output_shift);
  }
  if (output_code > (uint64_t)output_max_code) {
    return output_max_code;
  }
  return (int64_t)output_code;
}

static void rmsnorm_rtl_load_config(const char *path) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open RMSNorm RTL config: %s\n", path);
    exit(EXIT_FAILURE);
  }
  memset(&RMSNORM_RTL, 0, sizeof(RMSNORM_RTL));

  char line[4096];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty RMSNorm RTL config: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }
  int loaded_lut_entries = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    char *record_type = strtok(line, ",");
    char *key = strtok(NULL, ",");
    char *index_text = strtok(NULL, ",");
    char *value_text = strtok(NULL, ",\n\r");
    if (record_type == NULL || key == NULL || index_text == NULL ||
        value_text == NULL) {
      continue;
    }
    if (strcmp(record_type, "meta") == 0) {
      int value = atoi(value_text);
      if (strcmp(key, "reciprocal_size") == 0) {
        RMSNORM_RTL.reciprocal_size = value;
      } else if (strcmp(key, "reciprocal_bits") == 0) {
        RMSNORM_RTL.reciprocal_bits = value;
      } else if (strcmp(key, "reciprocal_fractional_bits") == 0) {
        RMSNORM_RTL.reciprocal_fractional_bits = value;
      } else if (strcmp(key, "lut_address_bits") == 0) {
        RMSNORM_RTL.lut_address_bits = value;
      } else if (strcmp(key, "lut_data_bits") == 0) {
        RMSNORM_RTL.lut_data_bits = value;
      } else if (strcmp(key, "lut_fractional_bits") == 0) {
        RMSNORM_RTL.lut_fractional_bits = value;
      }
    } else if (strcmp(record_type, "coefficient") == 0) {
      uint64_t value = strtoull(value_text, NULL, 10);
      if (strcmp(key, "reciprocal_size") == 0) {
        RMSNORM_RTL.reciprocal_code = value;
      } else if (strcmp(key, "inv_sqrt2") == 0) {
        RMSNORM_RTL.inv_sqrt2_code = value;
      }
    } else if (strcmp(record_type, "lut") == 0 &&
               strcmp(key, "rsqrt_mantissa") == 0) {
      int index = atoi(index_text);
      if (index < 0 || index >= RMSNORM_RTL_MAX_LUT_ENTRIES) {
        fprintf(stderr, "RMSNorm RTL LUT index out of range: %d\n", index);
        fclose(file);
        exit(EXIT_FAILURE);
      }
      RMSNORM_RTL.lut[index] = strtoull(value_text, NULL, 10);
      loaded_lut_entries++;
    }
  }
  fclose(file);

  if (RMSNORM_RTL.reciprocal_size <= 0 ||
      RMSNORM_RTL.reciprocal_bits < 2 ||
      RMSNORM_RTL.reciprocal_bits > 32 ||
      RMSNORM_RTL.reciprocal_fractional_bits < 1 ||
      RMSNORM_RTL.reciprocal_fractional_bits > 32 ||
      RMSNORM_RTL.lut_address_bits < 1 ||
      RMSNORM_RTL.lut_address_bits > 12 ||
      RMSNORM_RTL.lut_data_bits < 2 || RMSNORM_RTL.lut_data_bits > 32 ||
      RMSNORM_RTL.lut_fractional_bits < 1 ||
      RMSNORM_RTL.lut_fractional_bits >= RMSNORM_RTL.lut_data_bits ||
      RMSNORM_RTL.reciprocal_code == 0 ||
      RMSNORM_RTL.inv_sqrt2_code == 0) {
    fprintf(stderr, "invalid RMSNorm RTL config metadata: %s\n", path);
    exit(EXIT_FAILURE);
  }
  RMSNORM_RTL.lut_entries = 1 << RMSNORM_RTL.lut_address_bits;
  if (loaded_lut_entries != RMSNORM_RTL.lut_entries) {
    fprintf(stderr,
            "RMSNorm RTL config loaded %d LUT rows, expected %d: %s\n",
            loaded_lut_entries, RMSNORM_RTL.lut_entries, path);
    exit(EXIT_FAILURE);
  }
  RMSNORM_RTL.enabled = 1;
}

static float qkv_fixed_bridge_apply(float value, QKVFixedFormat fmt) {
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float residual_addq_apply(float a, float b, int layer, int is_ffn) {
  if (!RESIDUAL_ADDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS) {
    return a + b;
  }
  QKVFixedFormat fmt =
      is_ffn ? RESIDUAL_ADDQ.ffn[layer] : RESIDUAL_ADDQ.attention[layer];
  if (!fmt.valid) {
    return a + b;
  }
  float aq = fixedq_value(a, fmt.step, fmt.clamp_min, fmt.clamp_max);
  float bq = fixedq_value(b, fmt.step, fmt.clamp_min, fmt.clamp_max);
  return fixedq_value(aq + bq, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float rope_fixedq_apply(float value, int layer, RopeFixedStage stage) {
  if (!ROPE_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= ROPE_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!rope_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = ROPE_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float attention_score_fixedq_apply(float value, int layer,
                                          AttentionScoreFixedStage stage) {
  if (!ATTENTION_SCORE_FIXEDQ.enabled || layer < 0 ||
      layer >= ACT_FAKEQ_MAX_LAYERS || stage < 0 ||
      stage >= ATTENTION_SCORE_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!attention_score_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = ATTENTION_SCORE_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float softmax_fixedq_apply(float value, int layer,
                                  SoftmaxFixedStage stage) {
  if (!SOFTMAX_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= SOFTMAX_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!softmax_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = SOFTMAX_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float weighted_sum_fixedq_apply(float value, int layer,
                                       WeightedSumFixedStage stage) {
  if (!WEIGHTED_SUM_FIXEDQ.enabled || layer < 0 ||
      layer >= ACT_FAKEQ_MAX_LAYERS || stage < 0 ||
      stage >= WEIGHTED_SUM_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!weighted_sum_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = WEIGHTED_SUM_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float wo_fixedq_apply(float value, int layer, WoFixedStage stage) {
  if (!WO_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= WO_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!wo_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = WO_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float ffn_fixedq_apply(float value, int layer, FfnFixedStage stage) {
  if (!FFN_FIXEDQ.enabled || layer < 0 || layer >= ACT_FAKEQ_MAX_LAYERS ||
      stage < 0 || stage >= FFN_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!ffn_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = FFN_FIXEDQ.stage[stage][layer];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static float classifier_fixedq_apply(float value, ClassifierFixedStage stage) {
  if (!CLASSIFIER_FIXEDQ.enabled || stage < 0 ||
      stage >= CLASSIFIER_FIXEDQ_STAGE_COUNT) {
    return value;
  }
  if (!classifier_fixedq_stage_enabled(stage)) {
    return value;
  }
  QKVFixedFormat fmt = CLASSIFIER_FIXEDQ.stage[stage];
  if (!fmt.valid) {
    return value;
  }
  return fixedq_value(value, fmt.step, fmt.clamp_min, fmt.clamp_max);
}

static void qkv_accumulator_store_set_bits(int bits) {
  if (bits < 2 || bits > 30) {
    fprintf(stderr, "invalid QKV accumulator storage bits: %d\n", bits);
    exit(EXIT_FAILURE);
  }
  int64_t min64 = -(1LL << (bits - 1));
  int64_t max64 = (1LL << (bits - 1)) - 1;
  QKV_ACCUMULATOR_STORE.enabled = 1;
  QKV_ACCUMULATOR_STORE.bits = bits;
  QKV_ACCUMULATOR_STORE.min = (int32_t)min64;
  QKV_ACCUMULATOR_STORE.max = (int32_t)max64;
}

static int32_t qkv_accumulator_store_apply(int32_t value) {
  if (!QKV_ACCUMULATOR_STORE.enabled) {
    return value;
  }
  if (value > QKV_ACCUMULATOR_STORE.max) {
    return QKV_ACCUMULATOR_STORE.max;
  }
  if (value < QKV_ACCUMULATOR_STORE.min) {
    return QKV_ACCUMULATOR_STORE.min;
  }
  return value;
}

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

static void kv_fakeq_load_scale_table(const char *path, int n_layers, int bits) {
  FILE *file = fopen(path, "r");
  if (file == NULL) {
    fprintf(stderr, "failed to open KV fake-quant scale table: %s\n", path);
    exit(EXIT_FAILURE);
  }

  int qmax = kv_fakeq_qmax_for_bits(bits);
  if (qmax <= 0) {
    fprintf(stderr, "invalid KV fake-quant bit width: %d\n", bits);
    exit(EXIT_FAILURE);
  }
  if (n_layers > KV_FAKEQ_MAX_LAYERS) {
    fprintf(stderr, "too many layers for KV fake-quant table: %d\n", n_layers);
    exit(EXIT_FAILURE);
  }

  for (int i = 0; i < KV_FAKEQ_MAX_LAYERS; i++) {
    KV_FAKEQ.k_scale[i] = 0.0f;
    KV_FAKEQ.v_scale[i] = 0.0f;
  }

  char line[256];
  if (fgets(line, sizeof(line), file) == NULL) {
    fprintf(stderr, "empty KV fake-quant scale table: %s\n", path);
    fclose(file);
    exit(EXIT_FAILURE);
  }

  int loaded = 0;
  while (fgets(line, sizeof(line), file) != NULL) {
    int layer = -1;
    float k_scale = 0.0f;
    float v_scale = 0.0f;
    if (sscanf(line, "%d,%f,%f", &layer, &k_scale, &v_scale) == 3) {
      if (layer >= 0 && layer < n_layers) {
        KV_FAKEQ.k_scale[layer] = k_scale;
        KV_FAKEQ.v_scale[layer] = v_scale;
        loaded++;
      }
    }
  }
  fclose(file);

  if (loaded < n_layers) {
    fprintf(stderr,
            "KV fake-quant scale table loaded %d rows, expected at least %d\n",
            loaded, n_layers);
    exit(EXIT_FAILURE);
  }

  KV_FAKEQ.enabled = 1;
  KV_FAKEQ.bits = bits;
  KV_FAKEQ.qmax = qmax;
  KV_FAKEQ.loaded_layers = loaded;
}

static uint64_t trace_hash_bytes(uint64_t hash, const unsigned char *bytes,
                                 int n) {
  for (int i = 0; i < n; i++) {
    hash ^= (uint64_t)bytes[i];
    hash *= 1099511628211ull;
  }
  return hash;
}

static TraceStats trace_empty_stats(void) {
  TraceStats st;
  st.n = 0;
  st.sum = 0.0;
  st.sumsq = 0.0;
  st.min = INFINITY;
  st.max = -INFINITY;
  st.max_abs = 0.0f;
  st.hash = 1469598103934665603ull;
  return st;
}

static void trace_stats_add(TraceStats *st, float value) {
  st->n++;
  st->sum += value;
  st->sumsq += (double)value * (double)value;
  if (value < st->min)
    st->min = value;
  if (value > st->max)
    st->max = value;
  float abs_value = fabsf(value);
  if (abs_value > st->max_abs)
    st->max_abs = abs_value;
  uint32_t bits;
  memcpy(&bits, &value, sizeof(uint32_t));
  st->hash = trace_hash_bytes(st->hash, (unsigned char *)&bits, sizeof(bits));
}

static TraceStats trace_stats_from_vector(float *values, int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    trace_stats_add(&st, values[i]);
  }
  return st;
}

static TraceStats trace_stats_from_scalar(float value) {
  TraceStats st = trace_empty_stats();
  trace_stats_add(&st, value);
  return st;
}

static TraceStats trace_stats_combine(TraceStats *stats, int nstats) {
  TraceStats out = trace_empty_stats();
  for (int i = 0; i < nstats; i++) {
    TraceStats *st = &stats[i];
    if (st->n == 0)
      continue;
    out.n += st->n;
    out.sum += st->sum;
    out.sumsq += st->sumsq;
    if (st->min < out.min)
      out.min = st->min;
    if (st->max > out.max)
      out.max = st->max;
    if (st->max_abs > out.max_abs)
      out.max_abs = st->max_abs;
    out.hash = trace_hash_bytes(out.hash, (unsigned char *)&st->hash,
                                sizeof(st->hash));
  }
  return out;
}

static TraceStats trace_attention_stats(float *att, int n_heads, int seq_len,
                                        int valid_len, double *entropy,
                                        float *max_prob, int *peak_t) {
  TraceStats st = trace_empty_stats();
  double entropy_sum = 0.0;
  *max_prob = -INFINITY;
  *peak_t = 0;
  for (int h = 0; h < n_heads; h++) {
    float *row = att + h * seq_len;
    double head_entropy = 0.0;
    for (int t = 0; t < valid_len; t++) {
      float p = row[t];
      trace_stats_add(&st, p);
      if (p > *max_prob) {
        *max_prob = p;
        *peak_t = t;
      }
      if (p > 0.0f) {
        head_entropy -= (double)p * log((double)p);
      }
    }
    entropy_sum += head_entropy;
  }
  *entropy = n_heads > 0 ? entropy_sum / n_heads : 0.0;
  return st;
}

static TraceTopK trace_topk_from_logits(float *logits, int n, int k) {
  TraceTopK topk;
  topk.k = k > TRACE_TOPK_MAX ? TRACE_TOPK_MAX : k;
  for (int i = 0; i < TRACE_TOPK_MAX; i++) {
    topk.ids[i] = -1;
    topk.values[i] = -INFINITY;
  }
  for (int i = 0; i < n; i++) {
    float value = logits[i];
    for (int j = 0; j < topk.k; j++) {
      if (value > topk.values[j]) {
        for (int m = topk.k - 1; m > j; m--) {
          topk.values[m] = topk.values[m - 1];
          topk.ids[m] = topk.ids[m - 1];
        }
        topk.values[j] = value;
        topk.ids[j] = i;
        break;
      }
    }
  }
  return topk;
}

static TraceStats trace_stats_from_topk_values(TraceTopK topk) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < topk.k; i++) {
    trace_stats_add(&st, topk.values[i]);
  }
  return st;
}

static void trace_reset_record(int step, int token) {
  TRACE.step = step;
  TRACE.token = token;
  TRACE.has_layer = 0;
  TRACE.q = trace_empty_stats();
  TRACE.k = trace_empty_stats();
  TRACE.v = trace_empty_stats();
  TRACE.xb_attention_rmsnorm = trace_empty_stats();
  TRACE.att_scores = trace_empty_stats();
  TRACE.att_weights = trace_empty_stats();
  TRACE.weighted_sum = trace_empty_stats();
  TRACE.xb2_attention_projected = trace_empty_stats();
  TRACE.x_after_attention_residual = trace_empty_stats();
  TRACE.xb_ffn_projected = trace_empty_stats();
  TRACE.x_after_layer = trace_empty_stats();
  TRACE.x_after_final_rmsnorm = trace_empty_stats();
  TRACE.logits = trace_empty_stats();
  TRACE.att_entropy = 0.0;
  TRACE.att_max_prob = 0.0f;
  TRACE.att_peak_t = 0;
  for (int i = 0; i < TRACE_MAX_HEADS; i++) {
    TRACE.att_score_heads[i] = trace_empty_stats();
  }
}

static void trace_print_stats(FILE *file, const char *name, TraceStats st,
                              int *need_comma) {
  if (*need_comma)
    fprintf(file, ",");
  double mean = st.n > 0 ? st.sum / st.n : 0.0;
  double rms = st.n > 0 ? sqrt(st.sumsq / st.n) : 0.0;
  double var = st.n > 0 ? st.sumsq / st.n - mean * mean : 0.0;
  if (var < 0.0 && var > -1e-12)
    var = 0.0;
  double std = var > 0.0 ? sqrt(var) : 0.0;
  fprintf(file,
          "\"%s\":{\"n\":%d,\"mean\":%.9g,\"std\":%.9g,\"rms\":%.9g,"
          "\"min\":%.9g,\"max\":%.9g,\"max_abs\":%.9g,\"hash\":\"%016" PRIx64
          "\"}",
          name, st.n, mean, std, rms, st.n > 0 ? st.min : 0.0f,
          st.n > 0 ? st.max : 0.0f, st.max_abs, st.hash);
  *need_comma = 1;
}

static TraceStats trace_stats_from_int8_vector(int8_t *values, int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    trace_stats_add(&st, (float)values[i]);
  }
  return st;
}

static int trace_count_int8_abs_value(int8_t *values, int n, int target_abs) {
  int count = 0;
  for (int i = 0; i < n; i++) {
    int value = values[i];
    if (value < 0) {
      value = -value;
    }
    if (value == target_abs) {
      count++;
    }
  }
  return count;
}

static QKVMatmulStats qkv_matmul_empty_stats(void) {
  QKVMatmulStats stats;
  stats.acc = trace_empty_stats();
  stats.scale_product = trace_empty_stats();
  stats.group_value = trace_empty_stats();
  stats.output = trace_empty_stats();
  stats.w_scale = trace_empty_stats();
  stats.float_output_reference = trace_empty_stats();
  stats.fixed_output = trace_empty_stats();
  stats.group_value_fixed_error_abs = trace_empty_stats();
  stats.output_from_group_fixed_error_abs = trace_empty_stats();
  stats.output_fixed_error_abs = trace_empty_stats();
  return stats;
}

static FullPathStats full_path_empty_stats(void) {
  FullPathStats stats;
  stats.token_embedding_output = trace_empty_stats();
  stats.initial_hidden_state = trace_empty_stats();
  stats.hidden_before_attention_rmsnorm = trace_empty_stats();
  stats.hidden_after_attention_residual = trace_empty_stats();
  stats.hidden_before_ffn_rmsnorm = trace_empty_stats();
  stats.hidden_after_ffn_residual = trace_empty_stats();
  stats.rope_cos_factor = trace_empty_stats();
  stats.rope_sin_factor = trace_empty_stats();
  stats.q_even_times_cos = trace_empty_stats();
  stats.q_odd_times_sin = trace_empty_stats();
  stats.q_even_times_sin = trace_empty_stats();
  stats.q_odd_times_cos = trace_empty_stats();
  stats.k_even_times_cos = trace_empty_stats();
  stats.k_odd_times_sin = trace_empty_stats();
  stats.k_even_times_sin = trace_empty_stats();
  stats.k_odd_times_cos = trace_empty_stats();
  stats.attention_q_element = trace_empty_stats();
  stats.attention_k_element = trace_empty_stats();
  stats.attention_qk_product = trace_empty_stats();
  stats.attention_dot_accumulator = trace_empty_stats();
  stats.attention_scale_factor = trace_empty_stats();
  stats.attention_score_output = trace_empty_stats();
  stats.softmax_score_row = trace_empty_stats();
  stats.softmax_row_max = trace_empty_stats();
  stats.softmax_shifted_score = trace_empty_stats();
  stats.softmax_exp_input = trace_empty_stats();
  stats.softmax_exp_output = trace_empty_stats();
  stats.softmax_sum_exp = trace_empty_stats();
  stats.softmax_reciprocal_sum = trace_empty_stats();
  stats.softmax_probability_output = trace_empty_stats();
  stats.weighted_attention_probability = trace_empty_stats();
  stats.weighted_v_cache_value = trace_empty_stats();
  stats.weighted_probability_times_v = trace_empty_stats();
  stats.weighted_sum_accumulator = trace_empty_stats();
  stats.weighted_sum_output = trace_empty_stats();
  stats.attention_output_before_wo = trace_empty_stats();
  stats.wo_input_scale = trace_empty_stats();
  stats.wo_input_int8_code = trace_empty_stats();
  stats.wo_accumulator = trace_empty_stats();
  stats.wo_output = trace_empty_stats();
  stats.attention_residual_operand_a = trace_empty_stats();
  stats.attention_residual_operand_b = trace_empty_stats();
  stats.attention_residual_output = trace_empty_stats();
  stats.ffn_w1_accumulator = trace_empty_stats();
  stats.ffn_w1_output = trace_empty_stats();
  stats.ffn_w3_accumulator = trace_empty_stats();
  stats.ffn_w3_output = trace_empty_stats();
  stats.ffn_silu_input = trace_empty_stats();
  stats.ffn_silu_sigmoid = trace_empty_stats();
  stats.ffn_silu_output = trace_empty_stats();
  stats.ffn_silu_times_w3_product = trace_empty_stats();
  stats.ffn_w2_input = trace_empty_stats();
  stats.ffn_w2_accumulator = trace_empty_stats();
  stats.ffn_w2_output = trace_empty_stats();
  stats.ffn_residual_operand_a = trace_empty_stats();
  stats.ffn_residual_operand_b = trace_empty_stats();
  stats.ffn_residual_output = trace_empty_stats();
  return stats;
}

static FinalPathStats final_path_empty_stats(void) {
  FinalPathStats stats;
  stats.final_rmsnorm_input = trace_empty_stats();
  stats.final_rmsnorm_square = trace_empty_stats();
  stats.final_rmsnorm_sum_squares = trace_empty_stats();
  stats.final_rmsnorm_mean_square = trace_empty_stats();
  stats.final_rmsnorm_inv_rms = trace_empty_stats();
  stats.final_rmsnorm_weight = trace_empty_stats();
  stats.final_rmsnorm_normalized = trace_empty_stats();
  stats.final_rmsnorm_output = trace_empty_stats();
  stats.classifier_input_scale = trace_empty_stats();
  stats.classifier_input_int8_code = trace_empty_stats();
  stats.classifier_weight_scale = trace_empty_stats();
  stats.classifier_scale_product = trace_empty_stats();
  stats.classifier_group_value = trace_empty_stats();
  stats.classifier_accumulator = trace_empty_stats();
  stats.classifier_output = trace_empty_stats();
  stats.logits = trace_empty_stats();
  stats.topk_logits = trace_empty_stats();
  stats.top1_token = trace_empty_stats();
  stats.logit_gap = trace_empty_stats();
  return stats;
}

static SoftmaxProfileStats softmax_profile_empty_stats(void) {
  SoftmaxProfileStats stats;
  stats.score_row = trace_empty_stats();
  stats.row_max = trace_empty_stats();
  stats.shifted_score = trace_empty_stats();
  stats.exp_input = trace_empty_stats();
  stats.exp_output = trace_empty_stats();
  stats.sum_exp = trace_empty_stats();
  stats.reciprocal_sum = trace_empty_stats();
  stats.probability_output = trace_empty_stats();
  return stats;
}

static void qkv_profile_write_record(int step, int token, int layer,
                                     TraceStats xb_stats,
                                     TraceStats xq_scale_stats,
                                     TraceStats xq_q_stats,
                                     int xq_sat_count,
                                     int xq_preclamp_overflow_count,
                                     TraceStats dynamic_xq_scale_stats,
                                     TraceStats dynamic_xq_q_stats,
                                     int dynamic_xq_sat_count,
                                     TraceStats static_dequant_error_abs,
                                     TraceStats dynamic_dequant_error_abs,
                                     TraceStats static_vs_dynamic_dequant_abs,
                                     QKVMatmulStats q_stats,
                                     QKVMatmulStats k_stats,
                                     QKVMatmulStats v_stats,
                                     TraceStats q_after_rope,
                                     TraceStats k_after_rope,
                                     TraceStats ffn_xb_stats,
                                     TraceStats ffn_xq_scale_stats,
                                     TraceStats ffn_xq_q_stats,
                                     int ffn_xq_sat_count,
                                     int ffn_xq_preclamp_overflow_count,
                                     TraceStats ffn_dynamic_xq_scale_stats,
                                     TraceStats ffn_dynamic_xq_q_stats,
                                     int ffn_dynamic_xq_sat_count,
                                     TraceStats ffn_static_dequant_error_abs,
                                     TraceStats ffn_dynamic_dequant_error_abs,
                                     TraceStats ffn_static_vs_dynamic_dequant_abs,
                                     FullPathStats full_path_stats) {
  if (!QKV_PROFILE.enabled || QKV_PROFILE.file == NULL) {
    return;
  }
  FILE *file = QKV_PROFILE.file;
  fprintf(file,
          "{\"prompt_id\":\"%s\",\"step\":%d,\"pos\":%d,\"token\":%d,"
          "\"layer\":%d,\"xq_saturation_abs127\":%d,"
          "\"xq_preclamp_overflow_count\":%d,",
          QKV_PROFILE.prompt_id, step, step, token, layer, xq_sat_count,
          xq_preclamp_overflow_count);
  if (QKV_STATIC_INPUT.enabled) {
    fprintf(file, "\"dynamic_xq_saturation_abs127\":%d,",
            dynamic_xq_sat_count);
  }
  fprintf(file,
          "\"ffn_xq_saturation_abs127\":%d,"
          "\"ffn_xq_preclamp_overflow_count\":%d,",
          ffn_xq_sat_count, ffn_xq_preclamp_overflow_count);
  if (FFN_STATIC_INPUT.enabled) {
    fprintf(file, "\"ffn_dynamic_xq_saturation_abs127\":%d,",
            ffn_dynamic_xq_sat_count);
  }
  fprintf(file, "\"stats\":{");
  int need_comma = 0;
  trace_print_stats(file, "token_embedding_output",
                    full_path_stats.token_embedding_output, &need_comma);
  trace_print_stats(file, "initial_hidden_state",
                    full_path_stats.initial_hidden_state, &need_comma);
  trace_print_stats(file, "hidden_before_attention_rmsnorm",
                    full_path_stats.hidden_before_attention_rmsnorm,
                    &need_comma);
  trace_print_stats(file, "hidden_after_attention_residual",
                    full_path_stats.hidden_after_attention_residual,
                    &need_comma);
  trace_print_stats(file, "hidden_before_ffn_rmsnorm",
                    full_path_stats.hidden_before_ffn_rmsnorm, &need_comma);
  trace_print_stats(file, "hidden_after_ffn_residual",
                    full_path_stats.hidden_after_ffn_residual, &need_comma);
  trace_print_stats(file, "xb_rmsnorm_output", xb_stats, &need_comma);
  trace_print_stats(file, "xq_scale", xq_scale_stats, &need_comma);
  trace_print_stats(file, "xq_q_int8", xq_q_stats, &need_comma);
  if (QKV_STATIC_INPUT.enabled) {
    trace_print_stats(file, "dynamic_xq_scale_reference",
                      dynamic_xq_scale_stats, &need_comma);
    trace_print_stats(file, "dynamic_xq_q_int8_reference",
                      dynamic_xq_q_stats, &need_comma);
    trace_print_stats(file, "static_xq_dequant_error_abs",
                      static_dequant_error_abs, &need_comma);
    trace_print_stats(file, "dynamic_xq_dequant_error_abs",
                      dynamic_dequant_error_abs, &need_comma);
    trace_print_stats(file, "static_vs_dynamic_dequant_abs",
                      static_vs_dynamic_dequant_abs, &need_comma);
  }
  trace_print_stats(file, "q_w_scale", q_stats.w_scale, &need_comma);
  trace_print_stats(file, "k_w_scale", k_stats.w_scale, &need_comma);
  trace_print_stats(file, "v_w_scale", v_stats.w_scale, &need_comma);
  trace_print_stats(file, "q_scale_product", q_stats.scale_product,
                    &need_comma);
  trace_print_stats(file, "k_scale_product", k_stats.scale_product,
                    &need_comma);
  trace_print_stats(file, "v_scale_product", v_stats.scale_product,
                    &need_comma);
  trace_print_stats(file, "q_acc_int32_group", q_stats.acc, &need_comma);
  trace_print_stats(file, "k_acc_int32_group", k_stats.acc, &need_comma);
  trace_print_stats(file, "v_acc_int32_group", v_stats.acc, &need_comma);
  trace_print_stats(file, "q_group_value_float", q_stats.group_value,
                    &need_comma);
  trace_print_stats(file, "k_group_value_float", k_stats.group_value,
                    &need_comma);
  trace_print_stats(file, "v_group_value_float", v_stats.group_value,
                    &need_comma);
  trace_print_stats(file, "q_output_pre_rope", q_stats.output, &need_comma);
  trace_print_stats(file, "k_output_pre_rope", k_stats.output, &need_comma);
  trace_print_stats(file, "v_output", v_stats.output, &need_comma);
  if (QKV_FIXED_BRIDGE.enabled) {
    trace_print_stats(file, "q_output_pre_rope_float_reference",
                      q_stats.float_output_reference, &need_comma);
    trace_print_stats(file, "k_output_pre_rope_float_reference",
                      k_stats.float_output_reference, &need_comma);
    trace_print_stats(file, "v_output_float_reference",
                      v_stats.float_output_reference, &need_comma);
    trace_print_stats(file, "q_group_value_fixed16_error_abs",
                      q_stats.group_value_fixed_error_abs, &need_comma);
    trace_print_stats(file, "k_group_value_fixed16_error_abs",
                      k_stats.group_value_fixed_error_abs, &need_comma);
    trace_print_stats(file, "v_group_value_fixed16_error_abs",
                      v_stats.group_value_fixed_error_abs, &need_comma);
    trace_print_stats(file, "q_output_from_group_fixed16_error_abs",
                      q_stats.output_from_group_fixed_error_abs, &need_comma);
    trace_print_stats(file, "k_output_from_group_fixed16_error_abs",
                      k_stats.output_from_group_fixed_error_abs, &need_comma);
    trace_print_stats(file, "v_output_from_group_fixed16_error_abs",
                      v_stats.output_from_group_fixed_error_abs, &need_comma);
    trace_print_stats(file, "q_output_fixed16_error_abs",
                      q_stats.output_fixed_error_abs, &need_comma);
    trace_print_stats(file, "k_output_fixed16_error_abs",
                      k_stats.output_fixed_error_abs, &need_comma);
    trace_print_stats(file, "v_output_fixed16_error_abs",
                      v_stats.output_fixed_error_abs, &need_comma);
  }
  trace_print_stats(file, "q_after_rope", q_after_rope, &need_comma);
  trace_print_stats(file, "k_after_rope", k_after_rope, &need_comma);
  trace_print_stats(file, "ffn_xb_rmsnorm_output", ffn_xb_stats, &need_comma);
  trace_print_stats(file, "ffn_xq_scale", ffn_xq_scale_stats, &need_comma);
  trace_print_stats(file, "ffn_xq_q_int8", ffn_xq_q_stats, &need_comma);
  if (FFN_STATIC_INPUT.enabled) {
    trace_print_stats(file, "ffn_dynamic_xq_scale_reference",
                      ffn_dynamic_xq_scale_stats, &need_comma);
    trace_print_stats(file, "ffn_dynamic_xq_q_int8_reference",
                      ffn_dynamic_xq_q_stats, &need_comma);
    trace_print_stats(file, "ffn_static_xq_dequant_error_abs",
                      ffn_static_dequant_error_abs, &need_comma);
    trace_print_stats(file, "ffn_dynamic_xq_dequant_error_abs",
                      ffn_dynamic_dequant_error_abs, &need_comma);
    trace_print_stats(file, "ffn_static_vs_dynamic_dequant_abs",
                      ffn_static_vs_dynamic_dequant_abs, &need_comma);
  }
  trace_print_stats(file, "rope_cos_factor", full_path_stats.rope_cos_factor,
                    &need_comma);
  trace_print_stats(file, "rope_sin_factor", full_path_stats.rope_sin_factor,
                    &need_comma);
  trace_print_stats(file, "q_even_times_cos", full_path_stats.q_even_times_cos,
                    &need_comma);
  trace_print_stats(file, "q_odd_times_sin", full_path_stats.q_odd_times_sin,
                    &need_comma);
  trace_print_stats(file, "q_even_times_sin", full_path_stats.q_even_times_sin,
                    &need_comma);
  trace_print_stats(file, "q_odd_times_cos", full_path_stats.q_odd_times_cos,
                    &need_comma);
  trace_print_stats(file, "k_even_times_cos", full_path_stats.k_even_times_cos,
                    &need_comma);
  trace_print_stats(file, "k_odd_times_sin", full_path_stats.k_odd_times_sin,
                    &need_comma);
  trace_print_stats(file, "k_even_times_sin", full_path_stats.k_even_times_sin,
                    &need_comma);
  trace_print_stats(file, "k_odd_times_cos", full_path_stats.k_odd_times_cos,
                    &need_comma);
  trace_print_stats(file, "attention_q_element",
                    full_path_stats.attention_q_element, &need_comma);
  trace_print_stats(file, "attention_k_element",
                    full_path_stats.attention_k_element, &need_comma);
  trace_print_stats(file, "attention_qk_product",
                    full_path_stats.attention_qk_product, &need_comma);
  trace_print_stats(file, "attention_dot_accumulator",
                    full_path_stats.attention_dot_accumulator, &need_comma);
  trace_print_stats(file, "attention_scale_factor",
                    full_path_stats.attention_scale_factor, &need_comma);
  trace_print_stats(file, "attention_score_output",
                    full_path_stats.attention_score_output, &need_comma);
  trace_print_stats(file, "softmax_score_row",
                    full_path_stats.softmax_score_row, &need_comma);
  trace_print_stats(file, "softmax_row_max", full_path_stats.softmax_row_max,
                    &need_comma);
  trace_print_stats(file, "softmax_shifted_score",
                    full_path_stats.softmax_shifted_score, &need_comma);
  trace_print_stats(file, "softmax_exp_input",
                    full_path_stats.softmax_exp_input, &need_comma);
  trace_print_stats(file, "softmax_exp_output",
                    full_path_stats.softmax_exp_output, &need_comma);
  trace_print_stats(file, "softmax_sum_exp", full_path_stats.softmax_sum_exp,
                    &need_comma);
  trace_print_stats(file, "softmax_reciprocal_sum",
                    full_path_stats.softmax_reciprocal_sum, &need_comma);
  trace_print_stats(file, "softmax_probability_output",
                    full_path_stats.softmax_probability_output, &need_comma);
  trace_print_stats(file, "weighted_attention_probability",
                    full_path_stats.weighted_attention_probability,
                    &need_comma);
  trace_print_stats(file, "weighted_v_cache_value",
                    full_path_stats.weighted_v_cache_value, &need_comma);
  trace_print_stats(file, "weighted_probability_times_v",
                    full_path_stats.weighted_probability_times_v,
                    &need_comma);
  trace_print_stats(file, "weighted_sum_accumulator",
                    full_path_stats.weighted_sum_accumulator, &need_comma);
  trace_print_stats(file, "weighted_sum_output",
                    full_path_stats.weighted_sum_output, &need_comma);
  trace_print_stats(file, "attention_output_before_wo",
                    full_path_stats.attention_output_before_wo, &need_comma);
  trace_print_stats(file, "wo_input_scale", full_path_stats.wo_input_scale,
                    &need_comma);
  trace_print_stats(file, "wo_input_int8_code",
                    full_path_stats.wo_input_int8_code, &need_comma);
  trace_print_stats(file, "wo_accumulator", full_path_stats.wo_accumulator,
                    &need_comma);
  trace_print_stats(file, "wo_output", full_path_stats.wo_output, &need_comma);
  trace_print_stats(file, "attention_residual_operand_a",
                    full_path_stats.attention_residual_operand_a,
                    &need_comma);
  trace_print_stats(file, "attention_residual_operand_b",
                    full_path_stats.attention_residual_operand_b,
                    &need_comma);
  trace_print_stats(file, "attention_residual_output",
                    full_path_stats.attention_residual_output, &need_comma);
  trace_print_stats(file, "ffn_w1_accumulator",
                    full_path_stats.ffn_w1_accumulator, &need_comma);
  trace_print_stats(file, "ffn_w1_output", full_path_stats.ffn_w1_output,
                    &need_comma);
  trace_print_stats(file, "ffn_w3_accumulator",
                    full_path_stats.ffn_w3_accumulator, &need_comma);
  trace_print_stats(file, "ffn_w3_output", full_path_stats.ffn_w3_output,
                    &need_comma);
  trace_print_stats(file, "ffn_silu_input", full_path_stats.ffn_silu_input,
                    &need_comma);
  trace_print_stats(file, "ffn_silu_sigmoid",
                    full_path_stats.ffn_silu_sigmoid, &need_comma);
  trace_print_stats(file, "ffn_silu_output", full_path_stats.ffn_silu_output,
                    &need_comma);
  trace_print_stats(file, "ffn_silu_times_w3_product",
                    full_path_stats.ffn_silu_times_w3_product, &need_comma);
  trace_print_stats(file, "ffn_w2_input", full_path_stats.ffn_w2_input,
                    &need_comma);
  trace_print_stats(file, "ffn_w2_accumulator",
                    full_path_stats.ffn_w2_accumulator, &need_comma);
  trace_print_stats(file, "ffn_w2_output", full_path_stats.ffn_w2_output,
                    &need_comma);
  trace_print_stats(file, "ffn_residual_operand_a",
                    full_path_stats.ffn_residual_operand_a, &need_comma);
  trace_print_stats(file, "ffn_residual_operand_b",
                    full_path_stats.ffn_residual_operand_b, &need_comma);
  trace_print_stats(file, "ffn_residual_output",
                    full_path_stats.ffn_residual_output, &need_comma);
  fprintf(file, "}}\n");
}

static void qkv_profile_write_final_record(int step, int token,
                                           FinalPathStats stats,
                                           int classifier_sat_count) {
  if (!QKV_PROFILE.enabled || QKV_PROFILE.file == NULL) {
    return;
  }
  FILE *file = QKV_PROFILE.file;
  fprintf(file,
          "{\"prompt_id\":\"%s\",\"step\":%d,\"pos\":%d,\"token\":%d,"
          "\"layer\":-1,\"record_type\":\"final_classifier\","
          "\"classifier_xq_saturation_abs127\":%d,\"stats\":{",
          QKV_PROFILE.prompt_id, step, step, token, classifier_sat_count);
  int need_comma = 0;
  trace_print_stats(file, "final_rmsnorm_input", stats.final_rmsnorm_input,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_square", stats.final_rmsnorm_square,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_sum_squares",
                    stats.final_rmsnorm_sum_squares, &need_comma);
  trace_print_stats(file, "final_rmsnorm_mean_square",
                    stats.final_rmsnorm_mean_square, &need_comma);
  trace_print_stats(file, "final_rmsnorm_inv_rms", stats.final_rmsnorm_inv_rms,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_weight", stats.final_rmsnorm_weight,
                    &need_comma);
  trace_print_stats(file, "final_rmsnorm_normalized",
                    stats.final_rmsnorm_normalized, &need_comma);
  trace_print_stats(file, "final_rmsnorm_output", stats.final_rmsnorm_output,
                    &need_comma);
  trace_print_stats(file, "classifier_input_scale", stats.classifier_input_scale,
                    &need_comma);
  trace_print_stats(file, "classifier_input_int8_code",
                    stats.classifier_input_int8_code, &need_comma);
  trace_print_stats(file, "classifier_weight_scale",
                    stats.classifier_weight_scale, &need_comma);
  trace_print_stats(file, "classifier_scale_product",
                    stats.classifier_scale_product, &need_comma);
  trace_print_stats(file, "classifier_group_value",
                    stats.classifier_group_value, &need_comma);
  trace_print_stats(file, "classifier_accumulator",
                    stats.classifier_accumulator, &need_comma);
  trace_print_stats(file, "classifier_output", stats.classifier_output,
                    &need_comma);
  trace_print_stats(file, "logits", stats.logits, &need_comma);
  trace_print_stats(file, "topk_logits", stats.topk_logits, &need_comma);
  trace_print_stats(file, "top1_token", stats.top1_token, &need_comma);
  trace_print_stats(file, "logit_gap", stats.logit_gap, &need_comma);
  fprintf(file, "}}\n");
}

static void trace_write_record(float *logits, int vocab_size) {
  if (!TRACE.enabled || TRACE.file == NULL)
    return;
  TRACE.logits = trace_stats_from_vector(logits, vocab_size);
  TRACE.logits_topk = trace_topk_from_logits(logits, vocab_size, TRACE.topk);

  FILE *file = TRACE.file;
  fprintf(file,
          "{\"step\":%d,\"pos\":%d,\"token\":%d,\"layer\":%d,"
          "\"has_layer\":%d,",
          TRACE.step, TRACE.step, TRACE.token, TRACE.layer, TRACE.has_layer);

  fprintf(file, "\"logits_topk\":[");
  for (int i = 0; i < TRACE.logits_topk.k; i++) {
    if (i)
      fprintf(file, ",");
    fprintf(file, "{\"id\":%d,\"value\":%.9g}", TRACE.logits_topk.ids[i],
            TRACE.logits_topk.values[i]);
  }
  fprintf(file, "],");

  fprintf(file,
          "\"attention\":{\"entropy\":%.9g,\"max_prob\":%.9g,\"peak_t\":%d},",
          TRACE.att_entropy, TRACE.att_max_prob, TRACE.att_peak_t);

  fprintf(file, "\"stats\":{");
  int need_comma = 0;
  trace_print_stats(file, "q", TRACE.q, &need_comma);
  trace_print_stats(file, "k", TRACE.k, &need_comma);
  trace_print_stats(file, "v", TRACE.v, &need_comma);
  trace_print_stats(file, "xb_attention_rmsnorm", TRACE.xb_attention_rmsnorm,
                    &need_comma);
  trace_print_stats(file, "att_scores", TRACE.att_scores, &need_comma);
  trace_print_stats(file, "att_weights", TRACE.att_weights, &need_comma);
  trace_print_stats(file, "weighted_sum", TRACE.weighted_sum, &need_comma);
  trace_print_stats(file, "xb2_attention_projected",
                    TRACE.xb2_attention_projected, &need_comma);
  trace_print_stats(file, "x_after_attention_residual",
                    TRACE.x_after_attention_residual, &need_comma);
  trace_print_stats(file, "xb_ffn_projected", TRACE.xb_ffn_projected,
                    &need_comma);
  trace_print_stats(file, "x_after_layer", TRACE.x_after_layer, &need_comma);
  trace_print_stats(file, "x_after_final_rmsnorm",
                    TRACE.x_after_final_rmsnorm, &need_comma);
  trace_print_stats(file, "logits", TRACE.logits, &need_comma);
  fprintf(file, "}}\n");
  fflush(file);
}

// ----------------------------------------------------------------------------
// Transformer model

typedef struct {
  int dim;        // transformer dimension
  int hidden_dim; // for ffn layers
  int n_layers;   // number of layers
  int n_heads;    // number of query heads
  int n_kv_heads; // number of key/value heads (can be < query heads because of
                  // multiquery)
  int vocab_size; // vocabulary size, usually 256 (byte-level)
  int seq_len;    // max sequence length
} Config;

typedef struct {
  int8_t *q; // quantized values
  float *s;  // scaling factors
} QuantizedTensor;

typedef struct {
  // token embedding table
  QuantizedTensor *q_tokens;    // (vocab_size, dim)
  float *token_embedding_table; // same, but dequantized

  // weights for rmsnorms
  float *rms_att_weight; // (layer, dim) rmsnorm weights
  float *rms_ffn_weight; // (layer, dim)
  // weights for matmuls. note dim == n_heads * head_size
  QuantizedTensor *wq; // (layer, dim, n_heads * head_size)
  QuantizedTensor *wk; // (layer, dim, n_kv_heads * head_size)
  QuantizedTensor *wv; // (layer, dim, n_kv_heads * head_size)
  QuantizedTensor *wo; // (layer, n_heads * head_size, dim)
  // weights for ffn
  QuantizedTensor *w1; // (layer, hidden_dim, dim)
  QuantizedTensor *w2; // (layer, dim, hidden_dim)
  QuantizedTensor *w3; // (layer, hidden_dim, dim)
  // final rmsnorm
  float *rms_final_weight; // (dim,)
  // (optional) classifier weights for the logits, on the last layer
  QuantizedTensor *wcls;
} TransformerWeights;

typedef struct {
  // current wave of activations
  float *x;           // activation at current time stamp (dim,)
  float *xb;          // same, but inside a residual branch (dim,)
  float *xb2;         // an additional buffer just for convenience (dim,)
  float *hb;          // buffer for hidden dimension in the ffn (hidden_dim,)
  float *hb2;         // buffer for hidden dimension in the ffn (hidden_dim,)
  QuantizedTensor xq; // quantized x (dim,)
  QuantizedTensor hq; // quantized hb (hidden_dim,)
  float *q;           // query (dim,)
  float *k;           // key (dim,)
  float *v;           // value (dim,)
  float *att;         // buffer for scores/attention values (n_heads, seq_len)
  float *logits;      // output logits
  // kv cache
  float *key_cache;   // (layer, seq_len, dim)
  float *value_cache; // (layer, seq_len, dim)
} RunState;

typedef struct {
  Config config; // the hyperparameters of the architecture (the blueprint)
  TransformerWeights weights; // the weights of the model
  RunState state; // buffers for the "wave" of activations in the forward pass
  // some more state needed to properly clean up the memory mapping (sigh)
  int fd;            // file descriptor for memory mapping
  float *data;       // memory mapped data pointer
  ssize_t file_size; // size of the checkpoint file in bytes
} Transformer;

void malloc_run_state(RunState *s, Config *p) {
  // we calloc instead of malloc to keep valgrind happy
  int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
  s->x = calloc(p->dim, sizeof(float));
  s->xb = calloc(p->dim, sizeof(float));
  s->xb2 = calloc(p->dim, sizeof(float));
  s->hb = calloc(p->hidden_dim, sizeof(float));
  s->hb2 = calloc(p->hidden_dim, sizeof(float));
  s->xq = (QuantizedTensor){.q = calloc(p->dim, sizeof(int8_t)),
                            .s = calloc(p->dim, sizeof(float))};
  s->hq = (QuantizedTensor){.q = calloc(p->hidden_dim, sizeof(int8_t)),
                            .s = calloc(p->hidden_dim, sizeof(float))};
  s->q = calloc(p->dim, sizeof(float));
  s->k = calloc(kv_dim, sizeof(float));
  s->v = calloc(kv_dim, sizeof(float));
  s->att = calloc(p->n_heads * p->seq_len, sizeof(float));
  s->logits = calloc(p->vocab_size, sizeof(float));
  s->key_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
  s->value_cache = calloc(p->n_layers * p->seq_len * kv_dim, sizeof(float));
  // ensure all mallocs went fine
  if (!s->x || !s->xb || !s->xb2 || !s->hb || !s->hb2 || !s->q || !s->k ||
      !s->v || !s->att || !s->logits || !s->key_cache || !s->value_cache) {
    fprintf(stderr, "malloc failed!\n");
    exit(EXIT_FAILURE);
  }
}

void free_run_state(RunState *s) {
  free(s->x);
  free(s->xb);
  free(s->xb2);
  free(s->hb);
  free(s->hb2);
  free(s->xq.q);
  free(s->xq.s);
  free(s->hq.q);
  free(s->hq.s);
  free(s->q);
  free(s->k);
  free(s->v);
  free(s->att);
  free(s->logits);
  free(s->key_cache);
  free(s->value_cache);
}

// ----------------------------------------------------------------------------
// Quantization functions

void dequantize(QuantizedTensor *qx, float *x, int n) {
  for (int i = 0; i < n; i++) {
    x[i] = qx->q[i] * qx->s[i / GS];
  }
}

void quantize(QuantizedTensor *qx, float *x, int n) {
  int num_groups = n / GS;
  float Q_MAX = 127.0f;

  for (int group = 0; group < num_groups; group++) {

    // find the max absolute value in the current group
    float wmax = 0.0;
    for (int i = 0; i < GS; i++) {
      float val = fabs(x[group * GS + i]);
      if (val > wmax) {
        wmax = val;
      }
    }

    // calculate and write the scaling factor
    float scale = wmax / Q_MAX;
    qx->s[group] = scale;

    // calculate and write the quantized values
    for (int i = 0; i < GS; i++) {
      float quant_value = x[group * GS + i] / scale; // scale
      int8_t quantized = (int8_t)round(quant_value); // round and clamp
      qx->q[group * GS + i] = quantized;
    }
  }
}

#include "fixed_input_encoder.h"

static int quantize_with_static_scale(QuantizedTensor *qx, float *x, int n,
                                      float scale) {
  int num_groups = n / GS;
  int sat_count = 0;

  for (int group = 0; group < num_groups; group++) {
    qx->s[group] = scale;
    for (int i = 0; i < GS; i++) {
      float quant_value = x[group * GS + i] / scale;
      int quantized = (int)roundf(quant_value);
      if (quantized > 127) {
        quantized = 127;
      } else if (quantized < -127) {
        quantized = -127;
      }
      if (quantized == 127 || quantized == -127) {
        sat_count++;
      }
      qx->q[group * GS + i] = (int8_t)quantized;
    }
  }
  return sat_count;
}

static int count_static_preclamp_overflow(float *x, int n, float scale) {
  int overflow_count = 0;
  for (int i = 0; i < n; i++) {
    int requested_code = (int)roundf(x[i] / scale);
    if (requested_code > 127 || requested_code < -127) {
      overflow_count++;
    }
  }
  return overflow_count;
}

static int qkv_quantize_static_input(QuantizedTensor *qx, float *x, int n,
                                     int layer) {
  if (encoder_enabled) return encoder_quantize(qx->q, qx->s, x, n, QKV_STATIC_INPUT.scale[layer], layer, 0);
  return quantize_with_static_scale(qx, x, n, QKV_STATIC_INPUT.scale[layer]);
}

static int ffn_quantize_static_input(QuantizedTensor *qx, float *x, int n,
                                     int layer) {
  if (encoder_enabled) return encoder_quantize(qx->q, qx->s, x, n, FFN_STATIC_INPUT.scale[layer], layer, 1);
  return quantize_with_static_scale(qx, x, n, FFN_STATIC_INPUT.scale[layer]);
}

static int wo_quantize_static_input(QuantizedTensor *qx, float *x, int n,
                                    int layer) {
  return quantize_with_static_scale(qx, x, n, WO_STATIC_INPUT.scale[layer]);
}

static TraceStats qkv_dequant_error_stats(QuantizedTensor *qx, float *x,
                                          int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    float reconstructed = ((float)qx->q[i]) * qx->s[i / GS];
    trace_stats_add(&st, fabsf(reconstructed - x[i]));
  }
  return st;
}

static TraceStats qkv_dequant_diff_stats(int8_t *ref_q, float *ref_s,
                                         QuantizedTensor *candidate, int n) {
  TraceStats st = trace_empty_stats();
  for (int i = 0; i < n; i++) {
    float ref = ((float)ref_q[i]) * ref_s[i / GS];
    float cand = ((float)candidate->q[i]) * candidate->s[i / GS];
    trace_stats_add(&st, fabsf(cand - ref));
  }
  return st;
}

/* initialize `n` x quantized tensor (with `size_each` elements), starting from
 * memory pointed at *ptr */
QuantizedTensor *init_quantized_tensors(void **ptr, int n, int size_each) {
  void *p = *ptr;
  QuantizedTensor *res = malloc(n * sizeof(QuantizedTensor));
  for (int i = 0; i < n; i++) {
    /* map quantized int8 values*/
    res[i].q = (int8_t *)p;
    p = (int8_t *)p + size_each;
    /* map scale factors */
    res[i].s = (float *)p;
    p = (float *)p + size_each / GS;
  }
  *ptr = p; // advance ptr to current position
  return res;
}

#include "embedding16.h"
void memory_map_weights(TransformerWeights *w, Config *p, void *ptr,
                        uint8_t shared_classifier) {
  int head_size = p->dim / p->n_heads;
  // first are the parameters that are kept in fp32 (the rmsnorm (1D) weights)
  float *fptr = (float *)ptr; // cast our pointer to float*
  w->rms_att_weight = fptr;
  fptr += p->n_layers * p->dim;
  w->rms_ffn_weight = fptr;
  fptr += p->n_layers * p->dim;
  w->rms_final_weight = fptr;
  fptr += p->dim;

  // now read all the quantized weights
  ptr = (void *)fptr; // now cast the pointer back to void*
  w->q_tokens = init_quantized_tensors(&ptr, 1, p->vocab_size * p->dim);
  // dequantize token embedding table
  w->token_embedding_table=NULL;emb_load(p->vocab_size,p->dim);

  w->wq = init_quantized_tensors(&ptr, p->n_layers,
                                 p->dim * (p->n_heads * head_size));
  w->wk = init_quantized_tensors(&ptr, p->n_layers,
                                 p->dim * (p->n_kv_heads * head_size));
  w->wv = init_quantized_tensors(&ptr, p->n_layers,
                                 p->dim * (p->n_kv_heads * head_size));
  w->wo = init_quantized_tensors(&ptr, p->n_layers,
                                 (p->n_heads * head_size) * p->dim);

  w->w1 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);
  w->w2 = init_quantized_tensors(&ptr, p->n_layers, p->hidden_dim * p->dim);
  w->w3 = init_quantized_tensors(&ptr, p->n_layers, p->dim * p->hidden_dim);

  w->wcls = shared_classifier
                ? w->q_tokens
                : init_quantized_tensors(&ptr, 1, p->dim * p->vocab_size);
}

void read_checkpoint(char *checkpoint, Config *config,
                     TransformerWeights *weights, int *fd, float **data,
                     ssize_t *file_size) {
  FILE *file = fopen(checkpoint, "rb");
  if (!file) {
    fprintf(stderr, "Couldn't open file %s\n", checkpoint);
    exit(EXIT_FAILURE);
  }
  // read in magic number (uint32), has to be 0x616b3432, i.e. "ak42" in ASCII
  uint32_t magic_number;
  if (fread(&magic_number, sizeof(uint32_t), 1, file) != 1) {
    exit(EXIT_FAILURE);
  }
  if (magic_number != 0x616b3432) {
    fprintf(stderr, "Bad magic number\n");
    exit(EXIT_FAILURE);
  }
  // read in the version number (uint32), has to be 2
  int version;
  if (fread(&version, sizeof(int), 1, file) != 1) {
    exit(EXIT_FAILURE);
  }
  if (version != 2) {
    fprintf(stderr, "Bad version %d, need version 2\n", version);
    exit(EXIT_FAILURE);
  }
  int header_size = 256; // the header size for version 2 in bytes
  // read in the Config
  if (fread(config, sizeof(Config), 1, file) != 1) {
    exit(EXIT_FAILURE);
  }
  // read in flags
  uint8_t shared_classifier; // a byte to indicate if the classifier is shared
  if (fread(&shared_classifier, sizeof(uint8_t), 1, file) != 1) {
    exit(EXIT_FAILURE);
  }
  int group_size; // the group size used in quantization
  if (fread(&group_size, sizeof(int), 1, file) != 1) {
    exit(EXIT_FAILURE);
  }
  GS = group_size; // set as global, as it will be used in many places
  // figure out the file size
  fseek(file, 0, SEEK_END); // move file pointer to end of file
  *file_size = ftell(file); // get the file size, in bytes
  fclose(file);
  // memory map the Transformer weights into the data pointer
  *fd = open(checkpoint, O_RDONLY); // open in read only mode
  if (*fd == -1) {
    fprintf(stderr, "open failed!\n");
    exit(EXIT_FAILURE);
  }
  *data = mmap(NULL, *file_size, PROT_READ, MAP_PRIVATE, *fd, 0);
  if (*data == MAP_FAILED) {
    fprintf(stderr, "mmap failed!\n");
    exit(EXIT_FAILURE);
  }
  void *weights_ptr =
      ((char *)*data) + header_size; // skip header bytes. char is 1 byte
  memory_map_weights(weights, config, weights_ptr, shared_classifier);
}

void build_transformer(Transformer *t, char *checkpoint_path) {
  // read in the Config and the Weights from the checkpoint
  read_checkpoint(checkpoint_path, &t->config, &t->weights, &t->fd, &t->data,
                  &t->file_size);
  // Experiment launcher default: cap the runtime KV-cache length so this
  // checkpoint can run on a normal laptop without allocating the full
  // checkpoint max_seq_len.
#ifndef RUNQ_MAX_SEQ_LEN
#define RUNQ_MAX_SEQ_LEN 4096
#endif
  if (RUNQ_MAX_SEQ_LEN > 0 && t->config.seq_len > RUNQ_MAX_SEQ_LEN) {
    fprintf(stderr, "runtime seq_len capped from %d to %d\n", t->config.seq_len,
            RUNQ_MAX_SEQ_LEN);
    t->config.seq_len = RUNQ_MAX_SEQ_LEN;
  }
  // allocate the RunState buffers
  malloc_run_state(&t->state, &t->config);
}

void free_transformer(Transformer *t) {
  // free QuantizedTensors
  free(t->weights.q_tokens);
  free(t->weights.token_embedding_table);
  free(t->weights.wq);
  free(t->weights.wk);
  free(t->weights.wv);
  free(t->weights.wo);
  free(t->weights.w1);
  free(t->weights.w2);
  free(t->weights.w3);
  if (t->weights.wcls != t->weights.q_tokens) {
    free(t->weights.wcls);
  }
  // close the memory mapping
  if (t->data != MAP_FAILED) {
    munmap(t->data, t->file_size);
  }
  if (t->fd != -1) {
    close(t->fd);
  }
  // free the RunState buffers
  free_run_state(&t->state);
}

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

#include "residual15.h"
#include "ffn_h17.h"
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
    float x_scaled = h17_active ? ldexpf((float)h17_read(x+j),-res15_f[layer]) : emb_active ? ldexpf((float)emb_rms[j],-15) : ldexpf(x[j], -scale_shift);
    int64_t input_code = h17_active ? h17_rms[j] : emb_active ? emb_rms[j] : fixedq_code_from_float(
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
    float x_scaled = h17_active ? ldexpf((float)h17_read(x+j),-res15_f[layer]) : emb_active ? ldexpf((float)emb_rms[j],-15) : ldexpf(x[j], -scale_shift);
    int64_t input_code = h17_active ? h17_rms[j] : emb_active ? emb_rms[j] : fixedq_code_from_float(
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

#include "rmsnorm_sequence_probe.h"
static void rprobe_float(float *o, float *x, float *weight, int size) {
  // calculate sum of squares
  float ss = 0.0f;
  for (int j = 0; j < size; j++) {
    volatile float rounded_square = x[j] * x[j];
    ss += rounded_square;
    rprobe_add(0,j,x[j],x[j],0,0,0);
    rprobe_add(1,j,x[j]*x[j],x[j]*x[j],0,0,0);
  }
  rprobe_add(2,-1,ss,ss,0,0,0);
  ss /= size;
  rprobe_add(3,-1,ss,ss,0,0,0);
  ss += 1e-5f;
  ss = 1.0f / sqrtf(ss);
  rprobe_add(4,-1,ss,ss,0,0,0);
  // normalize and scale
  for (int j = 0; j < size; j++) {
    o[j] = weight[j] * (ss * x[j]);
    rprobe_add(5,j,weight[j],weight[j],0,0,0);
    rprobe_add(6,j,ss*x[j],ss*x[j],0,0,0);
    rprobe_add(7,j,o[j],o[j],0,0,0);
  }
}

static void rprobe_rtl_path(float *o, float *x, float *weight, int size,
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
    float x_scaled = h17_active ? ldexpf((float)h17_read(x+j),-res15_f[layer]) : emb_active ? ldexpf((float)emb_rms[j],-15) : ldexpf(x[j], -scale_shift);
    int64_t input_code = h17_active ? h17_rms[j] : emb_active ? emb_rms[j] : fixedq_code_from_float(
        x_scaled, state->input_step[layer], state->input_min[layer],
        state->input_max[layer]);
    rprobe_add(0,j,x_scaled,fixedq_float_from_code(input_code,input_fractional_bits),state->input_step[layer],state->input_min[layer],state->input_max[layer]);
    unsigned __int128 square_raw =
        (unsigned __int128)((__int128)input_code * input_code);
    uint64_t square_code = rmsnorm_rtl_requantize_unsigned(
        square_raw, input_fractional_bits * 2, square_fractional_bits,
        square_max_code);
    rprobe_add(1,j,ldexpl((long double)square_raw,-2*input_fractional_bits),fixedq_float_from_code(square_code,square_fractional_bits),state->square_step[layer],state->square_min[layer],state->square_max[layer]);
    uint64_t aligned_square = rmsnorm_rtl_requantize_unsigned(
        square_code, square_fractional_bits, sum_fractional_bits,
        sum_max_code);
    unsigned __int128 next_sum =
        (unsigned __int128)sum_code + aligned_square;
    rprobe_check(2,ldexpl((long double)next_sum,-sum_fractional_bits),state->sum_squares_step[layer],state->sum_squares_min[layer],state->sum_squares_max[layer]);
    sum_code = next_sum > sum_max_code ? sum_max_code : (uint64_t)next_sum;
    if(j==size-1) rprobe_add(2,-1,ldexpl((long double)next_sum,-sum_fractional_bits),fixedq_float_from_code(sum_code,sum_fractional_bits),state->sum_squares_step[layer],state->sum_squares_min[layer],state->sum_squares_max[layer]);
  }

  unsigned __int128 mean_raw =
      (unsigned __int128)sum_code * RMSNORM_RTL.reciprocal_code;
  uint64_t mean_code = rmsnorm_rtl_requantize_unsigned(
      mean_raw,
      sum_fractional_bits + RMSNORM_RTL.reciprocal_fractional_bits,
      mean_fractional_bits, mean_max_code);
  rprobe_add(3,-1,ldexpl((long double)mean_raw,-sum_fractional_bits-RMSNORM_RTL.reciprocal_fractional_bits),fixedq_float_from_code(mean_code,mean_fractional_bits),state->mean_square_step[layer],state->mean_square_min[layer],state->mean_square_max[layer]);
  double epsilon_scaled = ldexp(1.0e-5, -2 * scale_shift);
  uint64_t epsilon_code =
      (uint64_t)llround(ldexp(epsilon_scaled, mean_fractional_bits));
  unsigned __int128 mean_plus_epsilon =
      (unsigned __int128)mean_code + epsilon_code;
  uint64_t rsqrt_input_code = mean_plus_epsilon > mean_max_code
                                  ? mean_max_code
                                  : (uint64_t)mean_plus_epsilon;
  rprobe_check(3,ldexpl((long double)mean_plus_epsilon,-mean_fractional_bits),state->mean_square_step[layer],state->mean_square_min[layer],state->mean_square_max[layer]);
  int64_t inv_code = rmsnorm_rtl_rsqrt(
      rsqrt_input_code, mean_fractional_bits, inv_fractional_bits,
      inv_max_code);
  int64_t inv_raw = rmsnorm_rtl_rsqrt(rsqrt_input_code,mean_fractional_bits,inv_fractional_bits,INT64_MAX);
  rprobe_add(4,-1,ldexpl((long double)inv_raw,-inv_fractional_bits),fixedq_float_from_code(inv_code,inv_fractional_bits),state->inv_step[layer],state->inv_min[layer],state->inv_max[layer]);

  for (int j = 0; j < size; j++) {
    if(emb_active && (input_fractional_bits!=15 || scale_shift!=0))abort();
    float x_scaled = h17_active ? ldexpf((float)h17_read(x+j),-res15_f[layer]) : emb_active ? ldexpf((float)emb_rms[j],-15) : ldexpf(x[j], -scale_shift);
    int64_t input_code = h17_active ? h17_rms[j] : emb_active ? emb_rms[j] : fixedq_code_from_float(
        x_scaled, state->input_step[layer], state->input_min[layer],
        state->input_max[layer]);
    __int128 norm_raw = (__int128)inv_code * input_code;
    int64_t norm_code = rmsnorm_rtl_requantize_signed(
        norm_raw, inv_fractional_bits + input_fractional_bits,
        norm_fractional_bits, norm_min_code, norm_max_code);
    rprobe_add(6,j,ldexpl((long double)norm_raw,-inv_fractional_bits-input_fractional_bits),fixedq_float_from_code(norm_code,norm_fractional_bits),state->norm_step[layer],state->norm_min[layer],state->norm_max[layer]);
    int64_t weight_code = fixedq_code_from_float(
        weight[j], state->weight_step[layer], state->weight_min[layer],
        state->weight_max[layer]);
    rprobe_add(5,j,weight[j],fixedq_float_from_code(weight_code,weight_fractional_bits),state->weight_step[layer],state->weight_min[layer],state->weight_max[layer]);
    __int128 output_raw = (__int128)weight_code * norm_code;
    int64_t output_code = rmsnorm_rtl_requantize_signed(
        output_raw, weight_fractional_bits + norm_fractional_bits,
        output_fractional_bits, output_min_code, output_max_code);
    o[j] = fixedq_float_from_code(output_code, output_fractional_bits);
    rprobe_add(7,j,ldexpl((long double)output_raw,-weight_fractional_bits-norm_fractional_bits),o[j],state->output_step[layer],state->output_min[layer],state->output_max[layer]);
  }
}

static void rprobe_fixed_path(float *o, float *x, float *weight, int size,
                      const char *block, int layer) {
  RmsnormComputeQuantState *state =
      rmsnorm_computeq_state_for_block(block, 0);
  if (state == NULL || !state->enabled || layer < 0 ||
      layer >= ACT_FAKEQ_MAX_LAYERS) {
    rprobe_float(o, x, weight, size);
    return;
  }
  if (RMSNORM_RTL.enabled) {
    rprobe_rtl_path(o, x, weight, size, state, layer);
    return;
  }

  float ss = 0.0f;
  int scale_shift = state->scale_shift[layer];
  for (int j = 0; j < size; j++) {
    float x_scaled = ldexpf(x[j], -scale_shift);
    float xq = rprobe_fixed(0,j,x_scaled, state->input_step[layer],
                            state->input_min[layer],
                            state->input_max[layer]);
    float square = rprobe_fixed(1,j,xq * xq, state->square_step[layer],
                                state->square_min[layer],
                                state->square_max[layer]);
    float sum_raw = ss + square;
    rprobe_check(2,sum_raw,state->sum_squares_step[layer],state->sum_squares_min[layer],state->sum_squares_max[layer]);
    ss = fixedq_value(sum_raw, state->sum_squares_step[layer],
                      state->sum_squares_min[layer],
                      state->sum_squares_max[layer]);
    if (j == size-1) rprobe_add(2,-1,sum_raw,ss,state->sum_squares_step[layer],state->sum_squares_min[layer],state->sum_squares_max[layer]);
  }
  float mean_square = rprobe_fixed(3,-1,ss / size, state->mean_square_step[layer],
                                   state->mean_square_min[layer],
                                   state->mean_square_max[layer]);
  float eps_scaled = ldexpf(1e-5f, -2 * scale_shift);
  ss = 1.0f / sqrtf(mean_square + eps_scaled);
  ss = rprobe_fixed(4,-1,ss, state->inv_step[layer], state->inv_min[layer],
                    state->inv_max[layer]);

  for (int j = 0; j < size; j++) {
    float x_scaled = ldexpf(x[j], -scale_shift);
    float xq = fixedq_value(x_scaled, state->input_step[layer],
                            state->input_min[layer],
                            state->input_max[layer]);
    float normalized = rprobe_fixed(6,j,
        ss * xq, state->norm_step[layer], state->norm_min[layer],
        state->norm_max[layer]);
    float weightq = rprobe_fixed(5,j,weight[j], state->weight_step[layer],
                                 state->weight_min[layer],
                                 state->weight_max[layer]);
    o[j] = rprobe_fixed(7,j,weightq * normalized, state->output_step[layer],
                        state->output_min[layer], state->output_max[layer]);
  }
}


static void rmsnorm_observed(float *o,float *x,float *weight,int size,const char *block,int layer) {
  rmsnorm_computeq(o,x,weight,size,block,layer);
  if (!getenv("RUNQ_RMS_SEQUENCE_OUTPUT")) return;
  if (size != 3072 || layer<0 || layer>=28) { fprintf(stderr,"Unexpected RMSNorm dimensions\n"); exit(2); }
  rprobe_layer=layer; rprobe_site=strncmp(block,"att",3)!=0; rprobe_size=size;
  memset(rprobe_samples,0,sizeof(rprobe_samples));
  float shadow[3072];
  rprobe_fixed_path(shadow,x,weight,size,block,layer);
  if (memcmp(shadow,o,size*sizeof(float))) { fprintf(stderr,"RMSNorm observer differs at layer %d site %d\n",layer,rprobe_site); exit(2); }
  rprobe_finish();
}

void softmax(float *x, int size) {
  // find max value (for numerical stability)
  float max_val = x[0];
  for (int i = 1; i < size; i++) {
    if (x[i] > max_val) {
      max_val = x[i];
    }
  }
  // exp and sum
  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    x[i] = expf(x[i] - max_val);
    sum += x[i];
  }
  // normalize
  for (int i = 0; i < size; i++) {
    x[i] /= sum;
  }
}

SoftmaxProfileStats softmax_attention_apply(float *x, int size, int layer,
                                             int collect_stats) {
  SoftmaxProfileStats stats = softmax_profile_empty_stats();
  if (collect_stats) {
    stats.score_row = trace_stats_from_vector(x, size);
  }
  float max_val = x[0];
  for (int i = 1; i < size; i++) {
    if (x[i] > max_val) {
      max_val = x[i];
    }
  }
  max_val = softmax_fixedq_apply(max_val, layer, SOFTMAX_ROW_MAX);
  if (collect_stats) {
    trace_stats_add(&stats.row_max, max_val);
  }

  float sum = 0.0f;
  for (int i = 0; i < size; i++) {
    float shifted = x[i] - max_val;
    shifted = softmax_fixedq_apply(shifted, layer, SOFTMAX_SHIFTED_SCORE);
    float exp_value = expf(shifted);
    exp_value = softmax_fixedq_apply(exp_value, layer, SOFTMAX_EXP_OUTPUT);
    if (collect_stats) {
      trace_stats_add(&stats.shifted_score, shifted);
      trace_stats_add(&stats.exp_input, shifted);
      trace_stats_add(&stats.exp_output, exp_value);
    }
    x[i] = exp_value;
    sum += exp_value;
  }
  sum = softmax_fixedq_apply(sum, layer, SOFTMAX_SUM_EXP);
  if (collect_stats) {
    trace_stats_add(&stats.sum_exp, sum);
  }

  float reciprocal_sum = 1.0f / sum;
  reciprocal_sum =
      softmax_fixedq_apply(reciprocal_sum, layer, SOFTMAX_RECIPROCAL_SUM);
  if (collect_stats) {
    trace_stats_add(&stats.reciprocal_sum, reciprocal_sum);
  }
  for (int i = 0; i < size; i++) {
    x[i] *= reciprocal_sum;
    x[i] = softmax_fixedq_apply(x[i], layer, SOFTMAX_PROBABILITY_OUTPUT);
    if (collect_stats) {
      trace_stats_add(&stats.probability_output, x[i]);
    }
  }
  return stats;
}

SoftmaxProfileStats softmax_profiled(float *x, int size) {
  return softmax_attention_apply(x, size, -1, 1);
}

#include "combined_scale.h"
#include "qk_fixed_output.h"
static int softmax_integer_enabled;
static int32_t softmax_score_codes[24][4096];
#include "attention_integer.h"
static uint32_t weighted_v_weight_codes[24][4096];
#include "softmax_integer.h"
static int32_t wo13_codes[3072];
#include "weighted_v_integer.h"
#include "wo_static_runtime.h"
#include "wo_direct24_probe.h"

#include "wo_fixed14_runtime.h"
#include "rope_integer.h"
#include "integer_group_sum.h"

void matmul(float *xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d) {
  // W (d,n) @ x (n,) -> xout (d,)
  // by far the most amount of time is spent inside this little function
  // inputs to this function are both quantized

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {

    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    // do the matmul in groups of GS
    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      val += ((float)ival) * w->s[(in + j) / GS] * x->s[j / GS];
      ival = 0;
    }

    xout[i] = val;
  }
}

QKVMatmulStats matmul_qkv_profiled(float *xout, QuantizedTensor *x,
                                   QuantizedTensor *w, int n, int d) {
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows) {
    fprintf(stderr, "malloc failed for QKV matmul profile rows\n");
    exit(EXIT_FAILURE);
  }

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    TraceStats acc_stats = trace_empty_stats();
    TraceStats scale_product_stats = trace_empty_stats();
    TraceStats group_value_stats = trace_empty_stats();
    TraceStats w_scale_stats = trace_empty_stats();
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      int32_t stored_ival = qkv_accumulator_store_apply(ival);
      float weight_scale = w->s[(in + j) / GS];
      float input_scale = x->s[j / GS];
      float scale_product = weight_scale * input_scale;
      float group_value = ((float)stored_ival) * scale_product;
      trace_stats_add(&acc_stats, (float)stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      val += group_value;
      ival = 0;
    }

    xout[i] = val;
    acc_rows[i] = acc_stats;
    scale_product_rows[i] = scale_product_stats;
    group_value_rows[i] = group_value_stats;
    w_scale_rows[i] = w_scale_stats;
  }

  QKVMatmulStats stats = qkv_matmul_empty_stats();
  stats.acc = trace_stats_combine(acc_rows, d);
  stats.scale_product = trace_stats_combine(scale_product_rows, d);
  stats.group_value = trace_stats_combine(group_value_rows, d);
  stats.output = trace_stats_from_vector(xout, d);
  stats.w_scale = trace_stats_combine(w_scale_rows, d);

  free(acc_rows);
  free(scale_product_rows);
  free(group_value_rows);
  free(w_scale_rows);
  return stats;
}

void matmul_qkv_accumulator_store(float *xout, QuantizedTensor *x,
                                  QuantizedTensor *w, int n, int d) {
  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      int32_t stored_ival = qkv_accumulator_store_apply(ival);
      val += ((float)stored_ival) * w->s[(in + j) / GS] * x->s[j / GS];
      ival = 0;
    }

    xout[i] = val;
  }
}

void matmul_qkv_fixed_bridge(float *xout, QuantizedTensor *x,
                             QuantizedTensor *w, int n, int d, int layer,
                             int projection) {
  QKVFixedFormat group_fmt =
      QKV_FIXED_BRIDGE.group_value[projection][layer];
  QKVFixedFormat output_fmt = QKV_FIXED_BRIDGE.output[projection][layer];

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    float fixed_group_sum = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      int32_t stored_ival = qkv_accumulator_store_apply(ival);
      float scale_product = w->s[(in + j) / GS] * x->s[j / GS];
      float group_value = ((float)stored_ival) * scale_product;
      fixed_group_sum += qkv_fixed_bridge_apply(group_value, group_fmt);
      ival = 0;
    }

    xout[i] = qkv_fixed_bridge_apply(fixed_group_sum, output_fmt);
  }
}

QKVMatmulStats matmul_qkv_fixed_bridge_profiled(float *xout,
                                                QuantizedTensor *x,
                                                QuantizedTensor *w, int n,
                                                int d, int layer,
                                                int projection) {
  QKVFixedFormat group_fmt =
      QKV_FIXED_BRIDGE.group_value[projection][layer];
  QKVFixedFormat output_fmt = QKV_FIXED_BRIDGE.output[projection][layer];
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *float_output_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *fixed_output_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_error_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *from_group_error_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *output_error_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows ||
      !float_output_rows || !fixed_output_rows || !group_error_rows ||
      !from_group_error_rows || !output_error_rows) {
    fprintf(stderr, "malloc failed for QKV fixed bridge profile rows\n");
    exit(EXIT_FAILURE);
  }

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    TraceStats acc_stats = trace_empty_stats();
    TraceStats scale_product_stats = trace_empty_stats();
    TraceStats group_value_stats = trace_empty_stats();
    TraceStats w_scale_stats = trace_empty_stats();
    TraceStats float_output_stats = trace_empty_stats();
    TraceStats fixed_output_stats = trace_empty_stats();
    TraceStats group_error_stats = trace_empty_stats();
    TraceStats from_group_error_stats = trace_empty_stats();
    TraceStats output_error_stats = trace_empty_stats();
    float val = 0.0f;
    float fixed_group_sum = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      int32_t stored_ival = qkv_accumulator_store_apply(ival);
      float weight_scale = w->s[(in + j) / GS];
      float input_scale = x->s[j / GS];
      float scale_product = weight_scale * input_scale;
      float group_value = ((float)stored_ival) * scale_product;
      float fixed_group_value = qkv_fixed_bridge_apply(group_value, group_fmt);
      trace_stats_add(&acc_stats, (float)stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      trace_stats_add(&group_error_stats, fabsf(fixed_group_value - group_value));
      val += group_value;
      fixed_group_sum += fixed_group_value;
      ival = 0;
    }

    float fixed_output = qkv_fixed_bridge_apply(fixed_group_sum, output_fmt);
    trace_stats_add(&float_output_stats, val);
    trace_stats_add(&fixed_output_stats, fixed_output);
    trace_stats_add(&from_group_error_stats, fabsf(fixed_group_sum - val));
    trace_stats_add(&output_error_stats, fabsf(fixed_output - val));
    xout[i] = fixed_output;

    acc_rows[i] = acc_stats;
    scale_product_rows[i] = scale_product_stats;
    group_value_rows[i] = group_value_stats;
    w_scale_rows[i] = w_scale_stats;
    float_output_rows[i] = float_output_stats;
    fixed_output_rows[i] = fixed_output_stats;
    group_error_rows[i] = group_error_stats;
    from_group_error_rows[i] = from_group_error_stats;
    output_error_rows[i] = output_error_stats;
  }

  QKVMatmulStats stats = qkv_matmul_empty_stats();
  stats.acc = trace_stats_combine(acc_rows, d);
  stats.scale_product = trace_stats_combine(scale_product_rows, d);
  stats.group_value = trace_stats_combine(group_value_rows, d);
  stats.w_scale = trace_stats_combine(w_scale_rows, d);
  stats.float_output_reference = trace_stats_combine(float_output_rows, d);
  stats.fixed_output = trace_stats_combine(fixed_output_rows, d);
  stats.output = stats.fixed_output;
  stats.group_value_fixed_error_abs = trace_stats_combine(group_error_rows, d);
  stats.output_from_group_fixed_error_abs =
      trace_stats_combine(from_group_error_rows, d);
  stats.output_fixed_error_abs = trace_stats_combine(output_error_rows, d);

  free(acc_rows);
  free(scale_product_rows);
  free(group_value_rows);
  free(w_scale_rows);
  free(float_output_rows);
  free(fixed_output_rows);
  free(group_error_rows);
  free(from_group_error_rows);
  free(output_error_rows);
  return stats;
}

void matmul_wo_fixedq(float *xout, QuantizedTensor *x, QuantizedTensor *w,
                      int n, int d, int layer) {
  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      float stored_ival = wo_fixedq_apply((float)ival, layer, WO_ACCUMULATOR);
      val += stored_ival * w->s[(in + j) / GS] * x->s[j / GS];
      ival = 0;
    }

    xout[i] = wo_fixedq_apply(val, layer, WO_OUTPUT);
  }
}

QKVMatmulStats matmul_wo_fixedq_profiled(float *xout, QuantizedTensor *x,
                                         QuantizedTensor *w, int n, int d,
                                         int layer) {
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows) {
    fprintf(stderr, "malloc failed for Wo fixed quant profile rows\n");
    exit(EXIT_FAILURE);
  }

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    TraceStats acc_stats = trace_empty_stats();
    TraceStats scale_product_stats = trace_empty_stats();
    TraceStats group_value_stats = trace_empty_stats();
    TraceStats w_scale_stats = trace_empty_stats();
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      float stored_ival = wo_fixedq_apply((float)ival, layer, WO_ACCUMULATOR);
      float weight_scale = w->s[(in + j) / GS];
      float input_scale = x->s[j / GS];
      float scale_product = weight_scale * input_scale;
      float group_value = stored_ival * scale_product;
      trace_stats_add(&acc_stats, stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      val += group_value;
      ival = 0;
    }

    xout[i] = wo_fixedq_apply(val, layer, WO_OUTPUT);
    acc_rows[i] = acc_stats;
    scale_product_rows[i] = scale_product_stats;
    group_value_rows[i] = group_value_stats;
    w_scale_rows[i] = w_scale_stats;
  }

  QKVMatmulStats stats = qkv_matmul_empty_stats();
  stats.acc = trace_stats_combine(acc_rows, d);
  stats.scale_product = trace_stats_combine(scale_product_rows, d);
  stats.group_value = trace_stats_combine(group_value_rows, d);
  stats.output = trace_stats_from_vector(xout, d);
  stats.w_scale = trace_stats_combine(w_scale_rows, d);

  free(acc_rows);
  free(scale_product_rows);
  free(group_value_rows);
  free(w_scale_rows);
  return stats;
}

void matmul_ffn_fixedq(float *xout, QuantizedTensor *x, QuantizedTensor *w,
                       int n, int d, int layer, FfnFixedStage acc_stage,
                       FfnFixedStage output_stage) {
  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      float stored_ival = ffn_fixedq_apply((float)ival, layer, acc_stage);
      val += stored_ival * w->s[(in + j) / GS] * x->s[j / GS];
      ival = 0;
    }

    xout[i] = ffn_fixedq_apply(val, layer, output_stage);
  }
}

QKVMatmulStats matmul_ffn_fixedq_profiled(
    float *xout, QuantizedTensor *x, QuantizedTensor *w, int n, int d,
    int layer, FfnFixedStage acc_stage, FfnFixedStage output_stage) {
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows) {
    fprintf(stderr, "malloc failed for FFN fixed quant profile rows\n");
    exit(EXIT_FAILURE);
  }

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    TraceStats acc_stats = trace_empty_stats();
    TraceStats scale_product_stats = trace_empty_stats();
    TraceStats group_value_stats = trace_empty_stats();
    TraceStats w_scale_stats = trace_empty_stats();
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      float stored_ival = ffn_fixedq_apply((float)ival, layer, acc_stage);
      float weight_scale = w->s[(in + j) / GS];
      float input_scale = x->s[j / GS];
      float scale_product = weight_scale * input_scale;
      float group_value = stored_ival * scale_product;
      trace_stats_add(&acc_stats, stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      val += group_value;
      ival = 0;
    }

    xout[i] = ffn_fixedq_apply(val, layer, output_stage);
    acc_rows[i] = acc_stats;
    scale_product_rows[i] = scale_product_stats;
    group_value_rows[i] = group_value_stats;
    w_scale_rows[i] = w_scale_stats;
  }

  QKVMatmulStats stats = qkv_matmul_empty_stats();
  stats.acc = trace_stats_combine(acc_rows, d);
  stats.scale_product = trace_stats_combine(scale_product_rows, d);
  stats.group_value = trace_stats_combine(group_value_rows, d);
  stats.output = trace_stats_from_vector(xout, d);
  stats.w_scale = trace_stats_combine(w_scale_rows, d);

  free(acc_rows);
  free(scale_product_rows);
  free(group_value_rows);
  free(w_scale_rows);
  return stats;
}

void matmul_classifier_fixedq(float *xout, QuantizedTensor *x,
                              QuantizedTensor *w, int n, int d) {
  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      float stored_ival =
          classifier_fixedq_apply((float)ival, CLASSIFIER_ACCUMULATOR);
      val += stored_ival * w->s[(in + j) / GS] * x->s[j / GS];
      ival = 0;
    }

    xout[i] = classifier_fixedq_apply(val, CLASSIFIER_OUTPUT);
  }
}

QKVMatmulStats matmul_classifier_fixedq_profiled(float *xout,
                                                 QuantizedTensor *x,
                                                 QuantizedTensor *w, int n,
                                                 int d) {
  TraceStats *acc_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *scale_product_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *group_value_rows = calloc((size_t)d, sizeof(TraceStats));
  TraceStats *w_scale_rows = calloc((size_t)d, sizeof(TraceStats));
  if (!acc_rows || !scale_product_rows || !group_value_rows || !w_scale_rows) {
    fprintf(stderr, "malloc failed for classifier fixed quant profile rows\n");
    exit(EXIT_FAILURE);
  }

  int i;
#pragma omp parallel for private(i)
  for (i = 0; i < d; i++) {
    TraceStats acc_stats = trace_empty_stats();
    TraceStats scale_product_stats = trace_empty_stats();
    TraceStats group_value_stats = trace_empty_stats();
    TraceStats w_scale_stats = trace_empty_stats();
    float val = 0.0f;
    int32_t ival = 0;
    int in = i * n;

    int j;
    for (j = 0; j <= n - GS; j += GS) {
      for (int k = 0; k < GS; k++) {
        ival += ((int32_t)x->q[j + k]) * ((int32_t)w->q[in + j + k]);
      }
      float stored_ival =
          classifier_fixedq_apply((float)ival, CLASSIFIER_ACCUMULATOR);
      float weight_scale = w->s[(in + j) / GS];
      float input_scale = x->s[j / GS];
      float scale_product = weight_scale * input_scale;
      float group_value = stored_ival * scale_product;
      trace_stats_add(&acc_stats, stored_ival);
      trace_stats_add(&w_scale_stats, weight_scale);
      trace_stats_add(&scale_product_stats, scale_product);
      trace_stats_add(&group_value_stats, group_value);
      val += group_value;
      ival = 0;
    }

    xout[i] = classifier_fixedq_apply(val, CLASSIFIER_OUTPUT);
    acc_rows[i] = acc_stats;
    scale_product_rows[i] = scale_product_stats;
    group_value_rows[i] = group_value_stats;
    w_scale_rows[i] = w_scale_stats;
  }

  QKVMatmulStats stats = qkv_matmul_empty_stats();
  stats.acc = trace_stats_combine(acc_rows, d);
  stats.scale_product = trace_stats_combine(scale_product_rows, d);
  stats.group_value = trace_stats_combine(group_value_rows, d);
  stats.output = trace_stats_from_vector(xout, d);
  stats.w_scale = trace_stats_combine(w_scale_rows, d);

  free(acc_rows);
  free(scale_product_rows);
  free(group_value_rows);
  free(w_scale_rows);
  return stats;
}

#include "block2_sequence_probe.h"
float *forward(Transformer *transformer, int token, int pos) {

  // a few convenience variables
  Config *p = &transformer->config;
  TransformerWeights *w = &transformer->weights;
  RunState *s = &transformer->state;
  float *x = s->x;
  int dim = p->dim;
  int kv_dim = (p->dim * p->n_kv_heads) / p->n_heads;
  int kv_mul =
      p->n_heads /
      p->n_kv_heads; // integer multiplier of the kv sharing in multiquery
  int hidden_dim = p->hidden_dim;
  int head_size = dim / p->n_heads;

  // copy the token embedding into x
  if(QKV_PROFILE.enabled || !RMSNORM_RTL.enabled || res15_b!=32 || res15_f[0]!=31)abort();
  emb_token(w->q_tokens,token,pos);
  TraceStats token_embedding_stats = trace_empty_stats();
  if (QKV_PROFILE.enabled) {
    token_embedding_stats = trace_stats_from_vector(x, dim);
  }

  // forward all the layers
  for (int l = 0; l < p->n_layers; l++) {
    FullPathStats full_stats = full_path_empty_stats();
    if (QKV_PROFILE.enabled) {
      full_stats.token_embedding_output = token_embedding_stats;
      full_stats.initial_hidden_state = token_embedding_stats;
      full_stats.hidden_before_attention_rmsnorm =
          trace_stats_from_vector(x, dim);
    }

    // attention rmsnorm
    rmsnorm_observed(s->xb, x, w->rms_att_weight + l * dim, dim,
                     "att_rmsnorm_compute", l);
    emb_active=0;
    act_fakeq_vector("att_rmsnorm", l, s->xb, dim);
    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.has_layer = 1;
      TRACE.xb_attention_rmsnorm = trace_stats_from_vector(s->xb, dim);
    }

    // qkv matmuls for this position. When QKV_STATIC_INPUT is enabled, only
    // this activation quantization point uses the configured per-layer scale.
    TraceStats dynamic_xq_scale_stats = trace_empty_stats();
    TraceStats dynamic_xq_q_stats = trace_empty_stats();
    int dynamic_xq_sat_count = 0;
    int xq_preclamp_overflow_count = 0;
    TraceStats static_dequant_error_abs = trace_empty_stats();
    TraceStats dynamic_dequant_error_abs = trace_empty_stats();
    TraceStats static_vs_dynamic_dequant_abs = trace_empty_stats();
    if (QKV_STATIC_INPUT.enabled) {
      if (QKV_PROFILE.enabled) {
        quantize(&s->xq, s->xb, dim);
        int groups = dim / GS;
        int8_t *dynamic_q_ref = malloc((size_t)dim * sizeof(int8_t));
        float *dynamic_s_ref = malloc((size_t)groups * sizeof(float));
        if (dynamic_q_ref == NULL || dynamic_s_ref == NULL) {
          fprintf(stderr, "malloc failed for QKV dynamic quantize reference\n");
          exit(EXIT_FAILURE);
        }
        memcpy(dynamic_q_ref, s->xq.q, (size_t)dim * sizeof(int8_t));
        memcpy(dynamic_s_ref, s->xq.s, (size_t)groups * sizeof(float));
        dynamic_xq_scale_stats = trace_stats_from_vector(dynamic_s_ref, groups);
        dynamic_xq_q_stats = trace_stats_from_int8_vector(dynamic_q_ref, dim);
        dynamic_xq_sat_count =
            trace_count_int8_abs_value(dynamic_q_ref, dim, 127);
        dynamic_dequant_error_abs =
            qkv_dequant_error_stats(&s->xq, s->xb, dim);

        xq_preclamp_overflow_count = count_static_preclamp_overflow(
            s->xb, dim, QKV_STATIC_INPUT.scale[l]);
        qkv_quantize_static_input(&s->xq, s->xb, dim, l);
        static_dequant_error_abs =
            qkv_dequant_error_stats(&s->xq, s->xb, dim);
        static_vs_dynamic_dequant_abs =
            qkv_dequant_diff_stats(dynamic_q_ref, dynamic_s_ref, &s->xq, dim);

        free(dynamic_q_ref);
        free(dynamic_s_ref);
      } else {
        qkv_quantize_static_input(&s->xq, s->xb, dim, l);
      }
    } else {
      quantize(&s->xq, s->xb, dim);
    }
    bprobe_add(l,0,s->xb,s->xq.q,s->xq.s,dim,QKV_STATIC_INPUT.enabled,QKV_STATIC_INPUT.scale[l]);
    QKVMatmulStats qkv_q_stats = qkv_matmul_empty_stats();
    QKVMatmulStats qkv_k_stats = qkv_matmul_empty_stats();
    QKVMatmulStats qkv_v_stats = qkv_matmul_empty_stats();
    QKVMatmulStats wo_stats = qkv_matmul_empty_stats();
    QKVMatmulStats ffn_w1_stats = qkv_matmul_empty_stats();
    QKVMatmulStats ffn_w3_stats = qkv_matmul_empty_stats();
    QKVMatmulStats ffn_w2_stats = qkv_matmul_empty_stats();
    TraceStats qkv_xb_stats = trace_empty_stats();
    TraceStats qkv_xq_scale_stats = trace_empty_stats();
    TraceStats qkv_xq_q_stats = trace_empty_stats();
    TraceStats qkv_q_after_rope_stats = trace_empty_stats();
    TraceStats qkv_k_after_rope_stats = trace_empty_stats();
    int qkv_xq_sat_count = 0;
    if (QKV_PROFILE.enabled) {
      qkv_xb_stats = trace_stats_from_vector(s->xb, dim);
      qkv_xq_scale_stats = trace_stats_from_vector(s->xq.s, dim / GS);
      qkv_xq_q_stats = trace_stats_from_int8_vector(s->xq.q, dim);
      qkv_xq_sat_count = trace_count_int8_abs_value(s->xq.q, dim, 127);
      if (QKV_FIXED_BRIDGE.enabled) {
        qkv_q_stats = matmul_qkv_fixed_bridge_profiled(
            s->q, &s->xq, w->wq + l, dim, dim, l, 0);
        qkv_k_stats = matmul_qkv_fixed_bridge_profiled(
            s->k, &s->xq, w->wk + l, dim, kv_dim, l, 1);
        qkv_v_stats = matmul_qkv_fixed_bridge_profiled(
            s->v, &s->xq, w->wv + l, dim, kv_dim, l, 2);
      } else {
        qkv_q_stats = matmul_qkv_profiled(s->q, &s->xq, w->wq + l, dim, dim);
        qkv_k_stats =
            matmul_qkv_profiled(s->k, &s->xq, w->wk + l, dim, kv_dim);
        qkv_v_stats =
            matmul_qkv_profiled(s->v, &s->xq, w->wv + l, dim, kv_dim);
      }
    } else if (QKV_FIXED_BRIDGE.enabled) {
      matmul_qkv_fixed_bridge(s->q, &s->xq, w->wq + l, dim, dim, l, 0);
      matmul_qkv_fixed_bridge(s->k, &s->xq, w->wk + l, dim, kv_dim, l, 1);
      matmul_qkv_fixed_bridge(s->v, &s->xq, w->wv + l, dim, kv_dim, l, 2);
    } else if (QKV_ACCUMULATOR_STORE.enabled) {
      matmul_qkv_accumulator_store(s->q, &s->xq, w->wq + l, dim, dim);
      matmul_qkv_accumulator_store(s->k, &s->xq, w->wk + l, dim, kv_dim);
      matmul_qkv_accumulator_store(s->v, &s->xq, w->wv + l, dim, kv_dim);
    } else {
      integer_group_matmul(s->q, &s->xq, w->wq + l, dim, dim, l, 0);
      integer_group_matmul(s->k, &s->xq, w->wk + l, dim, kv_dim, l, 1);
      integer_group_matmul(s->v, &s->xq, w->wv + l, dim, kv_dim, l, 2);
    }

    if (rope_bits) {
      rope_rotate(s->q, s->k, dim, kv_dim, head_size, pos, l);
    } else {
    // RoPE relative positional encoding: complex-valued rotate q and k in each
    // head
    for (int i = 0; i < dim; i += 2) {
      int head_dim = i % head_size;
      float freq = 1.0f / powf(500000.0f, head_dim / (float)head_size);
      float val = pos * freq;
      float fcr = cosf(val);
      float fci = sinf(val);
      if (ROPE_FIXEDQ.enabled) {
        fcr = rope_fixedq_apply(fcr, l, ROPE_COS_FACTOR);
        fci = rope_fixedq_apply(fci, l, ROPE_SIN_FACTOR);
      }
      if (QKV_PROFILE.enabled) {
        trace_stats_add(&full_stats.rope_cos_factor, fcr);
        trace_stats_add(&full_stats.rope_sin_factor, fci);
      }
      int rotn = i < kv_dim ? 2 : 1; // how many vectors? 2 = q & k, 1 = q only
      for (int v = 0; v < rotn; v++) {
        float *vec =
            v == 0 ? s->q : s->k; // the vector to rotate (query or key)
        float v0 = vec[i];
        float v1 = vec[i + 1];
        if (ROPE_FIXEDQ.enabled) {
          RopeFixedStage input_stage = v == 0 ? ROPE_Q_BEFORE : ROPE_K_BEFORE;
          v0 = rope_fixedq_apply(v0, l, input_stage);
          v1 = rope_fixedq_apply(v1, l, input_stage);
        }
        float even_times_cos = v0 * fcr;
        float odd_times_sin = v1 * fci;
        float even_times_sin = v0 * fci;
        float odd_times_cos = v1 * fcr;
        if (ROPE_FIXEDQ.enabled) {
          if (v == 0) {
            even_times_cos =
                rope_fixedq_apply(even_times_cos, l, ROPE_Q_EVEN_COS);
            odd_times_sin =
                rope_fixedq_apply(odd_times_sin, l, ROPE_Q_ODD_SIN);
            even_times_sin =
                rope_fixedq_apply(even_times_sin, l, ROPE_Q_EVEN_SIN);
            odd_times_cos =
                rope_fixedq_apply(odd_times_cos, l, ROPE_Q_ODD_COS);
          } else {
            even_times_cos =
                rope_fixedq_apply(even_times_cos, l, ROPE_K_EVEN_COS);
            odd_times_sin =
                rope_fixedq_apply(odd_times_sin, l, ROPE_K_ODD_SIN);
            even_times_sin =
                rope_fixedq_apply(even_times_sin, l, ROPE_K_EVEN_SIN);
            odd_times_cos =
                rope_fixedq_apply(odd_times_cos, l, ROPE_K_ODD_COS);
          }
        }
        if (QKV_PROFILE.enabled) {
          if (v == 0) {
            trace_stats_add(&full_stats.q_even_times_cos, even_times_cos);
            trace_stats_add(&full_stats.q_odd_times_sin, odd_times_sin);
            trace_stats_add(&full_stats.q_even_times_sin, even_times_sin);
            trace_stats_add(&full_stats.q_odd_times_cos, odd_times_cos);
          } else {
            trace_stats_add(&full_stats.k_even_times_cos, even_times_cos);
            trace_stats_add(&full_stats.k_odd_times_sin, odd_times_sin);
            trace_stats_add(&full_stats.k_even_times_sin, even_times_sin);
            trace_stats_add(&full_stats.k_odd_times_cos, odd_times_cos);
          }
        }
        float out0 = even_times_cos - odd_times_sin;
        float out1 = even_times_sin + odd_times_cos;
        if (ROPE_FIXEDQ.enabled) {
          RopeFixedStage output_stage = v == 0 ? ROPE_Q_AFTER : ROPE_K_AFTER;
          out0 = rope_fixedq_apply(out0, l, output_stage);
          out1 = rope_fixedq_apply(out1, l, output_stage);
        }
        vec[i] = out0;
        vec[i + 1] = out1;
      }
    }

    }

    if (QKV_PROFILE.enabled) {
      qkv_q_after_rope_stats = trace_stats_from_vector(s->q, dim);
      qkv_k_after_rope_stats = trace_stats_from_vector(s->k, kv_dim);
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.has_layer = 1;
      TRACE.q = trace_stats_from_vector(s->q, dim);
      TRACE.k = trace_stats_from_vector(s->k, kv_dim);
      TRACE.v = trace_stats_from_vector(s->v, kv_dim);
    }

    // save key,value at this time step (pos) to our kv cache
    int loff = l * p->seq_len * kv_dim; // kv cache layer offset for convenience
    float *key_cache_row = s->key_cache + loff + pos * kv_dim;
    float *value_cache_row = s->value_cache + loff + pos * kv_dim;
    if (getenv("RUNQ_KV_RECALIBRATION_OUTPUT")) {
      for (int i = 0; i < kv_dim; i++) {
        kv_recalibration_add(l, 0, s->k[i], KV_FAKEQ.enabled ? KV_FAKEQ.k_scale[l] : 0);
        kv_recalibration_add(l, 1, s->v[i], KV_FAKEQ.enabled ? KV_FAKEQ.v_scale[l] : 0);
      }
    }
    if (KV_FAKEQ.enabled) {
      float k_scale = KV_FAKEQ.k_scale[l];
      float v_scale = KV_FAKEQ.v_scale[l];
      for (int i = 0; i < kv_dim; i++) {
        key_cache_row[i] =
            kv_fakeq_value(s->k[i], k_scale, KV_FAKEQ.qmax);
        attention_store_k(l, pos, i, s->k[i], k_scale, KV_FAKEQ.qmax, key_cache_row[i]);
        value_cache_row[i] =
            kv_fakeq_value(s->v[i], v_scale, KV_FAKEQ.qmax);
        wv_store(l, pos, i, s->v[i], v_scale, KV_FAKEQ.qmax, value_cache_row[i]);
      }
    } else {
      memcpy(key_cache_row, s->k, kv_dim * sizeof(*key_cache_row));
      memcpy(value_cache_row, s->v, kv_dim * sizeof(*value_cache_row));
    }

    // multihead attention. iterate over all heads
    int profile_heads =
        p->n_heads < TRACE_MAX_HEADS ? p->n_heads : TRACE_MAX_HEADS;
    TraceStats attention_q_element_heads[TRACE_MAX_HEADS];
    TraceStats attention_k_element_heads[TRACE_MAX_HEADS];
    TraceStats attention_qk_product_heads[TRACE_MAX_HEADS];
    TraceStats attention_dot_accumulator_heads[TRACE_MAX_HEADS];
    TraceStats attention_scale_factor_heads[TRACE_MAX_HEADS];
    TraceStats attention_score_output_heads[TRACE_MAX_HEADS];
    TraceStats softmax_score_row_heads[TRACE_MAX_HEADS];
    TraceStats softmax_row_max_heads[TRACE_MAX_HEADS];
    TraceStats softmax_shifted_score_heads[TRACE_MAX_HEADS];
    TraceStats softmax_exp_input_heads[TRACE_MAX_HEADS];
    TraceStats softmax_exp_output_heads[TRACE_MAX_HEADS];
    TraceStats softmax_sum_exp_heads[TRACE_MAX_HEADS];
    TraceStats softmax_reciprocal_sum_heads[TRACE_MAX_HEADS];
    TraceStats softmax_probability_output_heads[TRACE_MAX_HEADS];
    TraceStats weighted_attention_probability_heads[TRACE_MAX_HEADS];
    TraceStats weighted_v_cache_value_heads[TRACE_MAX_HEADS];
    TraceStats weighted_probability_times_v_heads[TRACE_MAX_HEADS];
    TraceStats weighted_sum_accumulator_heads[TRACE_MAX_HEADS];
    TraceStats weighted_sum_output_heads[TRACE_MAX_HEADS];
    for (int i = 0; i < TRACE_MAX_HEADS; i++) {
      attention_q_element_heads[i] = trace_empty_stats();
      attention_k_element_heads[i] = trace_empty_stats();
      attention_qk_product_heads[i] = trace_empty_stats();
      attention_dot_accumulator_heads[i] = trace_empty_stats();
      attention_scale_factor_heads[i] = trace_empty_stats();
      attention_score_output_heads[i] = trace_empty_stats();
      softmax_score_row_heads[i] = trace_empty_stats();
      softmax_row_max_heads[i] = trace_empty_stats();
      softmax_shifted_score_heads[i] = trace_empty_stats();
      softmax_exp_input_heads[i] = trace_empty_stats();
      softmax_exp_output_heads[i] = trace_empty_stats();
      softmax_sum_exp_heads[i] = trace_empty_stats();
      softmax_reciprocal_sum_heads[i] = trace_empty_stats();
      softmax_probability_output_heads[i] = trace_empty_stats();
      weighted_attention_probability_heads[i] = trace_empty_stats();
      weighted_v_cache_value_heads[i] = trace_empty_stats();
      weighted_probability_times_v_heads[i] = trace_empty_stats();
      weighted_sum_accumulator_heads[i] = trace_empty_stats();
      weighted_sum_output_heads[i] = trace_empty_stats();
    }
    int h;
#pragma omp parallel for private(h)
    for (h = 0; h < p->n_heads; h++) {
      TraceStats attention_q_element_stats = trace_empty_stats();
      TraceStats attention_k_element_stats = trace_empty_stats();
      TraceStats attention_qk_product_stats = trace_empty_stats();
      TraceStats attention_dot_accumulator_stats = trace_empty_stats();
      TraceStats attention_scale_factor_stats = trace_empty_stats();
      TraceStats attention_score_output_stats = trace_empty_stats();
      TraceStats weighted_attention_probability_stats = trace_empty_stats();
      TraceStats weighted_v_cache_value_stats = trace_empty_stats();
      TraceStats weighted_probability_times_v_stats = trace_empty_stats();
      TraceStats weighted_sum_accumulator_stats = trace_empty_stats();
      TraceStats weighted_sum_output_stats = trace_empty_stats();
      // get the query vector for this head
      float *q = s->q + h * head_size;
      // attention scores for this head
      float *att = s->att + h * p->seq_len;
      float score_scale = 1.0f / sqrtf(head_size);
      score_scale = attention_score_fixedq_apply(
          score_scale, l, ATTENTION_SCORE_SCALE_FACTOR);
      // iterate over all timesteps, including the current one
      for (int t = 0; t <= pos; t++) {
        // get the key vector for this head and at this timestep
        float *k = s->key_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        // calculate the attention score as the dot product of q and k
        float score = 0.0f;
        if (!attention_bits || attention_observe) {
        for (int i = 0; i < head_size; i++) {
          float q_value = attention_score_fixedq_apply(
              q[i], l, ATTENTION_SCORE_Q_ELEMENT);
          float k_value = attention_score_fixedq_apply(
              k[i], l, ATTENTION_SCORE_K_ELEMENT);
          float product = q_value * k_value;
          product = attention_score_fixedq_apply(
              product, l, ATTENTION_SCORE_QK_PRODUCT);
          if (QKV_PROFILE.enabled && h < profile_heads) {
            trace_stats_add(&attention_q_element_stats, q_value);
            trace_stats_add(&attention_k_element_stats, k_value);
            trace_stats_add(&attention_qk_product_stats, product);
          }
          score = attention_score_fixedq_apply(
              score + product, l, ATTENTION_SCORE_DOT_ACCUMULATOR);
        }
        if (QKV_PROFILE.enabled && h < profile_heads) {
          trace_stats_add(&attention_dot_accumulator_stats, score);
          trace_stats_add(&attention_scale_factor_stats, score_scale);
        }
        score *= score_scale;
        score = attention_score_fixedq_apply(score, l, ATTENTION_SCORE_OUTPUT);
        if (QKV_PROFILE.enabled && h < profile_heads) {
          trace_stats_add(&attention_score_output_stats, score);
        }
        }
        if (attention_bits || attention_observe)
          score = attention_integer_score(q, k, l, h, pos, t, score);
        // save the score to the attention buffer
        att[t] = score;
      }

      if (TRACE.enabled && l == TRACE.layer && h < TRACE_MAX_HEADS) {
        TRACE.att_score_heads[h] = trace_stats_from_vector(att, pos + 1);
      }

      // softmax the scores to get attention weights, from 0..pos inclusively
      if (QKV_PROFILE.enabled && h < profile_heads) {
        SoftmaxProfileStats softmax_stats =
            softmax_attention_apply(att, pos + 1, l, 1);
        softmax_score_row_heads[h] = softmax_stats.score_row;
        softmax_row_max_heads[h] = softmax_stats.row_max;
        softmax_shifted_score_heads[h] = softmax_stats.shifted_score;
        softmax_exp_input_heads[h] = softmax_stats.exp_input;
        softmax_exp_output_heads[h] = softmax_stats.exp_output;
        softmax_sum_exp_heads[h] = softmax_stats.sum_exp;
        softmax_reciprocal_sum_heads[h] = softmax_stats.reciprocal_sum;
        softmax_probability_output_heads[h] =
            softmax_stats.probability_output;
      } else if (SOFTMAX_FIXEDQ.enabled) {
        (void)softmax_attention_apply(att, pos + 1, l, 0);
      } else {
        soft_apply(att, pos + 1, l, h);
      }

      // weighted sum of the values, store back into xb
      float *xb = s->xb + h * head_size;
      if (!wv_bits) {
      memset(xb, 0, head_size * sizeof(float));
      for (int t = 0; t <= pos; t++) {
        // get the value vector for this head and at this timestep
        float *v =
            s->value_cache + loff + t * kv_dim + (h / kv_mul) * head_size;
        // get the attention weight for this timestep
        float a = att[t];
        if (QKV_PROFILE.enabled && h < profile_heads) {
          trace_stats_add(&weighted_attention_probability_stats, a);
        }
        // accumulate the weighted value into xb
        for (int i = 0; i < head_size; i++) {
          float product = a * v[i];
          product = weighted_sum_fixedq_apply(
              product, l, WEIGHTED_SUM_PROBABILITY_TIMES_V);
          xb[i] += product;
          xb[i] =
              weighted_sum_fixedq_apply(xb[i], l, WEIGHTED_SUM_ACCUMULATOR);
          if (QKV_PROFILE.enabled && h < profile_heads) {
            trace_stats_add(&weighted_v_cache_value_stats, v[i]);
            trace_stats_add(&weighted_probability_times_v_stats, product);
            trace_stats_add(&weighted_sum_accumulator_stats, xb[i]);
          }
        }
      }
      }
      if (wv_bits || wv_output) wv_apply(xb, att, s->value_cache + loff + (h / kv_mul) * head_size, l, h, pos);
      if (WEIGHTED_SUM_FIXEDQ.enabled) {
        for (int i = 0; i < head_size; i++) {
          xb[i] = weighted_sum_fixedq_apply(xb[i], l, WEIGHTED_SUM_OUTPUT);
        }
      }
      if (QKV_PROFILE.enabled && h < profile_heads) {
        weighted_sum_output_stats = trace_stats_from_vector(xb, head_size);
        attention_q_element_heads[h] = attention_q_element_stats;
        attention_k_element_heads[h] = attention_k_element_stats;
        attention_qk_product_heads[h] = attention_qk_product_stats;
        attention_dot_accumulator_heads[h] = attention_dot_accumulator_stats;
        attention_scale_factor_heads[h] = attention_scale_factor_stats;
        attention_score_output_heads[h] = attention_score_output_stats;
        weighted_attention_probability_heads[h] =
            weighted_attention_probability_stats;
        weighted_v_cache_value_heads[h] = weighted_v_cache_value_stats;
        weighted_probability_times_v_heads[h] =
            weighted_probability_times_v_stats;
        weighted_sum_accumulator_heads[h] = weighted_sum_accumulator_stats;
        weighted_sum_output_heads[h] = weighted_sum_output_stats;
      }
    }

    if (QKV_PROFILE.enabled) {
      full_stats.attention_q_element =
          trace_stats_combine(attention_q_element_heads, profile_heads);
      full_stats.attention_k_element =
          trace_stats_combine(attention_k_element_heads, profile_heads);
      full_stats.attention_qk_product =
          trace_stats_combine(attention_qk_product_heads, profile_heads);
      full_stats.attention_dot_accumulator =
          trace_stats_combine(attention_dot_accumulator_heads, profile_heads);
      full_stats.attention_scale_factor =
          trace_stats_combine(attention_scale_factor_heads, profile_heads);
      full_stats.attention_score_output =
          trace_stats_combine(attention_score_output_heads, profile_heads);
      full_stats.softmax_score_row =
          trace_stats_combine(softmax_score_row_heads, profile_heads);
      full_stats.softmax_row_max =
          trace_stats_combine(softmax_row_max_heads, profile_heads);
      full_stats.softmax_shifted_score =
          trace_stats_combine(softmax_shifted_score_heads, profile_heads);
      full_stats.softmax_exp_input =
          trace_stats_combine(softmax_exp_input_heads, profile_heads);
      full_stats.softmax_exp_output =
          trace_stats_combine(softmax_exp_output_heads, profile_heads);
      full_stats.softmax_sum_exp =
          trace_stats_combine(softmax_sum_exp_heads, profile_heads);
      full_stats.softmax_reciprocal_sum =
          trace_stats_combine(softmax_reciprocal_sum_heads, profile_heads);
      full_stats.softmax_probability_output =
          trace_stats_combine(softmax_probability_output_heads, profile_heads);
      full_stats.weighted_attention_probability = trace_stats_combine(
          weighted_attention_probability_heads, profile_heads);
      full_stats.weighted_v_cache_value =
          trace_stats_combine(weighted_v_cache_value_heads, profile_heads);
      full_stats.weighted_probability_times_v = trace_stats_combine(
          weighted_probability_times_v_heads, profile_heads);
      full_stats.weighted_sum_accumulator =
          trace_stats_combine(weighted_sum_accumulator_heads, profile_heads);
      full_stats.weighted_sum_output =
          trace_stats_combine(weighted_sum_output_heads, profile_heads);
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.att_scores =
          trace_stats_combine(TRACE.att_score_heads, p->n_heads);
      TRACE.att_weights =
          trace_attention_stats(s->att, p->n_heads, p->seq_len, pos + 1,
                                &TRACE.att_entropy, &TRACE.att_max_prob,
                                &TRACE.att_peak_t);
      TRACE.weighted_sum = trace_stats_from_vector(s->xb, dim);
    }

    if (QKV_PROFILE.enabled) {
      full_stats.attention_output_before_wo =
          trace_stats_from_vector(s->xb, dim);
    }

    if (wo14_mode) {
      if (wo14_mode == 1) wo13_quantize(&s->xq, s->xb, l, pos);
      wo14_matmul(s->xb2, &s->xq, w->wo + l, l);
    } else if (getenv("RUNQ_WO_DIRECT24")) {
      wo_direct_matmul(s->xb2, w->wo + l, dim, dim, l);
    } else {
    // final matmul to get the output of the attention
    if (wo13_enabled) {
      wo13_quantize(&s->xq,s->xb,l,pos);
    } else if (WO_STATIC_INPUT.enabled) {
      wo_quantize_static_input(&s->xq, s->xb, dim, l);
    } else {
      quantize(&s->xq, s->xb, dim);
    }
    if (QKV_PROFILE.enabled) {
      full_stats.wo_input_scale = trace_stats_from_vector(s->xq.s, dim / GS);
      full_stats.wo_input_int8_code =
          trace_stats_from_int8_vector(s->xq.q, dim);
      if (WO_FIXEDQ.enabled) {
        wo_stats =
            matmul_wo_fixedq_profiled(s->xb2, &s->xq, w->wo + l, dim, dim, l);
      } else {
        wo_stats = matmul_qkv_profiled(s->xb2, &s->xq, w->wo + l, dim, dim);
      }
      full_stats.wo_accumulator = wo_stats.acc;
      full_stats.wo_output = wo_stats.output;
    } else if (WO_FIXEDQ.enabled) {
      matmul_wo_fixedq(s->xb2, &s->xq, w->wo + l, dim, dim, l);
    } else {
      matmul(s->xb2, &s->xq, w->wo + l, dim, dim);
    }

    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.xb2_attention_projected = trace_stats_from_vector(s->xb2, dim);
    }

    if (QKV_PROFILE.enabled) {
      full_stats.attention_residual_operand_a = trace_stats_from_vector(x, dim);
      full_stats.attention_residual_operand_b =
          trace_stats_from_vector(s->xb2, dim);
    }

    // residual connection back into x
    h17_first(x,dim,l,pos);

    if (QKV_PROFILE.enabled) {
      full_stats.attention_residual_output = trace_stats_from_vector(x, dim);
      full_stats.hidden_after_attention_residual =
          full_stats.attention_residual_output;
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.x_after_attention_residual = trace_stats_from_vector(x, dim);
    }

    // ffn rmsnorm
    if (QKV_PROFILE.enabled) {
      full_stats.hidden_before_ffn_rmsnorm = trace_stats_from_vector(x, dim);
    }
    rmsnorm_observed(s->xb, x, w->rms_ffn_weight + l * dim, dim,
                     "ffn_rmsnorm_compute", l);
    h17_active=0;

    // Now for FFN in PyTorch we have: self.w2(F.silu(self.w1(x)) * self.w3(x))
    // first calculate self.w1(x) and self.w3(x)
    TraceStats ffn_xb_stats = trace_empty_stats();
    TraceStats ffn_xq_scale_stats = trace_empty_stats();
    TraceStats ffn_xq_q_stats = trace_empty_stats();
    int ffn_xq_sat_count = 0;
    int ffn_xq_preclamp_overflow_count = 0;
    TraceStats ffn_dynamic_xq_scale_stats = trace_empty_stats();
    TraceStats ffn_dynamic_xq_q_stats = trace_empty_stats();
    int ffn_dynamic_xq_sat_count = 0;
    TraceStats ffn_static_dequant_error_abs = trace_empty_stats();
    TraceStats ffn_dynamic_dequant_error_abs = trace_empty_stats();
    TraceStats ffn_static_vs_dynamic_dequant_abs = trace_empty_stats();
    if (QKV_PROFILE.enabled) {
      ffn_xb_stats = trace_stats_from_vector(s->xb, dim);
    }
    if (FFN_STATIC_INPUT.enabled) {
      if (QKV_PROFILE.enabled) {
        quantize(&s->xq, s->xb, dim);
        int groups = dim / GS;
        int8_t *dynamic_q_ref = malloc((size_t)dim * sizeof(int8_t));
        float *dynamic_s_ref = malloc((size_t)groups * sizeof(float));
        if (dynamic_q_ref == NULL || dynamic_s_ref == NULL) {
          fprintf(stderr, "malloc failed for FFN dynamic quantize reference\n");
          exit(EXIT_FAILURE);
        }
        memcpy(dynamic_q_ref, s->xq.q, (size_t)dim * sizeof(int8_t));
        memcpy(dynamic_s_ref, s->xq.s, (size_t)groups * sizeof(float));
        ffn_dynamic_xq_scale_stats =
            trace_stats_from_vector(dynamic_s_ref, groups);
        ffn_dynamic_xq_q_stats =
            trace_stats_from_int8_vector(dynamic_q_ref, dim);
        ffn_dynamic_xq_sat_count =
            trace_count_int8_abs_value(dynamic_q_ref, dim, 127);
        ffn_dynamic_dequant_error_abs =
            qkv_dequant_error_stats(&s->xq, s->xb, dim);

        ffn_xq_preclamp_overflow_count = count_static_preclamp_overflow(
            s->xb, dim, FFN_STATIC_INPUT.scale[l]);
        ffn_quantize_static_input(&s->xq, s->xb, dim, l);
        ffn_static_dequant_error_abs =
            qkv_dequant_error_stats(&s->xq, s->xb, dim);
        ffn_static_vs_dynamic_dequant_abs =
            qkv_dequant_diff_stats(dynamic_q_ref, dynamic_s_ref, &s->xq, dim);

        free(dynamic_q_ref);
        free(dynamic_s_ref);
      } else {
        ffn_quantize_static_input(&s->xq, s->xb, dim, l);
      }
    } else {
      quantize(&s->xq, s->xb, dim);
    }
    bprobe_add(l,1,s->xb,s->xq.q,s->xq.s,dim,FFN_STATIC_INPUT.enabled,FFN_STATIC_INPUT.scale[l]);
    if (QKV_PROFILE.enabled) {
      ffn_xq_scale_stats = trace_stats_from_vector(s->xq.s, dim / GS);
      ffn_xq_q_stats = trace_stats_from_int8_vector(s->xq.q, dim);
      ffn_xq_sat_count = trace_count_int8_abs_value(s->xq.q, dim, 127);
    }
    if (QKV_PROFILE.enabled) {
      if (FFN_FIXEDQ.enabled) {
        ffn_w1_stats = matmul_ffn_fixedq_profiled(
            s->hb, &s->xq, w->w1 + l, dim, hidden_dim, l,
            FFN_W1_ACCUMULATOR, FFN_W1_OUTPUT);
        ffn_w3_stats = matmul_ffn_fixedq_profiled(
            s->hb2, &s->xq, w->w3 + l, dim, hidden_dim, l,
            FFN_W3_ACCUMULATOR, FFN_W3_OUTPUT);
      } else {
        ffn_w1_stats = matmul_qkv_profiled(s->hb, &s->xq, w->w1 + l, dim,
                                           hidden_dim);
        ffn_w3_stats = matmul_qkv_profiled(s->hb2, &s->xq, w->w3 + l, dim,
                                           hidden_dim);
      }
      full_stats.ffn_w1_accumulator = ffn_w1_stats.acc;
      full_stats.ffn_w1_output = ffn_w1_stats.output;
      full_stats.ffn_w3_accumulator = ffn_w3_stats.acc;
      full_stats.ffn_w3_output = ffn_w3_stats.output;
    } else if (FFN_FIXEDQ.enabled) {
      matmul_ffn_fixedq(s->hb, &s->xq, w->w1 + l, dim, hidden_dim, l,
                        FFN_W1_ACCUMULATOR, FFN_W1_OUTPUT);
      matmul_ffn_fixedq(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim, l,
                        FFN_W3_ACCUMULATOR, FFN_W3_OUTPUT);
    } else {
      integer_group_matmul(s->hb, &s->xq, w->w1 + l, dim, hidden_dim, l, 3);
      integer_group_matmul(s->hb2, &s->xq, w->w3 + l, dim, hidden_dim, l, 4);
    }

    // SwiGLU non-linearity
    for (int i = 0; i < hidden_dim; i++) {
      float val = ffn_fixedq_apply(s->hb[i], l, FFN_SILU_INPUT);
      if (QKV_PROFILE.enabled) {
        trace_stats_add(&full_stats.ffn_silu_input, val);
      }
      // silu(x)=x*σ(x), where σ(x) is the logistic sigmoid
      float sigmoid = 1.0f / (1.0f + expf(-val));
      sigmoid = ffn_fixedq_apply(sigmoid, l, FFN_SILU_SIGMOID);
      val *= sigmoid;
      val = ffn_fixedq_apply(val, l, FFN_SILU_OUTPUT);
      if (QKV_PROFILE.enabled) {
        trace_stats_add(&full_stats.ffn_silu_sigmoid, sigmoid);
        trace_stats_add(&full_stats.ffn_silu_output, val);
      }
      // elementwise multiply with w3(x)
      val *= s->hb2[i];
      val = ffn_fixedq_apply(val, l, FFN_SILU_TIMES_W3_PRODUCT);
      if (QKV_PROFILE.enabled) {
        trace_stats_add(&full_stats.ffn_silu_times_w3_product, val);
      }
      s->hb[i] = ffn_fixedq_apply(val, l, FFN_W2_INPUT);
    }

    // final matmul to get the output of the ffn
    quantize(&s->hq, s->hb, hidden_dim);
    if (QKV_PROFILE.enabled) {
      full_stats.ffn_w2_input = trace_stats_from_vector(s->hb, hidden_dim);
      if (FFN_FIXEDQ.enabled) {
        ffn_w2_stats = matmul_ffn_fixedq_profiled(
            s->xb, &s->hq, w->w2 + l, hidden_dim, dim, l,
            FFN_W2_ACCUMULATOR, FFN_W2_OUTPUT);
      } else {
        ffn_w2_stats =
            matmul_qkv_profiled(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);
      }
      full_stats.ffn_w2_accumulator = ffn_w2_stats.acc;
      full_stats.ffn_w2_output = ffn_w2_stats.output;
    } else if (FFN_FIXEDQ.enabled) {
      matmul_ffn_fixedq(s->xb, &s->hq, w->w2 + l, hidden_dim, dim, l,
                        FFN_W2_ACCUMULATOR, FFN_W2_OUTPUT);
    } else {
      matmul(s->xb, &s->hq, w->w2 + l, hidden_dim, dim);
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.xb_ffn_projected = trace_stats_from_vector(s->xb, dim);
    }

    if (QKV_PROFILE.enabled) {
      full_stats.ffn_residual_operand_a = trace_stats_from_vector(x, dim);
      full_stats.ffn_residual_operand_b = trace_stats_from_vector(s->xb, dim);
    }

    // residual connection
    for (int i = 0; i < dim; i++) {
      x[i] = residual_addq_apply(h17_skip(x+i,l,i), s->xb[i], l, 1);
    }

    if (QKV_PROFILE.enabled) {
      full_stats.ffn_residual_output = trace_stats_from_vector(x, dim);
      full_stats.hidden_after_ffn_residual = full_stats.ffn_residual_output;
      qkv_profile_write_record(
          pos, token, l, qkv_xb_stats, qkv_xq_scale_stats, qkv_xq_q_stats,
          qkv_xq_sat_count, xq_preclamp_overflow_count,
          dynamic_xq_scale_stats, dynamic_xq_q_stats, dynamic_xq_sat_count,
          static_dequant_error_abs,
          dynamic_dequant_error_abs, static_vs_dynamic_dequant_abs,
          qkv_q_stats, qkv_k_stats, qkv_v_stats, qkv_q_after_rope_stats,
          qkv_k_after_rope_stats, ffn_xb_stats, ffn_xq_scale_stats,
          ffn_xq_q_stats, ffn_xq_sat_count,
          ffn_xq_preclamp_overflow_count, ffn_dynamic_xq_scale_stats,
          ffn_dynamic_xq_q_stats, ffn_dynamic_xq_sat_count,
          ffn_static_dequant_error_abs, ffn_dynamic_dequant_error_abs,
          ffn_static_vs_dynamic_dequant_abs, full_stats);
    }

    if (TRACE.enabled && l == TRACE.layer) {
      TRACE.x_after_layer = trace_stats_from_vector(x, dim);
    }
  }

  // final rmsnorm
  FinalPathStats final_stats = final_path_empty_stats();
  if (QKV_PROFILE.enabled) {
    final_rmsnorm_computeq_profiled(x, x, w->rms_final_weight, dim,
                                    &final_stats);
  } else {
    final_rmsnorm_computeq(x, x, w->rms_final_weight, dim);
  }

  if (TRACE.enabled) {
    TRACE.x_after_final_rmsnorm = trace_stats_from_vector(x, dim);
  }

  // classifier into logits
  quantize(&s->xq, x, dim);
  int classifier_sat_count = 0;
  if (QKV_PROFILE.enabled) {
    final_stats.classifier_input_scale =
        trace_stats_from_vector(s->xq.s, dim / GS);
    final_stats.classifier_input_int8_code =
        trace_stats_from_int8_vector(s->xq.q, dim);
    classifier_sat_count = trace_count_int8_abs_value(s->xq.q, dim, 127);
    QKVMatmulStats classifier_stats = CLASSIFIER_FIXEDQ.enabled
                                          ? matmul_classifier_fixedq_profiled(
                                                s->logits, &s->xq, w->wcls,
                                                dim, p->vocab_size)
                                          : matmul_qkv_profiled(
                                                s->logits, &s->xq, w->wcls,
                                                dim, p->vocab_size);
    final_stats.classifier_weight_scale = classifier_stats.w_scale;
    final_stats.classifier_scale_product = classifier_stats.scale_product;
    final_stats.classifier_group_value = classifier_stats.group_value;
    final_stats.classifier_accumulator = classifier_stats.acc;
    final_stats.classifier_output = classifier_stats.output;
  } else if (CLASSIFIER_FIXEDQ.enabled) {
    matmul_classifier_fixedq(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
  } else {
    matmul(s->logits, &s->xq, w->wcls, dim, p->vocab_size);
  }
  if (QKV_PROFILE.enabled) {
    final_stats.logits = trace_stats_from_vector(s->logits, p->vocab_size);
    TraceTopK topk = trace_topk_from_logits(s->logits, p->vocab_size, 5);
    final_stats.topk_logits = trace_stats_from_topk_values(topk);
    if (topk.k > 0) {
      final_stats.top1_token = trace_stats_from_scalar((float)topk.ids[0]);
    }
    if (topk.k > 1) {
      final_stats.logit_gap =
          trace_stats_from_scalar(topk.values[0] - topk.values[1]);
    }
    qkv_profile_write_final_record(pos, token, final_stats,
                                   classifier_sat_count);
  }
  if (TRACE.enabled) {
    trace_write_record(s->logits, p->vocab_size);
  }
  return s->logits;
}

// ----------------------------------------------------------------------------
// The Byte Pair Encoding (BPE) Tokenizer that translates strings <-> tokens

typedef struct {
  char *str;
  int id;
} TokenIndex;

typedef struct {
  char **vocab;
  float *vocab_scores;
  TokenIndex *sorted_vocab;
  int vocab_size;
  unsigned int max_token_length;
  unsigned char byte_pieces[512]; // stores all single-byte strings
} Tokenizer;

int compare_tokens(const void *a, const void *b) {
  return strcmp(((TokenIndex *)a)->str, ((TokenIndex *)b)->str);
}

void build_tokenizer(Tokenizer *t, char *tokenizer_path, int vocab_size) {
  // i should have written the vocab_size into the tokenizer file... sigh
  t->vocab_size = vocab_size;
  // malloc space to hold the scores and the strings
  t->vocab = (char **)malloc(vocab_size * sizeof(char *));
  t->vocab_scores = (float *)malloc(vocab_size * sizeof(float));
  t->sorted_vocab = NULL; // initialized lazily
  for (int i = 0; i < 256; i++) {
    t->byte_pieces[i * 2] = (unsigned char)i;
    t->byte_pieces[i * 2 + 1] = '\0';
  }
  // read in the file
  FILE *file = fopen(tokenizer_path, "rb");
  if (!file) {
    fprintf(stderr, "couldn't load %s\n", tokenizer_path);
    exit(EXIT_FAILURE);
  }
  if (fread(&t->max_token_length, sizeof(int), 1, file) != 1) {
    fprintf(stderr, "failed read\n");
    exit(EXIT_FAILURE);
  }
  int len;
  for (int i = 0; i < vocab_size; i++) {
    if (fread(t->vocab_scores + i, sizeof(float), 1, file) != 1) {
      fprintf(stderr, "failed read\n");
      exit(EXIT_FAILURE);
    }
    if (fread(&len, sizeof(int), 1, file) != 1) {
      fprintf(stderr, "failed read\n");
      exit(EXIT_FAILURE);
    }
    t->vocab[i] = (char *)malloc(len + 1);
    if (fread(t->vocab[i], len, 1, file) != 1) {
      fprintf(stderr, "failed read\n");
      exit(EXIT_FAILURE);
    }
    t->vocab[i][len] = '\0'; // add the string terminating token
  }
  fclose(file);
}

void free_tokenizer(Tokenizer *t) {
  for (int i = 0; i < t->vocab_size; i++) {
    free(t->vocab[i]);
  }
  free(t->vocab);
  free(t->vocab_scores);
  free(t->sorted_vocab);
}

char *decode(Tokenizer *t, int prev_token, int token) {
  char *piece = t->vocab[token];
  // following BOS (128000) token, sentencepiece decoder strips any leading
  // whitespace (see PR #89)
  if (prev_token == 128000 && piece[0] == ' ') {
    piece++;
  }
  // careful, some tokens designate raw bytes, and look like e.g. '<0x01>'
  // parse this and convert and return the actual byte
  unsigned char byte_val;
  if (sscanf(piece, "<0x%02hhX>", &byte_val) == 1) {
    piece = (char *)t->byte_pieces + byte_val * 2;
  }
  return piece;
}

void safe_printf(char *piece) {
  // piece might be a raw byte token, and we only want to print printable chars
  // or whitespace because some of the other bytes can be various control codes,
  // backspace, etc.
  if (piece == NULL) {
    return;
  }
  if (piece[0] == '\0') {
    return;
  }
  if (piece[1] == '\0') {
    unsigned char byte_val = piece[0];
    if (!(isprint(byte_val) || isspace(byte_val))) {
      return; // bad byte, don't print it
    }
  }
  printf("%s", piece);
}

int str_lookup(char *str, TokenIndex *sorted_vocab, int vocab_size) {
  // efficiently find the perfect match for str in vocab, return its index or -1
  // if not found
  TokenIndex tok = {.str = str}; // acts as the key to search for
  TokenIndex *res = bsearch(&tok, sorted_vocab, vocab_size, sizeof(TokenIndex),
                            compare_tokens);
  return res != NULL ? res->id : -1;
}

void encode(Tokenizer *t, char *text, int8_t bos, int8_t eos, int *tokens,
            int *n_tokens) {
  // encode the string text (input) into an upper-bound preallocated tokens[]
  // array bos != 0 means prepend the BOS token (=1), eos != 0 means append the
  // EOS token (=2)
  if (text == NULL) {
    fprintf(stderr, "cannot encode NULL text\n");
    exit(EXIT_FAILURE);
  }

  if (t->sorted_vocab == NULL) {
    // lazily malloc and sort the vocabulary
    t->sorted_vocab = malloc(t->vocab_size * sizeof(TokenIndex));
    for (int i = 0; i < t->vocab_size; i++) {
      t->sorted_vocab[i].str = t->vocab[i];
      t->sorted_vocab[i].id = i;
    }
    qsort(t->sorted_vocab, t->vocab_size, sizeof(TokenIndex), compare_tokens);
  }

  // create a temporary buffer that will store merge candidates of always two
  // consecutive tokens *2 for concat, +1 for null terminator +2 for UTF8 (in
  // case max_token_length is 1)
  char *str_buffer = malloc((t->max_token_length * 2 + 1 + 2) * sizeof(char));
  size_t str_len = 0;

  // start at 0 tokens
  *n_tokens = 0;

  // add optional BOS (=128000) token, if desired
  if (bos)
    tokens[(*n_tokens)++] = 128000;

  // regex to force splits from the Meta Llama 3 repo
  // (https://github.com/meta-llama/llama3/blob/main/llama/tokenizer.py):
  const char *normal_regex =
      "(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\\p{L}\\p{N}]?\\p{L}+|\\p{N}{1,3}| "
      "?[^\\s\\p{L}\\p{N}]+[\r\n]*|\\s*[\r\n]+|\\s+(?!\\S)|\\s+";
  // regex for special tokens ex. <|eot_id|>, <|start_header_id|> etc
  // in the tiktoken code its just all of the specail tokens "or"ed together
  // (https://github.com/openai/tiktoken/blob/main/src/lib.rs#L441)
  // TODO: add this in tokenizer export
  const char *special_regex =
      "<\\|begin_of_text\\|>|<\\|end_of_text\\|>|<\\|start_header_id\\|>|<\\|"
      "end_header_id\\|>|<\\|eot_id\\|>|<\\|reserved_special_token_([0-9]|[1-9]"
      "[0-9]|1[0-9][0-9]|2[0-4][0-9]|250)\\|>";

  const char *error;
  int erroffset;
  pcre *re_special = pcre_compile(special_regex, 0, &error, &erroffset, NULL);
  pcre *re_normal =
      pcre_compile(normal_regex, PCRE_UTF8 | PCRE_UCP | PCRE_CASELESS, &error,
                   &erroffset, NULL);

  if (re_special == NULL || re_normal == NULL) {
    fprintf(stderr, "Failed to compile regex: %s\n", error);
    exit(EXIT_FAILURE);
  }

  size_t idx = 0;
  size_t text_len = strlen(text);

  // inspired from the tiktoken code:
  // https://github.com/openai/tiktoken/blob/main/src/lib.rs#L216
  while (idx < text_len) {
    int ovector[512];
    int special_match = pcre_exec(re_special, NULL, text + idx, text_len - idx,
                                  0, 0, ovector, 512);
    int special_match_len = ovector[1] - ovector[0];

    size_t end = (special_match >= 0) ? idx + ovector[0] : text_len;

    // proces the tokens up to the start of the next special token, or end if
    // there is none
    while (idx < end) {
      int normal_match =
          pcre_exec(re_normal, NULL, text + idx, end - idx, 0, 0, ovector, 512);
      if (normal_match < 0)
        break;

      size_t normal_match_len = ovector[1] - ovector[0];
      char matched_str[normal_match_len + 1];
      strncpy(matched_str, text + idx, normal_match_len);
      matched_str[normal_match_len] = '\0';

      int token_id = str_lookup(matched_str, t->sorted_vocab, t->vocab_size);

      // if the split already forms a token, dont run BPE and just use it
      if (token_id != -1) {
        tokens[(*n_tokens)++] = token_id;
      } else {
        // BPE
        int split_tokens[1024];
        int split_n_tokens = 0;
        char *sequence = matched_str;

        strcpy(str_buffer, sequence);

        // Okay UTF-8 time. This will get messy. Here is the reference from
        // Wikipedia: Code point ↔ UTF-8 conversion First code point	Last
        // code point	Byte 1	Byte 2	Byte 3	Byte 4 U+0000	U+007F 0xxxxxxx
        // U+0080	U+07FF	    110xxxxx	10xxxxxx
        // U+0800	U+FFFF	    1110xxxx	10xxxxxx	10xxxxxx
        // U+10000	U+10FFFF    11110xxx	10xxxxxx	10xxxxxx
        // 10xxxxxx process the raw (UTF-8) byte sequence of the input string
        size_t str_len = 0;
        for (char *c = sequence; *c != '\0'; c++) {
          // reset buffer if the current byte is ASCII or a leading byte
          // 0xC0 is 11000000, so (*c & 0xC0) keeps the first 2 bits and zeros
          // the rest 0x80 is 10000000 in UTF-8, all continuation bytes start
          // with "10" in first two bits so in English this is: "if this byte is
          // not a continuation byte"
          if ((*c & 0xC0) != 0x80) {
            // this byte must be either a leading byte (11...) or an ASCII char
            // (0x...)
            // => reset our location, as we're starting a new UTF-8 codepoint
            str_len = 0;
          }

          // append the current byte to the buffer
          str_buffer[str_len++] =
              *c; // ++ is post-increment, incremented after this line
          str_buffer[str_len] = '\0';

          // while the next character is a continuation byte, continue appending
          // but if there are too many of them, just stop to avoid overruning
          // str_buffer size.
          if ((*(c + 1) & 0xC0) == 0x80 && str_len < 4) {
            continue;
          }
          // ok c+1 is not a continuation byte, so we've read in a full
          // codepoint
          int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);
          if (id != -1) {
            // we found this codepoint in vocab, add it as a token
            split_tokens[split_n_tokens++] = id;
          } else {
            // byte_fallback encoding: just encode each byte as a token
            for (int j = 0; j < str_len; j++) {
              split_tokens[split_n_tokens++] = (unsigned char)str_buffer[j];
            }
          }
          str_len =
              0; // protect against a sequence of stray UTF8 continuation bytes
        }

        // merge the best consecutive pair each iteration, according the scores
        // in vocab_scores
        while (1) {
          float best_score = 1e10;
          int best_id = -1;
          int best_idx = -1;

          for (int j = 0; j < split_n_tokens - 1; j++) {
            // check if we can merge the pair (tokens[i], tokens[i+1])
            sprintf(str_buffer, "%s%s", t->vocab[split_tokens[j]],
                    t->vocab[split_tokens[j + 1]]);
            int id = str_lookup(str_buffer, t->sorted_vocab, t->vocab_size);

            if (id != -1 && t->vocab_scores[id] < best_score) {
              // this merge pair exists in vocab! record its score and position
              best_score = t->vocab_scores[id];
              best_id = id;
              best_idx = j;
            }
          }

          if (best_idx == -1) {
            break; // we couldn't find any more pairs to merge, so we're done
          }

          // merge the consecutive pair (best_idx, best_idx+1) into new token
          // best_id
          split_tokens[best_idx] = best_id;
          // delete token at position best_idx+1, shift the entire sequence back
          // 1
          for (int j = best_idx + 1; j < split_n_tokens - 1; j++) {
            split_tokens[j] = split_tokens[j + 1];
          }
          split_n_tokens--; // token length decreased
        }

        // add the tokens from this split to the output tokens sequence
        for (int j = 0; j < split_n_tokens; j++) {
          tokens[(*n_tokens)++] = split_tokens[j];
        }
      }
      // move position past this matched sequence
      idx += normal_match_len;
    }

    // now add the special token if one was found
    if (special_match >= 0) {
      char matched_str[special_match_len + 1];
      strncpy(matched_str, text + idx, special_match_len);
      matched_str[special_match_len] = '\0';

      int special_token_id =
          str_lookup(matched_str, t->sorted_vocab, t->vocab_size);
      if (special_token_id != -1) {
        tokens[(*n_tokens)++] = special_token_id;
      }

      idx += special_match_len;
    }
  }

  // add optional EOS (=128001) token, if desired
  if (eos)
    tokens[(*n_tokens)++] = 128001;

  free(str_buffer);
  pcre_free(re_special);
  pcre_free(re_normal);
}

// ----------------------------------------------------------------------------
// The Sampler, which takes logits and returns a sampled token
// sampling can be done in a few ways: greedy argmax, sampling, top-p sampling

typedef struct {
  float prob;
  int index;
} ProbIndex; // struct used when sorting probabilities during top-p sampling

typedef struct {
  int vocab_size;
  ProbIndex *probindex; // buffer used in top-p sampling
  float temperature;
  float topp;
  unsigned long long rng_state;
} Sampler;

int sample_argmax(float *probabilities, int n) {
  // return the index that has the highest probability
  int max_i = 0;
  float max_p = probabilities[0];
  for (int i = 1; i < n; i++) {
    if (probabilities[i] > max_p) {
      max_i = i;
      max_p = probabilities[i];
    }
  }
  return max_i;
}

int sample_mult(float *probabilities, int n, float coin) {
  // sample index from probabilities (they must sum to 1!)
  // coin is a random number in [0, 1), usually from random_f32()
  float cdf = 0.0f;
  for (int i = 0; i < n; i++) {
    cdf += probabilities[i];
    if (coin < cdf) {
      return i;
    }
  }
  return n - 1; // in case of rounding errors
}

int compare(const void *a, const void *b) {
  ProbIndex *a_ = (ProbIndex *)a;
  ProbIndex *b_ = (ProbIndex *)b;
  if (a_->prob > b_->prob)
    return -1;
  if (a_->prob < b_->prob)
    return 1;
  return 0;
}

int sample_topp(float *probabilities, int n, float topp, ProbIndex *probindex,
                float coin) {
  // top-p sampling (or "nucleus sampling") samples from the smallest set of
  // tokens that exceed probability topp. This way we never sample tokens that
  // have very low probabilities and are less likely to go "off the rails".
  // coin is a random number in [0, 1), usually from random_f32()

  int n0 = 0;
  // quicksort indices in descending order of probabilities
  // values smaller than (1 - topp) / (n - 1) cannot be part of the result
  // so for efficiency we crop these out as candidates before sorting
  const float cutoff = (1.0f - topp) / (n - 1);
  for (int i = 0; i < n; i++) {
    if (probabilities[i] >= cutoff) {
      probindex[n0].index = i;
      probindex[n0].prob = probabilities[i];
      n0++;
    }
  }
  qsort(probindex, n0, sizeof(ProbIndex), compare);

  // truncate the list where cumulative probability exceeds topp
  float cumulative_prob = 0.0f;
  int last_idx = n0 - 1; // in case of rounding errors consider all elements
  for (int i = 0; i < n0; i++) {
    cumulative_prob += probindex[i].prob;
    if (cumulative_prob > topp) {
      last_idx = i;
      break; // we've exceeded topp by including last_idx
    }
  }

  // sample from the truncated list
  float r = coin * cumulative_prob;
  float cdf = 0.0f;
  for (int i = 0; i <= last_idx; i++) {
    cdf += probindex[i].prob;
    if (r < cdf) {
      return probindex[i].index;
    }
  }
  return probindex[last_idx].index; // in case of rounding errors
}

void build_sampler(Sampler *sampler, int vocab_size, float temperature,
                   float topp, unsigned long long rng_seed) {
  sampler->vocab_size = vocab_size;
  sampler->temperature = temperature;
  sampler->topp = topp;
  sampler->rng_state = rng_seed;
  // buffer only used with nucleus sampling; may not need but it's ~small
  sampler->probindex = malloc(sampler->vocab_size * sizeof(ProbIndex));
}

void free_sampler(Sampler *sampler) { free(sampler->probindex); }

unsigned int random_u32(unsigned long long *state) {
  // xorshift rng: https://en.wikipedia.org/wiki/Xorshift#xorshift.2A
  *state ^= *state >> 12;
  *state ^= *state << 25;
  *state ^= *state >> 27;
  return (*state * 0x2545F4914F6CDD1Dull) >> 32;
}
float random_f32(unsigned long long *state) { // random float32 in [0,1)
  return (random_u32(state) >> 8) / 16777216.0f;
}

int sample(Sampler *sampler, float *logits) {
  // sample the token given the logits and some hyperparameters
  int next;
  if (sampler->temperature == 0.0f) {
    // greedy argmax sampling: take the token with the highest probability
    next = sample_argmax(logits, sampler->vocab_size);
  } else {
    // apply the temperature to the logits
    for (int q = 0; q < sampler->vocab_size; q++) {
      logits[q] /= sampler->temperature;
    }
    // apply softmax to the logits to get the probabilities for next token
    softmax(logits, sampler->vocab_size);
    // flip a (float) coin (this is our source of entropy for sampling)
    float coin = random_f32(&sampler->rng_state);
    // we sample from this distribution to get the next token
    if (sampler->topp <= 0 || sampler->topp >= 1) {
      // simply sample from the predicted probability distribution
      next = sample_mult(logits, sampler->vocab_size, coin);
    } else {
      // top-p (nucleus) sampling, clamping the least likely tokens to zero
      next = sample_topp(logits, sampler->vocab_size, sampler->topp,
                         sampler->probindex, coin);
    }
  }
  return next;
}

// ----------------------------------------------------------------------------
// utilities: time

long time_in_ms() {
  // return time in milliseconds, for benchmarking the model speed
  struct timespec time;
  clock_gettime(CLOCK_REALTIME, &time);
  return time.tv_sec * 1000 + time.tv_nsec / 1000000;
}

// ----------------------------------------------------------------------------
// generation loop

void generate(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
              char *prompt, int steps) {
  char *empty_prompt = "";
  if (prompt == NULL) {
    prompt = empty_prompt;
  }

  // encode the (string) prompt into tokens sequence
  int num_prompt_tokens = 0;
  int *prompt_tokens = (int *)malloc((strlen(prompt) + 3) *
                                     sizeof(int)); // +3 for '\0', ?BOS, ?EOS
  encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
  if (num_prompt_tokens < 1) {
    fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
    exit(EXIT_FAILURE);
  }

  // start the main loop
  long start =
      0;    // used to time our code, only initialized after first iteration
  int next; // will store the next token in the sequence
  int token = prompt_tokens[0]; // kick off with the first token in the prompt
  int pos = 0;                  // position in the sequence
  while (pos < steps) {

    // forward the transformer to get logits for the next token
    float *logits = forward(transformer, token, pos);

    // advance the state state machine
    if (pos < num_prompt_tokens - 1) {
      // if we are still processing the input prompt, force the next prompt
      // token
      next = prompt_tokens[pos + 1];
    } else {
      // otherwise sample the next token from the logits
      next = sample(sampler, logits);
    }
    pos++;

    // data-dependent terminating condition: the BOS (=1) token delimits
    // sequences
    if (next == 1) {
      break;
    }

    // print the token as string, decode it with the Tokenizer object
    char *piece = decode(tokenizer, token, next);
    safe_printf(piece); // same as printf("%s", piece), but skips "unsafe" bytes
    fflush(stdout);
    token = next;

    // init the timer here because the first iteration can be slower
    if (start == 0) {
      start = time_in_ms();
    }
  }
  printf("\n");

  // report achieved tok/s (pos-1 because the timer starts after first
  // iteration)
  if (pos > 1) {
    long end = time_in_ms();
    fprintf(stderr, "achieved tok/s: %f\n",
            (pos - 1) / (double)(end - start) * 1000);
  }

  free(prompt_tokens);
}

void trace_teacher_force(Transformer *transformer, Tokenizer *tokenizer,
                         char *prompt, int steps) {
  if (prompt == NULL) {
    prompt = "";
  }

  int num_prompt_tokens = 0;
  int *prompt_tokens =
      (int *)malloc((strlen(prompt) + 3) * sizeof(int));
  encode(tokenizer, prompt, 1, 0, prompt_tokens, &num_prompt_tokens);
  if (num_prompt_tokens < 1) {
    fprintf(stderr, "something is wrong, expected at least 1 prompt token\n");
    exit(EXIT_FAILURE);
  }

  int limit = num_prompt_tokens;
  if (steps > 0 && steps < limit) {
    limit = steps;
  }
  if (limit > transformer->config.seq_len) {
    limit = transformer->config.seq_len;
  }

  uint64_t kv_digest = 1469598103934665603ULL;
  for (int pos = 0; pos < limit; pos++) {
    int token = prompt_tokens[pos];
    trace_reset_record(pos, token);
    rprobe_position=pos;
    float *logits = forward(transformer, token, pos);
    kv_digest = trace_hash_bytes(kv_digest, (const unsigned char *)logits,
                                 transformer->config.vocab_size * sizeof(float));
  }
  printf("KVPROFILE tokens=%d processed=%d logits_hash=%llu\n",
         num_prompt_tokens, limit, (unsigned long long)kv_digest);
  free(prompt_tokens);
}

void read_stdin(const char *guide, char *buffer, size_t bufsize) {
  // read a line from stdin, up to but not including \n
  printf("%s", guide);
  if (fgets(buffer, bufsize, stdin) != NULL) {
    size_t len = strlen(buffer);
    if (len > 0 && buffer[len - 1] == '\n') {
      buffer[len - 1] = '\0'; // strip newline
    }
  }
}

// ----------------------------------------------------------------------------
// chat loop
// I manually inspected the tokens for a few chat conversations compared to
// python reference and that seemed ok, but this was not thoroughly tested and
// is not safely implemented, it's more a proof of concept atm.

void chat(Transformer *transformer, Tokenizer *tokenizer, Sampler *sampler,
          char *cli_user_prompt, char *cli_system_prompt, int steps) {

  // buffers for reading the system prompt and user prompt from stdin
  // you'll notice they are soomewhat haphazardly and unsafely set atm
  char system_prompt[512];
  char user_prompt[512];
  char *rendered_prompt = NULL;
  int num_prompt_tokens = 0;
  int *prompt_tokens = NULL;
  int user_idx;

  long start =
      0; // used to time our code, only initialized after first iteration
  // start the main loop
  int8_t user_turn = 1; // user starts
  int next;             // will store the next token in the sequence
  int token;            // stores the current token to feed into the transformer
  int prev_token;
  int pos = 0; // position in the sequence
  while (pos < steps) {

    // when it is the user's turn to contribute tokens to the dialog...
    if (user_turn) {
      // get the (optional) system prompt at position 0
      if (pos == 0) {
        // at position 0, the user can also contribute a system prompt
        if (cli_system_prompt == NULL) {
          // system prompt was not passed in, attempt to get it from stdin
          read_stdin("Enter system prompt (optional): ", system_prompt,
                     sizeof(system_prompt));
        } else {
          // system prompt was passed in, use it
          snprintf(system_prompt, sizeof(system_prompt), "%s",
                   cli_system_prompt);
        }
      }
      // get the user prompt
      const char *active_user_prompt = user_prompt;
      if (pos == 0 && cli_user_prompt != NULL) {
        // user prompt for position 0 was passed in, use it
        active_user_prompt = cli_user_prompt;
      } else {
        // otherwise get user prompt from stdin
        read_stdin("User: ", user_prompt, sizeof(user_prompt));
      }
      // render user/system prompts into the Llama 3 Chat schema
      // https://www.llama.com/docs/model-cards-and-prompt-formats/meta-llama-3/
      const char *render_template = NULL;
      int has_system_prompt = pos == 0 && system_prompt[0] != '\0';
      if (has_system_prompt) {
        render_template =
            "<|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|><|start_"
            "header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|"
            ">assistant<|end_header_id|>";
      } else {
        render_template =
            "<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_"
            "header_id|>assistant<|end_header_id|>";
      }
      int rendered_len = has_system_prompt
                             ? snprintf(NULL, 0, render_template, system_prompt,
                                        active_user_prompt)
                             : snprintf(NULL, 0, render_template,
                                        active_user_prompt);
      if (rendered_len < 0) {
        fprintf(stderr, "failed to render chat prompt\n");
        exit(EXIT_FAILURE);
      }
      rendered_prompt = (char *)malloc((size_t)rendered_len + 1);
      if (rendered_prompt == NULL) {
        fprintf(stderr, "malloc failed for rendered chat prompt\n");
        exit(EXIT_FAILURE);
      }
      if (has_system_prompt) {
        snprintf(rendered_prompt, (size_t)rendered_len + 1, render_template,
                 system_prompt, active_user_prompt);
      } else {
        snprintf(rendered_prompt, (size_t)rendered_len + 1, render_template,
                 active_user_prompt);
      }
      free(prompt_tokens);
      prompt_tokens =
          (int *)malloc(((size_t)rendered_len + 3) * sizeof(int));
      if (prompt_tokens == NULL) {
        fprintf(stderr, "malloc failed for chat prompt tokens\n");
        exit(EXIT_FAILURE);
      }
      // encode the rendered prompt into tokens
      encode(tokenizer, rendered_prompt, 1, 0, prompt_tokens,
             &num_prompt_tokens);
      free(rendered_prompt);
      rendered_prompt = NULL;
      user_idx = 0; // reset the user index
      user_turn = 0;
      printf("Assistant: ");
    }

    // determine the token to pass into the transformer next
    if (user_idx < num_prompt_tokens) {
      // if we are still processing the input prompt, force the next prompt
      // token
      token = prompt_tokens[user_idx++];
    } else {
      // otherwise use the next token sampled from previous turn
      token = next;
    }
    // <|eot_id|> (=128009) token ends the Assistant turn
    if ((token == 128009 || token == 128001) && user_idx == num_prompt_tokens) {
      user_turn = 1;
    }

    // forward the transformer to get logits for the next token
    float *logits = forward(transformer, token, pos);
    next = sample(sampler, logits);
    pos++;
    if (user_idx >= num_prompt_tokens && next != 128009 && next != 128001 &&
        next != 128006) {
      // the Assistant is responding, so print its output
      char *piece = decode(tokenizer, token, next);
      safe_printf(
          piece); // same as printf("%s", piece), but skips "unsafe" bytes
      fflush(stdout);
      // init the timer here because the first iteration can be slower
      if (start == 0) {
        start = time_in_ms();
      }
    }
    if (user_idx >= num_prompt_tokens && next == 128009 || next == 128001) {
      printf("\n");
    }
  }
  printf("\n");
  // report achieved tok/s (pos-1 because the timer starts after first
  // iteration)
  if (pos > 1) {
    long end = time_in_ms();
    fprintf(stderr, "achieved tok/s: %f\n",
            (pos - 1) / (double)(end - start) * 1000);
  }
  free(prompt_tokens);
}

// ----------------------------------------------------------------------------
// CLI, include only if not testing
#ifndef TESTING

void error_usage() {
  fprintf(stderr, "Usage:   run <checkpoint> [options]\n");
  fprintf(stderr, "Example: run model.bin -n 256 -i \"Once upon a time\"\n");
  fprintf(stderr, "Options:\n");
  fprintf(stderr, "  -t <float>  temperature in [0,inf], default 1.0\n");
  fprintf(stderr, "  -p <float>  p value in top-p (nucleus) sampling in [0,1] "
                  "default 0.9\n");
  fprintf(stderr, "  -s <int>    random seed, default time(NULL)\n");
  fprintf(stderr, "  -n <int>    number of steps to run for, default 256. 0 = "
                  "max_seq_len\n");
  fprintf(stderr, "  -i <string> input prompt\n");
  fprintf(stderr, "  -z <string> optional path to custom tokenizer\n");
  fprintf(stderr,
          "  -m <string> mode: generate|chat|trace|qkvprofile, default: "
          "generate\n");
  fprintf(stderr, "  -y <string> (optional) system prompt in chat mode\n");
  fprintf(stderr, "  -d <string> trace dump path in trace mode\n");
  fprintf(stderr, "  -r <string> prompt/profile id in qkvprofile mode\n");
  fprintf(stderr, "  -l <int>    trace layer, default 27\n");
  fprintf(stderr, "  -k <int>    trace top-k logits count, default 5\n");
  fprintf(stderr, "  -g <string> KV fake-quant scale table CSV\n");
  fprintf(stderr, "  -b <int>    KV fake-quant bit width, default 8\n");
  fprintf(stderr, "  -a <string> activation fake-quant table CSV\n");
  fprintf(stderr, "  -c <string> RMSNorm compute-quant table CSV\n");
  fprintf(stderr,
          "  -I <string> RMSNorm RTL operator config CSV (fixed 1/size, "
          "epsilon alignment, rsqrt LUT)\n");
  fprintf(stderr,
          "  -u <string> Q/K/V static input scale table CSV, one scale per "
          "layer\n");
  fprintf(stderr,
          "  -U <string> FFN static input scale table CSV, one scale per "
          "layer\n");
  fprintf(stderr,
          "  -q <string> Q/K/V fixed bridge Q-format table CSV, per "
          "layer/projection\n");
  fprintf(stderr,
          "  -A <int>    Q/K/V signed accumulator storage bit width before "
          "fp32 scale\n");
  fprintf(stderr,
          "  -R <string> residual-add fixed16 alignment table CSV, per layer\n");
  fprintf(stderr,
          "  -O <string> RoPE fixed16 table CSV, per layer/stage\n");
  fprintf(stderr,
          "  -P <string> RoPE fixed16 mode: "
          "all|inputs|factors|products|outputs|inputs_outputs|"
          "factors_products, default all\n");
  fprintf(stderr,
          "  -S <string> attention-score fixed-point table CSV, per "
          "layer/stage\n");
  fprintf(stderr,
          "  -T <string> attention-score fixed-point mode: "
          "all|inputs|products|accumulator|scale|output|"
          "accumulator_output|products_accumulator_output, default all\n");
  fprintf(stderr,
          "  -X <string> Softmax fixed-point table CSV, per layer/stage\n");
  fprintf(stderr,
          "  -Y <string> Softmax fixed-point mode: "
          "all|row_max|shifted_score|exp_output|sum_exp|"
          "reciprocal_sum|probability_output, default probability_output\n");
  fprintf(stderr,
          "  -V <string> weighted-sum fixed-point table CSV, per "
          "layer/stage\n");
  fprintf(stderr,
          "  -W <string> weighted-sum fixed-point mode: "
          "all|products|accumulator|output|accumulator_output|"
          "products_accumulator_output, default all\n");
  fprintf(stderr,
          "  -M <string> Wo static input scale table CSV, one scale per "
          "layer\n");
  fprintf(stderr,
          "  -N <string> Wo fixed-point table CSV, per layer/stage\n");
  fprintf(stderr,
          "  -E <string> Wo fixed-point mode: "
          "all|accumulator|output|accumulator_output, default all\n");
  fprintf(stderr,
          "  -F <string> FFN fixed-point table CSV, per layer/stage\n");
  fprintf(stderr,
          "  -H <string> FFN fixed-point mode: "
          "all|w1w3|silu|w2|w1w3_silu|silu_w2, default all\n");
  fprintf(stderr,
          "  -G <string> final RMSNorm compute-quant table CSV\n");
  fprintf(stderr,
          "  -J <string> classifier fixed-point table CSV\n");
  fprintf(stderr,
          "  -L <string> classifier fixed-point mode: "
          "all|accumulator|output|accumulator_output, default all\n");
  exit(EXIT_FAILURE);
}

int main(int argc, char *argv[]) {
  encoder_load();
  atexit(encoder_write);
  atexit(kv_recalibration_write);
  atexit(rprobe_write);
  atexit(bprobe_write);

  // default parameters
  char *checkpoint_path = NULL; // e.g. out/model.bin
  char *tokenizer_path = "tokenizer.bin";
  float temperature =
      1.0f; // 0.0 = greedy deterministic. 1.0 = original. don't set higher
  float topp =
      0.9f; // top-p in nucleus sampling. 1.0 = off. 0.9 works well, but slower
  int steps = 256;                 // number of steps to run for
  char *prompt = NULL;             // prompt string
  unsigned long long rng_seed = 0; // seed rng with time by default
  char *mode = "generate";         // generate|chat
  char *system_prompt =
      NULL; // the (optional) system prompt to use in chat mode
  char *trace_path = NULL;
  char *profile_id = "prompt";
  int trace_layer = 27;
  int trace_topk = 5;
  char *kv_fakeq_scale_path = NULL;
  int kv_fakeq_bits = 8;
  char *act_fakeq_table_path = NULL;
  char *rmsnorm_computeq_table_path = NULL;
  char *rmsnorm_rtl_config_path = NULL;
  char *qkv_static_input_scale_path = NULL;
  char *ffn_static_input_scale_path = NULL;
  char *qkv_fixed_bridge_table_path = NULL;
  int qkv_accumulator_store_bits = 0;
  char *residual_addq_table_path = NULL;
  char *rope_fixedq_table_path = NULL;
  char *rope_fixedq_mode = "all";
  char *attention_score_fixedq_table_path = NULL;
  char *attention_score_fixedq_mode = "all";
  char *softmax_fixedq_table_path = NULL;
  char *softmax_fixedq_mode = "probability_output";
  char *weighted_sum_fixedq_table_path = NULL;
  char *weighted_sum_fixedq_mode = "all";
  char *wo_static_input_scale_path = NULL;
  char *wo_fixedq_table_path = NULL;
  char *wo_fixedq_mode = "all";
  char *ffn_fixedq_table_path = NULL;
  char *ffn_fixedq_mode = "all";
  char *final_rmsnorm_computeq_table_path = NULL;
  char *classifier_fixedq_table_path = NULL;
  char *classifier_fixedq_mode = "all";

  // poor man's C argparse so we can override the defaults above from the
  // command line
  if (argc >= 2) {
    checkpoint_path = argv[1];
  } else {
    error_usage();
  }
  for (int i = 2; i < argc; i += 2) {
    // do some basic validation
    if (i + 1 >= argc) {
      error_usage();
    } // must have arg after flag
    if (argv[i][0] != '-') {
      error_usage();
    } // must start with dash
    if (strlen(argv[i]) != 2) {
      error_usage();
    } // must be -x (one dash, one letter)
    // read in the args
    if (argv[i][1] == 't') {
      temperature = atof(argv[i + 1]);
    } else if (argv[i][1] == 'p') {
      topp = atof(argv[i + 1]);
    } else if (argv[i][1] == 's') {
      rng_seed = atoi(argv[i + 1]);
    } else if (argv[i][1] == 'n') {
      steps = atoi(argv[i + 1]);
    } else if (argv[i][1] == 'i') {
      prompt = argv[i + 1];
    } else if (argv[i][1] == 'z') {
      tokenizer_path = argv[i + 1];
    } else if (argv[i][1] == 'm') {
      mode = argv[i + 1];
    } else if (argv[i][1] == 'y') {
      system_prompt = argv[i + 1];
    } else if (argv[i][1] == 'd') {
      trace_path = argv[i + 1];
    } else if (argv[i][1] == 'r') {
      profile_id = argv[i + 1];
    } else if (argv[i][1] == 'l') {
      trace_layer = atoi(argv[i + 1]);
    } else if (argv[i][1] == 'k') {
      trace_topk = atoi(argv[i + 1]);
    } else if (argv[i][1] == 'g') {
      kv_fakeq_scale_path = argv[i + 1];
    } else if (argv[i][1] == 'b') {
      kv_fakeq_bits = atoi(argv[i + 1]);
    } else if (argv[i][1] == 'a') {
      act_fakeq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'c') {
      rmsnorm_computeq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'I') {
      rmsnorm_rtl_config_path = argv[i + 1];
    } else if (argv[i][1] == 'u') {
      qkv_static_input_scale_path = argv[i + 1];
    } else if (argv[i][1] == 'U') {
      ffn_static_input_scale_path = argv[i + 1];
    } else if (argv[i][1] == 'q') {
      qkv_fixed_bridge_table_path = argv[i + 1];
    } else if (argv[i][1] == 'A') {
      qkv_accumulator_store_bits = atoi(argv[i + 1]);
    } else if (argv[i][1] == 'R') {
      residual_addq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'O') {
      rope_fixedq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'P') {
      rope_fixedq_mode = argv[i + 1];
    } else if (argv[i][1] == 'S') {
      attention_score_fixedq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'T') {
      attention_score_fixedq_mode = argv[i + 1];
    } else if (argv[i][1] == 'X') {
      softmax_fixedq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'Y') {
      softmax_fixedq_mode = argv[i + 1];
    } else if (argv[i][1] == 'V') {
      weighted_sum_fixedq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'W') {
      weighted_sum_fixedq_mode = argv[i + 1];
    } else if (argv[i][1] == 'M') {
      wo_static_input_scale_path = argv[i + 1];
    } else if (argv[i][1] == 'N') {
      wo_fixedq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'E') {
      wo_fixedq_mode = argv[i + 1];
    } else if (argv[i][1] == 'F') {
      ffn_fixedq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'H') {
      ffn_fixedq_mode = argv[i + 1];
    } else if (argv[i][1] == 'G') {
      final_rmsnorm_computeq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'J') {
      classifier_fixedq_table_path = argv[i + 1];
    } else if (argv[i][1] == 'L') {
      classifier_fixedq_mode = argv[i + 1];
    } else {
      error_usage();
    }
  }

  // parameter validation/overrides
  if (rng_seed <= 0)
    rng_seed = (unsigned int)time(NULL);
  if (temperature < 0.0)
    temperature = 0.0;
  if (topp < 0.0 || 1.0 < topp)
    topp = 0.9;
  if (steps < 0)
    steps = 0;
  if (trace_topk < 1)
    trace_topk = 1;
  if (trace_topk > TRACE_TOPK_MAX)
    trace_topk = TRACE_TOPK_MAX;

  // build the Transformer via the model .bin file
  Transformer transformer;
  build_transformer(&transformer, checkpoint_path);
  if (steps == 0 || steps > transformer.config.seq_len)
    steps = transformer.config.seq_len; // override to ~max length
  if (kv_fakeq_scale_path != NULL) {
    kv_fakeq_load_scale_table(kv_fakeq_scale_path, transformer.config.n_layers,
                              kv_fakeq_bits);
  }
  if (act_fakeq_table_path != NULL) {
    act_fakeq_load_table(act_fakeq_table_path, transformer.config.n_layers);
  }
  if (rmsnorm_computeq_table_path != NULL) {
    rmsnorm_computeq_load_table(rmsnorm_computeq_table_path,
                                transformer.config.n_layers);
  }
  if (rmsnorm_rtl_config_path != NULL) {
    if (rmsnorm_computeq_table_path == NULL) {
      fprintf(stderr,
              "RMSNorm RTL config requires the per-layer Q-format table via "
              "-c\n");
      exit(EXIT_FAILURE);
    }
    rmsnorm_rtl_load_config(rmsnorm_rtl_config_path);
  }
  if (qkv_static_input_scale_path != NULL) {
    qkv_static_input_scale_load_table(qkv_static_input_scale_path,
                                      transformer.config.n_layers);
  }
  if (ffn_static_input_scale_path != NULL) {
    ffn_static_input_scale_load_table(ffn_static_input_scale_path,
                                      transformer.config.n_layers);
  }
  combined_prepare(&transformer);
  integer_group_prepare(&transformer);
  qk_prepare();
  rope_prepare();
  attention_prepare(transformer.config.n_layers, transformer.config.seq_len, transformer.config.dim * transformer.config.n_kv_heads / transformer.config.n_heads);
  soft_prepare();
  wv_prepare(transformer.config.seq_len);
  wo13_prepare();
  wo_direct_prepare();
  wo14_prepare(&transformer); res15_prepare(); h17_prepare(); atexit(h17_finish); if(!wo14_mode)abort();
  if (qkv_fixed_bridge_table_path != NULL) {
    qkv_fixed_bridge_load_table(qkv_fixed_bridge_table_path,
                                transformer.config.n_layers);
  }
  if (qkv_accumulator_store_bits > 0) {
    qkv_accumulator_store_set_bits(qkv_accumulator_store_bits);
  }
  if (residual_addq_table_path != NULL) {
    residual_addq_load_table(residual_addq_table_path,
                             transformer.config.n_layers);
  }
  if (rope_fixedq_table_path != NULL) {
    rope_fixedq_load_table(rope_fixedq_table_path,
                            transformer.config.n_layers);
    rope_fixedq_set_mode(rope_fixedq_mode);
  }
  if (attention_score_fixedq_table_path != NULL) {
    attention_score_fixedq_load_table(attention_score_fixedq_table_path,
                                      transformer.config.n_layers);
    attention_score_fixedq_set_mode(attention_score_fixedq_mode);
  }
  if (softmax_fixedq_table_path != NULL) {
    softmax_fixedq_load_table(softmax_fixedq_table_path,
                              transformer.config.n_layers);
    softmax_fixedq_set_mode(softmax_fixedq_mode);
    softmax_fixedq_validate_loaded_rows(transformer.config.n_layers);
  }
  if (weighted_sum_fixedq_table_path != NULL) {
    weighted_sum_fixedq_load_table(weighted_sum_fixedq_table_path,
                                   transformer.config.n_layers);
    weighted_sum_fixedq_set_mode(weighted_sum_fixedq_mode);
    weighted_sum_fixedq_validate_loaded_rows(transformer.config.n_layers);
  }
  if (wo_static_input_scale_path != NULL) {
    wo_static_input_scale_load_table(wo_static_input_scale_path,
                                     transformer.config.n_layers);
  }
  if (wo_fixedq_table_path != NULL) {
    wo_fixedq_load_table(wo_fixedq_table_path, transformer.config.n_layers);
    wo_fixedq_set_mode(wo_fixedq_mode);
    wo_fixedq_validate_loaded_rows(transformer.config.n_layers);
  }
  if (ffn_fixedq_table_path != NULL) {
    ffn_fixedq_load_table(ffn_fixedq_table_path, transformer.config.n_layers);
    ffn_fixedq_set_mode(ffn_fixedq_mode);
    ffn_fixedq_validate_loaded_rows(transformer.config.n_layers);
  }
  if (final_rmsnorm_computeq_table_path != NULL) {
    final_rmsnorm_computeq_load_table(final_rmsnorm_computeq_table_path);
  }
  if (classifier_fixedq_table_path != NULL) {
    classifier_fixedq_load_table(classifier_fixedq_table_path);
    classifier_fixedq_set_mode(classifier_fixedq_mode);
    classifier_fixedq_validate_loaded_rows();
  }

  // build the Tokenizer via the tokenizer .bin file
  Tokenizer tokenizer;
  build_tokenizer(&tokenizer, tokenizer_path, transformer.config.vocab_size);

  // build the Sampler
  Sampler sampler;
  build_sampler(&sampler, transformer.config.vocab_size, temperature, topp,
                rng_seed);

  // run!
  if (strcmp(mode, "generate") == 0) {
    generate(&transformer, &tokenizer, &sampler, prompt, steps);
  } else if (strcmp(mode, "chat") == 0) {
    chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
  } else if (strcmp(mode, "trace") == 0) {
    if (trace_path == NULL || prompt == NULL) {
      fprintf(stderr, "trace mode requires -d <trace_path> and -i <prompt>\n");
      error_usage();
    }
    TRACE.enabled = 1;
    TRACE.layer = trace_layer;
    TRACE.topk = trace_topk;
    TRACE.file = fopen(trace_path, "w");
    if (TRACE.file == NULL) {
      fprintf(stderr, "failed to open trace path: %s\n", trace_path);
      exit(EXIT_FAILURE);
    }
    trace_teacher_force(&transformer, &tokenizer, prompt, steps);
    fclose(TRACE.file);
    TRACE.file = NULL;
  } else if (strcmp(mode, "kvprofile") == 0) {
    trace_teacher_force(&transformer, &tokenizer, prompt, steps);
  } else if (strcmp(mode, "qkvprofile") == 0) {
    if (trace_path == NULL || prompt == NULL) {
      fprintf(stderr,
              "qkvprofile mode requires -d <trace_path> and -i <prompt>\n");
      error_usage();
    }
    QKV_PROFILE.enabled = 1;
    strncpy(QKV_PROFILE.prompt_id, profile_id,
            sizeof(QKV_PROFILE.prompt_id) - 1);
    QKV_PROFILE.prompt_id[sizeof(QKV_PROFILE.prompt_id) - 1] = '\0';
    QKV_PROFILE.file = fopen(trace_path, "w");
    if (QKV_PROFILE.file == NULL) {
      fprintf(stderr, "failed to open QKV profile path: %s\n", trace_path);
      exit(EXIT_FAILURE);
    }
    trace_teacher_force(&transformer, &tokenizer, prompt, steps);
    fclose(QKV_PROFILE.file);
    QKV_PROFILE.file = NULL;
    QKV_PROFILE.enabled = 0;
  } else {
    fprintf(stderr, "unknown mode: %s\n", mode);
    error_usage();
  }

  // memory and file handles cleanup
  free_sampler(&sampler);
  free_tokenizer(&tokenizer);
  free_transformer(&transformer);
  return 0;
}
#endif

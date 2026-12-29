/* Per-step trace fields and the old experiment switches. A declaration here does not
 * activate a computation. The CLI and loader tables select the path. */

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


/* Validate the edition and arguments, map weights, load numeric tables, then dispatch
 * to long_chat. The Python runner supplies paths relative to the repository root. */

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

#include "driver.h"

#include "edition.h"
int main(int argc, char *argv[]) {
  require_edition(argc, argv);
  long_entry(argc, argv);
  encoder_load();
  atexit(encoder_write);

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

  /* The controller launches C with the project root as its working directory,
   * regardless of where the command was typed. */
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
    /* The article and demo path enters long_chat, not the inherited interactive console. */
    long_chat(&transformer, &tokenizer, &sampler, prompt, system_prompt, steps);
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

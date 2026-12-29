/* direct24_kv10: reject a different Wo path, cache width or coefficient bank before
 * allocating the model. Paths come from decoder/configs/direct24_kv10.json. Files are
 * resolved from the project root, not a user home directory. */
static void require_edition(int argc, char **argv) {
  static const struct { const char *key, *value; } binding[] = {
    {"RUNQ_ATTENTION_INTEGER_TABLE", "decoder/params/kv10/attention.csv"},
    {"RUNQ_C26_TABLE", "decoder/params/shared/classifier.bin"},
    {"RUNQ_EMB16_COEFFICIENTS", "decoder/params/shared/embedding.bin"},
    {"RUNQ_F18_FORMAT", "decoder/params/direct24/ffn18.txt"},
    {"RUNQ_F25_TABLE", "decoder/params/direct24/final_norm.txt"},
    {"RUNQ_FIXED_ENCODER_TABLE", "decoder/params/shared/input_reciprocal.csv"},
    {"RUNQ_KV24_TABLE", "decoder/params/shared/kv24.csv"},
    {"RUNQ_KV27_BITS", "10"},
    {"RUNQ_KV27_TABLE", "decoder/params/shared/kv_writer.csv"},
    {"RUNQ_QK_TABLE", "decoder/params/shared/qk.csv"},
    {"RUNQ_R21_FORMAT", "decoder/params/shared/ffn_residual.txt"},
    {"RUNQ_R22_BITS", "40"},
    {"RUNQ_R22_MASK", "3"},
    {"RUNQ_RES15_FORMAT", "decoder/params/shared/attention_residual.txt"},
    {"RUNQ_ROPE_LUT", "decoder/params/shared/rope8192.bin"},
    {"RUNQ_S19_TABLE", "decoder/params/direct24/silu.bin"},
    {"RUNQ_SOFTMAX_INTEGER_TABLE", "decoder/params/shared/softmax.bin"},
    {"RUNQ_W20_COEFFICIENTS", "decoder/params/shared/w2.bin"},
    {"RUNQ_W20_FORMAT", "decoder/params/direct24/w2.txt"},
    {"RUNQ_WEIGHTED_V_TABLE", "decoder/params/kv10/weighted_v.csv"},
    {"RUNQ_WO14_MODE", "direct24"},
    {"RUNQ_WO14_TABLE", "decoder/params/direct24/wo.bin"},
    {"RUNQ_WO_STATIC_TABLE", "decoder/params/shared/wo_reciprocal.csv"},
  };
  for (size_t j = 0; j < sizeof binding / sizeof binding[0]; ++j) {
    const char *value = getenv(binding[j].key);
    if (!value || strcmp(value, binding[j].value) != 0) {
      fprintf(stderr, "direct24_kv10: expected %s=%s\n", binding[j].key, binding[j].value);
      exit(2);
    }
  }
  if (strcmp(long_arg(argc, argv, "-b"), "10"))
    long_error("direct24_kv10: expected -b 10");
  if (strcmp(long_arg(argc, argv, "-g"), "decoder/params/kv10/kv.csv"))
    long_error("direct24_kv10: expected -g decoder/params/kv10/kv.csv");
  if (strcmp(long_arg(argc, argv, "-c"), "decoder/params/shared/rms.csv"))
    long_error("direct24_kv10: expected -c decoder/params/shared/rms.csv");
  if (strcmp(long_arg(argc, argv, "-I"), "decoder/params/shared/rms_integer.csv"))
    long_error("direct24_kv10: expected -I decoder/params/shared/rms_integer.csv");
  if (strcmp(long_arg(argc, argv, "-u"), "decoder/params/shared/qkv.csv"))
    long_error("direct24_kv10: expected -u decoder/params/shared/qkv.csv");
  if (strcmp(long_arg(argc, argv, "-U"), "decoder/params/shared/ffn.csv"))
    long_error("direct24_kv10: expected -U decoder/params/shared/ffn.csv");
}

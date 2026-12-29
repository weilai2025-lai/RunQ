/* long_entry renders one chat turn. long_step feeds the previous token and its
 * absolute position to forward; long_emit decodes only visible output. */

#ifndef RUNQ_LONG_CONTEXT_DRIVER_H
#define RUNQ_LONG_CONTEXT_DRIVER_H
#include "loop.h"
#include "../diagnostics/accel_ranges.h"

/* Included immediately before the copied main(), after the original tokenizer,
 * Transformer and Sampler definitions. No arithmetic or parameter loader is
 * replaced. Preflight runs BEFORE the expensive model/coefficients allocation. */
static int *long_prompt;
static LongLoop long_state;

static void long_error(const char *message) {
  fprintf(stderr, "LONG_CONTEXT_ERROR: %s\n", message);
  exit(2);
}

static const char *long_arg(int argc, char **argv, const char *key) {
  for (int i = 2; i + 1 < argc; i += 2)
    if (!strcmp(argv[i], key)) return argv[i + 1];
  long_error("missing required command argument");
  return NULL;
}

static void long_report(const char *phase) {
  const char *path = getenv("RUNQ_LONG_REPORT");
  if (!path) long_error("RUNQ_LONG_REPORT is required");
  size_t length = strlen(path) + 5;
  char *temp = malloc(length);
  if (!temp) long_error("report allocation failed");
  snprintf(temp, length, "%s.tmp", path);
  FILE *f = fopen(temp, "w");
  if (!f) long_error("cannot write progress report");
  fprintf(f, "{\"phase\":\"%s\",\"context_capacity\":%d,"
          "\"prompt_tokens\":%d,\"max_new_tokens\":%d,"
          "\"prompt_tokens_processed\":%d,\"forward_calls\":%d,"
          "\"last_forward_position\":%d,\"generated_tokens\":%d,"
          "\"visible_tokens\":%d,\"stop_reason\":\"%s\",\"prompt_ids\":[",
          phase, long_state.capacity, long_state.prompt_count,
          long_state.max_new, long_state.prompt_processed,
          long_state.forward_count, long_state.last_position,
          long_state.generated_count, long_state.visible_count,
          long_state.stop ? long_state.stop : "running");
  for (int i = 0; i < long_state.prompt_count; i++)
    fprintf(f, "%s%d", i ? "," : "", long_prompt[i]);
  fputs("],\"generated_ids\":[", f);
  for (int i = 0; i < long_state.generated_count; i++)
    fprintf(f, "%s%d", i ? "," : "", long_state.generated[i]);
  fputs("]}\n", f);
  if (fclose(f) || rename(temp, path)) long_error("cannot commit progress report");
  free(temp);
}

static void long_entry(int argc, char **argv) {
  if (argc < 2 || argc % 2) long_error("invalid argument list");
  if (strcmp(long_arg(argc, argv, "-m"), "chat") ||
      strcmp(long_arg(argc, argv, "-t"), "0"))
    long_error("only the frozen greedy chat configuration is supported");
  const char *budget = getenv("RUNQ_LONG_MAX_NEW_TOKENS");
  char *end = NULL;
  long count = budget ? strtol(budget, &end, 10) : -1;
  if (!budget || !*budget || *end || count < 0 || count > 8192)
    long_error("max-new-tokens must be an integer from 0 through 8192");
  long_state.max_new = (int)count;
  long_state.last_position = -1;

  /* The checkpoint header is sufficient for tokenization and capacity checks.
   * Reading these 36 bytes does not load or copy the checkpoint weights. */
  uint32_t magic = 0, version = 0;
  Config config;
  FILE *model = fopen(argv[1], "rb");
  if (!model || fread(&magic, 4, 1, model) != 1 ||
      fread(&version, 4, 1, model) != 1 ||
      fread(&config, sizeof(config), 1, model) != 1)
    long_error("cannot read checkpoint header");
  fclose(model);
  if (magic != 0x616b3432 || version != 2 || config.dim != 3072 ||
      config.n_layers != 28 || config.n_heads != 24 ||
      config.n_kv_heads != 8 || config.vocab_size != 128256 || config.seq_len < 8192)
    long_error("checkpoint is not the frozen RunQ model");
  long_state.capacity = 8192;
  if (strcmp(long_arg(argc, argv, "-n"), "8192"))
    long_error("the copy requires -n 8192; answer budget is separate");

  const char *path = getenv("RUNQ_LONG_PROMPT_FILE");
  FILE *f = path ? fopen(path, "rb") : NULL;
  if (!f) long_error("cannot open prompt file");
  if (fseek(f, 0, SEEK_END)) long_error("cannot size prompt file");
  long bytes = ftell(f);
  if (bytes <= 0 || bytes > 1048576) long_error("prompt must be 1 byte to 1 MiB");
  rewind(f);
  char *prompt = malloc((size_t)bytes + 1);
  if (!prompt || fread(prompt, 1, (size_t)bytes, f) != (size_t)bytes)
    long_error("cannot read complete prompt");
  fclose(f);
  if (memchr(prompt, 0, (size_t)bytes)) long_error("NUL byte in prompt");
  prompt[bytes] = 0;
  const char *system = long_arg(argc, argv, "-y");
  if (strlen(system) >= 512) long_error("system prompt exceeds inherited limit");
  /* Byte-identical to Experiment 27's FIRST chat turn, including the absence
   * of a trailing newline after the assistant header. No content is cropped. */
  const char *with_system = "<|start_header_id|>system<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>";
  const char *without_system = "<|start_header_id|>user<|end_header_id|>\n\n%s<|eot_id|><|start_header_id|>assistant<|end_header_id|>";
  int n = *system ? snprintf(NULL, 0, with_system, system, prompt)
                  : snprintf(NULL, 0, without_system, prompt);
  if (n < 0) long_error("cannot render prompt");
  char *rendered = malloc((size_t)n + 1);
  long_prompt = malloc(((size_t)n + 3) * sizeof(int));
  if (!rendered || !long_prompt) long_error("tokenization allocation failed");
  if (*system) snprintf(rendered, (size_t)n + 1, with_system, system, prompt);
  else snprintf(rendered, (size_t)n + 1, without_system, prompt);
  Tokenizer tokenizer;
  build_tokenizer(&tokenizer, (char *)long_arg(argc, argv, "-z"), config.vocab_size);
  encode(&tokenizer, rendered, 1, 0, long_prompt, &long_state.prompt_count);
  free_tokenizer(&tokenizer);
  free(rendered);
  free(prompt);
  if (!long_budget_ok(long_state.prompt_count, long_state.max_new, 8192)) {
    long_state.stop = "context_budget_exceeded";
    long_report("rejected_before_model_load");
    long_error("full prompt plus reserved answer exceeds 8192; nothing was truncated");
  }
  long_report("preflight_passed");
  fprintf(stderr, "LONG_CONTEXT: prompt=%d reserved_answer=%d capacity=8192\n",
          long_state.prompt_count, long_state.max_new);
  if (getenv("RUNQ_LONG_PREFLIGHT")) {
    free(long_prompt);
    exit(0);
  }
}

typedef struct {
  Transformer *model;
  Tokenizer *tokenizer;
  Sampler *sampler;
} LongContext;

static double run_clock(void){
  struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
  return t.tv_sec + t.tv_nsec * 1e-9;
}
static double first_start;
static int long_step(void *opaque, int token, int pos) {
  LongContext *c = opaque;
  const char *policy=getenv("RUNQ_ACCEL_SKIP_PREFILL_CLASSIFIER");
  /* Skip a vocabulary sweep only while another prompt ID is already known. Still update
   * K and V for this position. */
  accel_ranges_register();
  accel_skip_classifier=policy && !strcmp(policy,"1") && pos+1<long_state.prompt_count;
  double started=accel_now();
  float *logits=forward(c->model,token,pos);
  double elapsed=accel_now()-started;
  int next=accel_skip_classifier?0:sample(c->sampler,logits);
  const char *path=getenv("RUNQ_ACCEL_TRACE");
  if(path){
    static FILE *trace;
    if(!trace){trace=fopen(path,"w");if(!trace)abort();}
    uint64_t kh=1469598103934665603ULL,vh=kh;
    for(int l=0;l<28;l++){
      size_t offset=((size_t)l*8192+pos)*1024;
      kh=f25_hash(kh,attention_k_codes+offset,1024*sizeof(int16_t));
      vh=f25_hash(vh,wv_cache+offset,1024*sizeof(int16_t));
    }
    uint64_t hidden=f25_hash(1469598103934665603ULL,i23_next,sizeof(i23_next));
    uint64_t norm=f25_hash(1469598103934665603ULL,f25_code[F25_OUTPUT],sizeof(f25_code[F25_OUTPUT]));
    fprintf(trace,"%d %d %d %d %llu %llu %llu %llu %.9f\n",pos,token,next,
      !accel_skip_classifier,(unsigned long long)kh,(unsigned long long)vh,
      (unsigned long long)hidden,(unsigned long long)norm,elapsed);
    fflush(trace);
  }
  if(pos==0) first_start=started;
  if(pos+1==long_state.prompt_count)
    fprintf(stderr,"FIRST %.9f %.9f\n",run_clock()-first_start,run_clock());
  return next;
}
static void long_emit(void *opaque, int previous, int token) {
  LongContext *c = opaque;
  safe_printf(decode(c->tokenizer, previous, token));
  fflush(stdout);
}
static void long_progress(void *opaque, const LongLoop *s) {
  (void)opaque;
  long_report(s->stop ? "finished" : "inference");
}
static void long_chat(Transformer *model, Tokenizer *tokenizer, Sampler *sampler,
                      char *unused_prompt, char *unused_system, int steps) {
  (void)unused_prompt; (void)unused_system;
  if (steps != 8192 || model->config.seq_len != 8192)
    long_error("runtime capacity disagrees with preflight");
  LongContext context = {model, tokenizer, sampler};
  long_report("inference");
  int status = long_loop(&long_state, long_prompt, &context,
                         long_step, long_emit, long_progress);
  long_report("finished");
  free(long_prompt);
  if (status) long_error("inference controller failed");
}
#endif

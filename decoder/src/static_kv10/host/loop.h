/* Consume supplied prompt IDs before feeding predictions back. The last prompt
 * position predicts the first answer ID. End tokens count toward the generation
 * budget. */

#ifndef RUNQ_LONG_CONTEXT_LOOP_H
#define RUNQ_LONG_CONTEXT_LOOP_H

/* This controller is independent of numerical kernels. Tests replace only the
 * forward callback; production calls the frozen Experiment 27 forward/sample.
 * A prediction made at the last prompt position is the FIRST answer token.
 * Earlier predictions must never replace any part of the supplied prompt. */
typedef struct {
  int prompt_count, max_new, capacity;
  int prompt_processed, forward_count, last_position;
  int generated_count, visible_count, generated[8192];
  const char *stop;
} LongLoop;

typedef int (*LongStep)(void *, int, int);
typedef void (*LongEmit)(void *, int, int);
typedef void (*LongProgress)(void *, const LongLoop *);

static int long_budget_ok(int prompt_count, int max_new, int capacity) {
  return capacity > 0 && capacity <= 8192 && prompt_count > 0 &&
         max_new >= 0 && prompt_count <= capacity &&
         max_new <= capacity - prompt_count;
}

static int long_loop(LongLoop *s, const int *prompt, void *context,
                     LongStep step, LongEmit emit, LongProgress progress) {
  s->last_position = -1;
  if (!long_budget_ok(s->prompt_count, s->max_new, s->capacity)) {
    s->stop = "context_budget_exceeded";
    return 2;
  }
  int token = prompt[0];
  for (int pos = 0; pos < s->capacity; ++pos) {
    int next = step(context, token, pos);
    s->last_position = pos;
    s->forward_count++;
    if (pos < s->prompt_count) s->prompt_processed++;
    if (next < 0 || next >= 128256) {
      s->stop = "invalid_prediction";
      return 3;
    }
    if (pos + 1 < s->prompt_count) {
      if (progress && s->prompt_processed % 32 == 0) progress(context, s);
      token = prompt[pos + 1];
      continue;
    }
    if (!s->max_new) {
      s->stop = "prefill_only";
      break;
    }
    s->generated[s->generated_count++] = next;
    if (next == 128009 || next == 128001) {
      s->stop = next == 128009 ? "end_of_turn" : "end_of_text";
      break;
    }
    if (next >= 128000) {
      s->stop = "unexpected_special_token";
      break;
    }
    emit(context, token, next);
    s->visible_count++;
    if (s->generated_count == s->max_new) {
      s->stop = "max_new_tokens";
      break;
    }
    token = next;
    if (progress && s->generated_count % 16 == 0) progress(context, s);
  }
  if (!s->stop) s->stop = "context_exhausted";
  if (progress) progress(context, s);
  return 0;
}
#endif

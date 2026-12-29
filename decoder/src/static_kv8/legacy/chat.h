/* Historical interactive console. For measured prompts, follow host/driver.h instead
 * of this interactive loop. */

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


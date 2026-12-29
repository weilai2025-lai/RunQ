/* Split text, merge byte pairs and map pieces to IDs using the matching vocabulary.
 * Decode reverses this for visible tokens only. This is CPU-side text processing. */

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
        int split_tokens[normal_match_len + 1];
        int split_n_tokens = 0;
        char *sequence = matched_str;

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


/* Load K and V scales for this payload width. The loader name predates the integer
 * writer; follow kv24_write for the actual stored value. */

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


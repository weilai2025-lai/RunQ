/* Requantize mean square and evaluate the reciprocal square root from the supplied
 * coefficient table. The signed exponent adjustment precedes output clipping. */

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

/* The table index follows normalization of the argument. Keep the exponent correction
 * paired with the lookup result. */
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


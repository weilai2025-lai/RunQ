#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>

/* Offline only: match the frozen FP32 coefficient calculation before encoding. */
int main(int argc, char **argv) {
  if (argc != 3) return 2;
  int bits = atoi(argv[1]);
  if (bits != 0 && bits != 16 && bits != 24 && bits != 32) return 2;
  FILE *file = fopen(argv[2], "wb");
  if (!file) return 2;
  for (int pos = 0; pos < 8192; pos++) for (int d = 0; d < 128; d += 2) {
    float freq = 1.0f / powf(500000.0f, d / 128.0f);
    float angle = pos * freq;
    float values[2] = {cosf(angle), sinf(angle)};
    for (int k = 0; k < 2; k++) {
      uint32_t raw;
      if (bits) raw = (uint32_t)(int32_t)llround(ldexp((double)values[k], bits - 2));
      else memcpy(&raw, &values[k], sizeof(raw));
      int bytes = bits ? bits / 8 : 4;
      for (int b = 0; b < bytes; b++) if (fputc((raw >> (8*b)) & 255, file) == EOF) return 2;
    }
  }
  return fclose(file) ? 2 : 0;
}

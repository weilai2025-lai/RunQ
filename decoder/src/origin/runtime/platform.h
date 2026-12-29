/* Original RunQ: grouped int8 weights, dynamically encoded inputs and floating group
 * scaling. */
/* The original RunQ comparison path. No fixed-point configuration is selected in this
 * tree. */

#include <ctype.h>
#include <fcntl.h>
#include <math.h>
#include <pcre.h> // for regex splits in tokenizer
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined _WIN32
#include "win.h"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
// ----------------------------------------------------------------------------
// Globals
int GS = 0; // group size global for quantization of the weights


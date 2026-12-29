/* static_kv10 | KV10 | Re-encode the weighted-V result once using the layer
 * reciprocal. Multiply the int8 input by int8 weights; select c.int8 (U0.32). */
/* Host libraries, memory mapping and thread dispatch. GS is read from the checkpoint;
 * kernels require a 64-weight group. */

#include <ctype.h>
#include <fcntl.h>
#include <inttypes.h>
#include <math.h>
#include <pcre.h> // for regex splits in tokenizer
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "accel.h"
#if defined _WIN32
#include "win.h"
#else
#include <sys/mman.h>
#include <unistd.h>
#endif
// ----------------------------------------------------------------------------
// Globals
int GS = 0; // group size global for quantization of the weights


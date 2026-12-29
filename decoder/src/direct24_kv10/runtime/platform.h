/* direct24_kv10 | KV10 | Keep the signed 24-bit weighted-V code and its fraction.
 * Bypass the int8 encoder; select c.direct (U0.24) for the int8 weight groups. */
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


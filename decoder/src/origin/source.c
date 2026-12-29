/* Original RunQ: grouped int8 weights, dynamically encoded inputs and floating group
 * scaling. */
/* Compile this file only. Header order follows C type dependencies, not token
 * execution. Read forward.h for the data path, host/driver.h for a turn, and the
 * local README for a guided tour. No other decoder edition is included. */

#include "runtime/platform.h"
#include "model/state.h"
#include "projection/encode.h"
#include "model/checkpoint.h"
#include "math/reference.h"

/* One token, all layers. */
#include "forward.h"

/* Text input, output selection and host entry. */
#include "host/tokenizer.h"
#include "host/sampling.h"
#include "legacy/generation.h"
#include "legacy/chat.h"
#include "host/main.h"

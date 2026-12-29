/* Declaration order for the attention pipeline. The shared planes pass scores,
 * probabilities and weighted-V codes between headers. See forward.h for execution
 * order. */

#include "../projection/combined_scale.h"
#include "../attention/kv_cache27.h"
#include "../projection/qk_fixed_output.h"
static int softmax_integer_enabled;
static int32_t softmax_score_codes[24][8192];
#include "../attention/attention_integer.h"
static uint32_t weighted_v_weight_codes[24][8192];
#include "../attention/softmax_integer.h"
static int32_t wo13_codes[3072];
#include "../attention/weighted_v_integer.h"
#include "../attention/attention_heads.h"
#include "../wo/wo_static_runtime.h"
#include "../diagnostics/wo_direct24_probe.h"

#include "../wo/wo_fixed14_runtime.h"
#include "../attention/rope_integer.h"
#include "../projection/integer_group_sum.h"


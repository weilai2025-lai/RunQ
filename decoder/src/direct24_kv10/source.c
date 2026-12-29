/* direct24_kv10 | KV10 | Keep the signed 24-bit weighted-V code and its fraction.
 * Bypass the int8 encoder; select c.direct (U0.24) for the int8 weight groups. */
/* Compile this file only. Header order follows C type dependencies, not token
 * execution. Read forward.h for the data path, host/driver.h for a turn, and the
 * local README for a guided tour. No other decoder edition is included. */

#if !defined(__APPLE__) || !defined(__aarch64__) || !defined(__ARM_FEATURE_DOTPROD)
#error "RunQ needs native Apple Silicon and ARM dot products. Use python3 runq.py build --config direct24_kv10."
#endif
#ifndef RUNQ_ACCEL_NEON_DOT32
#define RUNQ_ACCEL_NEON_DOT32 1
#endif

#include "runtime/platform.h"
#include "diagnostics/state.h"
#include "loaders/activation_scales.h"
#include "legacy/qkv_residual.h"
#include "legacy/rope.h"
#include "legacy/attention.h"
#include "legacy/softmax.h"
#include "legacy/weighted_sum.h"
#include "legacy/wo.h"
#include "legacy/feed_forward.h"
#include "legacy/classifier.h"
#include "math/rounding.h"
#include "norm/rsqrt.h"
#include "legacy/stage_probes.h"
#include "loaders/rmsnorm.h"
#include "legacy/activation.h"
#include "loaders/cache.h"
#include "diagnostics/statistics.h"
#include "diagnostics/reports.h"
#include "model/state.h"
#include "projection/encode.h"
#include "model/checkpoint.h"
#include "legacy/normalization.h"
#include "norm/rmsnorm.h"
#include "legacy/softmax_reference.h"
#include "flow/attention_modules.h"
#include "legacy/matmul.h"
#include "flow/output_modules.h"
#include "legacy/qkv_probe.h"
#include "legacy/wo_probe.h"
#include "legacy/ffn_probe.h"
#include "legacy/logit_probe.h"

/* One token, all layers. */
#include "forward.h"

/* Text input, output selection and host entry. */
#include "host/tokenizer.h"
#include "host/sampling.h"
#include "legacy/generation.h"
#include "legacy/chat.h"
#include "host/main.h"

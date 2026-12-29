# direct24_kv10 · C walkthrough

[繁體中文](README.zh-TW.md) · [RunQ](../../../README.md) · [Interactive map](https://weilai2025-lai.github.io/RunQ/#code/direct24_kv10) · [JSON](../../configs/direct24_kv10.json) · [RTL](../../../rtl/INDEX.md)

Start in [forward.h](forward.h) to see one token cross 28 layers. [source.c](source.c) is the only file to compile. Its include order resolves C declarations; it is not the execution order.

**KV10 · Direct 24-bit, U0.24**. Write K and V with their own layer scales. KV10 uses codes from -511 to +511. Feed weighted-V codes directly to Wo. With mode 2 the int8 encoder is skipped. Read c.direct as U0.24 in direct24/wo.bin and retain the full sum.

Follow the [edition check](host/edition.h) to the [cache tables](../../params/kv10/), [branch tables](../../params/direct24/), and [shared tables](../../params/shared/). The same Q8 file serves all four editions. Each edition has its own source, headers and executable.

## Build just this edition

Use a native Apple Silicon shell, Python 3.10+, C11 Clang and PCRE 1. Run from the repository root. This command neither needs weights nor starts inference.

```sh
python3 runq.py build --config direct24_kv10
```

Output: `work/bin/direct24_kv10`. For a new run, see [model files](../../../ACCESS.md) and [execution](../../../workflow/RUNNING.md).

## Host

| # | Open C | What crosses the boundary | Study |
|---:|:---|:---|:---|
| 01 | [Options and startup](host/main.h#L101) | Validate the edition before allocating the model. |  |
| 02 | [One prompt](host/driver.h#L56) | Read the checkpoint header, render the turn and check the token budget. |  |
| 03 | [Tokenizer](host/tokenizer.h#L119) | Map the complete input string to vocabulary IDs. |  |
| 04 | [Weight views](model/checkpoint.h#L22) | Locate grouped codes and scales. A host pointer is not a hardware port. |  |
| 05 | [Coefficient setup](projection/combined_scale.h#L61) | Prepare QKV and W1/W3 group coefficients before decoding. | [E06](https://weilai2025-lai.github.io/RunQ/#e06) |
| 06 | [Token controller](host/loop.h#L29) | Consume the known prompt before feeding a generated token back. | [E28](https://weilai2025-lai.github.io/RunQ/#e28/direct24) |
| 07 | [One position](host/driver.h#L145) | Send token and position to forward, then emit or continue. | [E28](https://weilai2025-lai.github.io/RunQ/#e28/direct24) |

## Decoder

| # | Open C | What crosses the boundary | Study |
|---:|:---|:---|:---|
| 08 | [One forward pass](forward.h#L4) | Follow the numbered steps in forward.h. The float pointer preserves the RunQ software interface. For RTL, follow i23_next across layer boundaries. When a prediction is needed, the sampler reads c26_next from the integer classifier, not the floating-point copy of the scores. |  |
| 09 | [Embedding](model/embedding16.h#L42) | One token row supplies separate normalization and residual codes. | [E16](https://weilai2025-lai.github.io/RunQ/#e16/direct24) |
| 10 | [Layer entry](residual/interlayer23_path.h#L6) | Align the previous output separately for RMSNorm and the skip path. | [E23](https://weilai2025-lai.github.io/RunQ/#e23/direct24) |
| 11 | [RMSNorm](norm/rmsnorm.h#L11) | Use separate tables for the attention and FFN normalization sites. | [E02](https://weilai2025-lai.github.io/RunQ/#e02) |
| 12 | [Inverse root](norm/rsqrt.h#L44) | Normalize the input to the table and restore its exponent. | [E03](https://weilai2025-lai.github.io/RunQ/#e03) |
| 13 | [Input encoding](projection/fixed_input_encoder.h#L115) | Multiply by the site reciprocal, then round and saturate. | [E05](https://weilai2025-lai.github.io/RunQ/#e05) |
| 14 | [Q, K and V](projection/integer_group_sum.h#L73) | Rescale once per group, accumulate the row, then apply the output grid. | [E07](https://weilai2025-lai.github.io/RunQ/#e07) |

## Attention

| # | Open C | What crosses the boundary | Study |
|---:|:---|:---|:---|
| 15 | [Projection outputs](projection/qk_fixed_output.h#L71) | Hand off Q and K to rotation; keep V on its own grid. | [E08](https://weilai2025-lai.github.io/RunQ/#e08) |
| 16 | [RoPE](attention/rope_integer.h#L125) | Rotate Q and K in pairs using the position-indexed table. | [E09](https://weilai2025-lai.github.io/RunQ/#e09) |
| 17 | [KV write](attention/kv_cache27.h#L80) | Write K and V with their own layer scales. KV10 uses codes from -511 to +511. | [E24](https://weilai2025-lai.github.io/RunQ/#e24/direct24) |
| 18 | [Head schedule](attention/attention_heads.h#L16) | Three query heads read each KV head. Finish all heads before Wo. | [E10](https://weilai2025-lai.github.io/RunQ/#e10) |
| 19 | [Scores](attention/attention_integer.h#L159) | Read cached keys up to the current position and score them against Q. | [E10](https://weilai2025-lai.github.io/RunQ/#e10) |
| 20 | [Softmax](attention/softmax_integer.h#L97) | Turn the valid prefix of score codes into probability codes. | [E11](https://weilai2025-lai.github.io/RunQ/#e11) |
| 21 | [Value reduction](attention/weighted_v_tile.h#L47) | Combine probability codes with the matching V rows. | [E12](https://weilai2025-lai.github.io/RunQ/#e12) |
| 22 | [Weighted V](attention/weighted_v_integer.h#L64) | Commit the signed 24-bit codes that both Wo designs consume. | [E12](https://weilai2025-lai.github.io/RunQ/#e12) |
| 23 | [Wo entrance](forward.h#L118) | Feed weighted-V codes directly to Wo. With mode 2 the int8 encoder is skipped. | [E13](https://weilai2025-lai.github.io/RunQ/#e13/direct24) |
| 24 | [Wo projection](wo/wo_fixed14_runtime.h#L75) | Read c.direct as U0.24 in direct24/wo.bin and retain the full sum. | [E14](https://weilai2025-lai.github.io/RunQ/#e14/direct24) |

## FFN & output

| # | Open C | What crosses the boundary | Study |
|---:|:---|:---|:---|
| 25 | [First residual](residual/residual22.h#L72) | Align Wo and the skip input, then keep a wide copy for the next addition. | [E15](https://weilai2025-lai.github.io/RunQ/#e15/direct24) |
| 26 | [Second RMSNorm](forward.h#L135) | Re-enter RMSNorm with the FFN site parameters. | [E17](https://weilai2025-lai.github.io/RunQ/#e17/direct24) |
| 27 | [W1 and W3](ffn/ffn_output18.h#L76) | Preserve separate fractions for the two gate operands. | [E18](https://weilai2025-lai.github.io/RunQ/#e18/direct24) |
| 28 | [SiLU and gate](ffn/silu19.h#L109) | Interpolate SiLU for W1 and combine it with W3. | [E19](https://weilai2025-lai.github.io/RunQ/#e19/direct24) |
| 29 | [W2](ffn/w2_integer20.h#L84) | Return the gated vector to the hidden dimension. | [E20](https://weilai2025-lai.github.io/RunQ/#e20/direct24) |
| 30 | [Second residual](residual/residual22.h#L91) | Combine the retained first sum with W2 and hand it to the next layer. | [E22](https://weilai2025-lai.github.io/RunQ/#e22/direct24) |
| 31 | [Final RMSNorm](output/final_rmsnorm25.h#L206) | Normalize once after the last layer, not inside the loop. | [E25](https://weilai2025-lai.github.io/RunQ/#e25/direct24) |
| 32 | [Vocabulary ranking](output/classifier26.h#L78) | Compare integer totals. Equal scores keep the earlier vocabulary ID. | [E26](https://weilai2025-lai.github.io/RunQ/#e26/direct24) |
| 33 | [Next token](host/sampling.h#L126) | Return c26_next. The floating logit mirror is not the decision. | [E26](https://weilai2025-lai.github.io/RunQ/#e26/direct24) |
| 34 | [Decode text](host/driver.h#L178) | Decode the chosen ID and advance to the next position. | [E28](https://weilai2025-lai.github.io/RunQ/#e28/direct24) |

## Keep the roles separate

The headers form one C translation unit. Files ending in `.inc` keep the original local scope for optional instrumentation or fallback branches; do not compile them separately. [Diagnostics](diagnostics/) preserve observations, [legacy](legacy/) holds earlier alternatives, and [runtime](runtime/) schedules rows on the host.

For RTL, follow the [memory contract](../../../rtl/MEMORY.md). Map codes to real clocked memories and handshakes. File I/O, host pointers and float probes are not synthesizable data paths.

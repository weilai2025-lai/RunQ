# RunQ · Fixed-point inference for Llama 3.2 3B Instruct

**[Open the interactive handbook](https://weilai2025-lai.github.io/RunQ/)** · [Inspect values](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1) · [Explore the C code](https://weilai2025-lai.github.io/RunQ/#code/static_kv10) · [Get model files](https://weilai2025-lai.github.io/RunQ/#access) · [GitHub Releases](https://github.com/weilai2025-lai/RunQ/releases/tag/v1.0.0)

**English** · [繁體中文](README.zh-TW.md) &nbsp; | &nbsp; [28 experiments](workflow/GUIDE.md) · [Four configurations](#four-configurations) · [C to RTL](rtl/INDEX.md) · [Access](ACCESS.md)

RunQ stores projection weights as 8-bit integers, but the original decoder still uses floating point to combine groups of dot products. This project keeps those weights and follows the computation from a token ID to the next token, replacing each floating-point handoff on the selected path with an explicit fixed-point format, coefficient or lookup.

**New to the work?** Start at [E01](https://weilai2025-lai.github.io/RunQ/#e01). Read the handbook in English or switch to Traditional Chinese without losing your place. No account, model or compiler is required. For offline reading, extract the source archive and open [`docs/index.html`](docs/index.html) with the `docs/` folder intact.

| Start here | What to look for |
|:---|:---|
| [Start at experiment 01](workflow/GUIDE.md#e01) | Encode the same value as a key and a value, then read both back. Each experiment ends with the decision that leads to the next one. |
| [Follow a projection](workflow/GUIDE.md#e07) | A row with 3,072 products becomes 48 group sums. See where the fixed coefficient enters the computation. |
| [See why the decoder branches](workflow/GUIDE.md#e13) | The two paths handle the same attention output differently. E14 then selects the coefficient format for each. |
| [Read the recorded results](#recorded-results) | Compare cache widths on short questions before looking at the 100 reading questions. |
| [Start a hardware module](rtl/INDEX.md) | Follow a Wq row from its file offset to a clocked memory port. The C reference defines the arithmetic. |
| [Work with a coding agent](AGENTS.md) | Give the agent a configuration, layer and operator. Keep model execution and publication opt-in. |

## Four configurations

The attention output projection, **Wo**, receives a 24-bit weighted sum of values. The static branch rounds that vector onto an 8-bit grid before the projection. The direct branch passes the original 24-bit codes to a wider multiplier. Both branches use the same 8-bit Wo weights. The **KV cache** stores keys and values for subsequent tokens. Changing its precision creates two versions of each branch.

| Configuration file | Wo input × weight | Group coefficient | K or V element | Integrated C |
|:---|:---|:---|:---|:---|
| [`static_kv8`](decoder/configs/static_kv8.json) | 8 × 8 bits | U0.32 | 8 bits | [Guide](decoder/src/static_kv8/) · [Forward](decoder/src/static_kv8/forward.h) · [Layers](https://weilai2025-lai.github.io/RunQ/#config/static_kv8/0) · [Wo values](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv8/1?tensor=Wo) |
| [`static_kv10`](decoder/configs/static_kv10.json) | 8 × 8 bits | U0.32 | 10 bits | [Guide](decoder/src/static_kv10/) · [Forward](decoder/src/static_kv10/forward.h) · [Layers](https://weilai2025-lai.github.io/RunQ/#config/static_kv10/0) · [Wo values](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1?tensor=Wo) |
| [`direct24_kv8`](decoder/configs/direct24_kv8.json) | 24 × 8 bits | U0.24 | 8 bits | [Guide](decoder/src/direct24_kv8/) · [Forward](decoder/src/direct24_kv8/forward.h) · [Layers](https://weilai2025-lai.github.io/RunQ/#config/direct24_kv8/0) · [Wo values](https://weilai2025-lai.github.io/RunQ/#explorer/direct24_kv8/1?tensor=Wo) |
| [`direct24_kv10`](decoder/configs/direct24_kv10.json) | 24 × 8 bits | U0.24 | 10 bits | [Guide](decoder/src/direct24_kv10/) · [Forward](decoder/src/direct24_kv10/forward.h) · [Layers](https://weilai2025-lai.github.io/RunQ/#config/direct24_kv10/0) · [Wo values](https://weilai2025-lai.github.io/RunQ/#explorer/direct24_kv10/1?tensor=Wo) |

U0.32 and U0.24 denote unsigned coefficients with 32 and 24 fractional bits. They rescale **group sums**, not the vector entering Wo. Consult the [layer map](decoder/layers.csv) for the selected configuration and layer (0–27). The [binding manifest](decoder/bindings.json) identifies the matching files. The configurations share a checkpoint; they are not four separate model downloads.

**Execution target: a native Apple Silicon Mac (arm64).** The fixed kernels use ARM NEON dot products and macOS dispatch. x86 and Rosetta are unsupported. Choose one [C edition](decoder/README.md) and build it without downloading weights.

## Inspect actual values

Open [Weights & parameters](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1) at Wq, layer 1, row 0. Column 0 holds `-115` (`0x8D`). Select group 0 and then group 1: the **group multipliers** are `96,829` and `81,744`. The heat map shows individual weights; the bar chart shows one multiplier per group. Expand **RTL row image** for the packed word and byte lanes. These are data layouts, not a hardware simulation.

- [Compare all four configurations](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1?view=tables&table=kv) at the same layer. Switch modules for formats, scales, reciprocal codes, and source records.
- [Inspect lookup tables](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1?view=lut&lut=rope) by index, or by position and frequency pair for RoPE. Each selected entry shows the stored code and decoded value.
- **Without installing anything**, inspect row 0 of every matrix at every layer, all RMSNorm gains, parameter tables and complete lookup banks. **For any other row**, open **Local files** and select the installed RunQ folder or the [extracted release files](ACCESS.md). Reading stays in the browser tab. No model execution or tokenizer is needed.

## Model files

[Llama 3.2 3B Instruct · RunQ Q8](https://github.com/weilai2025-lai/RunQ/releases/tag/v1.0.0) contains two weight volumes and one archive with the tokenizer and five coefficient files. After reviewing and accepting the [license](notices/Llama-3.2-LICENSE.txt) and [use policy](notices/Llama-3.2-USE_POLICY.md), run from the repository root:

```sh
python3 prepare.py release --accept-llama-license
```

This downloads, joins and checks seven files without starting inference. Allow about 7 GiB during installation. Article inputs and keys are separate. See [offline installation and datasets](ACCESS.md).

## Research sequence

[![Four stages from KV storage to the 100-question reading evaluation](docs/workflow-en.svg)](workflow/GUIDE.md)

| Phase | Design decision |
|:---|:---|
| [01 · E01–04](workflow/GUIDE.md#e01) | Use 13 calibration texts to set ranges and 12 other texts to examine rounding and range violations. |
| [02 · E05–12](workflow/GUIDE.md#e05) | Carry integer codes through the projections, RoPE, attention scores, Softmax and the weighted sum of values. [E11](workflow/GUIDE.md#e11) records a retained grid that missed its original peak-error target. |
| [03 · E13–26](workflow/GUIDE.md#e13) | Carry both Wo choices through residual addition, the feed-forward network, normalization and the classifier. |
| [04 · E27–28](workflow/GUIDE.md#e27) | Compare each wider cache with KV8 on the same branch. Evaluate the four retained paths on full articles without tuning on them. |

## Recorded results

On the **20 development questions**, both branches met the core requirement on 13 questions with KV8. At KV10 the static branch reached 16 and the direct branch 15. The direct branch gained three questions but lost one. With KV12 the counts fell to 13 and 12; with KV16 they were 13 and 16. Only KV10 improved both branches over KV8 while adding just two bits per cached element. KV8 remained the control. [Recorded short answers](workflow/short/final.json)

On the **100 reading questions**, each configuration read the same 40 QuALITY and 60 MultiFieldQA-en articles. The last three columns are the human content review. Answer F1 measures word overlap, not the fraction of answers judged correct.

| Configuration | Choice / 40 | Mean Answer F1 / 100 | Correct / 60 | Partial | Wrong |
|:---|---:|---:|---:|---:|---:|
| Original RunQ | 25 | 45.08 | 42 | 9 | 9 |
| Static int8 · KV8 | 23 | 47.31 | 44 | 8 | 8 |
| Static int8 · KV10 | 27 | 44.99 | 44 | 6 | 10 |
| Direct 24-bit · KV8 | 22 | 47.71 | 44 | 6 | 10 |
| Direct 24-bit · KV10 | 26 | 50.14 | 44 | 6 | 10 |

Both branches gained four multiple-choice answers with KV10. On short answers, F1 moved in opposite directions even though all four paths had 44 fully correct responses. This describes the selected questions, not a general accuracy or hardware speed claim. [Study summary](articles/recorded_summary.json) · [500 outcomes](articles/outcomes.json) · [Question manifest](articles/roster.json)

## Reproduction

The reader uses archived measurements. The first command only reads stored evidence. The C examples below require the [Apple Silicon toolchain](workflow/RUNNING.md); generating answers also requires the [model files](ACCESS.md).

```sh
python3 runq.py replay --step 14
```

```sh
python3 runq.py build --config static_kv10
python3 runq.py demo --config static_kv10 --name first-demo
python3 runq.py stages --step 13 --case 12 --name clubs
```

For article inputs, numerical probes and the optional full selected-path run, see [Reproduction guide](workflow/RUNNING.md). The pipeline applies the recorded choices; it neither repeats every rejected sweep nor automatically reassigns human ratings. New outputs stay under `work/`. Keep the archived evidence unchanged.

## Scope and attribution

Wei In Lai · Northwestern University · Built with Llama.

The [included RunQ source](decoder/upstream/runq.c) belongs to the [llama2.c](https://github.com/karpathy/llama2.c) lineage. [Original evaluation path](decoder/src/origin/source.c) · [Notices](Notice.txt) · [Access and redistribution](ACCESS.md). The fixed-point path is a software reference for future RTL. The included SystemVerilog examples are not a synthesized accelerator. Model assets are distributed separately under the Llama terms. The article texts are not distributed.

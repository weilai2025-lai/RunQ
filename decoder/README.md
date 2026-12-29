# Decoder source · 解碼程式

[Handbook](https://weilai2025-lai.github.io/RunQ/#code/static_kv10) · [Home](../README.md) · [繁中首頁](../README.zh-TW.md) · [Parameters](layers.csv) · [C to RTL](../rtl/INDEX.md)

Choose a row. Each folder contains an independent C translation unit, a numbered `forward.h` and local operator headers. Read in execution order, not in compiler include order. All four fixed editions share one Q8 checkpoint, not each other's source files.

挑選一列即可閱讀整個版本。入口檔負責編譯，追蹤資料時從各自的 `forward.h` 開始。4 個固定點版本共用權重，原始碼不需跨目錄拼湊。

| Edition | C guide · 導讀 | Entry | Execution order | Settings |
|:---|:---|:---|:---|:---|
| static_kv8 | [EN](src/static_kv8/README.md) · [繁中](src/static_kv8/README.zh-TW.md) | [source.c](src/static_kv8/source.c) | [forward.h](src/static_kv8/forward.h) | [JSON](configs/static_kv8.json) |
| static_kv10 | [EN](src/static_kv10/README.md) · [繁中](src/static_kv10/README.zh-TW.md) | [source.c](src/static_kv10/source.c) | [forward.h](src/static_kv10/forward.h) | [JSON](configs/static_kv10.json) |
| direct24_kv8 | [EN](src/direct24_kv8/README.md) · [繁中](src/direct24_kv8/README.zh-TW.md) | [source.c](src/direct24_kv8/source.c) | [forward.h](src/direct24_kv8/forward.h) | [JSON](configs/direct24_kv8.json) |
| direct24_kv10 | [EN](src/direct24_kv10/README.md) · [繁中](src/direct24_kv10/README.zh-TW.md) | [source.c](src/direct24_kv10/source.c) | [forward.h](src/direct24_kv10/forward.h) | [JSON](configs/direct24_kv10.json) |
| Original RunQ | [Reference](src/origin/) | [source.c](src/origin/source.c) | [forward.h](src/origin/forward.h) | [JSON](configs/origin.json) |

## Scope · 使用範圍

- **Read:** [34 handoffs per fixed edition](modules.json), [28 experiments](../workflow/GUIDE.md), [archived kernels](../workflow/kernels/) and the [unmodified upstream reference](upstream/runq.c) are separate. The numerical study predates this source reorganization.
- **Compile:** native arm64 macOS on Apple Silicon, C11 Clang, Python 3.10+ and PCRE 1. Use `python3 runq.py build --config direct24_kv8` from the project root. The executable is placed in `work/bin/direct24_kv8`. No x86, Rosetta or Linux target is provided.
- **Run:** follow [model access](../ACCESS.md) and [execution](../workflow/RUNNING.md). Start from the matching configuration JSON, not the bare executable. Never infer a numeric width from a host type or the historical file signature.
- **Map to RTL:** follow the [memory contract](../rtl/MEMORY.md). Preserve arithmetic, stream tags and valid handshakes. A CPU memory map, simulator file read or testbench initialization is not a physical data path.

閱讀與編譯都不需要模型。實際推論只支援原生 Apple Silicon Mac。請使用完整的配置 ID，不要只靠 Wo 分支名稱挑表。歷史實驗保留當時的程式與評讀；4 版導讀是重新整理的原始碼，不代表用整理後的執行檔重新產生過這些結果。

# Original RunQ · 原始對照版

[All editions](../../README.md) · [Settings](../../configs/origin.json) · [Upstream source](../../upstream/runq.c)

The reference keeps integer weight codes and floating group scaling. This is the comparison path, not a fifth fixed-point edition. The configuration supplies the same checkpoint and tokenizer as the four fixed editions.

原版以整數儲存投影權重，組和的縮放仍使用浮點數。它是比較基準，不是第 5 份固定點配置。

| Step · 步驟 | C | Follow · 閱讀重點 |
|:---|:---|:---|
| Startup · 啟動 | [main](host/main.h), [checkpoint](model/checkpoint.h) | Read weights and initialize state · 載入權重與狀態 |
| Input · 輸入 | [driver](host/driver.h), [tokenizer](host/tokenizer.h) | Render one prompt and produce IDs · 組合提示並轉為編號 |
| Prefill · 讀入提示 | [loop](host/loop.h) | Consume every prompt token · 逐一讀取提示詞元 |
| Layer loop · 逐層計算 | [forward](forward.h) | Track the two residuals and cache updates · 追蹤快取與兩次殘差 |
| Arithmetic · 運算 | [encode](projection/encode.h), [reference](math/reference.h) | Compare dynamic group scales with the four fixed paths · 比較動態與預設尺度 |
| Output · 輸出 | [sampling](host/sampling.h) | Choose the largest logit at temperature zero · 溫度為 0 時取最高分 |

Use `python3 runq.py build --config origin` to compile [source.c](source.c) without running inference. Use an Apple Silicon Mac and the [same development environment](../../../workflow/RUNNING.md) as for the fixed editions.

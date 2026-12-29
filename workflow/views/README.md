# Measurement records · 量測資料格式

[Research guide](../GUIDE.md) · [中文導覽](../GUIDE.zh-TW.md) · [Evidence inventory](../evidence/index.json) · [Final C operators](../operators.json)

Each `eNN.json` contains a display-ready subset of a saved study. `rows` provides the plotted points, `tables` any available comparison tables and `archives` the historical provenance. Paths under the old project’s `output/` or `tools/` are **source identifiers**, not commands or missing runtime dependencies. The inventory lists the accompanying records in this edition. Never recalculate model outputs to fill a missing distribution.

每份檔案取自既有量測。要了解每一步為何採用該格式，先看手冊，再追查圖中使用的欄位。`archives` 裡的舊專案路徑只交代來源。不要因某一步沒有完整直方圖，就把極值或平均值當成分布。

| Field | Meaning |
|:---|:---|
| `l` | Zero-based layer unless the exception below applies. |
| `s` | Signal, storage choice, format or test site. |
| `b` | Empty for a shared record, otherwise `static` or `direct24`. |
| `v` | Named statistics for **this** comparison. `mae` is mean absolute error and `peak` is maximum absolute error. A peak in integer codes is not the same as an error in reconstructed values. |
| `n` | Observation count, when saved. `v.samples` can be a smaller, separately paired population. |
| `k`, `h` | If present, the histogram family and archived counts. No histogram is implied by a missing field. |

**Axes.** E16 compares the two embedding destinations by validation text. E23 indexes destination layers. E24 indexes reciprocal bits, E25 indexes validation texts, and E26 indexes fractional bits. E27 compares cache widths at each layer. E28 uses [input metadata](../../articles/roster.json) and [paired outcomes](../../articles/outcomes.json) instead of numerical layer records.

**Label boundaries.** E02–03 range statistics and paired precision traces have different denominators. E13 compares input encoding on static and a local reference on direct; their errors are not a head-to-head ranking. E14 holds each projection input fixed. E15 uses one 29-token trace in the layer chart; the separate summary covers the validation set. A recorded pass is scoped to its test.

| Family | Interpretation |
|:---|:---|
| `codes` | Count at integer code `j − 127`. The two endpoint bins are not clipping counters. |
| `binary` | Separate zero count, plus nonempty pairs `[j,count]`. Interval: [2^(base+j), 2^(base+j+1)). Empty intervals are omitted. |
| `log30`, `log31` | For offset d = 30 or 31, interior bins span [2^(j−d), 2^(j−d+1)). The first bin includes zero and the last is open-ended. |
| `decimal` | Zero is separate. Positive errors end at successive upper bounds from 10⁻⁸ through 10⁻², with a final tail above 10⁻². |

A histogram does not preserve the exact percentile inside a bin. Report either a retained statistic or the **bin upper bound**, not an invented exact value.

層號從 0 起算。E16 以驗證文字為單位，比較嵌入向量送往正規化與殘差的兩路編碼。E23 是接收層；E24、E25、E26 的橫軸依序為倒數位寬、驗證文字編號、係數小數位。E28 改以題目為單位。整數分布的端點不等於截限；由分組頻數估算百分位時，只能標示分組上界。

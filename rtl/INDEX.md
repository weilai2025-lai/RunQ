# From C to RTL · 從程式追到硬體

[Home](../README.md) · [繁體中文](../README.zh-TW.md) · [Memory protocol](MEMORY.md) · [Machine contract](contract.json) · [Address map](checkpoint_layout.json)

**Start with one row, not the whole chip.** Use `static_kv10`, zero-based layer 1, Wq row 0. Keep the C result as a numerical reference. A hardware implementation must explain how the weight, coefficient and activation reach a multiplier on a real device.

**先完成一列。** 範例是 `static_kv10`、從 0 起算的第 1 層、Wq 第 0 列。C 決定數值，硬體另須交代權重、係數和輸入如何在有效的時脈邊緣送到乘法器。本節是設計起點，不是合成報告。

## 1. Follow one row · 追蹤一列

| Boundary | Data and owner |
|:---|:---|
| [Checkpoint](checkpoint_layout.json) → host | Wq starts at byte 419,328,256. Each layer spans 10,027,008 bytes. Layer 1, row 0 begins at byte **429,355,264**. It contains 3,072 signed weight bytes. Its scales start at 429,355,264 + 3,072 × 3,072 = **438,792,448**. These are file offsets, not physical addresses. |
| [Host image](images.py) → DDR | For each of 48 groups, combine the stored scale with the selected layer input scale offline. The image contains 768 words of packed int8 weights and 48 words of U0.32 coefficients. The host maps this 816 × 4 = **3,264-byte** image to device-visible memory. |
| DDR → [tile](runq_tile.sv) | A platform adapter must supply real, ordered transfers to the tile. The descriptor covers 816 words; the last beat belongs to the entire descriptor, not each sub-burst. Do not read an incomplete bank. |
| Tile → [Wq row](runq_wq_row.sv) | A producer must provide 768 words of matching activation codes. Four signed products per word × 16 accepted words form one group. Fetch the corresponding unsigned coefficient, extend it with a leading zero, then add the scaled group to the wide sum. |
| Row → next operator | Hold the signed 64-bit result and its identity until accepted. The row engine ends **before** [Q/K narrowing](../decoder/src/static_kv10/projection/qk_fixed_output.h#L71) and RoPE. |

主機先利用**檔案的位元組偏移**找到權重與尺度，再將整數映像放進裝置可讀的記憶體，取得**匯流排上的位元組位址**。載入片上記憶體後，用的是**本地字索引**：0–767 存權重，768–815 存係數。這 3 種位址不能混用。[完整格式與讀寫時序](MEMORY.md)

The [E07 record](../workflow/evidence/e07/wq-record.json) stores group sums rather than the 3,072 activations. It can illustrate scaling, not serve as a complete stimulus for the dot product. Do not infer the missing activations or assume the new integrated path supplies the same ones.

E07 留下的是各組點積結果，不能反推每個輸入，也不能直接拿組和冒充模擬輸入。需要完整逐位元對照時，請先取得同一次運算的真實輸入與預期輸出。

## 2. Choose the active operator · 確認實際路徑

The experiment number is a history marker. Start from the [configuration](../decoder/configs/) and [active call sites](../workflow/operators.json). Shared helper files can contain branches that are **not** selected. The examples below use static_kv10 except for the direct Wo example. Open the [four C editions](../decoder/README.md) to select a different operator map. The cache width and Wo path are both part of the ID.

| Function in C | RTL responsibility | Data to preserve |
|:---|:---|:---|
| [Embedding](../decoder/src/static_kv10/model/embedding16.h) | Read one vocabulary row and its embedding coefficients. | Token ID, group, output grid |
| [RMSNorm](../decoder/src/static_kv10/norm/rmsnorm.h#L128) · [inverse RMS](../decoder/src/static_kv10/norm/rsqrt.h#L44) | Square, reduce, apply inverse root, gain and rounding. [Table example](runq_rsqrt_table.sv) covers only the synchronous lookup. | Site, layer, mantissa, parity, exponent, gain |
| [Input encoding](../decoder/src/static_kv10/projection/fixed_input_encoder.h#L115) · [group MAC](../decoder/src/static_kv10/projection/integer_group_sum.h#L73) | Use the reciprocal once per input, then a different coefficient at each group boundary. | Sign, accumulator width and fraction |
| [RoPE](../decoder/src/static_kv10/attention/rope_integer.h#L125) · [KV write](../decoder/src/static_kv10/attention/kv_cache27.h#L80) | Rotate Q and K as pairs. Append K and V under separate scales. [KV example](runq_kv_page.sv) is one page, not a complete memory controller. | Position, layer, KV head, plane, valid length |
| [Scores](../decoder/src/static_kv10/attention/attention_integer.h#L159) · [Softmax](../decoder/src/static_kv10/attention/softmax_integer.h#L97) · [weighted V](../decoder/src/static_kv10/attention/weighted_v_integer.h#L64) | Read visible K positions, reduce a row and match each weight with V at the same position. | Causal limit, rounding, matched position |
| [Wo branch](../decoder/src/static_kv10/forward.h#L118) · [static](../decoder/src/static_kv10/wo/wo_fixed14_runtime.h#L75) · [direct](../decoder/src/direct24_kv10/wo/wo_fixed14_runtime.h#L75) | Only mode 1 re-encodes the input. Mode 2 consumes 24-bit codes with their input fraction. | C range checks, static: 22-bit group, 60-bit total; direct: 38-bit group, 68-bit total |
| [Residuals](../decoder/src/static_kv10/residual/residual22.h#L72) · [layer boundary](../decoder/src/static_kv10/residual/interlayer23_path.h#L6) | Align both operands before addition. Keep the skip path separate from the narrowed RMSNorm input. | 40-bit residual and its fraction |
| [W1 and W3](../decoder/src/static_kv10/ffn/ffn_output18.h#L76) · [SiLU](../decoder/src/static_kv10/ffn/silu19.h#L97) · [W2](../decoder/src/static_kv10/ffn/w2_integer20.h#L84) | Interpolate between table entries. Pair the gate with the matching W3 component, not the next one. | Index, remainder, delayed W3; W2 has 128 groups |
| [Final RMSNorm](../decoder/src/static_kv10/output/final_rmsnorm25.h#L206) · [classifier](../decoder/src/static_kv10/output/classifier26.h#L78) | Slice vocabulary rows and reduce scores to the winning token. | Integer ordering; smallest ID on an exact tie |

C 檔案中出現的函式不一定真的執行。例如兩個目錄都能找到 `wo13_quantize`，但只有 `wo14_mode == 1` 才會呼叫它。直接分支使用模式 2，保留 24 位元分量與其小數位。設計前先核對呼叫條件，再決定乘法器和累加器位寬。

## 3. Require evidence · 硬體驗收

1. **Data delivery.** Specify reset, load, ownership, visibility and reload. For an FPGA, demonstrate mapped block RAM or a documented initialized ROM and the actual read port. For an ASIC, provide the selected SRAM/ROM macro, enables, timing and integration. For large tensors, identify the external memory and refill protocol.
2. **Functional comparison.** A testbench may read a file to drive public pins or an independent scoreboard. The design under test may not open files, use hidden hierarchical writes, replace a table with a simulator math function or use DPI to compute a result. Only a pre-edge valid handshake transfers a value. A stalled response retains data and tags.
3. **Physical implementation.** The optional [synthesis helper](synthesize.py) targets one Xilinx family. Check the actual mapped cells, port connectivity and latency; a RAM attribute is not proof. Report timing separately. A passing functional waveform does not establish a clock frequency.
4. **Open work.** The board interface, real DMA master, full KV page owner, remaining operators, matching activation capture, integration, timing and board bring-up are separate deliverables. No end-to-end hardware result is claimed here.

權重和 LUT 必須有真的載入或初始化途徑。測試平台可讀檔，但只能透過公開介面送入資料，不能直接改寫設計內部記憶體。握手成立時取樣的是時脈邊緣前的穩定值；邊緣後更新的是後續交易。功能模擬、合成後的實體記憶體、靜態時序和板端結果要分開記錄。

**First agent assignment · 第一次交辦**

> Read AGENTS.md and rtl/contract.json. Trace static_kv10, layer 1, Wq row 0. List all data sources, units, byte offsets, local word ranges, transfer qualifiers, rounding points and open dependencies. Compare the proposed port sequence with runq_tile.sv and runq_wq_row.sv. Report missing evidence before proposing edits. Do not run the model, simulate, synthesize or publish.

> 先讀 AGENTS.md 與 rtl/contract.json，追蹤 static_kv10 第 1 層 Wq 第 0 列。列出來源、單位、檔案偏移、本地字索引、有效傳輸條件、取整位置與缺少的資料。對照載入器與列運算模組的介面，先報告證據缺口。不要執行模型、模擬、合成或發布。

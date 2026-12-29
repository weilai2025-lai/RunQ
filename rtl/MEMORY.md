# From a C value to hardware that can read it

**Scope.** This is a proposed interface for the next implementer. The saved C results precede this guide. The supplied SystemVerilog is source for three example blocks, not a full decoder, a board driver, an ASIC netlist or evidence of successful simulation, memory mapping or timing. See [the interface contract](contract.json) and [the bilingual reader](../docs/index.html#rtl).

## 1. Bind the exact path

Start from the configuration JSON. For example, [static_kv10](../decoder/configs/static_kv10.json) selects the static C path, its Wo coefficients and both KV10 factor tables. [direct24_kv10](../decoder/configs/direct24_kv10.json) keeps the payload width but changes the Wo input and other downstream formats. The integrated functions and line references are indexed by experiment in [operators.json](../workflow/operators.json).

The checkpoint is a software interchange file, not a sequence of hardware commands. Some gain arrays and weight scales are stored as floating-point values. Host software can convert those constants **before inference**. The C environment can also reconstruct values for diagnostics and store bit patterns inside float containers. A piece of C that mentions float is neither proof of a required FPU nor proof of an integer-only executable. Trace which value is actually consumed by the next selected operator.

| C boundary | Hardware owner | Action |
|---|---|---|
| memory_map_weights, init_quantized_tensors | Host image builder | Resolve per-layer code and scale planes. Never cast all checkpoint bytes to int8. |
| combined_prepare | Host coefficient builder | Multiply stored weight scale and selected input scale once, round positive product × 2³², emit unsigned groups in row order. |
| encoder_quantize, integer_group_matmul | Input encoder, dot and group scaler | Distinguish input reciprocal from group coefficient. Keep a wide signed prefix until the row is complete. |
| qk_output, rope_rotate | Narrowing and rotation | Keep layer, head, pair and token position; take cos and sin from the same table entry. |
| kv24_write, attention_integer_score, soft_apply, wv_apply | KV owner, attention and reductions | Bind K/V reciprocals and downstream scale factors to the cache width. Match a weight and V by position. |
| wo13_quantize, wo14_matmul | Wo input selector and row engine | Static path uses a new int8 encoding. Direct path bypasses it. The two coefficient formats differ. |
| r22_first, h17_skip, r22_second, i23_enter | Residual store and fork | Keep all 40 code bits and the fraction. Do not reconstruct the skip input from the 16-bit RMSNorm branch. |
| f18_output, s19_lookup, s19_apply, w20_matmul | FFN and LUT banks | Pair SiLU(W1) with W3 at the same element. W2 consumes 128 groups per row. |
| f25_final, c26_classifier | Final normalization and token reduction | Bind the right final format. Compare integer token scores, with lowest token ID winning an exact tie. |

## 2. Layout and export

[checkpoint_layout.json](checkpoint_layout.json) gives zero-based **byte offsets** for this checkpoint. Header = 256 bytes. The two 28 × 3,072 normalization gain matrices and the last 3,072 gains come before the embedding matrix. For a layer with R rows and N columns, each row contains N signed bytes. Each group of 64 has one float32 scale. The scale plane follows all R rows of that layer. The next layer starts after both planes. Tensor order: token, Wq, Wk, Wv, Wo, W1, W2, W3. The classifier reuses token weights, not token coefficients.

```text
stride_bytes    = R*N + 4*R*(N/64)
layer_base      = tensor_offset + layer*stride_bytes
row_code_byte   = layer_base + row*N
group_byte      = row_code_byte + 64*group
scale_byte      = layer_base + R*N + 4*(row*(N/64) + group)
```

A request for a physical address based on those offsets alone is invalid. The host must allocate a buffer visible to the DMA master, respect the board's alignment and cache-coherency requirements, transfer the image, and pass the mapped **bus byte address** to the hardware. The local memory port uses **word indices**, not byte addresses.

Run these only when new hardware images are needed, from the extracted package root:

```sh
python3 rtl/images.py row --config static_kv10 --tensor Wq --layer 1 --row 0 --name firstrow
python3 rtl/images.py rsqrt --config static_kv10 --name firsttable
python3 rtl/images.py luts --config direct24_kv10 --name tables
python3 rtl/images.py gains --config direct24_kv10 --layer 1 --name gains
```

[images.py](images.py) creates a new directory under work/images for each requested image, with a JSON descriptor and little-endian binary data. The row exporter also accepts Wk, Wv, Wo, W1, W2, W3, token and classifier. A row image is not the whole decoder. W2 has 8,192 input codes per row, whereas a Wq row has 3,072. The example row RTL is specific to Wq. Reusing it for W2 without resizing and reworking the arithmetic would be incorrect.

- Wq, Wk, Wv, W1, W3: interpret each checkpoint scale as binary32, multiply in binary64 by the applicable recorded binary32 input scale, scale by 2³², then round by floor(x + 0.5). The U0.32 output is a positive unsigned code. There are 48 different coefficient positions in each Wq row, not one coefficient for the entire row.
- Wo: skip the 8-byte historical magic. Each record contains two uint64 words, [direct, static]. Select the branch's own file **and** field. The stale U48 magic does not set precision. The compiled constants are 32 fractional bits in [static](../decoder/src/static_kv10/wo/wo_fixed14_math.h) and 24 in [direct24](../decoder/src/direct24_kv10/wo/wo_fixed14_math.h). Preserve the latter's input fraction.
- W2: after the 4-byte header, mode 7 selects coefficient plane 2 and output format 1. Classifier: after the 16-byte header, use plane 1. Embedding: the 16-byte header is followed by 64-bit containers holding F40 coefficients. Use the shape and fraction in the row descriptor; never infer precision from container size.
- Layer gains: use the corresponding weight step and bounds from rms.csv. Quantize with ties away from zero and saturate. Final gains and epsilon are already encoded in the branch-specific final_norm.txt. Preserve all eight stage descriptors.
- RMSNorm, Softmax, SiLU and RoPE: see [the lookup guide](../docs/index.html#hardware/tables). RMSNorm's mantissa index is only part of the inverse-root algorithm. Its 256-word image does not replace the exponent correction. SiLU is interpolated. Read adjacent entries, retain the remainder and delay the matching W3 operand until the gate is available.

## 3. First hardware slice: Wq[1, 0]

[The recorded arithmetic](../workflow/evidence/e07/wq-record.json) is from numerical validation text val_short_umbrella, token position 0, zero-based layer 1, row 0 at E07. Its first two groups have signed sums −452 and 124. Multiplying by their recorded coefficients 96,829 and 81,744 yields −43,766,708 and 10,136,256. All 48 products add to −247,713,643 in units of 2⁻³², before E08 narrowing. This is an intermediate E07 example, not a promise that every later configuration presents the same activation vector.

[runq_wq_row.sv](runq_wq_row.sv) requests 816 words through [runq_tile.sv](runq_tile.sv). Words 0–767 hold weights, four signed bytes per word; words 768–815 contain one unsigned coefficient each. A new row is admitted only on start_valid && start_ready. The activation producer then supplies 768 words, four signed codes at a time. Never treat group sums as per-lane activations. They are not invertible. To drive the whole dot product one needs the actual matching activation vector from that run or a **separately authorized** new capture.

Sixteen accepted activation words make 64 products. The dot completes before its coefficient is read. Extend the unsigned coefficient with a leading zero before signed multiplication. The final 64-bit result is held unchanged until result_ready. This deliberately simple schedule is not a throughput claim. For more lanes, provision the same rate of independent coefficient reads and reductions. An implementation that emits two dots per cycle and accepts only one scaled group per cycle will eventually stall.

## 4. Physical reads, writes and ownership

[runq_rsqrt_table.sv](runq_rsqrt_table.sv) loads 256 words through the same DMA-facing interface. An accepted request for index 0 should return the saved 24-bit code 8,380,428 paired with the request tag. The module implements the lookup only. The caller owns the mantissa address, parity and exponent. The bank acts as read-only memory during computation; it is physically writable during an authorized, quiescent load.

The loader is **not an AXI master**. Its descriptor counts 32-bit words. A platform adapter splits descriptors into legal bursts, restores ordering and translates the device's error signals. It asserts data_last on the last word of the entire descriptor, not on every sub-burst. An early last or data error leaves the bank invalid. A missing last requires an external watchdog and coordinated reset. Do not reset one side while the other side still owes a response.

For a read, the pre-edge address and qualifier determine the accepted request. After the edge a registered output and valid are prepared. The consumer can first accept that response at the following edge. When valid is high and ready is low, data and tags must remain stable. The local examples use one outstanding read and prohibit simultaneous replacement; plan buffers explicitly before increasing throughput.

[runq_kv_page.sv](runq_kv_page.sv) stores **one** page for one sequence, layer, K or V plane and KV head. These tags live in the external owner. Each page holds 16 positions × 128 lanes, grouped as four B-bit lanes per word. The local word index is 32 × (position mod 16) + floor(component / 4). Lane = component mod 4. A response with rsp_miss is not data. Refill before retrying. On replacement, write back any dirty words and wait for acknowledgments before invalidation. Issue invalidate only when idle. Do not discard a stalled response.

A possible packed DDR order for one sequence is [layer][K or V][KV head][position][component]. For capacity T and width B, one bit offset is:

```text
bit_offset = ((((layer*2 + plane)*8 + kv_head)*T + position)*128 + component)*B
```

This is a proposed packing contract, not the C heap layout. At KV10 a local word is 40 bits. A real packer may coalesce four words into five 32-bit transfers. Padding changes physical traffic and must be included in the budget. Each of eight KV heads serves three of the 24 query heads. The first token of a new question has no valid prefix from the previous question.

## 5. Evidence for future implementation

An authorized engineer may use [synthesize.py](synthesize.py) with Yosys to collect a Xilinx 7-series inventory. The script reads only the listed RTL files. It records an output under work/synthesis and rejects a missing RAMB18/RAMB36 mapping. A RAM attribute is not evidence. Inspect depth, enables, read latency, addresses, data connections and stalls in the actual technology netlist. Another target requires its own flow. For ASIC work, instantiate or map to a characterized SRAM or ROM macro, integrate its latency and pin polarity, and run constraints and timing on that implementation.

Simulation file input may drive a testbench **only via public pins**. No hierarchical writes, hidden RAM initialization, system-function arithmetic, DPI data substitution or fake completion in the design under test. Preserve expected and observed transaction traces, including stalled cycles, out-of-order hazards, first and last addresses, fresh reset, error recovery, negative products, half cases and saturation. A functional trace cannot establish physical timing. A mapping report cannot establish numerical correctness.

## 中文導讀

先從 [中英文手冊的硬體篇](../docs/index.html#rtl) 切換為「繁中」。先找出權重檔中的資料，再由主機離線整理成整數映像，透過真實的命令和資料介面寫進片上記憶體。檔案偏移、DDR 匯流排位址、片上字位址不能混用。這裡的 RTL 是提供接手者的起點，尚未整合板端控制器或宣稱已合成。

時脈邊緣前穩定且握手成立的值，才是本次被接收的資料；邊緣之後更新的是下一筆回應。資料端停等時，值與標籤都必須保持不變。測試平台可以讀檔，但只能透過設計對外公開的介面送資料。不能直接灌入 DUT 內部陣列，再宣稱硬體能讀取權重。快取還需實作頁面擁有者、補入、寫回和換頁邏輯。

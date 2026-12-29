[RunQ home](../README.md)   ·   [繁體中文](GUIDE.zh-TW.md)   ·   [C to RTL](../rtl/INDEX.md)

# From the cache to the next token

The decoder runs 28 layers for each token. The 28 experiments below are different: they trace the order in which the operations were converted to fixed point. Follow each decision to the archived measurements, the graded responses and the relevant function in the final decoder.

For the interactive charts, download the repository and open `docs/index.html` in a browser. To read the decisions here, select a step below.

| Phase | Steps in development order |
|:---|:---|
| **01 · Storage and normalization** | [E01 KV storage](#e01) · [E02 RMSNorm formats](#e02) · [E03 Inverse RMS](#e03) · [E04 Input scales](#e04) |
| **02 · Attention** | [E05 Integer encoder](#e05) · [E06 Group coefficients](#e06) · [E07 Row accumulation](#e07) · [E08 Q and K outputs](#e08) · [E09 RoPE](#e09) · [E10 Attention scores](#e10) · [E11 Softmax](#e11) · [E12 Weighted V](#e12) |
| **03 · Two decoder paths** | [E13 Wo input](#e13) · [E14 Wo coefficients](#e14) · [E15 First residual](#e15) · [E16 Token embedding](#e16) · [E17 FFN input and skip](#e17) · [E18 W1 and W3](#e18) · [E19 SiLU and gate](#e19) · [E20 W2 projection](#e20) · [E21 Second residual](#e21) · [E22 Shared storage](#e22) · [E23 Layer boundary](#e23) · [E24 KV writer](#e24) · [E25 Final RMSNorm](#e25) · [E26 Classifier](#e26) |
| **04 · Selection and evaluation** | [E27 Cache widths](#e27) · [E28 Article evaluation](#e28) |

E00 is the original RunQ reference. From E13 on, compare within one Wo branch before comparing across branches. E27 uses that branch’s KV8 path as its baseline for every wider cache. A format used later did not necessarily pass every original criterion. See E11 in particular.

---
### Storage and normalization
Measure cache and RMSNorm ranges. Fix the scales at the projection inputs.

## E01
**Keep keys and values**

The decoder reads text one unit at a time. For each unit, called a token, it saves a key (K) and a value (V) at each layer. Later tokens compare their queries with the keys, then combine the values. A small rounding error in a saved entry can therefore be read more than once. That repeated use made the cache a natural place to start.

Original RunQ stores the entries as 32-bit floating-point numbers (FP32). To study an 8-bit cache, first measure the largest magnitude separately for K and V in each layer. Multiply it by a safety margin and divide by 127. The result is the scale: the distance between adjacent codes. The early C experiment stores the reconstructed float, so it tests the loss of precision before changing the memory interface.

### Teaching example: Why the same 0.1 becomes two different codes

Use 0.1 as a teaching input for both paths. The two layer 0 scales are from the KV8 parameter table and already include the 1.40 margin. The original value is the reference for both reconstructions.

**01 · Encode the key**

```text
0.1 ÷ 0.21644312143 ≈ 0.462015 → 0
−127 ≤ 0 ≤ 127
```

Divide by the K scale, round to the nearest integer and confine it to the symmetric signed 8-bit range. Halfway values round away from zero. Here the nearest code is zero without clipping.

**02 · Encode the value**

```text
0.1 ÷ 0.00860868394 ≈ 11.61618 → 12
−127 ≤ 12 ≤ 127
```

The smaller spacing gives V more steps near zero. Both writes use eight bits; neither reaches the limit.

**03 · Read both entries back**

```text
K: 0 × 0.21644312143 = 0
|0 − 0.1| = 0.1
V: 12 × 0.00860868394 ≈ 0.10330421
|0.10330421 − 0.1| ≈ 0.00330421
```

Multiply each code by its own scale. Rounding alone erased this small key, even though it was well inside the range.

The initial rule required zero out-of-range codes and at most 85% occupancy at the busiest site. A margin of 1.35 had no violations but reached 88.32%. At 1.40 the peak fell to 84.94%. This rule selected the starting cache; it was not a permanent limit on all later stages.

**Reading the evidence.** The bars show the share of each layer’s available range used on validation inputs. Compare K and V at one layer, then read the counts at the two ends of the code histogram. Reaching an end code is not by itself proof of clipping.

**Decision.** Measure K and V separately in every layer. The recorded 8-bit sweep retained a 1.40 margin. The early cache experiment models the stored values; it is not yet an integer cache writer.

**Hardware.** Reserve separate K and V planes. Carry layer, position and KV head with every transfer. E24 and E27 define the final writer.

[Measurements](views/e01.json) · [Source records](../workflow/evidence/e01/kv.json) · Final C `kv24_write`: [static_kv8](../decoder/src/static_kv8/attention/kv_cache27.h#L80) · [static_kv10](../decoder/src/static_kv10/attention/kv_cache27.h#L80) · [direct24_kv8](../decoder/src/direct24_kv8/attention/kv_cache27.h#L80) · [direct24_kv10](../decoder/src/direct24_kv10/attention/kv_cache27.h#L80)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e01` | `e00` | [Decoder](../workflow/kernels/e00/source.c) · [Probe](../workflow/kernels/e00-numerical/observed.c) | [Review](../workflow/short/e01.json) |

The cached values come from projections. Before deciding how to compute those projections, follow their input back to the normalization at the start of each block.

[Next: E02 RMSNorm formats](#e02) · [Index](#from-the-cache-to-the-next-token)

## E02
**Set the RMSNorm grids**

Before the attention projections and again before the feed-forward network (FFN), RMSNorm rescales a vector by its root mean square. One large sum controls the gain applied to all 3,072 components. Giving the sum the same format as one input would ignore both its sign and its range.

Keep the E01 cache. Start each signal at 16 bits, then examine its own range. We write Qm.f for a signed code with one sign bit, m integer bits and f fractional bits. Um.f has no sign bit. Dividing the stored integer by 2ᶠ gives the represented value. At this stage the C code can still evaluate an operation in floating point before rounding it to the chosen grid.

### Teaching example: From one component to a shared gain

Use the layer 0 pre-attention formats in rms.csv. To make every term visible, set all 3,072 inputs to 0.01563 and the learned gain for the illustrated component to 0.125. These are teaching values. E03 will reuse the same square sum.

**01 · Keep the unrounded answer for comparison**

```text
mean = 3,072 × 0.01563² ÷ 3,072 = 0.0002442969
y = 0.125 × 0.01563 ÷ √(0.0002442969 + 0.00001)
≈ 0.122517594
```

The small constant ε = 0.00001 keeps the divisor nonzero. This is a real-number reference for the example, not a measured RunQ output.

**02 · Encode, square and reduce**

```text
Q0.15: round(0.01563 × 32,768) = 512
U0.30: 512² = 262,144
U2.30: 3,072 × 262,144 = 805,306,368
805,306,368 ÷ 2³⁰ = 0.75
```

512 fits signed 16 bits. Squaring doubles the fractional count to 30. Although this sum is below one, the selected unsigned 32-bit accumulator can represent sums up to just under four.

**03 · Form the mean and inverse root**

```text
U0.32: 0.75 ÷ 3,072 × 2³² = 1,048,576
Q7.8: round(2⁸ ÷ √(1,048,576 ÷ 2³² + 0.00001))
= round(16,058.424) = 16,058
```

The square sum uses 30 fractional bits; the mean uses 32. Converting the scale before taking the reciprocal root gives a gain of 16,058 ÷ 256, within the signed 16-bit limit.

**04 · Apply the gain and weight**

```text
Q5.10: round(512 × 16,058 ÷ 2¹³) = 1,004
Q1.14: 0.125 × 2¹⁴ = 2,048
Q3.12: round(1,004 × 2,048 ÷ 2¹²) = 502
|502 ÷ 4,096 − 0.122517594| ≈ 0.000041000
```

The first product has 15 + 8 fractional bits and needs 10, so remove 13. The next has 10 + 14 and needs 12. Both outputs fit signed 16 bits without clipping.

The format table separates unsigned reductions from signed activations. In the layer 0 example, keeping the same fine spacing for the square and the sum costs two additional integer bits. Other layers and the FFN site have their own tables.

**Reading the evidence.** The range covers the recorded values. Errors come from paired traces of the preceding and candidate paths on common tokens, not from every value in the range record. The sample count and the population count therefore differ.

**Decision.** Choose separate formats for attention and feed-forward normalization in every layer. Start from a 16-bit grid, retain the wider reductions recorded in rms.csv and keep the 1.25 guard where specified.

**Hardware.** Index the format descriptor by layer and normalization site. Align before addition, narrow only at the C boundaries.

[Measurements](views/e02.json) · [Source records](../workflow/evidence/e02/normalization.json) · Final C `rmsnorm_computeq`: [static_kv8](../decoder/src/static_kv8/norm/rmsnorm.h#L128) · [static_kv10](../decoder/src/static_kv10/norm/rmsnorm.h#L128) · [direct24_kv8](../decoder/src/direct24_kv8/norm/rmsnorm.h#L128) · [direct24_kv10](../decoder/src/direct24_kv10/norm/rmsnorm.h#L128)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e02` | `e01` | [Decoder](../workflow/kernels/e00/source.c) · [Probe](../workflow/kernels/e00-numerical/observed.c) | [Review](../workflow/short/e02.json) |

The grids are now fixed. The remaining division and square root can be replaced without changing what any output code means.

[Next: E03 Inverse RMS](#e03) · [Index](#from-the-cache-to-the-next-token)

## E03
**Replace division and square root**

E02 assigned a format to the mean and to its inverse root. Hardware would still have to divide by 3,072 and evaluate a square root. The vector length never changes, so its reciprocal can be stored once. For the inverse root, the leading bit sets the magnitude and a short lookup table (LUT) supplies the remaining factor.

Keep the same normalization weights and grids. Compare the gain obtained from the E02 mean with the gain obtained using the stored reciprocal and one table read. Restoring the exponent is part of the operation: the table entry by itself is not the gain.

### Teaching example: One lookup for the E02 square sum

Layer 0, before attention. The input is the E02 teaching sum 805,306,368 in U2.30. The reciprocal and entry 10 come from rms_integer.csv. The output is a signed 16-bit Q7.8 gain.

**01 · Replace the division**

```text
U0.24: round(2²⁴ ÷ 3,072) = 5,461
U0.32: round(805,306,368 × 5,461 ÷ 2²²) = 1,048,512
1,048,512 + round(0.00001 × 2³²) = 1,091,462
```

The multiplier produces 30 + 24 fractional bits. Removing 22 leaves 32. The approximate mean lies 64 codes below the exact division in E02. After adding ε the code still fits unsigned 32 bits.

**02 · Use the leading bit to address the table**

```text
2²⁰ ≤ 1,091,462 < 2²¹
e = 20 − 32 = −12
⌊(1,091,462 − 2²⁰) × 256 ÷ 2²⁰⌋ = 10
```

Subtract the leading one, then place the remainder in one of 256 equal intervals. Address selection rounds down, unlike the nearest rounding used for the stored values.

**03 · Restore the exponent**

```text
U1.23: LUT[10] = 8,221,693
2^(−e/2) = 2⁶
Q7.8: round(8,221,693 × 2⁶ × 2⁸ ÷ 2²³)
= round(16,057.9941) = 16,058
```

Here the exponent is even. For an odd exponent, the C operator also applies the stored inverse square root of two. The result here lies between 0 and 32,767.

**04 · Compare like with like**

```text
16,058 ÷ 256 = 62.7265625
|62.7265625 − 62.72821844| ≈ 0.00165594
|16,058 − 16,058| = 0
```

There is a small difference from the unrounded gain at the E02 mean, but none from its Q7.8 code. Applying the same weight therefore gives the same output code 502 in this example.

Agreement at this one code does not imply that every input maps to the same gain. The recorded traces below follow both paths across tokens, where a different gain can also affect later inputs.

**Reading the evidence.** Compare inverse RMS and output at the same site. The former is a scalar per token; the latter is a vector. Paired errors compare the two propagated paths. They do not isolate the lookup error alone.

**Decision.** Use a stored reciprocal of 3,072, normalize the mantissa, read a reciprocal-square-root table and restore the exponent. The 8-bit address selects one of 256 entries; each entry carries 23 fractional bits.

**Hardware.** Use one synchronous read, delay exponent parity with the request and apply the inverse-root-of-two coefficient for the odd case.

[Measurements](views/e03.json) · [Source records](../workflow/evidence/e02/normalization.json) · Final C `rmsnorm_rtl_rsqrt`: [static_kv8](../decoder/src/static_kv8/norm/rsqrt.h#L44) · [static_kv10](../decoder/src/static_kv10/norm/rsqrt.h#L44) · [direct24_kv8](../decoder/src/direct24_kv8/norm/rsqrt.h#L44) · [direct24_kv10](../decoder/src/direct24_kv10/norm/rsqrt.h#L44)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e03` | `e02` | [Decoder](../workflow/kernels/e00/source.c) · [Probe](../workflow/kernels/e00-numerical/observed.c) | [Review](../workflow/short/e03.json) |

The projected input is now a fixed-point vector. Its weight matrices still expect an integer byte for every component. The next decision is how large one step of that byte should be.

[Next: E04 Input scales](#e04) · [Index](#from-the-cache-to-the-next-token)

## E04
**Freeze projection input scales**

The normalization output feeds three projections in attention (Wq, Wk, Wv) and two in the feed-forward network (W1, W3). Original RunQ finds a fresh input scale for each group of 64 values. In a vector with 3,072 components that takes 48 group maxima, repeated for every token.

E04 selects one scale per layer and input site from calibration texts. The two sites across 28 layers need 56 stored scales. A fixed scale avoids the repeated search, but a small group can now occupy only a few codes. The weight groups themselves do not change.

### Teaching example: One group, two ways to set its scale

Start a new example at layer 0 before Wq. All 64 teaching inputs are 0.1 before rounding to signed 16-bit Q3.12. Use the recorded QKV scale for the static path. The arithmetic below uses the displayed values.

**01 · Establish the shared input**

```text
round(0.1 × 2¹²) = 410 ∈ [−32,768, 32,767]
x = 410 ÷ 4,096 = 0.10009765625
```

Compare the encoders against x. The earlier error of 0.00009765625 already exists before either encoder runs.

**02 · Dynamic scale for 64 equal values**

```text
s = 0.10009765625 ÷ 127 ≈ 0.000788171
round(x ÷ s) = 127
|127 × s − x| = 0
```

With the unrounded scale this group lands exactly at the endpoint. Code 127 is valid; it is not a clipped 128.

**03 · Use the stored scale instead**

```text
s = 0.0410113036633
round(x ÷ s) = round(2.440733) = 2 ∈ [−127, 127]
|2 × s − x| ≈ 0.01807505
```

The same code 2 can now feed all three attention projections. This deliberately uniform group shows the cost of sharing a scale; it does not estimate the average loss.

The input sites had their own 95% occupancy rule. The retained margin of 1.25 reached 94.21% at its busiest site, layer 24 before attention, with no out-of-range values. The cache’s 85% starting rule does not apply here.

**Reading the evidence.** Compare the two code histograms at the same layer. A wide input range reduces the risk of exceeding the limits but spreads the representable numbers farther apart. This is the input bridge, not the KV writer.

**Decision.** Use one scale per layer for Q/K/V, and another for W1/W3. The bridge retained a margin of 1.25. This choice is independent of the 1.40 margin used for KV storage.

**Hardware.** Read the projection-site descriptor once per layer and fan out the encoded vector to the appropriate row engines.

[Measurements](views/e04.json) · [Source records](../workflow/evidence/e04/bridge.json) · Final C `qkv_quantize_static_input`: [static_kv8](../decoder/src/static_kv8/projection/encode.h#L79) · [static_kv10](../decoder/src/static_kv10/projection/encode.h#L79) · [direct24_kv8](../decoder/src/direct24_kv8/projection/encode.h#L79) · [direct24_kv10](../decoder/src/direct24_kv10/projection/encode.h#L79)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e04` | `e03` | [Decoder](../workflow/kernels/e00/source.c) · [Probe](../workflow/kernels/e00-numerical/observed.c) | [Review](../workflow/short/e04.json) |

The divisor is now constant. E05 uses the same code 410 to test whether a stored reciprocal can replace division without changing the byte sent to Wq.

[Next: E05 Integer encoder](#e05) · [Index](#from-the-cache-to-the-next-token)

---
### Attention
Follow a row of integer products through rotation, attention scores and the weighted sum of values.

## E05
**Encode normalized inputs**

E04 removed the search for a scale, but its encoder still divides every value by that scale. Multiplication is enough if the reciprocal is known before inference. The question is how many fractional bits the reciprocal needs near a rounding boundary.

Keep the same input, scale and signed 8-bit output interval. Change only the operation that produces the code. An error in the reciprocal matters to the next projection when it moves a value across a half-integer.

### Teaching example: Replace a division by one integer product

Continue E04 at the layer 0 attention input: signed Q3.12 code 410 and scale 0.041011303663253784. The reciprocal is U6.16, an unsigned 22-bit code.

**01 · Keep the division as a reference**

```text
x = 410 ÷ 2¹² = 0.10009765625
FP32(x ÷ 0.041011303663253784) ≈ 2.44073343
round(2.44073343) = 2 ∈ [−127, 127]
```

This is the E04 static division, not the dynamic group maximum from original RunQ.

**02 · Store the reciprocal before inference**

```text
1 ÷ 0.041011303663253784 ≈ 24.38352139
R = round(24.38352139 × 65,536) = 1,597,998
0 ≤ R ≤ 4,194,303
```

The stored value represents 1,597,998 ÷ 65,536 ≈ 24.38351440. The six integer bits hold its magnitude; 16 bits hold the fraction.

**03 · Multiply, then round once**

```text
410 × 1,597,998 = 655,179,180
655,179,180 ÷ 2²⁸ ≈ 2.44073264
⌊(655,179,180 + 134,217,728) ÷ 2²⁸⌋ = 2
```

The signed 38-bit product has 12 + 16 fractional bits. Add half a unit at bit 27 before shifting. For a negative product apply the rule to its magnitude and restore its sign.

**04 · Two different error measures**

```text
−127 ≤ 2 ≤ 127
|2 − 2| = 0
|2 × 0.041011303663253784 − 0.10009765625| ≈ 0.01807505
```

Both paths send the same byte. The byte still represents a rounded approximation of the original component.

A zero count of differing codes is evidence about this replacement on the recorded inputs. The nonzero reconstruction error comes from encoding the activation at eight bits, which both encoders do.

**Reading the evidence.** Code disagreements count changes to the integer sent to a projection. Reconstruction error measures a different distance: the decoded value versus the incoming value. Identical codes can still represent rounded inputs.

**Decision.** Store the reciprocal with 16 fractional bits. The recorded encoder comparison found no differing codes in 129,540,096 values at this step. Later stages use their own propagated inputs.

**Hardware.** Preserve the signed multiply, rounding shift and clamp. Do not replace the reciprocal with a run-time real division.

[Measurements](views/e05.json) · [Source records](../workflow/evidence/e05/) · Final C `encoder_quantize`: [static_kv8](../decoder/src/static_kv8/projection/fixed_input_encoder.h#L115) · [static_kv10](../decoder/src/static_kv10/projection/fixed_input_encoder.h#L115) · [direct24_kv8](../decoder/src/direct24_kv8/projection/fixed_input_encoder.h#L115) · [direct24_kv10](../decoder/src/direct24_kv10/projection/fixed_input_encoder.h#L115)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e05` | `e04` | [Decoder](../workflow/kernels/e05/source.c) · [Probe](../workflow/kernels/e05-numerical/observed.c) | [Review](../workflow/short/e05.json) |

The projection now has integer inputs and integer weights. Their dot product is still in code units. E06 puts back the two scales that give each group sum its value.

[Next: E06 Group coefficients](#e06) · [Index](#from-the-cache-to-the-next-token)

## E06
**Combine the scales**

A projection multiplies the byte from E05 by an 8-bit weight. Each group of 64 weights shares one weight scale. The input scale now stays fixed for the entire vector, so the two scales can be multiplied together before the first token arrives.

For a given group sum, compare two successive FP32 multiplications with one multiplication by a stored coefficient. At E06 each restored group still returns to FP32 for the sum across groups. That last addition is the subject of E07.

### Teaching example: The first coefficient in a Wq row

Layer 0, Wq, row 0, group 0. The scales are recorded. To make the group sum transparent, use 64 teaching pairs of input code 2 and weight code 3. The actual measured group follows in E07.

**01 · Start from the same sum**

```text
S = 64 × (2 × 3) = 384
FP32(384 × 0.00163016736042) ≈ 0.6259842515
FP32(0.6259842515 × 0.0410113036633) ≈ 0.02567243017
```

S is a signed 32-bit integer. The reference applies the weight scale first and then the input scale. FP32 here means rounding the result of that operation to single precision.

**02 · Prepare one coefficient per group**

```text
C = 0.00163016736042 × 0.0410113036633 ≈ 0.00006685528864
R = round(C × 2³²) = 287,141 ∈ [0, 4,294,967,295]
|287,141 ÷ 2³² − C| ≈ 6.48 × 10⁻¹¹
```

U0.32 is an unsigned 32-bit fraction. Only R is needed for this group at inference time. It differs across weight groups even when their input scale is identical.

**03 · Restore the group contribution**

```text
P = 384 × 287,141 = 110,262,144
FP32(P ÷ 2³²) ≈ 0.02567240596
|0.02567240596 − 0.02567243017| ≈ 2.42 × 10⁻⁸
```

P fits signed 64 bits with 32 fractional bits. The last difference compares group values, not the coefficients themselves.

Encoding the coefficient once removes one runtime multiplication per group. It does not remove the 48 distinct coefficients required by a 3,072-column row. The peak coefficient error and the peak group error below are therefore different quantities.

**Reading the evidence.** Read coefficient relative error separately from output error. A small relative error on a coefficient can contribute differently depending on the magnitude and sign of the corresponding group sum.

**Decision.** Combine the scales offline and encode one unsigned coefficient per group with 32 fractional bits. A 3,072-column row still has 48 distinct groups, not one shared multiplier value.

**Hardware.** Pack coefficients in layer, row, group order. Supply one coefficient for every accepted 64-lane dot.

[Measurements](views/e06.json) · [Source records](../workflow/evidence/e06/) · Final C `combined_prepare`: [static_kv8](../decoder/src/static_kv8/projection/combined_scale.h#L61) · [static_kv10](../decoder/src/static_kv10/projection/combined_scale.h#L61) · [direct24_kv8](../decoder/src/direct24_kv8/projection/combined_scale.h#L61) · [direct24_kv10](../decoder/src/direct24_kv10/projection/combined_scale.h#L61)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e06` | `e05` | [Decoder](../workflow/kernels/e06/source.c) · [Probe](../workflow/kernels/e06-numerical/observed.c) | [Review](../workflow/short/e06.json) |

All 48 scaled products have 32 fractional bits. They can be added as integers before any conversion to floating point.

[Next: E07 Row accumulation](#e07) · [Index](#from-the-cache-to-the-next-token)

## E07
**Accumulate a projection row**

E06 fixed the unit of each scaled group. E07 moves the conversion to the end of the row, so the adder receives integer products and no longer rounds to FP32 after every group.

The group sums and coefficients remain identical. The reference converts each product to FP32 and adds in group order. The candidate adds the integer products in the same order and converts only the final sum for the next operation in this experiment.

### Recorded example: Follow all 48 contributions into one Q component

Validation text val_short_umbrella, token 0 (the start marker), layer 0, Wq row 0. The first group sum is now the recorded −111, replacing the teaching sum 384. The coefficient is still 287,141.

**01 · Accumulate the first two groups**

```text
P₀ = −111 × 287,141 = −31,872,651
P₁ = −107 × 331,838 = −35,506,666
P₀ + P₁ = −67,379,317
```

Each signed 32-bit group sum is multiplied by an unsigned U0.32 coefficient. The resulting signed products have the same 32 fractional bits, even though their coefficients differ.

**02 · Include groups 2 through 47**

```text
P₀ + P₁ + … + P₄₇ = 507,562,813
507,562,813 ÷ 2³² ≈ 0.11817617645
FP32(0.11817617645) ≈ 0.11817617714
```

The sum begins negative and ends positive. A signed 64-bit accumulator can store this result. Its intermediate sums also have to fit, so the profile records the largest running magnitude.

**03 · Compare the two rounding schedules**

```text
FP32 sum: Σ FP32(Pᵢ ÷ 2³²) ≈ 0.11817619205
|0.11817617714 − 0.11817619205| ≈ 1.49 × 10⁻⁸
```

The reference includes single-precision additions. This difference concerns only where the same 48 products are rounded, not the original input quantization.

The table following this calculation keeps both running sums visible. The separate layer 1 inspector uses another measured row. Their group IDs match, but their input scales and coefficients need not.

<details><summary>Layer 0 · Trace all 48 group products</summary>

| Group | Group sum | Coefficient | Product | Integer total | FP32 sum |
|---:|---:|---:|---:|---:|---:|
| 0 | -111 | 287141 | -31872651 | -31872651 | -0.007420930080 |
| 1 | -107 | 331838 | -35506666 | -67379317 | -0.01568796858 |
| 2 | -64 | 141539 | -9058496 | -76437813 | -0.01779706404 |
| 3 | -94 | 228900 | -21516600 | -97954413 | -0.02280678786 |
| 4 | 10 | 176077 | 1760770 | -96193643 | -0.02239682712 |
| 5 | 6 | 438839 | 2633034 | -93560609 | -0.02178377658 |
| 6 | 28 | 246508 | 6902224 | -86658385 | -0.02017672732 |
| 7 | -76 | 215356 | -16367056 | -103025441 | -0.02398747951 |
| 8 | 17 | 325066 | 5526122 | -97499319 | -0.02270082943 |
| 9 | -29 | 226191 | -6559539 | -104058858 | -0.02422809042 |
| 10 | -172 | 246508 | -42399376 | -146458234 | -0.03409996629 |
| 11 | 0 | 292559 | 0 | -146458234 | -0.03409996629 |
| 12 | -42 | 390079 | -16383318 | -162841552 | -0.03791450337 |
| 13 | 49 | 227546 | 11149754 | -151691798 | -0.03531849757 |
| 14 | -515 | 185558 | -95562370 | -247254168 | -0.05756834522 |
| 15 | -18 | 258698 | -4656564 | -251910732 | -0.05865253508 |
| 16 | 70 | 303395 | 21237650 | -230673082 | -0.05370775983 |
| 17 | -40 | 245154 | -9806160 | -240479242 | -0.05599093437 |
| 18 | -159 | 214002 | -34026318 | -274505560 | -0.06391330063 |
| 19 | -811 | 165242 | -134011262 | -408516822 | -0.09511522949 |
| 20 | 176 | 174723 | 30751248 | -377765574 | -0.08795540035 |
| 21 | -317 | 250571 | -79431007 | -457196581 | -0.1064493731 |
| 22 | -161 | 266825 | -42958825 | -500155406 | -0.1164515018 |
| 23 | 47 | 192330 | 9039510 | -491115896 | -0.1143468246 |
| 24 | -50 | 335901 | -16795050 | -507910946 | -0.1182572246 |
| 25 | -76 | 327774 | -24910824 | -532821770 | -0.1240572259 |
| 26 | -348 | 258698 | -90026904 | -622848674 | -0.1450182498 |
| 27 | -136 | 197748 | -26893728 | -649742402 | -0.1512799263 |
| 28 | -201 | 246508 | -49548108 | -699290510 | -0.1628162414 |
| 29 | 311 | 230255 | 71609305 | -627681205 | -0.1461434066 |
| 30 | -44 | 237027 | -10429188 | -638110393 | -0.1485716403 |
| 31 | -45 | 200457 | -9020565 | -647130958 | -0.1506718993 |
| 32 | 0 | 260052 | 0 | -647130958 | -0.1506718993 |
| 33 | -138 | 181495 | -25046310 | -672177268 | -0.1565034539 |
| 34 | -204 | 205875 | -41998500 | -714175768 | -0.1662819982 |
| 35 | 150 | 321002 | 48150300 | -666025468 | -0.1550711393 |
| 36 | -23 | 195039 | -4485897 | -670511365 | -0.1561155915 |
| 37 | -17 | 446965 | -7598405 | -678109770 | -0.1578847319 |
| 38 | 4387 | 292559 | 1283456333 | 605346563 | 0.1409432441 |
| 39 | -78 | 178786 | -13945308 | 591401255 | 0.1376963556 |
| 40 | -518 | 327774 | -169786932 | 421614323 | 0.09816475213 |
| 41 | -126 | 186913 | -23551038 | 398063285 | 0.09268134832 |
| 42 | 114 | 219419 | 25013766 | 423077051 | 0.09850531816 |
| 43 | 0 | 365699 | 0 | 423077051 | 0.09850531816 |
| 44 | -31 | 243799 | -7557769 | 415519282 | 0.09674564004 |
| 45 | 8 | 357572 | 2860576 | 418379858 | 0.09741166979 |
| 46 | 480 | 228900 | 109872000 | 528251858 | 0.1229932383 |
| 47 | -65 | 318293 | -20689045 | 507562813 | 0.1181761920 |

</details>

**Reading the evidence.** Inspect the largest running sum before choosing an accumulator width. The histogram below concerns row-output error, not accumulator occupancy. The worked row uses Wq at layer 1.

**Decision.** Keep the signed group sums, scale products and running prefix in integer form. Check the peak prefix as well as the final sum because cancellation can hide an intermediate overflow.

**Hardware.** Sign-extend the dot and zero-extend the coefficient before multiplication. Reset the accumulator only on an accepted first group.

[Measurements](views/e07.json) · [Source records](../workflow/evidence/e07/) · Final C `integer_group_matmul`: [static_kv8](../decoder/src/static_kv8/projection/integer_group_sum.h#L73) · [static_kv10](../decoder/src/static_kv10/projection/integer_group_sum.h#L73) · [direct24_kv8](../decoder/src/direct24_kv8/projection/integer_group_sum.h#L73) · [direct24_kv10](../decoder/src/direct24_kv10/projection/integer_group_sum.h#L73)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e07` | `e06` | [Decoder](../workflow/kernels/e07/source.c) · [Probe](../workflow/kernels/e07-numerical/observed.c) | [Review](../workflow/short/e07.json) |

Keep the layer 0 integer total 507,562,813. E08 uses it directly to form the narrower code that the rotation will read.

[Next: E08 Q and K outputs](#e08) · [Index](#from-the-cache-to-the-next-token)

## E08
**Narrow Q and K**

E07 gives one wide integer per output. A query Q and a key K both pass through a position-dependent rotation called RoPE. If that rotation reads every accumulator bit, the multipliers become wider. E08 tests how many bits to keep at the input of the rotation.

Compare 16, 24 and 32 bits while keeping the same group arithmetic. Choose a binary point separately for Q and K at each layer. These 56 settings do not apply to V, which does not rotate.

### Recorded example: Narrow the row sum from E07

Use the same layer 0 Wq row 0 at position 0 of val_short_umbrella. The recorded sum is signed Q31.32. The new input to RoPE is signed 16-bit Q5.10.

**01 · Read the original grid**

```text
507,562,813 ÷ 2³² ≈ 0.11817617645
FP32(0.11817617645) ≈ 0.11817617714
```

This is the value the E07 path passed to RoPE. Keep it for a like-for-like comparison.

**02 · Round from 32 to 10 fractional bits**

```text
32 − 10 = 22
507,562,813 = 121 × 4,194,304 + 52,029
52,029 < 2²¹ → 121 ∈ [−32,768, 32,767]
```

Discarding 22 bits means dividing by 2²². The remainder is smaller than half a step so the quotient stays 121. The result fits without clipping.

**03 · Compare at the rotation input**

```text
121 ÷ 1,024 = 0.1181640625
|0.1181640625 − 0.11817617714| ≈ 0.000012115
```

The units now match. Comparing the two raw codes would measure the change of scale rather than the error in the input.

The smallest candidate, 16 bits, passed the recorded checks. Its peak difference of 0.00048828125 is larger than this single example. The wider candidates reduced that peak, but the design criterion was the narrowest passing input.

**Reading the evidence.** The width sweep measures a local change at the projection output. The selected fraction varies with the layer and projection. Read inherited events separately from new range events.

**Decision.** Keep 16-bit signed outputs with separate layer and projection fractions. V follows its own path and does not undergo RoPE.

**Hardware.** Attach the correct Q/K fraction to the even and odd coordinates and advance them together.

[Measurements](views/e08.json) · [Source records](../workflow/evidence/e08/) · Final C `qk_output`: [static_kv8](../decoder/src/static_kv8/projection/qk_fixed_output.h#L71) · [static_kv10](../decoder/src/static_kv10/projection/qk_fixed_output.h#L71) · [direct24_kv8](../decoder/src/direct24_kv8/projection/qk_fixed_output.h#L71) · [direct24_kv10](../decoder/src/direct24_kv10/projection/qk_fixed_output.h#L71)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e08` | `e07` | [Decoder](../workflow/kernels/e08/source.c) · [Probe](../workflow/kernels/e08-numerical/observed.c) | [Review](../workflow/short/e08.json) |

At position 0 the rotation angle is zero. To see the two components actually mix, E09 moves to position 1 of the same validation text.

[Next: E09 RoPE](#e09) · [Index](#from-the-cache-to-the-next-token)

## E09
**Rotate by token position**

RoPE rotates adjacent pairs in each attention head. The angle depends on the token position and the pair’s index, not on the token’s content. These two indices are enough to look up the cosine and sine instead of evaluating them during inference.

Take the same Q5.10 input pair on both paths. E08 used floating-point coefficients and operations. E09 reads signed Q1.30 coefficients and retains all four products through the addition and subtraction.

### Recorded example: Rotate components 2 and 3

val_short_umbrella, token position 1, layer 0, Q head 0. The two signed 16-bit input codes are 812 and 61. Indices start at zero. Each head contains 128 components, or 64 pairs.

**01 · Locate the two coefficients**

```text
1 × 64 + ⌊2 ÷ 2⌋ = 65
θ = 1 × 500,000^(−2/128)
c = round(0.686146915 × 2³⁰) = 736,744,640
s = round(0.727463007 × 2³⁰) = 781,107,456
```

Address 65 holds the pair. The coefficients come from the recorded FP32 cosine and sine of θ and fit signed 32 bits. A single read supplies both outputs.

**02 · Calculate the floating-point pair**

```text
a = 812 ÷ 1,024 = 0.79296875
b = 61 ÷ 1,024 = 0.0595703125
a cos θ − b sin θ ≈ 0.544093072 − 0.043335199 ≈ 0.500757873
a sin θ + b cos θ ≈ 0.576855421 + 0.040873986 ≈ 0.617729425
```

The first output subtracts the cross term. The second adds it. The displayed products are shortened after the recorded single-precision operations.

**03 · Keep the binary point through both sums**

```text
812 × 736,744,640 − 61 × 781,107,456 = 550,589,092,864
812 × 781,107,456 + 61 × 736,744,640 = 679,200,677,312
```

Each product has 10 + 30 = 40 fractional bits. Both results fit the signed 48-bit interval, so neither is rounded or clipped mid-rotation.

**04 · Return to the comparison boundary**

```text
FP32(550,589,092,864 ÷ 2⁴⁰) ≈ 0.500757873
FP32(679,200,677,312 ÷ 2⁴⁰) ≈ 0.617729425
|Δ₂| = 0   ·   |Δ₃| = 0
```

At the original E09 comparison point the two FP32 outputs agree. Subsequent work can consume the integer results directly.

The local rotation did not clip for any width. The 16- and 24-bit candidates nevertheless recorded five and two inherited violations. The 32-bit table was the first to clear both checks. This is why looking only at the two zero differences above would be misleading.

**Reading the evidence.** The chart uses the 32-bit table sweep record. This specifies coefficient storage, not the width of the Q or K input. The historical position limit and the final runner capacity are different.

**Decision.** Use signed 32-bit cosine and sine with 30 fractional bits. The original sweep covered 4,096 positions. The article runner ships the 8,192-position table.

**Hardware.** Read one cosine/sine pair at position × 64 + pair. Keep both coordinates and layer tags until the response is accepted.

[Measurements](views/e09.json) · [Source records](../workflow/evidence/e09/) · Final C `rope_rotate`: [static_kv8](../decoder/src/static_kv8/attention/rope_integer.h#L125) · [static_kv10](../decoder/src/static_kv10/attention/rope_integer.h#L125) · [direct24_kv8](../decoder/src/direct24_kv8/attention/rope_integer.h#L125) · [direct24_kv10](../decoder/src/direct24_kv10/attention/rope_integer.h#L125)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e09` | `e08` | [Decoder](../workflow/kernels/e09/source.c) · [Probe](../workflow/kernels/e09-numerical/observed.c) | [Review](../workflow/short/e09.json) |

Each rotated Q now needs a score against every visible K. Rather than rotating again, E10 reads K from the cache and uses a dot product.

[Next: E10 Attention scores](#e10) · [Index](#from-the-cache-to-the-next-token)

## E10
**Compute attention scores**

After rotation, one query is compared with a cached key at each visible position. A dot product measures the match. Dividing by the square root of the head size keeps long dot products from setting an unnecessarily large scale for Softmax.

The rotated Q is wide. Narrow it before multiplying by the stored K codes. The K scale is shared by all 128 terms, so it can be combined with 1/√128 and applied once after the sum. The width sweep changes Q, not K or the final score.

### Recorded example: Score position 0 from position 1

val_short_umbrella, layer 0, Q head 0. Use the full head at position 1, starting with component 0 rather than the pair from E09. The matching key is at position 0, with KV8 scale 0.21644312143.

**01 · Follow the FP32 path**

```text
Q₀ = FP32(1,062,323,250,176 ÷ 2⁴⁰) ≈ 0.9661773443
K₀ = 1 × 0.21644312143
Q₀ × K₀ ≈ 0.2091224343
34.5137062073 × 0.0883883461 ≈ 3.0506093502
```

The first product is only one of 128. Their recorded single-precision sum is 34.5137062073. The final factor is the model’s FP32 approximation of 1/√128.

**02 · Form the integer dot product**

```text
Q5.18: round(1,062,323,250,176 ÷ 2²²) = 253,278
253,278 × 1 = 253,278
D = Σ(qᵢ × kᵢ) = 41,801,111
```

Q drops from 40 to 18 fractional bits and fits signed 24 bits. K is a signed byte. The 128 integer products accumulate into signed 39 bits, retaining all 18 fractional bits.

**03 · Scale the entire dot product once**

```text
C = round(0.21644312143 × 0.0883883461 × 2³²) = 82,167,232
D × C = 3,434,681,585,394,752
round(3,434,681,585,394,752 ÷ 2²⁵) = 102,361,488
```

The U0.32 coefficient brings the product to 50 fractional bits. Remove 25 to reach Q6.25. The result fits signed 32 bits, distinct from the 24-bit Q input.

**04 · Compare scores, not probabilities**

```text
FP32(102,361,488 ÷ 2²⁵) ≈ 3.05061006546
|3.05061006546 − 3.05060935020| ≈ 7.15 × 10⁻⁷
```

The score includes Q narrowing, coefficient rounding and accumulation. It is not yet the weight assigned to position 0.

The 16-bit candidate had one inherited violation. Both wider candidates cleared the checks, so 24 bits was the first eligible Q width. This tells us how accurately the scores were stored; it does not identify which position matters most.

**Reading the evidence.** Keep one query head fixed to compare layers. Scores here precede normalization; a small absolute score error is not itself a probability change or an answer error.

**Decision.** The selected Q operand uses 24 bits. The score gets a separate format and a layer-specific factor that includes the K scale. Do not interpret 24 as the score width.

**Hardware.** Map query head h to KV head floor(h / 3). Accumulate 128 products per visible position; never consume a future position.

[Measurements](views/e10.json) · [Source records](../workflow/evidence/e10/) · Final C `attention_integer_score`: [static_kv8](../decoder/src/static_kv8/attention/attention_integer.h#L159) · [static_kv10](../decoder/src/static_kv10/attention/attention_integer.h#L159) · [direct24_kv8](../decoder/src/direct24_kv8/attention/attention_integer.h#L159) · [direct24_kv10](../decoder/src/direct24_kv10/attention/attention_integer.h#L159)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e10` | `e09` | [Decoder](../workflow/kernels/e10/source.c) · [Probe](../workflow/kernels/e10-numerical/observed.c) | [Review](../workflow/short/e10.json) |

Softmax needs the entire row for one query head. Move one token forward to position 2 so all three positions, including the current one, contribute to the denominator.

[Next: E11 Softmax](#e11) · [Index](#from-the-cache-to-the-next-token)

## E11
**Normalize the scores**

At position 2, a query head has three scores: one for each position from 0 through 2. Softmax converts the three scores into shares of a total. The other 23 query heads each form their own row and their own denominator.

Original RunQ subtracts the largest score, takes exponentials and divides by their sum. The integer path stores samples of the exponential and interpolates between neighbors. A second table supplies an initial reciprocal, which one correction step refines.

### Recorded example: One weight, three terms in its denominator

val_short_umbrella, layer 0, Q head 0 at position 2. The signed Q6.25 scores for positions 0, 1, 2 are 105,187,787, −20,499,033 and −26,020,064. Follow position 1.

**01 · Establish the FP32 weight**

```text
−0.61091876 − 3.13484025 ≈ −3.74575901
exp(−3.74575901) ≈ 0.0236176960
FP32 sum: 1 + 0.0236176960 + 0.0200345181 ≈ 1.0436522961
0.0236176960 ÷ 1.0436522961 ≈ 0.02262985148
```

The largest score shifts to zero, so its exponential is one. The other two terms still influence the denominator even when we inspect only one weight.

**02 · Locate the exponential interval**

```text
d = 105,187,787 − (−20,499,033) = 125,686,820
2^(25 − 10) = 32,768
d = 3,835 × 32,768 + 21,540
```

The table stores exp(−d / 2²⁵) on a grid spaced by 2⁻¹⁰. The nonnegative gap gives address 3,835 and the remainder gives the distance into this interval.

**03 · Interpolate and sum the row**

```text
L = 25,375,590   R = 25,350,821
E = L − round((L − R) × 21,540 ÷ 32,768)
= 25,375,590 − 16,282 = 25,359,308
S = 1,073,741,824 + E + 21,511,899 = 1,120,613,031
```

The exponential code lies between its two U1.30 neighbors. The three terms share a scale; their integer sum S is the common denominator.

**04 · Refine the reciprocal**

```text
2³⁰ ≤ S < 2³¹ → m = 2S = 2,241,226,062
⌊(m − 2³¹) ÷ 2²¹⌋ = 44 → r₀ = 2,058,047,034
u = round(m × r₀ ÷ 2³¹) = 2,147,885,342
r = round(r₀ × (2³² − u) ÷ 2³¹) = 2,057,662,069
```

m represents S / 2³⁰ on a U1.31 grid. Table entry 44 approximates its reciprocal. The product u is slightly above one on that grid, so multiplying by the correction 2 minus that product reduces the estimate.

**05 · Encode position 1**

```text
W = round(25,359,308 × 2,057,662,069 ÷ 2³¹) = 24,298,619
0 ≤ W ≤ 2³⁰
|FP32(W ÷ 2³⁰) − 0.02262985147535801| ≈ 1.86 × 10⁻⁹
```

The reciprocal accounts for the normalized denominator. Here its leading bit is 30 and the output keeps 30 fractional bits, so only the reciprocal’s 31 fractional bits are removed. The resulting weight is about 2.26%.

This small error is not the worst case. The finer G12 grid and the G10 grid both reached the same recorded peak, above the original limit. G12 therefore did not resolve the missed criterion. Later stages continued with G10, with that limitation still on record.

**Reading the evidence.** The peak measures one weight. Row L1 adds the absolute differences over a row, while the row-sum gap measures normalization. The retained G10 grid missed the original peak gate; the later decoder used it with that limitation.

**Limitation.** The 10- and 12-bit grids both reached a peak error of 1.31 × 10⁻⁶, above the original 10⁻⁶ limit. Later stages used the interpolated G10 table. Carrying it forward did not turn that local result into a pass.

**Hardware.** Subtract the row maximum, read adjacent exponent samples, interpolate and normalize with the reciprocal table. Hold the row until its sum is available.

[Measurements](views/e11.json) · [Source records](../workflow/evidence/e11/) · Final C `soft_apply`: [static_kv8](../decoder/src/static_kv8/attention/softmax_integer.h#L97) · [static_kv10](../decoder/src/static_kv10/attention/softmax_integer.h#L97) · [direct24_kv8](../decoder/src/direct24_kv8/attention/softmax_integer.h#L97) · [direct24_kv10](../decoder/src/direct24_kv10/attention/softmax_integer.h#L97)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e11` | `e10` | [Decoder](../workflow/kernels/e11/source.c) · [Probe](../workflow/kernels/e11-numerical/observed.c) | [Review](../workflow/short/e11.json) |

The three integer weights now have a destination. Each multiplies the value stored at the same position. E12 follows one output component through that sum.

[Next: E12 Weighted V](#e12) · [Index](#from-the-cache-to-the-next-token)

## E12
**Form the weighted value**

E11 assigned most of the weight to position 0. That does not mean position 0 supplies most of every output. A weight decides how much of a value to keep; the value itself can be zero.

Stay with the same head and the same three positions. In the reference calculation, each cached V is restored before the weighted sum. Since the three V codes share a scale, the integer path can take that scale outside the sum and apply it once.

### Recorded example: Two small terms with opposite signs

val_short_umbrella, layer 0, query head 0 at position 2. Read component 0 of V at positions 0, 1 and 2. The signed cache codes are 0, 7 and −8. The scale per code is 0.008608683943748474.

**01 · Restore before summing**

```text
v₁ = 7 × 0.00860868394 ≈ 0.06026079
v₂ = −8 × 0.00860868394 ≈ −0.06886947
y_ref ≈ 0 + 0.00136369281 − 0.00132205582
≈ 0.00004163699
```

The reference multiplies each restored value by its weight. Position 0 contributes nothing to this component. The other two terms nearly cancel, so retaining small differences matters.

**02 · Pair entries by position**

```text
D = 1,028,831,035 × 0 + 24,298,619 × 7 + 20,612,133 × (−8)
= 0 + 170,090,333 − 164,897,064 = 5,193,269
```

The middle weight is the code from E11. Each weight has 30 fractional bits. D still needs the layer’s V scale; it is not yet the output code.

**03 · Apply the common scale once**

```text
C = round(0.008608683943748474 × 2³²) = 36,974,016
D × C = 192,016,011,098,304
30 + 32 − 23 = 39
round(192,016,011,098,304 ÷ 2³⁹) = 349
```

The scale adds 32 fractional bits. To store a signed Q0.23 result, remove 39 bits with nearest rounding, ties away from zero. Do not round the three products separately.

**04 · Check the output component**

```text
−8,388,608 ≤ 349 ≤ 8,388,607
349 ÷ 2²³ ≈ 0.00004160404
|0.00004160404 − 0.00004163699| ≈ 3.295 × 10⁻⁸
```

The code fits without clipping. The error compares two weighted values, not two Softmax weights. The number 349 will be the starting point of E13.

None of the three widths went out of range. The 16-bit output still missed the error criterion. Moving from 24 to 32 bits reduced the mean error but did not reduce the recorded peak.

**Reading the evidence.** The layer plot is the earlier 24-bit weighted-V sweep. Its bins describe the output of that sweep; they are not a new measurement of the later U0.32 factor implementation or of either Wo branch.

**Decision.** Accumulate the integer products before applying the layer’s V factor. Retain 24 signed bits per output component. Both later branches start from this exact interface.

**Hardware.** Keep the V read aligned with its weight and token position. Round only after the reduction specified in the kernel.

[Measurements](views/e12.json) · [Source records](../workflow/evidence/e12/) · Final C `wv_apply`: [static_kv8](../decoder/src/static_kv8/attention/weighted_v_integer.h#L64) · [static_kv10](../decoder/src/static_kv10/attention/weighted_v_integer.h#L64) · [direct24_kv8](../decoder/src/direct24_kv8/attention/weighted_v_integer.h#L64) · [direct24_kv10](../decoder/src/direct24_kv10/attention/weighted_v_integer.h#L64)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e12` | `e11` | [Decoder](../workflow/kernels/e12/source.c) · [Probe](../workflow/kernels/e12-numerical/observed.c) | [Review](../workflow/short/e12.json) |

The output projection Wo already has 8-bit weights. E13 compares what happens when its input is narrowed to match them and when it keeps all 24 bits.

[Next: E13 Wo input](#e13) · [Index](#from-the-cache-to-the-next-token)

---
### Two decoder paths
Keep two inputs to Wo. Carry each through the residuals and feed-forward network to token selection.

## E13
**Choose the Wo input**

The weighted vector now contains 3,072 components. Wo combines them into another vector of the same length. A multiplier with two 8-bit inputs is attractive for hardware, but reducing each component to that width can erase small differences before the first multiply.

Keep Wo’s weights and the 64-entry groups fixed. One branch encodes the vector with a single input scale per layer. The other sends the 24-bit vector straight to the multiplier. Compare them at the input first; the scaling of their dot products comes later.

### Recorded example: Follow the code 349 into Wo

Continue E12 at layer 0, position 2, component 0. Both branches start from exactly 349 / 2²³. The static scale was set from calibration, before this validation text was read.

#### Static int8

**01 · Set the size of one input step**

```text
s = FP32(0.43978417 × 1.25 ÷ 127)
  = 0.004328584298491478
R = round(2²⁴ ÷ s)
  = round(3,875,912,964.395) = 3,875,912,964 < 2³²
```

Calibration supplies the peak. A margin of 1.25 reserves headroom, and 127 is the largest positive code. Use the stored FP32 scale for the U8.24 reciprocal. Replacing it with 0.0043285843 would give a code one lower. This reciprocal encodes the input; E14 scales the output of each group.

**02 · Compare the two encoders**

```text
y = 349 ÷ 2²³ ≈ 0.00004160404
round(FP32(y ÷ s)) = round(0.009611466) = 0
349 × 3,875,912,964 = 1,352,693,624,436
round(1,352,693,624,436 ÷ 2⁴⁷) = 0
```

The reciprocal contributes 24 fractional bits and y contributes 23. Removing 47 bits gives the same code as division in FP32. The result is within [−127, 127].

**03 · Measure what the code represents**

```text
0 × 0.0043285843 = 0
|0 − 349 ÷ 2²³| ≈ 4.1604 × 10⁻⁵
```

Both encoders agree, but the represented value changed. There is no clipping: the input was simply much smaller than half a step.

#### Direct 24-bit

**01 · Keep the original grid**

```text
Q0.23: 349 ÷ 2²³ ≈ 0.00004160404
−8,388,608 ≤ 349 ≤ 8,388,607
Wo input = 349
```

Wo receives the stored signed code. There is no reciprocal lookup, rounding or new saturation step. The multiplier must accept 24 bits on this side and 8 on the weight side.

**02 · Compare at the same boundary**

```text
Static: round(0.00004160404 ÷ 0.0043285843) = 0
Direct: |349 ÷ 2²³ − 349 ÷ 2²³| = 0
```

The static branch would round this component to zero. Here the new encoding error is zero, but the earlier E12 error remains. The two zeros describe different things.

**03 · Keep the binary point with the sum**

```text
D = 349 × w₀ + … + y₆₃ × w₆₃
Contribution = (D ÷ 2²³) × s_weight
```

An integer dot product with 64 weight codes still carries the 23 fractional bits of the input. Only the group weight scale remains to be encoded.

A wider static range can represent a larger peak, but makes the step between codes larger. The direct path avoids that particular compromise at the cost of a wider multiplier. The two paths are kept separate from here on.

**Reading the evidence.** Static: these are the input encoder errors at a margin of 1.25. Direct: the local reference compares FP32 with FP64 on the bypassed input. The two panels have different targets; their error magnitudes do not rank the branches.

**Decision.** Keep both alternatives. Static int8 uses a per-layer reciprocal to encode the input again. Direct 24-bit uses the weighted-V code unchanged. Neither path changes the original int8 Wo weights.

**Hardware.** Only mode 1 calls wo13_quantize. Mode 2 passes the 24-bit codes directly to wo14_matmul. Both source trees contain both cases; the configuration selects one.

[Measurements](views/e13.json) · [Source records](../workflow/evidence/e13/) · Final C `wo14_mode`: [static_kv8](../decoder/src/static_kv8/forward.h#L118) · [static_kv10](../decoder/src/static_kv10/forward.h#L118) · [direct24_kv8](../decoder/src/direct24_kv8/forward.h#L118) · [direct24_kv10](../decoder/src/direct24_kv10/forward.h#L118)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e13_static` | `e12` | [Decoder](../workflow/kernels/e13_static/source.c) · [Probe](../workflow/kernels/e13_static-numerical/observed.c) | [Review](../workflow/short/e13_static.json) |
| `e13_direct24` | `e12` | [Decoder](../workflow/kernels/e13_direct24/source.c) · [Probe](../workflow/kernels/e13_direct24-numerical/observed.c) | [Review](../workflow/short/e13_direct24.json) |

Both paths now produce integer group sums. Two equal sums may still contribute different amounts to a row, because their weight scales differ. E14 shows how to combine them.

[Next: E14 Wo coefficients](#e14) · [Index](#from-the-cache-to-the-next-token)

## E14
**Scale the Wo group sums**

The reciprocal in E13 acted before a dot product. The coefficients here act after it. Every 64 weights have their own scale, so adding raw integer sums would give some groups too much influence and others too little.

Use the same Wo input for the fixed-point calculation and the local FP32 check within each branch. Compare five coefficient precisions. A coefficient is useful only if it preserves nonzero scales, stays within range and meets both error limits.

### Teaching example: Add two groups with different scales

A deliberately simple row: only groups 0 and 1 contribute. Their weight scales are 1/128 and 1/256. Both input encodings below describe the same example. The measurements that follow use the saved validation set.

#### Static int8

**01 · Start from the E13 reference**

```text
D₀ = D₁ = 16   s_input = 1/16
16 × (1/128) × (1/16) = 0.0078125
16 × (1/256) × (1/16) = 0.00390625
y_ref = 0.01171875
```

The two integer sums are equal, but group 0 contributes twice as much. The input scale is shared across this layer, not the weight scale.

**02 · Combine the two scales in advance**

```text
C₀ = round(2³² ÷ (16 × 128)) = 2,097,152
C₁ = round(2³² ÷ (16 × 256)) = 1,048,576
T = 16 × C₀ + 16 × C₁ = 50,331,648
```

The U0.32 coefficient includes the input scale and one group’s weight scale. A single integer multiplication per group places both terms on the same grid.

**03 · Read the row result**

```text
−2⁵⁹ ≤ 50,331,648 < 2⁵⁹
50,331,648 ÷ 2³² = 0.01171875
|0.01171875 − 0.01171875| = 0
```

The running total fits in 60 signed bits. This example is exact because the scales are powers of two. Do not multiply the input scale a second time.

#### Direct 24-bit

**01 · Account for the input fraction**

```text
D₀ = D₁ = 8,388,608 = 2²³
(8,388,608 ÷ 2²³) × (1/128) = 0.0078125
(8,388,608 ÷ 2²³) × (1/256) = 0.00390625
y_ref = 0.01171875
```

These sums use the Q0.23 grid of the teaching example. Dividing by 2²³ restores their input scale. Both terms match the static example before rounding.

**02 · Encode only the weight scale**

```text
C₀ = round(2²⁴ ÷ 128) = 131,072
C₁ = round(2²⁴ ÷ 256) = 65,536
T = 8,388,608 × (131,072 + 65,536)
= 1,649,267,441,664
```

The 24 fractional bits in U0.24 describe the weight coefficient, not the width of the input. Their shared number 24 is coincidental.

**03 · Restore both binary points**

```text
−2⁶⁷ ≤ 1,649,267,441,664 < 2⁶⁷
23 + 24 = 47
1,649,267,441,664 ÷ 2⁴⁷ = 0.01171875
|0.01171875 − 0.01171875| = 0
```

The row fits in 68 signed bits. The input fraction was never removed, so the final denominator includes it as well as the coefficient fraction.

The actual distinction appears in the recorded peak errors. At 24 fractional bits, static reached 2.57 × 10⁻³, above the 10⁻⁴ limit, while direct reached 6.84 × 10⁻⁵. At 32 bits the static peak fell to 1.06 × 10⁻⁵. The mean error limit was 10⁻⁵.

**Reading the evidence.** The reference projection receives exactly the same input as the candidate. A format must keep mean absolute error at or below 10⁻⁵ and the peak at or below 10⁻⁴, preserve nonzero coefficients and avoid overflow. The selected formats also had to clear the range checks.

**Decision.** Test 16, 24, 32, 40 and 48 fractional bits on the same local input. The narrowest eligible formats were U0.32 for static int8 and U0.24 for direct24. The latter carries the activation fraction separately.

**Hardware.** The active C checks are 22 signed bits per group and 60 for the row prefix on static int8, or 38 and 68 on direct 24-bit. The __int128 C container is not an RTL width prescription.

[Measurements](views/e14.json) · [Source records](../workflow/evidence/e14/) · Final C `wo14_matmul`: [static_kv8](../decoder/src/static_kv8/wo/wo_fixed14_runtime.h#L75) · [static_kv10](../decoder/src/static_kv10/wo/wo_fixed14_runtime.h#L75) · [direct24_kv8](../decoder/src/direct24_kv8/wo/wo_fixed14_runtime.h#L75) · [direct24_kv10](../decoder/src/direct24_kv10/wo/wo_fixed14_runtime.h#L75)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e14_static` | `e13_static` | [Decoder](../workflow/kernels/e14_static/source.c) · [Probe](../workflow/kernels/e14_static-numerical/observed.c) | [Review](../workflow/short/e14_static.json) |
| `e14_direct24` | `e13_direct24` | [Decoder](../workflow/kernels/e14_direct24/source.c) · [Probe](../workflow/kernels/e14_direct24-numerical/observed.c) | [Review](../workflow/short/e14_direct24.json) |

A row of Wo now has a scaled integer result. Its next use is an addition, but the vector that bypassed attention is usually on another grid. E15 aligns the pair.

[Next: E15 First residual](#e15) · [Index](#from-the-cache-to-the-next-token)

## E15
**Add the first residual**

Attention changes a token’s representation, but it does not replace it. The first residual adds the Wo result to the vector x that entered attention. Their integer codes cannot be added until one step means the same amount on both sides.

Keep one component of x and the matching Wo row sum T. E14 restored the row before adding it in FP32. E15 first rounds each operand to the layer’s residual grid, then adds with one extra bit. The 32-bit output here belongs to this experiment, before E22.

### Recorded example: Align the skip input with one Wo row

val_short_umbrella, position 0, layer 1, component 0. Each branch has already followed its own path through layer 0. Use its own x and T when comparing the two adders.

#### Static int8

**01 · Reproduce the earlier sum**

```text
T = −4,464,055
FP32(T ÷ 2³²) ≈ −0.001039368799
FP32(−0.003706597257 + (−0.001039368799)) ≈ −0.004745965824
```

Restore the row using the fractional count from E14. The second addend is the projected attention output; the first is the value that took the skip path.

**02 · Move both operands to Q3.28**

```text
x_code = round(−0.003706597257 × 2²⁸) = −994,982
32 − 28 = 4
wo_code = round(−4,464,055 ÷ 2⁴) = −279,003
```

The larger the original fractional count, the farther the right shift. Round the magnitude to the nearest integer before restoring the sign. Both codes now count units of 2⁻²⁸.

**03 · Add before narrowing**

```text
−994,982 − 279,003 = −1,273,985 ∈ [−2³¹, 2³¹ − 1]
−1,273,985 ÷ 2²⁸ ≈ −0.004745963961
|−0.004745963961 − (−0.004745965824)| ≈ 1.86 × 10⁻⁹
```

Check the full 33-bit sum against the signed 32-bit bounds. No clipping occurs here. The discrepancy is the effect of changing where the operands were rounded.

#### Direct 24-bit

**01 · Reproduce the earlier sum**

```text
T = −172,803,265,166
FP32(T ÷ 2⁴⁷) ≈ −0.001227841014
FP32(−0.003547480097 + (−0.001227841014)) ≈ −0.004775321111
```

Restore the row using the fractional count from E14. The second addend is the projected attention output; the first is the value that took the skip path.

**02 · Move both operands to Q3.28**

```text
x_code = round(−0.003547480097 × 2²⁸) = −952,269
47 − 28 = 19
wo_code = round(−172,803,265,166 ÷ 2¹⁹) = −329,596
```

The larger the original fractional count, the farther the right shift. Round the magnitude to the nearest integer before restoring the sign. Both codes now count units of 2⁻²⁸.

**03 · Add before narrowing**

```text
−952,269 − 329,596 = −1,281,865 ∈ [−2³¹, 2³¹ − 1]
−1,281,865 ÷ 2²⁸ ≈ −0.004775319248
|−0.004775319248 − (−0.004775321111)| ≈ 1.86 × 10⁻⁹
```

Check the full 33-bit sum against the signed 32-bit bounds. No clipping occurs here. The discrepancy is the effect of changing where the operands were rounded.

A clean addition alone does not clear the whole path. In the static run the adder itself recorded no overflow, yet upstream bridge and encoder events remained. Separate those inherited events from the adder’s own error.

**Reading the evidence.** The layer profile is one validation example, val_short_umbrella. The table below it covers the full validation bank. Its recorded verdict also tracks inherited events, so zero local overflow alone is insufficient.

**Decision.** Align the two inputs to the chosen per-layer grid, then add and narrow. The original local decision and the later shared 40-bit residual design in E22 are distinct.

**Hardware.** Keep a wide aligned temporary for both shifted operands. Count input clipping separately from saturation of the sum.

[Measurements](views/e15.json) · [Source records](../workflow/evidence/e15/) · Final C `r22_first`: [static_kv8](../decoder/src/static_kv8/residual/residual22.h#L72) · [static_kv10](../decoder/src/static_kv10/residual/residual22.h#L72) · [direct24_kv8](../decoder/src/direct24_kv8/residual/residual22.h#L72) · [direct24_kv10](../decoder/src/direct24_kv10/residual/residual22.h#L72)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e15_static` | `e14_static` | [Decoder](../workflow/kernels/e15_static/source.c) · [Probe](../workflow/kernels/e15_static-numerical/observed.c) | [Review](../workflow/short/e15_static.json) |
| `e15_direct24` | `e14_direct24` | [Decoder](../workflow/kernels/e15_direct24/source.c) · [Probe](../workflow/kernels/e15_direct24-numerical/observed.c) | [Review](../workflow/short/e15_direct24.json) |

This still leaves the source of x. At layer 0 there is no previous layer to provide it. E16 goes back to the token’s row in the embedding table.

[Next: E16 Token embedding](#e16) · [Index](#from-the-cache-to-the-next-token)

## E16
**Read the token embedding once**

The first layer uses its input twice. RMSNorm needs it immediately, while the residual adder needs it only after attention finishes. Rounding once for RMSNorm and reusing that value for the residual would discard detail too early.

Use the token ID to find the embedding row and the component index to find a group of 64. E15 restored each entry in FP32. E16 instead multiplies its signed byte by one precomputed coefficient, then rounds the full product twice, independently.

### Recorded example: One embedding, two rounding decisions

val_short_umbrella, position 0, token ID 128000, component 20 of group 0. This input precedes the Wo branch and is common to both paths.

**01 · Locate the old rounding point**

```text
x = FP32(−14 × 0.0011841781670227647)
= −0.016578493639826775
round(x × 2¹⁵) = −543
round(x × 2³¹) = −35,602,044
```

The floating-point product is rounded once before either code is produced. Keep these two codes as separate reference targets.

**02 · Form the shared integer product**

```text
C = round(0.0011841781670227647 × 2⁴⁰) = 1,302,017,664
P = −14 × 1,302,017,664 = −18,228,247,296
```

C is prepared offline. At inference the embedding byte and C come from two indexed reads. The product carries 40 fractional bits and is not rounded to FP32.

**03 · Feed the normalizer and the skip path**

```text
Q0.15: round(−18,228,247,296 ÷ 2²⁵) = −543 ∈ [−2¹⁵, 2¹⁵ − 1]
Q0.31: round(−18,228,247,296 ÷ 2⁹) = −35,602,046 ∈ [−2³¹, 2³¹ − 1]
−35,602,046 − (−35,602,044) = −2
```

The two shifts are 40 − 15 and 40 − 31. Nothing clips. The 16-bit result matches exactly, while the skip differs by two units of 2⁻³¹ because the intermediate FP32 rounding disappeared.

The validation records distinguish the number of changed codes from the size of each change. A count on the finer skip grid is not a count of clipped entries or incorrect answers.

**Reading the evidence.** Each bar covers one validation text. On the skip path, the count is the number of different Q0.31 codes. Compare it with the largest change in code units, then switch to the RMSNorm input on its coarser grid.

**Decision.** Use one integer product and round it separately to 15 and 31 fractional bits. The two outputs share their source, not their rounding error.

**Hardware.** Index the embedding row by token ID. Share a coefficient across 64 entries and fork before rounding; do not recover the skip value from the 16-bit output.

[Measurements](views/e16.json) · [Source records](../workflow/evidence/e16/) · Final C `emb_token`: [static_kv8](../decoder/src/static_kv8/model/embedding16.h#L42) · [static_kv10](../decoder/src/static_kv10/model/embedding16.h#L42) · [direct24_kv8](../decoder/src/direct24_kv8/model/embedding16.h#L42) · [direct24_kv10](../decoder/src/direct24_kv10/model/embedding16.h#L42)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e16_static` | `e15_static` | [Decoder](../workflow/kernels/embedding16_static/source.c) · [Probe](../workflow/kernels/embedding16_static-numerical/observed.c) | [Review](../workflow/short/embedding16_static.json) |
| `e16_direct24` | `e15_direct24` | [Decoder](../workflow/kernels/embedding16_direct24/source.c) · [Probe](../workflow/kernels/embedding16_direct24-numerical/observed.c) | [Review](../workflow/short/embedding16_direct24.json) |

The same two-consumer pattern occurs again after the first residual addition. This time the narrow result enters the feed-forward network, and the wide value must survive until that network finishes.

[Next: E17 FFN input and skip](#e17) · [Index](#from-the-cache-to-the-next-token)

## E17
**Feed the FFN and preserve the skip**

After the first residual addition, the hidden vector h has two jobs. Its normalized version goes to the feed-forward network (FFN). Its original value must remain available for the second addition. The second use is why a single 16-bit copy is not enough.

E16 temporarily restored h in FP32 before encoding the FFN input. E17 derives the narrow code directly from the integer sum. Hold that sum fixed so the comparison measures only the removal of the intermediate rounding.

### Recorded example: How an apparent half step changes a code

These two near-midpoint examples come from different elements of val_short_umbrella in layer 0. Compare the two calculations within one branch, not the two branches against one another.

#### Static int8

**01 · Identify the original code**

```text
pos 20 · index 284
h = −71,335,934 ÷ 2³¹ ≈ −0.03321838286
```

The signed Q0.31 code is the output of the first residual. Set it aside intact for the later addition.

**02 · Round through FP32**

```text
FP32(h) = −0.0332183837890625
round(FP32(h) × 2¹⁵) = round(−1,088.5) = −1,089
```

The FP32 conversion places the value exactly halfway between two Q0.15 codes. The tie rule selects the one farther from zero.

**03 · Round the full integer once**

```text
31 − 15 = 16
round(−71,335,934 ÷ 2¹⁶) = round(−1,088.499969) = −1,088
−1,088 − (−1,089) = 1
```

Without the FP32 conversion there is no tie. Both results fit in [−32,768, 32,767]. Only the narrow input changes by one step; the stored residual is unchanged.

#### Direct 24-bit

**01 · Identify the original code**

```text
pos 5 · index 647
h = 90,406,908 ÷ 2³¹ ≈ 0.04209899716
```

The signed Q0.31 code is the output of the first residual. Set it aside intact for the later addition.

**02 · Round through FP32**

```text
FP32(h) = 0.0420989990234375
round(FP32(h) × 2¹⁵) = round(1,379.5) = 1,380
```

The FP32 conversion places the value exactly halfway between two Q0.15 codes. The tie rule selects the one farther from zero.

**03 · Round the full integer once**

```text
31 − 15 = 16
round(90,406,908 ÷ 2¹⁶) = round(1,379.499939) = 1,379
1,379 − 1,380 = −1
```

Without the FP32 conversion there is no tie. Both results fit in [−32,768, 32,767]. Only the narrow input changes by one step; the stored residual is unchanged.

The recorded counts describe differences at the FFN input, not errors in the wide copy. A difference of one code unit can be a consequence of removing a rounding step rather than a loss of range.

**Reading the evidence.** Separate the number of changed normalization inputs from the number of changed skip codes. A one-code difference can result from alignment even when neither path clips.

**Decision.** Round h directly for the FFN normalizer while retaining its wide code separately for the second residual. The final decoder integrates this fork in r22_first.

**Hardware.** Tag the retained vector by layer and position. A later update must not overtake its paired FFN output.

[Measurements](views/e17.json) · [Source records](../workflow/evidence/e17/) · Final C `r22_first`: [static_kv8](../decoder/src/static_kv8/residual/residual22.h#L72) · [static_kv10](../decoder/src/static_kv10/residual/residual22.h#L72) · [direct24_kv8](../decoder/src/direct24_kv8/residual/residual22.h#L72) · [direct24_kv10](../decoder/src/direct24_kv10/residual/residual22.h#L72)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e17_static` | `e16_static` | [Decoder](../workflow/kernels/e17_static/source.c) · [Probe](../workflow/kernels/e17_static-numerical/observed.c) | [Review](../workflow/short/e17_static.json) |
| `e17_direct24` | `e16_direct24` | [Decoder](../workflow/kernels/e17_direct24/source.c) · [Probe](../workflow/kernels/e17_direct24-numerical/observed.c) | [Review](../workflow/short/e17_direct24.json) |

The saved residual can wait. Follow the normalized vector into W1 and W3, the two parallel projections at the entrance to the FFN.

[Next: E18 W1 and W3](#e18) · [Index](#from-the-cache-to-the-next-token)

## E18
**Format W1 and W3**

W1 and W3 read the same normalized vector but have different weights. W1 will control a gate and W3 supplies the values that pass through it. Their outputs must be paired by component; they need not share a binary point.

Keep the integer dot products and per-group coefficients. E17 restored each wide sum in FP32. E18 compares storing each projection in 16, 24 or 32 bits instead. For a fair local comparison, both paths start from the same row sum.

### Recorded example: From the first group to a W1 output

val_short_umbrella, position 2, layer 0, W1 row 0. The first two products are 0 × (−9) and (−1) × (−15). D₀ below is the recorded sum of all 64 products, and T includes all 48 groups.

#### Static int8

**01 · Scale the first group**

```text
D₀ × C₀ = −1,320 × 38,915 = −51,367,800
T = Σ(D × C) = −93,048,156
```

C₀ combines the FFN input scale and this group’s weight scale in U0.32. Every contribution to T therefore has 32 fractional bits.

**02 · Compare the two ways of storing T**

```text
FP32(−93,048,156) ÷ 2³² ≈ −0.02166446298
round(−93,048,156 ÷ 2¹²) = −22,717
```

The W1 format here is signed Q3.20. Removing 32 − 20 = 12 bits with rounding produces a code inside the signed 24-bit range [−8,388,608, 8,388,607].

**03 · Match the W3 component**

```text
a = −22,717 ÷ 2²⁰ ≈ −0.02166461945
|a − a_ref| ≈ 1.56 × 10⁻⁷
b = 159,961 ÷ 2²¹ ≈ 0.07627534866
```

Compare a with the prior W1 output, not with b. The corresponding W3 result b has its own row of weights and one more fractional bit in this layer.

#### Direct 24-bit

**01 · Scale the first group**

```text
D₀ × C₀ = −1,369 × 38,915 = −53,274,635
T = Σ(D × C) = −96,939,790
```

C₀ combines the FFN input scale and this group’s weight scale in U0.32. Every contribution to T therefore has 32 fractional bits.

**02 · Compare the two ways of storing T**

```text
FP32(−96,939,790) ÷ 2³² ≈ −0.02257055417
round(−96,939,790 ÷ 2¹²) = −23,667
```

The W1 format here is signed Q3.20. Removing 32 − 20 = 12 bits with rounding produces a code inside the signed 24-bit range [−8,388,608, 8,388,607].

**03 · Match the W3 component**

```text
a = −23,667 ÷ 2²⁰ ≈ −0.02257061005
|a − a_ref| ≈ 5.59 × 10⁻⁸
b = 171,652 ÷ 2²¹ ≈ 0.08185005188
```

Compare a with the prior W1 output, not with b. The corresponding W3 result b has its own row of weights and one more fractional bit in this layer.

The narrowest candidate did not clip, yet its rounding error was too large. Twenty-four bits were sufficient in the recorded comparisons, without forcing W1 and W3 to use the same scale.

**Reading the evidence.** The 24-bit profiles use a separate fraction per projection and layer. Compare their errors on the same branch; the width sweep pools both projections.

**Decision.** Retain signed 24-bit results with separate fractions for the two projections and each layer. Fetch the FFN format file belonging to the selected Wo branch.

**Hardware.** Match W1[i] and W3[i] by index. Buffer the faster response when the row engines finish at different times.

[Measurements](views/e18.json) · [Source records](../workflow/evidence/e18/) · Final C `f18_output`: [static_kv8](../decoder/src/static_kv8/ffn/ffn_output18.h#L76) · [static_kv10](../decoder/src/static_kv10/ffn/ffn_output18.h#L76) · [direct24_kv8](../decoder/src/direct24_kv8/ffn/ffn_output18.h#L76) · [direct24_kv10](../decoder/src/direct24_kv10/ffn/ffn_output18.h#L76)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e18_static` | `e17_static` | [Decoder](../workflow/kernels/e18_static/source.c) · [Probe](../workflow/kernels/e18_static-numerical/observed.c) | [Review](../workflow/short/e18_static.json) |
| `e18_direct24` | `e17_direct24` | [Decoder](../workflow/kernels/e18_direct24/source.c) · [Probe](../workflow/kernels/e18_direct24-numerical/observed.c) | [Review](../workflow/short/e18_direct24.json) |

The pair a and b travels together into E19. Only a passes through SiLU. The output of that function then multiplies b.

[Next: E19 SiLU and gate](#e19) · [Index](#from-the-cache-to-the-next-token)

## E19
**Interpolate the SiLU gate**

The projections now produce integer codes, but the gate still contains an exponential. Instead of evaluating that curve from scratch for every component, the decoder stores samples of SiLU and estimates the value between adjacent samples.

E18 evaluated a / (1 + exp(−a)) and multiplied it by b. E19 keeps the same input pair and changes how the curve is evaluated and how the product is rounded. Check both the gate itself and the product that W2 receives.

### Recorded example: Use the lower bits to interpolate

Continue E18 at position 2, layer 0, component 0. The selected table starts at −27, ends at 27 and stores a signed Q5.26 sample every 1/1,024. The input grid has 2²⁰ steps per unit.

#### Static int8

**01 · Calculate the reference product**

```text
a = −22,717 ÷ 2²⁰   b = 159,961 ÷ 2²¹
SiLU(a) ≈ −0.02166461945 ÷ (1 + 1.02190101) ≈ −0.01071497425
p_ref ≈ −0.01071497425 × 0.07627534866 ≈ −0.00081728841
```

The reference uses FP32 at each step. Its displayed decimals are abbreviated. The table path below starts directly with the two integer codes.

**02 · Find the address and offset**

```text
−22,717 − (−27 × 2²⁰) = 28,288,835
28,288,835 = 27,625 × 1,024 + 835
```

There are 2²⁰ / 2¹⁰ = 1,024 input steps in one table interval. The quotient selects the left entry. The remainder gives the distance toward the right entry.

**03 · Read two samples and interpolate**

```text
L = LUT[27,625] = −745,200
R = LUT[27,626] = −713,152
s = L + round((R − L) × 835 ÷ 1,024)
= −745,200 + 26,133 = −719,067
```

The result lies between the two signed samples. For an RTL implementation both reads must complete before the interpolation uses their difference.

**04 · Multiply by W3 and round for W2**

```text
26 + 21 − 26 = 21
round(−719,067 × 159,961 ÷ 2²¹) = −54,847
−54,847 ÷ 2²⁶ ≈ −0.00081728399
|p − p_ref| ≈ 4.42 × 10⁻⁹
```

The full product carries 47 fractional bits. The branch table sets how many remain. Both the interpolated result and the rounded product fit signed 32-bit storage.

#### Direct 24-bit

**01 · Calculate the reference product**

```text
a = −23,667 ÷ 2²⁰   b = 171,652 ÷ 2²¹
SiLU(a) ≈ −0.02257061005 ÷ (1 + 1.02282727) ≈ −0.01115795318
p_ref ≈ −0.01115795318 × 0.08185005188 ≈ −0.00091327907
```

The reference uses FP32 at each step. Its displayed decimals are abbreviated. The table path below starts directly with the two integer codes.

**02 · Find the address and offset**

```text
−23,667 − (−27 × 2²⁰) = 28,287,885
28,287,885 = 27,624 × 1,024 + 909
```

There are 2²⁰ / 2¹⁰ = 1,024 input steps in one table interval. The quotient selects the left entry. The remainder gives the distance toward the right entry.

**03 · Read two samples and interpolate**

```text
L = LUT[27,624] = −777,216
R = LUT[27,625] = −745,200
s = L + round((R − L) × 909 ÷ 1,024)
= −777,216 + 28,420 = −748,796
```

The result lies between the two signed samples. For an RTL implementation both reads must complete before the interpolation uses their difference.

**04 · Multiply by W3 and round for W2**

```text
26 + 21 − 25 = 22
round(−748,796 × 171,652 ÷ 2²²) = −30,644
−30,644 ÷ 2²⁵ ≈ −0.00091326237
|p − p_ref| ≈ 1.67 × 10⁻⁸
```

The full product carries 47 fractional bits. The branch table sets how many remain. Both the interpolated result and the rounded product fit signed 32-bit storage.

Improving the curve alone does not guarantee an equally good product. The candidate comparison records two peaks. The second is the error at the actual input to W2.

**Reading the evidence.** Compare the SiLU estimate and the gated product separately for mode 2. W3 can attenuate or amplify an activation difference; the product error is not a pure lookup error.

**Decision.** Read adjacent SiLU samples and interpolate using the remainder. Multiply the result by the matching W3 component. Mode 2 stores signed 32-bit samples with 26 fractional bits and emits a 32-bit gated vector.

**Hardware.** Use paired banks, a second read port or two cycles. Delay W3 and the interpolation remainder until both samples return.

[Measurements](views/e19.json) · [Source records](../workflow/evidence/e19/) · Final C `s19_lookup`: [static_kv8](../decoder/src/static_kv8/ffn/silu19.h#L97) · [static_kv10](../decoder/src/static_kv10/ffn/silu19.h#L97) · [direct24_kv8](../decoder/src/direct24_kv8/ffn/silu19.h#L97) · [direct24_kv10](../decoder/src/direct24_kv10/ffn/silu19.h#L97)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e19_static` | `e18_static` | [Decoder](../workflow/kernels/e19_static/source.c) · [Probe](../workflow/kernels/e19_static-numerical/observed.c) | [Review](../workflow/short/e19_static.json) |
| `e19_direct24` | `e18_direct24` | [Decoder](../workflow/kernels/e19_direct24/source.c) · [Probe](../workflow/kernels/e19_direct24-numerical/observed.c) | [Review](../workflow/short/e19_direct24.json) |

Each of the 8,192 FFN components now has a gated value. W2 combines them back into the 3,072 components needed by the residual path.

[Next: E20 W2 projection](#e20) · [Index](#from-the-cache-to-the-next-token)

## E20
**Project back through W2**

W2 has to read the entire gated vector for each output. At 64 entries per group, a row now spans 8,192 / 64 = 128 groups, instead of the 48 in W1. The first component from E19 contributes to the first of these groups.

E19 still used dynamic int8 encoding at W2. E20 feeds the wide gated codes directly into the projection. The two widths under test now mean different things: the precision of the weight scale and the storage width of the final output.

### Recorded example: Follow the first term through a 128-group row

val_short_umbrella, position 2, layer 0, W2 row 0. The first weight code is 29. The first group uses scale 0.00030565637280233204. The last sum below collects groups 2 through 127.

#### Static int8

**01 · Move from one product to one group**

```text
−54,847 × 29 = −1,590,563
D₀ = −402,991,872
C₀ = round(0.0003056563728 × 2³²) = 1,312,784
D₀ × C₀ = −529,041,281,691,648
```

D₀ includes the other 63 products. The input is already on a power-of-two grid, so C₀ encodes just the weight scale. The next group has its own coefficient.

**02 · Sum before reducing precision**

```text
T = −529,041,281,691,648 − 195,689,593,510,076
+ 1,732,388,991,521,121 = 1,007,658,116,319,397
26 + 32 − 19 = 39
round(T ÷ 2³⁹) = 1,833
```

The output shift is the sum of the input and coefficient fractions minus the output fraction. The result fits the signed 24-bit range [−2²³, 2²³ − 1].

**03 · Use the same reference for both projections**

```text
z_ref = Σ[(D ÷ 2²⁶) × s_weight] ≈ 0.00349601444
|1,833 ÷ 2¹⁹ − z_ref| ≈ 1.56 × 10⁻⁷
|0.00315454928 − z_ref| ≈ 3.41 × 10⁻⁴
```

The first error is the new output; the second is the earlier dynamic-input W2. The reference uses FP64 for measurement only, with the same inputs and original group scales. No reference result enters the fixed-point decoder.

#### Direct 24-bit

**01 · Move from one product to one group**

```text
−30,644 × 29 = −888,676
D₀ = −219,966,867
C₀ = round(0.0003056563728 × 2³²) = 1,312,784
D₀ × C₀ = −288,768,983,527,728
```

D₀ includes the other 63 products. The input is already on a power-of-two grid, so C₀ encodes just the weight scale. The next group has its own coefficient.

**02 · Sum before reducing precision**

```text
T = −288,768,983,527,728 − 114,179,101,022,039
+ 887,005,628,852,710 = 484,057,544,302,943
25 + 32 − 20 = 37
round(T ÷ 2³⁷) = 3,522
```

The output shift is the sum of the input and coefficient fractions minus the output fraction. The result fits the signed 24-bit range [−2²³, 2²³ − 1].

**03 · Use the same reference for both projections**

```text
z_ref = Σ[(D ÷ 2²⁵) × s_weight] ≈ 0.00335882200
|3,522 ÷ 2²⁰ − z_ref| ≈ 1.89 × 10⁻⁸
|0.00337595679 − z_ref| ≈ 1.71 × 10⁻⁵
```

The first error is the new output; the second is the earlier dynamic-input W2. The reference uses FP64 for measurement only, with the same inputs and original group scales. No reference result enters the fixed-point decoder.

Read the candidate pairs in order: coefficient bits first, output bits second. Widening the output cannot recover information already lost when a group scale was rounded.

**Reading the evidence.** Each pair lists coefficient fraction first and output width second. Holding one number fixed isolates the choice of the other. The plotted layer profile is mode 7, not all nine candidates.

**Decision.** Use mode 7: the 32-fractional-bit coefficient plane and the 24-bit signed output grid. Choose the output fraction from the branch-specific W2 table.

**Hardware.** Accumulate 128 groups per row. In mode 7 the plane index is 7 divided by 3, truncated to 2; the output index is 7 modulo 3, or 1.

[Measurements](views/e20.json) · [Source records](../workflow/evidence/e20/) · Final C `w20_matmul`: [static_kv8](../decoder/src/static_kv8/ffn/w2_integer20.h#L84) · [static_kv10](../decoder/src/static_kv10/ffn/w2_integer20.h#L84) · [direct24_kv8](../decoder/src/direct24_kv8/ffn/w2_integer20.h#L84) · [direct24_kv10](../decoder/src/direct24_kv10/ffn/w2_integer20.h#L84)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e20_static` | `e19_static` | [Decoder](../workflow/kernels/e20_static/observed.c) | [Review](../workflow/short/e20_static.json) |
| `e20_direct24` | `e19_direct24` | [Decoder](../workflow/kernels/e20_direct24/observed.c) | [Review](../workflow/short/e20_direct24.json) |

W2 has restored the original vector length. Retrieve the wide copy saved before the FFN and add the matching components.

[Next: E21 Second residual](#e21) · [Index](#from-the-cache-to-the-next-token)

## E21
**Close the FFN residual**

The FFN has finished. Its output z must be added to h, the vector saved before normalization in E17. Adding z to the normalized copy instead would change the model even if the arithmetic were exact.

Hold h and the W2 result fixed. Previously the program restored both values and added them in FP32. Now align both codes to a common grid, add them in a wider register and check the result before storage.

### Recorded example: Move one operand right and the other left

val_short_umbrella, layer 0, position 2, component 0. The skip input has 31 fractional bits. The target for this second addition has 28. The W2 input to this adder is the output from E20.

#### Static int8

**01 · Add the represented inputs**

```text
h = −1,711,386 ÷ 2³¹   z = 1,833 ÷ 2¹⁹
h + z ≈ −0.00079692621 + 0.00349617004
≈ 0.00269924384
```

This sum is the local reference. For this element the previous FP32 addition represents it exactly. The reference already includes any error inherited from W2.

**02 · Align the two codes**

```text
round(−1,711,386 ÷ 2³) = −213,923
1,833 × 2⁹ = 938,496
```

The right shift rounds the skip value. The left shift only appends zeros to the W2 code, so it changes the code’s magnitude without changing its represented value.

**03 · Check the sum against the reference**

```text
−213,923 + 938,496 = 724,573
724,573 ÷ 2²⁸ ≈ 0.00269924477
|next − (h + z)| = 2⁻³⁰ ≈ 9.31 × 10⁻¹⁰
```

The sum fits signed 32-bit storage. Its error is one quarter of a 2⁻²⁸ step, caused here by rounding h. This is not the end-to-end difference from RunQ.

#### Direct 24-bit

**01 · Add the represented inputs**

```text
h = −970,198 ÷ 2³¹   z = 3,522 ÷ 2²⁰
h + z ≈ −0.00045178365 + 0.00335884094
≈ 0.00290705729
```

This sum is the local reference. For this element the previous FP32 addition represents it exactly. The reference already includes any error inherited from W2.

**02 · Align the two codes**

```text
round(−970,198 ÷ 2³) = −121,275
3,522 × 2⁸ = 901,632
```

The right shift rounds the skip value. The left shift only appends zeros to the W2 code, so it changes the code’s magnitude without changing its represented value.

**03 · Check the sum against the reference**

```text
−121,275 + 901,632 = 780,357
780,357 ÷ 2²⁸ ≈ 0.00290705636
|next − (h + z)| = 2⁻³⁰ ≈ 9.31 × 10⁻¹⁰
```

The sum fits signed 32-bit storage. Its error is one quarter of a 2⁻²⁸ step, caused here by rounding h. This is not the end-to-end difference from RunQ.

Among the tested 16-, 24- and 32-bit versions, only 32 bits met the local criterion. Local accuracy and enough headroom for both residual sites are different design questions.

**Reading the evidence.** The per-layer plot uses the 32-bit candidate. Error against the represented sum and differences at the next interface are separate observations. E22 revisits the storage choice.

**Decision.** Evaluate the operand alignment and output rounding against the sum of the same represented inputs. This isolates the adder from errors already present in W2.

**Hardware.** Keep input alignment and output clipping as separate boundaries. Use the E22 implementation for the final branch.

[Measurements](views/e21.json) · [Source records](../workflow/evidence/e21/) · Final C `r22_second`: [static_kv8](../decoder/src/static_kv8/residual/residual22.h#L91) · [static_kv10](../decoder/src/static_kv10/residual/residual22.h#L91) · [direct24_kv8](../decoder/src/direct24_kv8/residual/residual22.h#L91) · [direct24_kv10](../decoder/src/direct24_kv10/residual/residual22.h#L91)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e21_static` | `e20_static` | [Decoder](../workflow/kernels/e21_static/observed.c) | [Review](../workflow/short/e21_static.json) |
| `e21_direct24` | `e20_direct24` | [Decoder](../workflow/kernels/e21_direct24/observed.c) | [Review](../workflow/short/e21_direct24.json) |

E22 keeps these fractional positions and spends additional bits on range at both additions.

[Next: E22 Shared storage](#e22) · [Index](#from-the-cache-to-the-next-token)

## E22
**Unify residual storage**

The first addition produces h; the second reads h back. A wider register at just one site cannot protect the other. E22 considers the two additions together, keeping the existing fractional positions so that wider storage buys range rather than finer steps.

Compare 40 and 48 bits with the earlier 32-bit representation. For each sum, check the aligned inputs, the wide addition and the stored result separately. The copy sent to the FFN normalizer remains 16 bits.

### Recorded example: Trace the wide value that survives the FFN

The 40-bit record for val_short_umbrella, position 2, layer 0, component 0. Return to the first residual and locate the source of h used in E21.

#### Static int8

**01 · Distinguish range from resolution**

```text
Q0.31: [−1, 1 − 2⁻³¹]
Q8.31: [−256, 256 − 2⁻³¹]
round(−0.0006843628361821175 × 2³¹) = −1,469,658
```

The same embedding value has the same code in either format. Eight extra integer bits extend the range by 256, while the distance between adjacent values stays at 2⁻³¹.

**02 · Align the attention result**

```text
Wo = −483,456 ÷ 2³²
round(−483,456 ÷ 2¹) = −241,728
−1,469,658 − 241,728 = −1,711,386
```

Align Wo to 31 fractional bits. Use 41 bits to keep the carry from adding two signed 40-bit operands, then check [−2³⁹, 2³⁹ − 1] before writing h.

**03 · Check the value that will be read back**

```text
x + Wo ≈ −0.00068436283618 − 0.00011256337166
≈ −0.00079692620784
−1,711,386 ÷ 2³¹ ≈ −0.00079692620784
|h − (x + Wo)| = 0
```

Compare with the sum before alignment. The second adder reads this wide h, not the FFN’s 16-bit copy. That adder uses 28 fractional bits here, despite sharing the 40-bit storage width.

#### Direct 24-bit

**01 · Distinguish range from resolution**

```text
Q0.31: [−1, 1 − 2⁻³¹]
Q8.31: [−256, 256 − 2⁻³¹]
round(−0.0006843628361821175 × 2³¹) = −1,469,658
```

The same embedding value has the same code in either format. Eight extra integer bits extend the range by 256, while the distance between adjacent values stays at 2⁻³¹.

**02 · Align the attention result**

```text
Wo = 32,732,631,896 ÷ 2⁴⁷
round(32,732,631,896 ÷ 2¹⁶) = 499,460
−1,469,658 + 499,460 = −970,198
```

Align Wo to 31 fractional bits. Use 41 bits to keep the carry from adding two signed 40-bit operands, then check [−2³⁹, 2³⁹ − 1] before writing h.

**03 · Check the value that will be read back**

```text
x + Wo ≈ −0.00068436283618 + 0.00023257933816
≈ −0.00045178349802
−970,198 ÷ 2³¹ ≈ −0.00045178364962
|h − (x + Wo)| ≈ 1.516 × 10⁻¹⁰
```

Compare with the sum before alignment. The second adder reads this wide h, not the FFN’s 16-bit copy. That adder uses 28 fractional bits here, despite sharing the 40-bit storage width.

The two residual sites have separate range records. Inspect the stored sum at each site, then the readback check at the second site. A wider format does not remove an alignment error that occurred before the add.

**Reading the evidence.** Switch between the two sites at a fixed layer. Both traces refer to the 40-bit format. Range checks on the sum and on the narrower RMSNorm input are reported separately.

**Decision.** Use 40 signed bits for both residuals. The fractional position can still vary by layer and site. Read residual1 and residual2 separately in the layer map.

**Hardware.** Retain all 40 bits in storage. Splitting across banks is legal; writing a 32-bit host integer is not equivalent.

[Measurements](views/e22.json) · [Source records](../workflow/evidence/e22/) · Final C `r22_add`: [static_kv8](../decoder/src/static_kv8/residual/residual22.h#L39) · [static_kv10](../decoder/src/static_kv10/residual/residual22.h#L39) · [direct24_kv8](../decoder/src/direct24_kv8/residual/residual22.h#L39) · [direct24_kv10](../decoder/src/direct24_kv10/residual/residual22.h#L39)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e22_static` | `e21_static` | [Decoder](../workflow/kernels/e22_static/observed.c) | [Review](../workflow/short/e22_static.json) |
| `e22_direct24` | `e21_direct24` | [Decoder](../workflow/kernels/e22_direct24/observed.c) | [Review](../workflow/short/e22_direct24.json) |

The second sum now closes one layer. There are 27 boundaries between 28 layers, and the next layer may expect a different grid. E23 follows the first crossing.

[Next: E23 Layer boundary](#e23) · [Index](#from-the-cache-to-the-next-token)

## E23
**Cross a layer boundary**

A complete integer layer can still require floating point between layers. In E22 the outgoing residual was restored to FP32 before the next layer prepared two inputs. E23 carries the integer and its fractional position across that boundary.

The receiving layer needs a narrow copy for attention RMSNorm and a wide copy for its first residual. Derive both from the sender. Rounding the narrow copy and widening it again would give a different skip input.

### Recorded example: Layer 0 hands one component to layer 1

val_short_umbrella, position 2, component 0. The 40-bit output of layer 0 has 28 fractional bits. Layer 1 needs Q3.12 at the normalizer and Q11.28 at the residual input.

#### Static int8

**01 · Read both targets from one source**

```text
x = FP32(724,573 ÷ 2²⁸) ≈ 0.00269924477
round(x × 2¹²) = 11   round(x × 2²⁸) = 724,573
```

The earlier transfer restored one value and then encoded it twice. The first code is for normalization; the second is the bypass value.

**02 · Remove the conversion**

```text
28 − 12 = 16   28 − 28 = 0
round(724,573 ÷ 2¹⁶) = 11
724,573 × 2⁰ = 724,573
```

The narrow value fits 16 signed bits. The second grid is unchanged here, so the 40-bit word passes through without rounding. Other boundaries must use their own format entries.

**03 · Separate agreement from conversion loss**

```text
|11 ÷ 2¹² − 724,573 ÷ 2²⁸| ≈ 1.3698 × 10⁻⁵
|724,573 ÷ 2²⁸ − 724,573 ÷ 2²⁸| = 0
```

Both methods delivered identical codes for this element. The narrow copy still differs from the source because a 2⁻¹² step is coarser than a 2⁻²⁸ step.

#### Direct 24-bit

**01 · Read both targets from one source**

```text
x = FP32(780,357 ÷ 2²⁸) ≈ 0.00290705636
round(x × 2¹²) = 12   round(x × 2²⁸) = 780,357
```

The earlier transfer restored one value and then encoded it twice. The first code is for normalization; the second is the bypass value.

**02 · Remove the conversion**

```text
28 − 12 = 16   28 − 28 = 0
round(780,357 ÷ 2¹⁶) = 12
780,357 × 2⁰ = 780,357
```

The narrow value fits 16 signed bits. The second grid is unchanged here, so the 40-bit word passes through without rounding. Other boundaries must use their own format entries.

**03 · Separate agreement from conversion loss**

```text
|12 ÷ 2¹² − 780,357 ÷ 2²⁸| ≈ 2.2631 × 10⁻⁵
|780,357 ÷ 2²⁸ − 780,357 ÷ 2²⁸| = 0
```

Both methods delivered identical codes for this element. The narrow copy still differs from the source because a 2⁻¹² step is coarser than a 2⁻²⁸ step.

The layer number in the boundary measurements is the receiver. Layer 1 reads layer 0; layer 27 reads layer 26. Layer 0 receives an embedding instead, as shown in E16.

**Reading the evidence.** The axis labels the receiving layer. Layer 0 has no previous decoder layer, so there are 27 boundaries. The two views show the normalization input and the next residual path.

**Decision.** Carry the signed 40-bit code and its fractional position. Independently align it to the next 16-bit normalization input and to the next 40-bit residual.

**Hardware.** Release a stored vector only when both consumers have accepted it. Route layer 27 to final normalization rather than a nonexistent layer 28.

[Measurements](views/e23.json) · [Source records](../workflow/evidence/e23/) · Final C `i23_enter`: [static_kv8](../decoder/src/static_kv8/residual/interlayer23_path.h#L6) · [static_kv10](../decoder/src/static_kv10/residual/interlayer23_path.h#L6) · [direct24_kv8](../decoder/src/direct24_kv8/residual/interlayer23_path.h#L6) · [direct24_kv10](../decoder/src/direct24_kv10/residual/interlayer23_path.h#L6)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e23_static` | `e22_static` | [Decoder](../workflow/kernels/e23_static/observed.c) | [Review](../workflow/short/e23_static.json) |
| `e23_direct24` | `e22_direct24` | [Decoder](../workflow/kernels/e23_direct24/observed.c) | [Review](../workflow/short/e23_direct24.json) |

This connects successive layers for one token. Another connection spans different tokens: later attention reads earlier K and V entries. E24 returns to the moment those entries are written.

[Next: E24 KV writer](#e24) · [Index](#from-the-cache-to-the-next-token)

## E24
**Encode K and V writes**

E01 chose how much information to store per cache element. It did not eliminate the division used to produce that element. E24 keeps the payload at 8 bits and changes only the conversion that writes it.

A key K comes from the rotated integer output of RoPE. A value V comes directly from the Wv projection. Each has a layer-specific scale. Replace division by that scale with a multiply by its stored reciprocal and a rounded shift.

### Recorded example: A 24-bit coefficient writes an 8-bit key

val_short_umbrella, layer 0, position 2, key component 0. Both branches have the same source here. The RoPE code R has 40 fractional bits; the layer’s key scale is 0.21644312143325806.

**01 · Find the code from the earlier writer**

```text
R = −4,003,893,832,128
FP32(R ÷ 2⁴⁰) ≈ −3.641520262
round(FP32(−3.641520262 ÷ 0.2164431214))
= round(−16.82437515) = −17
```

This is the reference for the encoding operation. It uses the very same R as the integer writer, not a key from a different decoder.

**02 · Encode the reciprocal before inference**

```text
C = round(2²¹ ÷ 0.21644312143325806) = 9,689,160
0 ≤ 9,689,160 < 2²⁴
R × C = −38,794,367,962,501,332,480
```

This unsigned 24-bit entry has 21 fractional bits. Table generation rounds ties to even. At runtime the full product must survive until the shift; this particular product exceeds signed 64-bit storage.

**03 · Round once and check the payload**

```text
40 + 21 = 61
⌊(|R × C| + 2⁶⁰) ÷ 2⁶¹⌋ = 17
q = −17 ∈ [−127, 127]
```

The runtime rule rounds a tie away from zero by adding half a step to the magnitude and restoring the sign. The resulting byte needs no clipping.

**04 · Check the writer and the cache separately**

```text
q_new − q_old = −17 − (−17) = 0
−17 × 0.21644312143325806 ≈ −3.67953306
|−3.67953306 − (−3.64152023)| ≈ 0.038013
```

The writers agree. The stored value still differs from the RoPE value. A more precise reciprocal and a wider cache address different errors.

The 16-, 24- and 32-bit candidates here describe the writer only. Keep the 8-bit payload unchanged when reading these comparisons. E27 will return to this same key and change the payload.

**Reading the evidence.** These three points are reciprocal widths, not cache payloads or layers. All reuse the same source for each signal. Fractional code error is measured before rounding; code disagreements are measured after it.

**Decision.** Compare 16-, 24- and 32-bit reciprocal storage with the cache held at 8 bits. The retained writer uses 24-bit reciprocals. E27 later changes the payload width and corresponding scale tables.

**Hardware.** Multiply by the selected reciprocal, round the signed magnitude at the recorded shift and clamp symmetrically. Select the KV27 table when that mode is active.

[Measurements](views/e24.json) · [Source records](../workflow/evidence/e24/) · Final C `kv24_write`: [static_kv8](../decoder/src/static_kv8/attention/kv_cache27.h#L80) · [static_kv10](../decoder/src/static_kv10/attention/kv_cache27.h#L80) · [direct24_kv8](../decoder/src/direct24_kv8/attention/kv_cache27.h#L80) · [direct24_kv10](../decoder/src/direct24_kv10/attention/kv_cache27.h#L80)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e24_static` | `e23_static` | [Decoder](../workflow/kernels/e24_static/observed.c) | [Review](../workflow/short/e24_static.json) |
| `e24_direct24` | `e23_direct24` | [Decoder](../workflow/kernels/e24_direct24/observed.c) | [Review](../workflow/short/e24_direct24.json) |

With the cache write in place, follow the current token past the last layer. Only the final normalization and vocabulary projection remain before a new token can be chosen.

[Next: E25 Final RMSNorm](#e25) · [Index](#from-the-cache-to-the-next-token)

## E25
**Normalize the final residual**

After layer 27, the last residual has a different destination. A final RMSNorm prepares one vector shared by every vocabulary row. The widths named in “static int8” and “direct 24-bit” describe Wo, not this normalizer.

Each branch has its own residual distribution. Compare 16, 24 and 32 bits within each one. The main width controls element storage; sums, products and the inverse square root can use their own formats.

### Recorded example: One output depends on all 3,072 inputs

val_short_umbrella, position 2, after layer 27. Follow component 0. Its gain is 1.765625. Each square contributes to a common mean; the totals for the other 3,071 entries are from the recorded trace.

#### Static int8

**01 · Establish the FP32 output**

```text
x = −402,524 ÷ 2²¹ ≈ −0.1919384003
m ≈ 4,314.712890625 ÷ 3,072 + 0.00001 ≈ 1.40453899
x × (1/√m) × 1.765625 ≈ −0.2859521806
```

The numerator of the mean is the recorded sum of squared inputs in the reference. Adding a small positive constant keeps the denominator nonzero.

**02 · Accumulate on the chosen grid**

```text
round(−402,524 ÷ 2⁶) = −6,289
round((−6,289)² ÷ 2¹³) = 4,828
S = 4,828 + 565,533,502 = 565,538,330
```

The input keeps 15 fractional bits. Squaring doubles that count to 30, so remove 13 bits to reach the 17 fractional bits of the accumulator.

**03 · Form the mean and address the table**

```text
M = round(565,538,330 × 5,461 ÷ 2¹⁵) + 671 = 94,251,306
⌊(M − 2²⁶) × 256 ÷ 2²⁶⌋ = 103
LUT[103] = 7,078,813
```

5,461 / 2²⁴ approximates 1/3,072. The rounded shift places the mean on a grid with 26 fractional bits; 671 is the small constant on that grid. This mean lies in [1, 2), so the table index needs no exponent adjustment.

**04 · Apply the gain and check the output**

```text
round(−6,289 × 7,078,813 ÷ 2²¹) = −21,228
round(−21,228 × 3,702,784 ÷ 2²¹) = −37,481 ∈ [−2²³, 2²³ − 1]
|−37,481 ÷ 2¹⁷ − (−0.2859521806)| ≈ 5.156 × 10⁻⁶
```

The first multiplication normalizes the component; the second applies its learned gain. Compare the result after both operations with the reference output. This is the component the classifier receives.

#### Direct 24-bit

**01 · Establish the FP32 output**

```text
x = −215,763 ÷ 2²¹ ≈ −0.102883816
m ≈ 4,148.91748047 ÷ 3,072 + 0.00001 ≈ 1.35056913
x × (1/√m) × 1.765625 ≈ −0.1563101262
```

The numerator of the mean is the recorded sum of squared inputs in the reference. Adding a small positive constant keeps the denominator nonzero.

**02 · Accumulate on the chosen grid**

```text
round(−215,763 ÷ 2¹⁴) = −13
(−13)² × 2³ = 1,352
1,352 ÷ 2² = 338
S = 338 + 135,963,888 = 135,964,226
```

The input keeps 7 fractional bits, its square is stored with 17, and the accumulator has 15. The final division by four aligns that square with the sum.

**03 · Form the mean and address the table**

```text
M = round(135,964,226 × 5,461 ÷ 2¹³) + 671 = 90,637,956
⌊(M − 2²⁶) × 256 ÷ 2²⁶⌋ = 89
round(LUT[89] ÷ 2⁸) = round(7,220,809 ÷ 256) = 28,206
```

5,461 / 2²⁴ approximates 1/3,072. The rounded shift places the mean on a grid with 26 fractional bits; 671 is the small constant on that grid. This mean lies in [1, 2), so the table index needs no exponent adjustment.

**04 · Apply the gain and check the output**

```text
round(−13 × 28,206 ÷ 2¹³) = −45
round(−45 × 14,464 ÷ 2¹³) = −79 ∈ [−2¹⁵, 2¹⁵ − 1]
|−79 ÷ 2⁹ − (−0.1563101262)| ≈ 2.0133 × 10⁻³
```

The first multiplication normalizes the component; the second applies its learned gain. Compare the result after both operations with the reference output. This is the component the classifier receives.

The narrower option passed the recorded local check on direct 24-bit, but missed it on static int8. A single element cannot establish either decision. The comparison below uses each branch’s full validation record.

**Reading the evidence.** These are 12 validation texts, not 12 layers. The candidate table includes the saved gate decision; peak relative error alone is not the complete gate. The two branches retained different formats.

**Decision.** Select this format separately by branch. The static-int8 path retained a 24-bit final RMSNorm candidate and direct24 retained a 16-bit candidate. These names describe Wo, not final normalization.

**Hardware.** Use final_norm.txt from the right branch. Keep reduction widths, lookup address, exponent correction and per-component gain distinct.

[Measurements](views/e25.json) · [Source records](../workflow/evidence/e25/) · Final C `f25_final`: [static_kv8](../decoder/src/static_kv8/output/final_rmsnorm25.h#L206) · [static_kv10](../decoder/src/static_kv10/output/final_rmsnorm25.h#L206) · [direct24_kv8](../decoder/src/direct24_kv8/output/final_rmsnorm25.h#L206) · [direct24_kv10](../decoder/src/direct24_kv10/output/final_rmsnorm25.h#L206)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e25_static` | `e24_static` | [Decoder](../workflow/kernels/e25_static/observed.c) | [Review](../workflow/short/e25_static.json) |
| `e25_direct24` | `e24_direct24` | [Decoder](../workflow/kernels/e25_direct24/observed.c) | [Review](../workflow/short/e25_direct24.json) |

The classifier reads this vector once for each vocabulary row. E26 shows one row and explains how its integer score participates in the next-token decision.

[Next: E26 Classifier](#e26) · [Index](#from-the-cache-to-the-next-token)

## E26
**Select the next token**

Every vocabulary row turns the same normalized vector into one score. The largest score selects the next token under greedy decoding. This last step matters even when only one token changes: the selected token becomes part of the next input.

The earlier classifier encoded its input again as int8. Here it consumes the E25 codes directly. All rows of a branch share the input fraction and coefficient precision, so their integer totals can be ranked without restoring floating-point scores.

### Recorded example: Build one vocabulary score from 48 groups

val_short_umbrella, position 2, vocabulary row 0. This row illustrates the arithmetic; its index is not a claim that token 0 won. The first input is the output just obtained in E25.

#### Static int8

**01 · Combine 64 integer products**

```text
−37,481 × 34 = −1,274,354
−89,450 × 30 = −2,683,500
D₀ = −1,274,354 − 2,683,500 + 10,826,422 = 6,868,568
```

The last term collects the other 62 products. The resulting dot product still uses the input’s binary point and does not yet include the group’s weight scale.

**02 · Scale and accumulate without intermediate shifts**

```text
C₀ = round(0.00033449186594 × 2²⁴) = 5,612
P₀ = 6,868,568 × 5,612 = 38,546,403,616
T = 38,546,403,616 + 16,102,746,382,514 = 16,141,292,786,130
```

The other 47 groups supply the second term in T. Each uses its own U0.24 coefficient. Since all products have the same denominator, no per-group output rounding is necessary.

**03 · Measure the approximation, rank the integer**

```text
−2⁶⁷ ≤ T < 2⁶⁷   17 + 24 = 41
16,141,292,786,130 ÷ 2⁴¹ ≈ 7.340210134
|7.340210134 − 7.340193857| ≈ 1.628 × 10⁻⁵
```

The comparison uses the original group scales on the very same input. It isolates coefficient approximation, not the complete change from E25. For selection compare T across rows and keep the smaller token ID on an exact tie.

#### Direct 24-bit

**01 · Combine 64 integer products**

```text
−79 × 34 = −2,686
−417 × 30 = −12,510
D₀ = −2,686 − 12,510 + 72,136 = 56,940
```

The last term collects the other 62 products. The resulting dot product still uses the input’s binary point and does not yet include the group’s weight scale.

**02 · Scale and accumulate without intermediate shifts**

```text
C₀ = round(0.00033449186594 × 2²⁴) = 5,612
P₀ = 56,940 × 5,612 = 319,547,280
T = 319,547,280 + 64,155,888,953 = 64,475,436,233
```

The other 47 groups supply the second term in T. Each uses its own U0.24 coefficient. Since all products have the same denominator, no per-group output rounding is necessary.

**03 · Measure the approximation, rank the integer**

```text
−2⁵⁹ ≤ T < 2⁵⁹   9 + 24 = 33
64,475,436,233 ÷ 2³³ ≈ 7.505928659
|7.505928659 − 7.505912413| ≈ 1.625 × 10⁻⁵
```

The comparison uses the original group scales on the very same input. It isolates coefficient approximation, not the complete change from E25. For selection compare T across rows and keep the smaller token ID on an exact tie.

A small score error matters most when two leading rows are close. The score comparison shows how far a number moved. To see whether that changed the substance of the answer, read the paired responses below.

**Reading the evidence.** The horizontal axis is the coefficient fraction. The top-1 count compares the winner with the local reference on matching inputs. It is not the number of incorrectly answered questions.

**Decision.** Use the 24-fractional-bit classifier coefficient plane in both branches. Reduce row scores in integer form and select the lowest token ID on an exact tie.

**Hardware.** Read tied token weights, but bind the classifier coefficients rather than the embedding coefficients. Reduce signed scores together with their token IDs.

[Measurements](views/e26.json) · [Source records](../workflow/evidence/e26/) · Final C `c26_classifier`: [static_kv8](../decoder/src/static_kv8/output/classifier26.h#L78) · [static_kv10](../decoder/src/static_kv10/output/classifier26.h#L78) · [direct24_kv8](../decoder/src/direct24_kv8/output/classifier26.h#L78) · [direct24_kv10](../decoder/src/direct24_kv10/output/classifier26.h#L78)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e26_static` | `e25_static` | [Decoder](../workflow/kernels/e26_static/source.c) | [Review](../workflow/short/e26_static.json) |
| `e26_direct24` | `e25_direct24` | [Decoder](../workflow/kernels/e26_direct24/source.c) | [Review](../workflow/short/e26_direct24.json) |

The decoder can now choose a token on either fixed-point path. With both complete, E27 changes the cache width and compares whole responses rather than isolated arithmetic alone.

[Next: E27 Cache widths](#e27) · [Index](#from-the-cache-to-the-next-token)

---
### Selection and evaluation
Compare cache widths on 20 short questions. Take four configurations to 100 complete articles.

## E27
**Select the cache widths**

In E24 the two writers agreed on the byte −17, but the value it represented was still about 0.038 away from the input. Now the decoder is complete, so we can change the number of cache levels and examine both the stored value and the eventual answer.

Within each Wo branch, use KV8 as the control. KV10, KV12 and KV16 increase the symmetric code limit for both K and V. Recompute the scale tables for the new limits while keeping nearly the same real range. Compare the 20 development answers by question, not just by total.

### Recorded comparison: The same key, followed by a paired answer

Return to the key from E24: val_short_umbrella, layer 0, position 2, component 0. Then compare two responses to a separate development question. The last line counts questions across the full set of 20: KV8 successes + gains − losses.

#### Static int8

**01 · Keep the range and reduce the step**

```text
KV8:  127 × 0.2164431214 ≈ 27.4883
KV10: 511 × 0.0537931062 ≈ 27.4883
0.2164431214 ÷ 0.0537931062 ≈ 4.02
```

The ten-bit scale is the stored FP32 value of the old scale times 127/511. Rounding the scale table can move an endpoint slightly. Each cached element costs two extra bits.

**02 · Write the ten-bit code**

```text
C = round(2¹⁹ ÷ 0.053793106228113174) = 9,746,379
q = round(−4,003,893,832,128 × 9,746,379 ÷ 2⁵⁹)
= −68 ∈ [−511, 511]
```

C still occupies 24 bits. Its 19 fractional bits and the source’s 40 make 59. The stored cache word is −68, not the reciprocal coefficient.

**03 · Compare the two reconstructions**

```text
K ≈ −3.64152023
KV8:  |−17 × 0.2164431214 − K| ≈ 0.038013
KV10: |−68 × 0.0537931062 − K| ≈ 0.016411
```

The stored key is closer in this example. That alone cannot tell us whether generating a full answer will improve. The next comparison uses the saved answers, not the distance between codes.

**04 · Question 12: the same final number**

```text
24 × 3/8 = 9   9 × 1/3 = 3
KV8:  3 → total math club membership
KV10: 3 → members in both clubs
13 + 3 − 0 = 16
```

The question asks how many students joined both clubs. One third of the nine robotics members did. Both responses ended with three, but KV8 also claimed the entire math club had only three members. KV10 identified the overlap without that mistake. This was one of three gains, with no losses.

#### Direct 24-bit

**01 · Keep the range and reduce the step**

```text
KV8:  127 × 0.2164431214 ≈ 27.4883
KV10: 511 × 0.0537931062 ≈ 27.4883
0.2164431214 ÷ 0.0537931062 ≈ 4.02
```

The ten-bit scale is the stored FP32 value of the old scale times 127/511. Rounding the scale table can move an endpoint slightly. Each cached element costs two extra bits.

**02 · Write the ten-bit code**

```text
C = round(2¹⁹ ÷ 0.053793106228113174) = 9,746,379
q = round(−4,003,893,832,128 × 9,746,379 ÷ 2⁵⁹)
= −68 ∈ [−511, 511]
```

C still occupies 24 bits. Its 19 fractional bits and the source’s 40 make 59. The stored cache word is −68, not the reciprocal coefficient.

**03 · Compare the two reconstructions**

```text
K ≈ −3.64152023
KV8:  |−17 × 0.2164431214 − K| ≈ 0.038013
KV10: |−68 × 0.0537931062 − K| ≈ 0.016411
```

The stored key is closer in this example. That alone cannot tell us whether generating a full answer will improve. The next comparison uses the saved answers, not the distance between codes.

**04 · Question 13: a loss inside a net gain**

```text
KV8:  4 × 88 − (82 + 91 + 87) = 352 − 260 = 92
KV10: 88 − 86.67 = 1.33
13 + 3 − 1 = 15
```

The student needs an average of 88 over four exams. KV8 correctly subtracted the first three scores from the required total of 352. KV10 reported the difference between averages instead. Across the 20 questions, the branch lost this one and gained three.

The wider settings did not improve both branches consistently. At KV12 the two counts were 13 and 12. At KV16 they were 13 and 16. The comparison below shows both the gains and the losses behind a total.

**Reading the evidence.** For a local write comparison the saved KV10 path supplies the same pre-write values to all widths. The answer comparison uses separate full decodes at each width. Only that second comparison includes feedback through future tokens.

**Decision.** From KV8 to KV10, core-correct answers rose from 13 to 16 for static and from 13 to 15 for direct24. KV16 reached 16 on direct24 but only 13 on static. Retain KV8 as control and KV10 as the common wider choice.

**Hardware.** Change the K/V write reciprocals, score factor, weighted-V factor and packing together. Ten bits in a 16-bit container do not save 6 bits on a physical bus.

[Measurements](views/e27.json) · [Source records](../workflow/evidence/e27/) · Final C `kv27_prepare`: [static_kv8](../decoder/src/static_kv8/attention/kv_cache27.h#L62) · [static_kv10](../decoder/src/static_kv10/attention/kv_cache27.h#L62) · [direct24_kv8](../decoder/src/direct24_kv8/attention/kv_cache27.h#L62) · [direct24_kv10](../decoder/src/direct24_kv10/attention/kv_cache27.h#L62)

| Stage | Parent | Snapshot | Short answers |
|:---|:---|:---|:---|
| `e27_static_kv10` | `e26_static` | [Decoder](../workflow/kernels/e27_static/source.c) | [Review](../workflow/short/e27_static_kv10.json) |
| `e27_static_kv12` | `e26_static` | [Decoder](../workflow/kernels/e27_static/source.c) | [Review](../workflow/short/e27_static_kv12.json) |
| `e27_static_kv16` | `e26_static` | [Decoder](../workflow/kernels/e27_static/source.c) | [Review](../workflow/short/e27_static_kv16.json) |
| `e27_direct24_kv10` | `e26_direct24` | [Decoder](../workflow/kernels/e27_direct24/source.c) | [Review](../workflow/short/e27_direct24_kv10.json) |
| `e27_direct24_kv12` | `e26_direct24` | [Decoder](../workflow/kernels/e27_direct24/source.c) | [Review](../workflow/short/e27_direct24_kv12.json) |
| `e27_direct24_kv16` | `e26_direct24` | [Decoder](../workflow/kernels/e27_direct24/source.c) | [Review](../workflow/short/e27_direct24_kv16.json) |

Two Wo paths and two retained cache widths give four configurations. E28 freezes all four before moving from development questions to full articles.

[Next: E28 Article evaluation](#e28) · [Index](#from-the-cache-to-the-next-token)

## E28
**Read the full articles**

The four configurations were chosen on short inputs. A longer article asks the decoder to keep using its cache across many more positions. To test that change in workload, freeze the scales and formats before reading the articles.

Give original RunQ and the four fixed-point configurations the same complete input for each question. Start each question with a fresh context and use greedy decoding. Grade an option by its label. For a written answer, keep the official word-overlap score separate from the review against the article.

### Recorded comparison: Read two questions before comparing totals

The saved evaluation covers 40 QuALITY and 60 MultiFieldQA-en items, one per article. The public record contains question IDs, outcomes and response fingerprints. It omits the articles and answer text. Each pair below reads from KV8 to KV10 within one Wo branch.

**01 · q002: hold the question fixed**

```text
Correct option: 4    RunQ: 2
Static int8:    4 → 4
Direct 24-bit:  2 → 4
```

All five decoders read the same 2,814 tokens about an invention in a toy rocket. RunQ chose option 2. Static selected the correct option, 4, at both widths. Only direct 24-bit switched from 2 to 4. The result tells us which choice changed, not which layer caused the change.

**02 · q022: separate wording from content**

```text
               F1 (0–100)    Review
RunQ              20            C
Static int8     20 → 0        C → C
Direct 24-bit    0 → 0        C → C
```

All five answers were correct on review (C). On the static branch, word overlap with the reference fell from 20 to 0, but the answer remained correct. Both direct 24-bit answers also scored zero. Here, word overlap alone would miss three correct answers.

**03 · Read each task with its own denominator**

```text
RunQ: 25/40 = 62.5%
Static: 23/40 = 57.5% → 27/40 = 67.5%
Direct: 22/40 = 55.0% → 26/40 = 65.0%
```

Both branches gained four correct choices in this sample. That is a ten-percentage-point difference for each. It does not imply that they changed the same four answers.

**04 · Check the written answers separately**

```text
RunQ: 42/60 = 70.0%   F1: 45.08
Static: 44/60 → 44/60   F1: 47.31 → 44.99
Direct: 44/60 → 44/60   F1: 47.71 → 50.14
```

Both fixed-point branches remained at 44 fully correct answers, while their mean F1 scores moved in opposite directions. Partial answers are a separate category, not additional full successes.

These are two tasks on 100 articles, not one pooled accuracy score. Use the question-level records to distinguish a change in wording, a change in the chosen option and a change in the reviewed content.

**Reading the evidence.** Choice accuracy measures selection among four alternatives. Short answers admit several valid phrasings, so content review and reference-word overlap are kept separate.

**Study scope.** Compare original RunQ with all four fixed configurations on 40 QuALITY questions and 60 MultiFieldQA-en questions. Keep the complete first response, the official metric and the content review as separate records.

**Hardware.** Reset the logical cache length between requests. Compare one accepted token at a time before testing autonomous generation.

[Recorded results](../articles/recorded_summary.json) · [Question manifest](../articles/roster.json) · Final C `RUNQ_LONG_PROMPT_FILE`: [static_kv8](../decoder/src/static_kv8/host/driver.h#L87) · [static_kv10](../decoder/src/static_kv10/host/driver.h#L87) · [direct24_kv8](../decoder/src/direct24_kv8/host/driver.h#L87) · [direct24_kv10](../decoder/src/direct24_kv10/host/driver.h#L87)

[All 500 recorded outcomes](../articles/outcomes.json) · [Input access](../ACCESS.md)

To continue with RTL, choose one of the four named configurations and follow its C operations, coefficient tables and memory interfaces together. The software results establish the reference behavior; they are not evidence of a synthesized accelerator.

[Continue to the four configurations](../README.md#four-configurations) · [Index](#from-the-cache-to-the-next-token)

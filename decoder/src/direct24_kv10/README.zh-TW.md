# direct24_kv10 · C 程式導讀

[English](README.md) · [RunQ](../../../README.zh-TW.md) · [互動地圖](https://weilai2025-lai.github.io/RunQ/#code/direct24_kv10) · [JSON](../../configs/direct24_kv10.json) · [RTL](../../../rtl/INDEX.md)

從 [forward.h](forward.h) 追蹤一個詞元如何通過 28 層。只編譯 [source.c](source.c)；其中的引入順序是為了滿足 C 的宣告相依性，不是實際運算順序。

**KV10 · 直接 24-bit，U0.24**. 依各層 K、V 的尺度分別寫入。KV10 編碼範圍為 -511 至 +511。 模式 2 保留加權結果的 24 位元編碼，不經過 int8 編碼器。 從 direct24/wo.bin 讀取 U0.24 欄位 c.direct，保留完整組和的累加結果。

從[配置檢查](host/edition.h)可以找到[快取表](../../params/kv10/)、[分支表](../../params/direct24/)、[共用表](../../params/shared/)。4 版共用一份 Q8 權重，各自有自己的原始碼、標頭及執行檔。

## 單獨編譯這一版

使用原生 Apple Silicon 環境、Python 3.10 以上版本、C11 Clang 與 PCRE 1。在專案根目錄執行以下指令，不需要權重，也不會啟動推論。

```sh
python3 runq.py build --config direct24_kv10
```

輸出：`work/bin/direct24_kv10`. 若要執行推論，請看[模型取得](../../../ACCESS.md)與[操作說明](../../../workflow/RUNNING.md)。

## 主機

| # | 前往 C | 輸入與輸出 | 實驗 |
|---:|:---|:---|:---|
| 01 | [啟動與設定](host/main.h#L101) | 載入模型前核對配置和綁定的表格。 |  |
| 02 | [組合提示](host/driver.h#L56) | 先讀檔頭，再組合這輪訊息並核對詞元預算。 |  |
| 03 | [分詞](host/tokenizer.h#L119) | 將完整輸入文字轉成詞元編號。 |  |
| 04 | [權重配置](model/checkpoint.h#L22) | 定位每組編碼和尺度。主機指標不是硬體的讀取埠。 |  |
| 05 | [準備係數](projection/combined_scale.h#L61) | 解碼前先準備 QKV、W1 與 W3 的組和縮放係數。 | [E06](https://weilai2025-lai.github.io/RunQ/#e06) |
| 06 | [詞元控制](host/loop.h#L29) | 先讀完已知的提示詞元，接著才把生成的詞元送回模型。 | [E28](https://weilai2025-lai.github.io/RunQ/#e28/direct24) |
| 07 | [單一位置](host/driver.h#L145) | 傳入目前的詞元和位置，決定繼續讀取或輸出。 | [E28](https://weilai2025-lai.github.io/RunQ/#e28/direct24) |

## 解碼器

| # | 前往 C | 輸入與輸出 | 實驗 |
|---:|:---|:---|:---|
| 08 | [完整前向運算](forward.h#L4) | 從 forward.h 的編號追蹤資料流。函式保留原始 RunQ 的浮點指標介面；設計 RTL 時，跨層傳遞的是 i23_next 中的固定點編碼。需要選出下一個詞元時，取樣器讀取整數分類器算出的 c26_next，不使用浮點分數副本。 |  |
| 09 | [詞嵌入](model/embedding16.h#L42) | 同一列權重分別產生正規化和殘差所需編碼。 | [E16](https://weilai2025-lai.github.io/RunQ/#e16/direct24) |
| 10 | [層間交接](residual/interlayer23_path.h#L6) | 前一層輸出分別對齊正規化與殘差支路的格式。 | [E23](https://weilai2025-lai.github.io/RunQ/#e23/direct24) |
| 11 | [正規化](norm/rmsnorm.h#L11) | 注意力與前饋網路前的正規化各有自己的數值表。 | [E02](https://weilai2025-lai.github.io/RunQ/#e02) |
| 12 | [倒平方根](norm/rsqrt.h#L44) | 查表前調整數值範圍，查表後再補回指數。 | [E03](https://weilai2025-lai.github.io/RunQ/#e03) |
| 13 | [輸入編碼](projection/fixed_input_encoder.h#L115) | 乘上該處的尺度倒數後取整並截限。 | [E05](https://weilai2025-lai.github.io/RunQ/#e05) |
| 14 | [Q、K、V 投影](projection/integer_group_sum.h#L73) | 先縮放各組點積，再加總整列並對齊輸出刻度。 | [E07](https://weilai2025-lai.github.io/RunQ/#e07) |

## 注意力

| # | 前往 C | 輸入與輸出 | 實驗 |
|---:|:---|:---|:---|
| 15 | [投影輸出](projection/qk_fixed_output.h#L71) | Q 和 K 交給旋轉模組，V 保留自己的刻度。 | [E08](https://weilai2025-lai.github.io/RunQ/#e08) |
| 16 | [位置旋轉](attention/rope_integer.h#L125) | 依位置查表，成對旋轉 Q 與 K。 | [E09](https://weilai2025-lai.github.io/RunQ/#e09) |
| 17 | [寫入快取](attention/kv_cache27.h#L80) | 依各層 K、V 的尺度分別寫入。KV10 編碼範圍為 -511 至 +511。 | [E24](https://weilai2025-lai.github.io/RunQ/#e24/direct24) |
| 18 | [注意力頭分工](attention/attention_heads.h#L16) | 每 3 個查詢頭共用 1 個 KV 頭，各頭完成後再送往 Wo。 | [E10](https://weilai2025-lai.github.io/RunQ/#e10) |
| 19 | [注意力分數](attention/attention_integer.h#L159) | 用 Q 與截至目前位置的 K 計算分數。 | [E10](https://weilai2025-lai.github.io/RunQ/#e10) |
| 20 | [Softmax](attention/softmax_integer.h#L97) | 將有效位置的分數轉成機率編碼。 | [E11](https://weilai2025-lai.github.io/RunQ/#e11) |
| 21 | [V 加權和](attention/weighted_v_tile.h#L47) | 用各位置的機率編碼對對應的 V 加權求和。 | [E12](https://weilai2025-lai.github.io/RunQ/#e12) |
| 22 | [加權結果](attention/weighted_v_integer.h#L64) | 輸出兩種 Wo 設計都會使用的有號 24 位元編碼。 | [E12](https://weilai2025-lai.github.io/RunQ/#e12) |
| 23 | [Wo 輸入](forward.h#L118) | 模式 2 保留加權結果的 24 位元編碼，不經過 int8 編碼器。 | [E13](https://weilai2025-lai.github.io/RunQ/#e13/direct24) |
| 24 | [Wo 投影](wo/wo_fixed14_runtime.h#L75) | 從 direct24/wo.bin 讀取 U0.24 欄位 c.direct，保留完整組和的累加結果。 | [E14](https://weilai2025-lai.github.io/RunQ/#e14/direct24) |

## 前饋與輸出

| # | 前往 C | 輸入與輸出 | 實驗 |
|---:|:---|:---|:---|
| 25 | [第一次殘差](residual/residual22.h#L72) | 對齊 Wo 和殘差輸入，相加後保留較寬的值給下一次加法。 | [E15](https://weilai2025-lai.github.io/RunQ/#e15/direct24) |
| 26 | [第二次正規化](forward.h#L135) | 改用前饋網路的參數再做一次正規化。 | [E17](https://weilai2025-lai.github.io/RunQ/#e17/direct24) |
| 27 | [W1、W3 投影](ffn/ffn_output18.h#L76) | 兩個閘控運算元分別保留自己的小數位數。 | [E18](https://weilai2025-lai.github.io/RunQ/#e18/direct24) |
| 28 | [SiLU 與閘控](ffn/silu19.h#L109) | 以查表內插求得 W1 的 SiLU，再與 W3 相乘。 | [E19](https://weilai2025-lai.github.io/RunQ/#e19/direct24) |
| 29 | [W2 投影](ffn/w2_integer20.h#L84) | 將閘控結果投影回隱藏向量的維度。 | [E20](https://weilai2025-lai.github.io/RunQ/#e20/direct24) |
| 30 | [第二次殘差](residual/residual22.h#L91) | 將第一個殘差和與 W2 結果相加，再交給下一層。 | [E22](https://weilai2025-lai.github.io/RunQ/#e22/direct24) |
| 31 | [最終正規化](output/final_rmsnorm25.h#L206) | 在最後一層之後才執行一次最終正規化。 | [E25](https://weilai2025-lai.github.io/RunQ/#e25/direct24) |
| 32 | [詞彙排序](output/classifier26.h#L78) | 直接比較整數總和，同分時保留編號較小者。 | [E26](https://weilai2025-lai.github.io/RunQ/#e26/direct24) |
| 33 | [選出下一個詞元](host/sampling.h#L126) | 回傳 c26_next。浮點分數副本不參與選詞。 | [E26](https://weilai2025-lai.github.io/RunQ/#e26/direct24) |
| 34 | [輸出文字](host/driver.h#L178) | 將選出的編號轉回文字，再前進到下一個位置。 | [E28](https://weilai2025-lai.github.io/RunQ/#e28/direct24) |

## 區分程式的用途

所有標頭在同一個 C 編譯單元內使用。`.inc` 保留了原本函式的區域變數範圍，請勿獨立編譯。[診斷](diagnostics/)記錄觀測值，[歷史路徑](legacy/)保留先前比較的作法，[執行環境](runtime/)管理 CPU 平行運算。

設計 RTL 時依[記憶體介面](../../../rtl/MEMORY.md)安排同步記憶體與交握。讀檔、主機指標和浮點診斷都不是可合成的資料路徑。

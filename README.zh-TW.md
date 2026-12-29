# RunQ · Llama 3.2 3B Instruct 固定點推論

**[開啟互動手冊](https://weilai2025-lai.github.io/RunQ/)** · [權重與量化參數](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1) · [4 版 C 導讀](https://weilai2025-lai.github.io/RunQ/#code/static_kv10) · [模型與權重](https://weilai2025-lai.github.io/RunQ/#access) · [GitHub Releases](https://github.com/weilai2025-lai/RunQ/releases/tag/v1.0.0)

[English](README.md) · **繁體中文** &nbsp; | &nbsp; [28 項實驗](workflow/GUIDE.zh-TW.md) · [4 個配置](#4-個配置) · [C 到 RTL](rtl/INDEX.md) · [資料取得](ACCESS.md)

原始 RunQ 已將投影權重存成 8 位元整數，但每組點積算完後，仍要轉回浮點才能縮放並加總。為了讓專用硬體能接續完成後面的運算，這項研究保留原有的量化權重，從讀入詞元編號到選出下一個詞元，逐步定下運算所需的固定點格式、係數與查找表。

**第一次閱讀**可直接從 [E01](https://weilai2025-lai.github.io/RunQ/#e01) 開始。手冊預設為英文，可在同一步切換繁中。閱讀、查表和查看程式都不必登入或下載模型。離線閱讀請下載原始碼並解壓縮，保留 `docs/` 目錄完整，再用瀏覽器開啟 [`docs/index.html`](docs/index.html)。

| 想了解的問題 | 建議從這裡開始 |
|:---|:---|
| [第一次接手 RunQ？](workflow/GUIDE.zh-TW.md#e01) | 從 0.1 寫入 K、V 再讀回的算例開始。每章末尾會說明這次選定了什麼，以及下一次實驗為何接著做。 |
| [投影怎麼改成固定點？](workflow/GUIDE.zh-TW.md#e07) | 用一列 Wq 的算例，追蹤 3,072 項乘積如何分成 48 組，再看係數用在哪裡。 |
| [為什麼有兩條 Wo 分支？](workflow/GUIDE.zh-TW.md#e13) | 兩條路徑接收同一個注意力輸出，差別在投影前是否再取整一次。下一步才決定各自的組和縮放係數。 |
| [精度提高後，回答變好了嗎？](#作答結果) | 先看短題如何用來選擇快取位寬，再比較 100 道長文題的結果。 |
| [要從哪個模組開始做 RTL？](rtl/INDEX.md) | 從 Wq 一列開始，沿著檔案位址、載入介面與同步記憶體讀取，對照 C 的整數運算。 |
| [如何讓 AI agent 接手？](AGENTS.md) | 指定配置、層與運算。讀取紀錄不等於授權模型推論或對外發布。 |

## 4 個配置

注意力將各位置的 V 加權後，送進輸出投影 **Wo** 的是 24 位元向量。靜態分支先把分量重新編為 8 位元整數，直接分支則保留原有的 24 位元編碼。兩者使用相同的 8 位元權重。後續詞元還會反覆讀取 **KV 快取**裡的鍵和值，因此每條分支又各保留 2 種快取位寬。

| 設定檔 | Wo 輸入 × 權重 | 組和縮放係數 | 每個 K 或 V 元素 | 最終 C 程式 |
|:---|:---|:---|:---|:---|
| [`static_kv8`](decoder/configs/static_kv8.json) | 8 × 8 位元 | U0.32 | 8 位元 | [導讀](decoder/src/static_kv8/README.zh-TW.md) · [前向運算](decoder/src/static_kv8/forward.h) · [逐層資料](https://weilai2025-lai.github.io/RunQ/#config/static_kv8/0) · [Wo 數值](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv8/1?tensor=Wo) |
| [`static_kv10`](decoder/configs/static_kv10.json) | 8 × 8 位元 | U0.32 | 10 位元 | [導讀](decoder/src/static_kv10/README.zh-TW.md) · [前向運算](decoder/src/static_kv10/forward.h) · [逐層資料](https://weilai2025-lai.github.io/RunQ/#config/static_kv10/0) · [Wo 數值](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1?tensor=Wo) |
| [`direct24_kv8`](decoder/configs/direct24_kv8.json) | 24 × 8 位元 | U0.24 | 8 位元 | [導讀](decoder/src/direct24_kv8/README.zh-TW.md) · [前向運算](decoder/src/direct24_kv8/forward.h) · [逐層資料](https://weilai2025-lai.github.io/RunQ/#config/direct24_kv8/0) · [Wo 數值](https://weilai2025-lai.github.io/RunQ/#explorer/direct24_kv8/1?tensor=Wo) |
| [`direct24_kv10`](decoder/configs/direct24_kv10.json) | 24 × 8 位元 | U0.24 | 10 位元 | [導讀](decoder/src/direct24_kv10/README.zh-TW.md) · [前向運算](decoder/src/direct24_kv10/forward.h) · [逐層資料](https://weilai2025-lai.github.io/RunQ/#config/direct24_kv10/0) · [Wo 數值](https://weilai2025-lai.github.io/RunQ/#explorer/direct24_kv10/1?tensor=Wo) |

U0.32 和 U0.24 是分別保留 32 和 24 個小數位的無號係數，用來縮放**每組點積的結果**，不是將 Wo 輸入編成 int8 的係數。請依配置和層號（0–27）查閱[逐層參數](decoder/layers.csv)，再透過[檔案對照表](decoder/bindings.json)找出所需資料。4 個配置共用同一份模型權重。

**推論環境：原生 Apple Silicon Mac（arm64）。** 使用 ARM NEON 點積和 macOS 的 dispatch，不支援 x86 或 Rosetta。專案可以放在任意目錄。從 [C 模組索引](decoder/README.md) 選一版，編譯不需要權重。

## 查閱實際數值

直接開啟[權重與量化參數](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1)，起點是 Wq 第 1 層、第 0 列。第 0 欄的權重為 `-115`（`0x8D`）。點選第 0 組與第 1 組，兩組的**組和縮放係數**分別是 `96,829` 與 `81,744`。色格逐一列出權重，長條圖則每組顯示 1 個係數。展開「RTL 列映像」可核對每個位元組在 32 位元字組中的位置。這是資料排列方式，並非硬體模擬結果。

- [同一層比較 4 個配置](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1?view=tables&table=kv)：切換模組可查格式、尺度、倒數編碼和參數檔原值。
- [查閱完整查找表](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1?view=lut&lut=rope)：指定索引，或在 RoPE 選取詞元位置與頻率組，即可對照編碼與還原值。
- **不用安裝**即可瀏覽各層每個矩陣的第 0 列、所有 RMSNorm 增益、參數表和完整查找表。要看**其他任一列**，請按「本機檔案」，選取已安裝的 RunQ 資料夾，或[解壓縮後的檔案](ACCESS.md)。瀏覽器只在本機分頁讀取，不上傳檔案，不需要分詞器，也不執行推論。

## 取得模型與參數

[Llama 3.2 3B Instruct · RunQ Q8](https://github.com/weilai2025-lai/RunQ/releases/tag/v1.0.0) 包含 2 個權重分卷與 1 個分詞器和係數包。閱讀並同意 [Llama 3.2 授權](notices/Llama-3.2-LICENSE.txt)和[使用政策](notices/Llama-3.2-USE_POLICY.md)後，在專案根目錄執行：

```sh
python3 prepare.py release --accept-llama-license
```

自動下載、合併並核對 7 份檔案，沒有推論。安裝時請預留約 7 GiB。長文原文與答案另依各資料集條款取得，見[離線匯入與資料集說明](ACCESS.md)。

## 研究流程

[![從 KV 快取到長文評估的 4 階段](docs/workflow-zh-TW.svg)](workflow/GUIDE.zh-TW.md)

| 階段 | 當時的決策 |
|:---|:---|
| [01 · E01–04](workflow/GUIDE.zh-TW.md#e01) | 先用 13 份校準文字量測數值範圍，再用另外 12 份文字檢查超界與取整誤差。 |
| [02 · E05–12](workflow/GUIDE.zh-TW.md#e05) | 依序接通投影、位置旋轉、注意力分數、Softmax 與 V 加權和。[E11](workflow/GUIDE.zh-TW.md#e11) 說明後續沿用的設定為何仍有一項誤差門檻未通過。 |
| [03 · E13–26](workflow/GUIDE.zh-TW.md#e13) | 從 Wo 入口分成兩路，分別接上殘差加法、前饋網路、正規化與分類器。 |
| [04 · E27–28](workflow/GUIDE.zh-TW.md#e27) | 各種加寬方案都與同一分支的 KV8 比較。確定配置後，沿用原有格式和尺度回答長文題。 |

## 作答結果

在 **20 道開發短題**中，使用 KV8 時，兩條分支各有 13 題答到核心。換成 KV10 後，靜態分支增加到 16 題，直接分支增加到 15 題。直接分支雖然多答對 2 題，逐題看卻是 3 題改善、1 題退步。再加寬到 KV12，兩條分支分別只有 13 和 12 題答到核心；KV16 則是 13 和 16 題。相較於 KV8，只有 KV10 在兩條分支都有改善，每個元素也僅多用 2 位元，因此長文測試選用 KV10，並保留 KV8 作為對照。[短題原答與評級](workflow/short/final.json)

在 **100 道長文題**中，每個配置都讀取相同的 40 篇 QuALITY 文章與 60 篇 MultiFieldQA-en 文章。下表最後 3 欄是依文章內容評讀短答的結果。Answer F1 衡量用詞重疊程度，並不是答對率。

| 配置 | 選擇題答對 / 40 | 平均 Answer F1 / 100 | 短答正確 / 60 | 部分正確 | 錯誤 |
|:---|---:|---:|---:|---:|---:|
| 原始 RunQ | 25 | 45.08 | 42 | 9 | 9 |
| 靜態 int8 · KV8 | 23 | 47.31 | 44 | 8 | 8 |
| 靜態 int8 · KV10 | 27 | 44.99 | 44 | 6 | 10 |
| 直接 24-bit · KV8 | 22 | 47.71 | 44 | 6 | 10 |
| 直接 24-bit · KV10 | 26 | 50.14 | 44 | 6 | 10 |

兩條分支改用 KV10 後，選擇題都多答對 4 題。短答的平均 F1 雖然一降一升，4 個配置完整答對的題數卻都是 44 題。這是這批題目的觀察結果，不能據此推論所有輸入的正確率或晶片速度。[統計摘要](articles/recorded_summary.json) · [500 筆結果](articles/outcomes.json) · [題目清單](articles/roster.json)

## 重現方式

手冊直接呈現保存的量測。以下指令供日後有需要時在專案根目錄執行。第一行只需要 Python，讀取既有紀錄，不啟動模型。

```sh
python3 runq.py replay --step 14
```

備妥[授權檔案與編譯環境](ACCESS.md)後，才可用下列指令產生新的結果：

```sh
python3 runq.py build --config static_kv10
python3 runq.py demo --config static_kv10 --name first-demo
python3 runq.py stages --step 13 --case 12 --name clubs
```

數值量測、長文與整條流程的用法請見[執行指南](workflow/RUNNING.md)。流程沿用當時選定的格式，不會重新搜尋所有淘汰的候選，也不會將舊的人工評級套用到新回答。新結果存入 `work/`，與歷史紀錄分開。

## 研究範圍與來源

Wei In Lai · Northwestern University · Built with Llama.

[隨附的 RunQ 原始碼](decoder/upstream/runq.c)源自 [llama2.c](https://github.com/karpathy/llama2.c) 系列。[實驗使用的原始對照版本](decoder/src/origin/source.c) · [授權聲明](Notice.txt) · [取得與散布範圍](ACCESS.md)。固定點 C 程式是後續 RTL 設計的數值參考。SystemVerilog 範例不代表已完成加速器合成。模型檔案依 Llama 條款另外提供，長文原文不隨專案散布。

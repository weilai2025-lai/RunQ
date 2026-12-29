# Reproducing a decision or a run · 重現決策與推論

[Home](../README.md) · [28 decisions](GUIDE.md) · [28 項決策](GUIDE.zh-TW.md) · [Assets](../ACCESS.md) · [Agents](../AGENTS.md)

Run from the **repository root**, not the `workflow/` folder. The illustrated handbook and the recorded decisions need no model. Choose exactly the level of work you intend. This edition packages the procedures and historical results, not a new execution certificate.

從**專案根目錄**執行。看手冊或查決策不必跑模型。以下由小到大列出不同用途，並非要求逐一執行；本版記載歷史結果，不代表交接時重新跑過。

## 1. Look up E14 without inference · 查閱舊紀錄

```sh
python3 runq.py replay --step 14
```

The program reads the [recorded sweep](evidence/e14/coefficients.json), [limits](evidence/e14/method.json) and [range checks](evidence/e14/selection.json). It combines per-layer errors using the recorded sample counts. Of 16, 24, 32, 40 and 48 fractional bits, the narrowest supported choices were 32 for the static Wo path and 24 for the direct path. Changing E14 does not change the input encoding selected at E13.

E14 比較 5 種組和係數，依各層樣本數計算平均誤差，再看最大誤差、範圍和非零係數是否被取整為零。這與 E13 決定是否先將 Wo 輸入重新編成 int8 是不同的決策。指令只讀既有數據，不重新搜尋格式。

## 2. Build a selected decoder · 建立選定的解碼器

**Supported target: native arm64 macOS on Apple Silicon.** The fixed C kernels use ARM NEON dot products and system dispatch. Do not use x86, Rosetta or a translated shell. Reading the site and archived evidence is platform-independent. Use Python 3.10+, C11 Clang and **PCRE 1** (`pcre.h`, not PCRE2). Set `CC` to a compiler path if needed. The build finds `pcre-config` or uses `PCRE_PREFIX`. Run commands from the extracted project root; the driver resolves files relative to its own location even when called from another directory.

推論目標是原生 arm64 的 Apple Silicon Mac，請勿使用 x86 或 Rosetta。純閱讀不受平台限制。只編譯一版請用第一行，不需要權重。第二行會啟動模型，先取得[模型與係數](../ACCESS.md)。更換版本請使用[首頁列出的配置 ID](../README.zh-TW.md#4-個配置)，另取執行名稱。`origin` 為對照版本。

```sh
python3 runq.py build --config static_kv10
python3 runq.py demo --config static_kv10 --name first-demo
```

## 3. Inspect one historical stage · 指定單一步驟

```sh
python3 runq.py stages --step 13 --case 12 --name clubs
python3 runq.py stages --step 14 --bank validation --case 1 --name wo14
```

The first command follows both E13 paths on short question 12. The second uses the first numerical validation text. `--case` is one-based within its bank: `calibration` (13), `validation` (12), `short` (20). A [plan](stages.json) binds each step to an archived kernel, inputs, switches, parent and saved answers. E00 is the original. For E01–04 several plans intentionally use the same source with different switches. The [historical recipes](recipes/index.json) document the original searches; their workspace paths are not portable commands.

前者在第 12 道社團題比較兩條 Wo 路徑，後者讀取第 1 份驗證文字。依 [執行規格](stages.json) 的 `parent` 找前一步，不要用檔名順序推斷。輸出在 `work/stages/<name>/<bank>/`，歷史回答保留在 [short/](short/)。E27 比較的起點是同一分支 E26 的 KV8；最後的短題比較另含相同生成預算的補充紀錄。

## 4. Run one article · 指定一篇文章

Install [both article sources](../ACCESS.md) first. The first command checks that the encoded prompt matches the saved sequence without generating an answer. The second makes **five** new runs on the same question. Inspect `work/runs/toy/q002/` and keep the attempt folders.

先準備長文輸入。第一行檢查提示詞元，第二行才讓原版及 4 個配置回答同一道題。程式比較原答指紋並計算官方指標；[已確認的人工評讀](../articles/review_status.json)只適用於歷史回答。新回答要另行評讀。

```sh
python3 runq.py preflight --question q002 --config all
python3 runq.py articles --question q002 --config all --threads 4 --name toy
```

## 5. Optional full run · 選用的完整流程

**Expensive.** Budget disk, CPU and uninterrupted time before opting in. Use an unchanged name only to resume the same setup. The selected-path pipeline reads the stored decisions, applies the calibration and validation inputs to the retained plans, then runs the development and article cases. It does **not** recreate all discarded parameter sweeps, choose formats autonomously or award human ratings.

**此處才是整批推論。** 這條流程會啟動大量 C 運算，請先確認資源。它沿用當年選定的參數，並非從零尋找最佳格式。相同名稱只供原設定續跑。不要刪改未完成的紀錄，換配置或輸入時改用新名稱。未完成的嘗試不算最後結果。

```sh
python3 runq.py pipeline --name research01 --threads 4 --confirm-batch
```

If only article runs are needed, use `python3 runq.py articles --question all --config all --threads 4 --name reading01 --confirm-batch` **instead**. Do not run both commands to obtain one study.

只需長文時改用上面單獨的 `articles` 指令，不要在完整流程後重複執行。若結果不同，先比對檔案指紋、輸入詞元、設定、生成上限與停止條件。若仍有差異，保留新紀錄，不能以修改歷史答案或評級使兩者一致。

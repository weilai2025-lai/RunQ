# Materials and access · 資料取得

[RunQ](README.md) · [繁體中文首頁](README.zh-TW.md) · [Execution guide](workflow/RUNNING.md) · [File manifest](assets/required.json)

**Read first.** The handbook and code are readable without a model. The [versioned GitHub release](https://github.com/weilai2025-lai/RunQ/releases/tag/v1.0.0) contains the exact Q8 export, tokenizer and coefficient planes. Long articles and reference answers are not included.

**先閱讀，再決定是否需要模型。** 手冊、程式和歷史結果都不需要權重。執行推論使用本頁的 7 份檔案，長文題目與參考答案須另依資料集條款取得。

**Inspect without inference.** [Weights & parameters](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1) includes a reference row for every matrix, the RMSNorm gains, format maps and lookup tables. To open every row, review the terms below and select **Local files**. Either choose the folder prepared by `prepare.py release`, or extract the three release ZIPs and select both checkpoint parts and the five coefficient files. Keep the two `wo.bin` files in separate folders. They can be selected one at a time. The tokenizer is only needed for inference.

**只查數值，不執行推論。** [權重與量化參數](https://weilai2025-lai.github.io/RunQ/#explorer/static_kv10/1)內附各矩陣第 0 列、RMSNorm 增益、格式與查找表。查詢其他列前請先閱讀下方授權，再按「本機檔案」選取 `prepare.py release` 安裝好的資料夾。也可先解壓縮 3 份 Release 檔案，再選取 2 份權重分卷和 5 份係數檔。兩份 `wo.bin` 請保留在各自的資料夾，可以分次選取。查看數值不需要分詞器。

The reader checks the first block and each requested 1 MiB block against the pinned release. This is not a full-file verification. Files are read locally and disconnected on reload. A copied page link records the coordinates, not access to the files.

手冊按區塊核對檔案開頭與實際讀取的部分，每塊 1 MiB，並非逐一檢查整份檔案。資料不會上傳，重新整理後須再選取。分享的頁面連結只包含座標，不包含本機檔案的存取權。

## 1. Runtime files · 推論檔案

The [Llama 3.2 3B Instruct model card](https://huggingface.co/meta-llama/Llama-3.2-3B-Instruct) is the starting point for the upstream terms. Read the [Community License](notices/Llama-3.2-LICENSE.txt), [acceptable use policy](notices/Llama-3.2-USE_POLICY.md) and [notices](Notice.txt). The original model repository does **not** supply this particular RunQ checkpoint and all of its derived tables. Do not rename another export to match.

[`assets/required.json`](assets/required.json) lists the expected byte lengths and SHA-256 fingerprints. These identify a particular export; hashes do not grant rights. Allow about 3.55 GiB for the installed files in addition to any separate ZIP or download cache.

| Relative path | Use · 用途 |
|:---|:---|
| `model/llama3_2_3b_instruct_q8.bin` | Shared Q8 matrix data and scales · 共用權重與尺度 |
| `model/tokenizer.bin` | Token IDs and text · 詞元編碼與文字 |
| `decoder/params/shared/embedding.bin` | Fixed-point embedding parameters · 詞嵌入參數 |
| `decoder/params/shared/w2.bin` | FFN output projection · 前饋輸出投影 |
| `decoder/params/shared/classifier.bin` | Vocabulary scores · 詞彙分類器 |
| `decoder/params/static/wo.bin` | Static Wo group coefficients · 靜態分支組和係數 |
| `decoder/params/direct24/wo.bin` | Direct Wo group coefficients · 直接分支組和係數 |

### GitHub Releases · 取得模型

Built with Llama. The ZIPs are publicly downloadable. The command-line confirmation is not a server-side access gate. Read the license and acceptable use policy above before using them. Public availability does not waive any terms.

下載檔案前請閱讀上方授權及使用政策。GitHub 公開附件不設登入或同意門檻，安裝指令的確認旗標不會取代授權條件。

| [Release v1.0.0](https://github.com/weilai2025-lai/RunQ/releases/tag/v1.0.0) | Contents · 內容 |
|:---|:---|
| [01.zip](https://github.com/weilai2025-lai/RunQ/releases/download/v1.0.0/Llama-3.2-3B-Instruct-RunQ-Q8-01.zip) | First half of the Q8 checkpoint · 權重前半部 |
| [02.zip](https://github.com/weilai2025-lai/RunQ/releases/download/v1.0.0/Llama-3.2-3B-Instruct-RunQ-Q8-02.zip) | Second half of the same file · 同一權重檔的後半部 |
| [Parameters.zip](https://github.com/weilai2025-lai/RunQ/releases/download/v1.0.0/Llama-3.2-3B-Instruct-RunQ-Q8-Parameters.zip) | Tokenizer, embedding, W2, classifier, static Wo and direct Wo · 分詞器和 5 份係數 |

After acceptance, run **one** command below. The first uses HTTPS; for offline installation keep all three ZIPs under their original names in `work/downloads/`. Do not concatenate the ZIPs. The installer checks the [archive fingerprints](assets/release.json), joins the uncompressed weight bytes in order, then checks each [installed file](assets/required.json). It never overwrites a different file. Budget about 7 GiB for 3.03 GiB of archives and 3.55 GiB of installed data. Temporary online downloads are removed on exit; offline originals are kept.

同意條款後，請在專案根目錄**擇一**執行。第一行自動下載。離線時請把 3 份 ZIP 保留完整檔名放入 `work/downloads/`，使用第二行。程式只合併解壓後的權重位元組，先核對壓縮檔，再核對安裝檔，不會執行推論或覆蓋不同內容的檔案。

```sh
python3 prepare.py release --accept-llama-license
python3 prepare.py release --accept-llama-license --from-dir "work/downloads"
```

### Existing authorized handover · 既有交接包

**Local route.** If you already have the separate private handover, point to its extracted root or ZIP. This is not the GitHub source ZIP.

**本機方式。** 已持有另行提供的完整交接包時可改用下列其中一行。不要將 GitHub 原始碼 ZIP 或上面的權重分卷交給 `local`。

```sh
python3 prepare.py local "work/RunQ_Research_Handover.zip"
python3 prepare.py local "work/RunQ_Research_Handover"
```

If an authorized private handover also includes the exact 100 study inputs and answer keys, add `--articles` to the chosen local command. In that case skip section 2. Do not commit the resulting files.

若完整交接包已包含 100 題輸入及答案，且授權涵蓋這些資料，可在上述其中一行末尾加上 `--articles`，不必再做第 2 節。這些檔案只能留在個人工作區，不要提交到 Git。

## 2. Article inputs · 文章與題目

Use the original sources under their respective conditions. The repository includes [study IDs and fingerprints](articles/roster.json), not the source texts, long answers or official reference answers. Do not download copies from a mirror just because the filenames agree.

| Source | File to supply | Selection |
|:---|:---|:---|
| [QuALITY](https://github.com/nyu-mll/quality) · v1.0.1 | `data/v1.0.1/QuALITY.v1.0.1.htmlstripped.dev` | 40 questions, one per article |
| [LongBench v1](https://huggingface.co/datasets/zai-org/LongBench/tree/5e628be450b7e67fb7ae6e201bd6d8f7056f7672) · MultiFieldQA-en | `multifieldqa_en.jsonl` inside `data.zip` | 60 questions, one per article |

The source revisions recorded for the study are `f84977c40dbfef70c9cab48037b7becfc8e45f73` for QuALITY and `5e628be450b7e67fb7ae6e201bd6d8f7056f7672` for LongBench data. Keep source files outside the project. The importer uses the original IDs, reconstructs the two prompt templates and checks the exact article and prompt bytes. The study IDs are not contiguous; use the manifest, not a loop over 1 to 100. Never trim whitespace or substitute a missing article.

請依各來源的條件取得上表的 2 個檔案，放在專案以外的資料夾。每篇文章各取 1 題。研究編號不連續，應依清單找原題號。匯入工具會重建提示文字並檢查原文和提示的指紋；遇到版本不符時，應先查明來源，不能修改空格或自行換題。

```sh
python3 prepare.py articles \
  --quality "work/datasets/QuALITY.v1.0.1.htmlstripped.dev" \
  --longbench "work/datasets/multifieldqa_en.jsonl"
```

## 3. Before sharing · 分享前

The [llama2.c license](notices/llama2.c-LICENSE.txt) and the [LongBench code license](notices/LongBench-code-LICENSE.txt) concern their respective upstream code. They do not constitute a blanket license for all research files, weights or article texts. [LongBench code](https://github.com/THUDM/LongBench) and dataset access are separate. Keep the exact source notices with any approved distribution. Confirm the rights to the project code and derived data with the appropriate owners before releasing them.

這份專案未替整個專案指定新的開源授權。上游程式授權不等於論文程式、模型與文章都可以再散布。再散布前應確認專案權利人、可分享的內容和授權，保留適用聲明。請以尚未匯入私有檔案的乾淨副本發布，不要分享執行過推論的工作目錄。

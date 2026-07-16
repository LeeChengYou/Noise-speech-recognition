# 碩士論文研究計劃書：基於 Whisper 之噪音強健語音辨識 — Aurora-2 與 Aurora-3 實驗規劃

> 版本：v1.0（文獻回顧已整合，方法選型已定案）
> 日期：2026-07-16
> 依據：`paper/auroua2.pdf`（Aurora-2 官方實驗框架）、`paper/aurora3.pdf`（Aurora-3 官方資料集說明）

---

## 1. 研究目標

以 OpenAI Whisper 為基準模型，系統性評估其在 **人工加噪（Aurora-2）** 與
**真實車內噪音（Aurora-3）** 兩類噪音語音上的辨識能力，並比較多種噪音處理策略
（降噪前處理、多條件 fine-tune、資料增強等）的效益，產出可供碩士論文使用的
準確、可重現的實驗數據。

核心研究問題（RQ）：

- **RQ1**：Whisper zero-shot 在不同 SNR / 噪音類型 / 真實車內條件下的 WER 劣化曲線為何？
  與 Aurora 官方 HTK / ETSI AFE 基線相比如何？
- **RQ2**：fine-tune（含多條件訓練資料）能將 Whisper 的噪音強健性提升多少？
  在「見過的噪音（Aurora-2 Test A）」與「沒見過的噪音（Test B）/ 通道失配（Test C）」
  上的泛化差異為何？
- **RQ3**：降噪前處理（speech enhancement front-end）接 Whisper **何時有益、何時有害**？
  （文獻顯示 SE 前端在大型 ASR 上常反而傷害——見 §6.2）
  增益如何隨「模型尺寸 × SNR × 噪音類型」變化？Observation Adding 等混合策略能否補救？
- **RQ4**：人工加噪（Aurora-2）上得到的結論，是否能轉移到真實錄音（Aurora-3）？

---

## 2. 資料集規格（依官方文件）

### 2.1 Aurora-2（Hirsch & Pearce, ISCA ASR2000）

- 來源：TIDigits 美式英文連續數字（"oh"/"zero"/1–9，1–7 位數字串），
  降採樣至 **8 kHz**，經 G.712 頻率特性濾波後人工加噪。
- 噪音 8 種：subway、babble、car、exhibition hall、restaurant、street、airport、train station。
- SNR 檔位：clean、20、15、10、5、0、−5 dB。
- 訓練集兩種模式（各 8440 句）：
  - **Clean-condition training**：全乾淨（G.712 濾波）。
  - **Multi-condition training**：4 種噪音（subway/babble/car/exhibition）× {clean, 20, 15, 10, 5 dB}。
- 測試集（每組 1001 句 × 7 SNR）：
  - **Test A**：與 multi-condition 訓練相同的 4 種噪音（匹配噪音）。
  - **Test B**：另外 4 種噪音（restaurant/street/airport/station；不匹配噪音）。
  - **Test C**：2 種噪音（subway/street）＋ **MIRS** 通道濾波（通道失配）。
- 官方基線：HTK whole-word digit HMM（16 states、3 Gaussians/state）。
- 慣例指標：**word accuracy / WER，對 0–20 dB 五個 SNR 取平均** 報告，
  另附 per-SNR、per-noise 明細。

### 2.2 Aurora-3（SpeechDat-Car 子集）

- 來源：SpeechDat-Car 計畫，**真實車內錄音** 的連續數字，多語言
  （官方系列涵蓋芬蘭語、西班牙語、德語、丹麥語等，依實際取得的語言版本為準）。
- 雙麥克風：close-talk（近講）與 hands-free（遠場），涵蓋多種行車噪音條件
  （怠速、市區、高速公路、開窗等）。
- 官方三種實驗條件：
  - **WM（Well-Matched）**：訓練/測試涵蓋相同的麥克風與噪音分布。
  - **MM（Medium Mismatch）**：中度失配（訓練與測試的噪音條件部分不同）。
  - **HM（High Mismatch）**：高度失配（近講訓練、遠場測試）。
- 取樣率 8 kHz；官方基線同為 HTK 數字 HMM。
- 定位：Aurora-2 驗證「人工加噪」下的方法，Aurora-3 驗證方法在
  **真實噪音＋真實通道** 下是否成立——這是論文論證強度的關鍵。
- **注意**：本節為官方協定描述；實際實驗規模（語言版本、句數）
  待 Phase 0 資料盤點後鎖定（見 §2.3），目前不可視為已定案。

### 2.3 待確認事項（Phase 0 完成前為 blocking）

- [ ] 實際持有的 Aurora-2 / Aurora-3 資料完整性盤點（語言版本、授權、目錄結構、標註格式）。
- [ ] Aurora-3 實際取得哪些語言 → 決定 Whisper 多語言評估範圍。
- [ ] 8 kHz → 16 kHz 上採樣策略確定（Whisper 輸入需 16 kHz；文獻標準做法即直接上採樣）。
- [ ] 於 IEEE Xplore / ISCA Archive 手動補查「Aurora-2/3 × 現代模型」，
      確認 §6.1(d) 的文獻空白主張成立（網路搜尋已查無，尚缺非 arXiv 老會議之確認）。
- [ ] 補驗兩篇擷取失敗的論文全文（DQLoRA arXiv 2507.10313、adapter-noise arXiv 2402.18275）
      與一則低信心數字（graphcore「20.8%→11.1%」）——引用前必須釘死原始出處。

---

## 3. 基準模型與實驗設計

### 3.1 Whisper 基準（Phase 1：zero-shot）

- 模型尺寸掃描：`tiny` → `base` → `small` → `medium` → `large-v3` / `large-v3-turbo`
  （先用 small/medium 打通 pipeline，最終報告至少含 3 個尺寸的尺寸-強健性曲線）。
- 解碼設定 **固定並寫入設定檔**（論文可重現性要求）：
  - `temperature=0`（greedy）、`condition_on_previous_text=False`（防 hallucination 累積）、
    `language` 強制指定、`task=transcribe`、關閉 timestamps（純轉寫）。
- 8 kHz 音訊統一以同一套 resampler 上採樣至 16 kHz（工具與參數記錄於實驗設定）。

### 3.2 文字正規化與 WER 計算（數據準確性的核心）

數字串辨識的 WER 極易被正規化規則扭曲，規則必須先凍結再跑實驗：

- Whisper 會輸出 "123" 或 "one two three" 混雜 → 建立 **確定性正規化器**：
  阿拉伯數字 → 逐位數字詞；"oh"/"o"/"zero" 依 TIDigits 標註慣例對應；
  去除標點、大小寫、多餘詞。
- 正規化器需有 **單元測試**（含 "oh" vs "zero"、連寫數字、Whisper 常見幻覺樣式）。
- WER 工具統一（jiwer 或 SCTK sclite），全論文只用一套；
  報告時同時附 raw WER 與 normalized WER 的差異說明。
- Aurora 慣例對齊：報 word accuracy 與 WER，0–20 dB 平均＋逐 SNR/噪音/測試集明細。
- 統計檢定：對關鍵比較（如 zero-shot vs fine-tune）做 bootstrap 信賴區間或
  MAPSSWE 檢定，論文數據不可只報單點。
- **錯誤分類**：低 SNR 下 Whisper 的 hallucination 是獨立病態（見 §6.1a），
  insertion/hallucination rate 與 substitution/deletion 分開統計與報告；
  極端 WER 句子逐句人工抽查。

### 3.3 Aurora-2 實驗矩陣（Phase 2–3）

| # | 系統 | 訓練資料 | 測 A | 測 B | 測 C | 回答 |
|---|------|----------|------|------|------|------|
| E0 | 官方 HTK 基線（引用官方數字） | clean / multi | ✓ | ✓ | ✓ | 對照 |
| E1 | Whisper zero-shot（各尺寸） | 無 | ✓ | ✓ | ✓ | RQ1 |
| E2 | Whisper FT-clean | clean training | ✓ | ✓ | ✓ | RQ2 |
| E3 | Whisper FT-multi | multi-condition | ✓ | ✓ | ✓ | RQ2 |
| E4 | 降噪前端 + Whisper zero-shot | 無（前端用預訓練降噪） | ✓ | ✓ | ✓ | RQ3 |
| E5 | 降噪前端 + Whisper FT | 依 E3 | ✓ | ✓ | ✓ | RQ3 |
| E6 | （擴充）動態噪音混合增強 FT | multi + 增強 | ✓ | ✓ | ✓ | RQ2/3 |
| E7 | wav2vec2-robust / WavLM + CTC FT（第二基準線） | multi-condition | ✓ | ✓ | ✓ | RQ2 對照 |

- fine-tune 起始超參：HF 官方 recipe（LR 1e-5、batch 16、5000 steps、warmup 500、
  fp16＋gradient checkpointing）；full FT vs LoRA 以小規模先導決定（§6.3-1）。
- 降噪前端定案：DEMUCS ＋ CMGAN（預訓練權重），＋ Observation Adding 對照（§6.3-2）。

### 3.4 Aurora-3 實驗矩陣（Phase 4）

- 對每個持有語言，跑官方 WM / MM / HM 三條件：
  - A1：Whisper zero-shot（多語言能力直接測）。
  - A2：Whisper FT（各條件官方訓練集）。
  - A3：Aurora-2 上勝出的噪音處理方法移植過來 → 驗證 RQ4。
  - A4：wav2vec2-robust / WavLM + CTC fine-tune（第二基準線，與 A2 同協定）。
- 分析軸：人工加噪 vs 真實噪音的方法效益差異；近講 vs 遠場；語言間差異。

### 3.5 延伸方向（時間允許才做，不列入承諾）

- 增強前端與 Whisper 的 joint fine-tune。
- Attention-head 層級的 hallucination 修復（Calm-Whisper 路線）移植到 Aurora 場景。

（註：wav2vec2/WavLM 第二基準線已升格為承諾工作，見 E7／A4 與 §6.3-3。）

---

## 4. 工程與可重現性規範

- 每個實驗一份 config（YAML/JSON）：模型、資料、解碼、正規化、種子全記錄。
- 結果落地為 CSV/JSON（per-utterance 假設輸出 + per-condition 匯總），
  不允許只留 stdout 數字；圖表由結果檔重生成。
- 隨機種子固定；GPU/套件版本記錄（requirements + 環境快照）。
- 每完成一個實驗矩陣格子即落檔（結果 + config + git commit）。
- 資料集不進 git；程式與 config 進 git。

## 5. 階段時程（以 2026-07 起算，供調整）

| Phase | 內容 | 產出 | 預估 |
|---|---|---|---|
| 0 | 資料盤點、8k→16k pipeline、正規化器＋單元測試、WER 工具定案 | 可跑通的 eval pipeline | 2–3 週 |
| 1 | Whisper zero-shot 全矩陣（Aurora-2 A/B/C × 7 SNR × 尺寸） | RQ1 完整數據＋劣化曲線 | 2–3 週 |
| 2 | Whisper fine-tune（clean / multi-condition） | RQ2 數據 | 4–6 週 |
| 3 | 降噪前端實驗（E4–E6） | RQ3 數據 | 4–6 週 |
| 4 | Aurora-3 全套（zero-shot / FT / 方法移植） | RQ4 數據 | 4–6 週 |
| 5 | 統計檢定、消融、論文撰寫 | 論文章節 | 持續 |

## 6. 文獻回顧與方法定案（待補）

> 完整文獻筆記（含全部來源 URL）：
> - `paper/notes/lit-whisper.md`：Whisper 噪音評估、fine-tune recipe、數字串正規化陷阱、Aurora 上的現代模型先例。
> - `paper/notes/lit-noise.md`：降噪前端譜系與「增強是否傷 ASR」證據、SSL 噪音強健性、可比較的近期基準。

### 6.1 Whisper 於噪音環境之相關研究（依 lit-whisper 調查，完整來源見 paper/notes/lit-whisper.md）

**(a) 噪音下的行為**：Whisper 對加性噪音比監督式基準強（原論文, arXiv 2212.04356），
但 WER 隨 SNR 下降近似指數上升；其內部表徵並非噪音不變——反而高度關聯噪音類型
（Whisper-AT, arXiv 2307.03183, 2023）。低 SNR / 非語音輸入會觸發**獨立的
hallucination 病態**（自信地捏造文字，非單純替代錯誤）：−4/−2 dB 下 hallucination
rate 增加約 20 個百分點，同篇並提出 attention-head 層級修復法，
可降 >80% hallucination 且 WER 幾乎不受影響（arXiv 2501.11378, 2025）；
Calm-Whisper（arXiv 2505.12969, 2025）為同路線的後續工作。
→ **設計含義**：Aurora-2 的 0/−5 dB 檔位預期大量 hallucination 插入錯誤，
結果章節應把 insertion/hallucination rate 與 substitution WER **分開報告**。

**(b) Fine-tune recipe**：HF 官方 recipe 為 encoder+decoder 全參數微調
（LR 1e-5、batch 16、5000 steps、warmup 500、fp16＋gradient checkpointing）；
LoRA/PEFT 訓練 <1% 參數，加超參搜尋可再降 6–21% relative WER
（MDPI Appl. Sci. 2025）。8 kHz 電話頻寬的標準做法就是直接上採樣到 16 kHz，
查無更複雜的頻寬擴展方案。可直接複用的程式資源：HF blog notebook、
HF Audio Course ch.5、vasistalodagala/whisper-finetune repo。
（推斷，非文獻明說：Aurora 每條件句數少且句子極短，LoRA 樣本效率可能較優、
full FT 有災難性遺忘風險——列為實驗中要驗證的假設，E2/E3 同時跑兩種方式的小規模先導。）

**(c) 正規化陷阱（直接命中本論文）**：正規化選擇可讓 WER 從 21.83% 變 11.29%
（arXiv 2408.16287, 2024），且該文明確指出 token "O" 在 "Oh"/"0"/"zero" 間的歧義
——正是 Aurora 數字評分的核心問題。另一文（arXiv 2409.02449, 2024）警示
Whisper 內建 normalizer 會製造虛假的 WER 改善，正規化方式必須在論文中明文報告。
→ 支持 §3.2 的「凍結正規化器＋雙軌報告（raw / normalized）」設計。

**(d) 文獻空白（論文貢獻點）**：經 ~10 種查詢變化，**查無任何現代 E2E/SSL 模型
（Whisper/wav2vec2/conformer）在官方 Aurora-2/Aurora-3 測試集上的結果**；
既有結果全為 2000 年代 HMM/GMM 時代。與 §6.2(d) 的 benchmark 遷移現象互相印證。
→ 本論文可主張「首次以 Whisper 系統性回填 Aurora 基準」為貢獻之一，
但需先在 IEEE Xplore 與 ISCA Archive 手動補查非 arXiv 的會議論文確認（列入 Phase 0）。

### 6.2 噪音處理方法譜系與選型（依 lit-noise 調查，完整來源見 paper/notes/lit-noise.md）

**(a) 降噪前端 + ASR：不必然有益，大型 ASR 上常有害——這改寫了 RQ3 的假設。**

- 正面：bridge module（學習混合權重）+ CMGAN/DEMUCS/MP-SENet/SEMamba 接
  Whisper base 可相對降 WER 7–9%，但接 large-v3 只剩 2.6%
  （*Bridging the Gap*, arXiv 2406.12699, 2024）——模型越大，前端增益越小。
- 負面：*When De-noising Hurts*（arXiv 2512.17562, 2025）在 Whisper large-v3 /
  Parakeet / Gemini 上測 MetricGAN+ 前端，**40 種條件全部是原始噪音音訊優於增強後**；
  *When Denoising Hinders*（arXiv 2603.04710, 2026）在 SAM-Audio + Whisper
  zero-shot 上同樣得到負面結果。機制：SE artifacts/失真對 ASR 的傷害蓋過去噪效益
  （*Rethinking Processing Distortions*, IEEE/ACM TASLP 2024）。
- 對策階梯（成本由低到高）：Observation Adding（原始/增強訊號加權混合）→
  bridge module → SE+ASR 聯合微調。針對 ASR loss 訓練的前端
  （Front-End Adaptation Network, arXiv 2406.18928）比獨立訓練的通用 SE 可靠。

→ **論文機會點**：RQ3 從「降噪幫助多少」改為「降噪何時幫助、何時傷害」——
在 Aurora-2 的受控 SNR 檔位上量化「SE 增益 × 模型尺寸 × SNR」三維關係，
並用 Observation Adding 做低成本補救對照。這比單純堆方法更有論文價值。

**(b) SSL 模型抗噪性**：WavLM 因預訓練含 masked speech denoising 目標，
天生優於原版 wav2vec 2.0（arXiv 2110.13900）；噪音上 continued-pretrain 的
wav2vec2.0 可打平或小勝同尺寸 Whisper，惟同尺寸比較下 Whisper 在重疊語音
與更多樣噪音場景仍較好——兩者互有優劣（CPT-Boosted W2V2, arXiv 2409.14494）。CHiME-4 上 adapter 微調 ≈ 全參數微調
效果、成本低很多（arXiv 2402.18275）。→ 支持把 wav2vec2/WavLM+CTC 從
「延伸方向」升為正式第二基準線。

**(c) 資料層面方法**：multi-condition + MUSAN 混噪 + SpecAugment 是低成本
高性價比基線，低 SNR 時 noise-aware training 邊際效益最大——已有論文在
Whisper 四種尺寸上做過同型消融（arXiv 2509.25878, 2025），方法論可直接借鑑。

**(d) Benchmark 現況（重要）**：2021–2026 幾乎查無在 Aurora-2/3/4 上的新論文，
學界主流已遷移至 CHiME-7/8 DASR（WavLM/Whisper backbone）。
→ 論文須主動論證選用 Aurora 的理由：8 kHz 電話頻寬與 Whisper 訓練域差異大、
Aurora-2 提供受控 SNR 檔位可做乾淨的消融、Aurora-3 有真實車內噪音與
官方 WM/MM/HM 失配協定；並將定位寫成「小詞彙受控噪音實驗」，
在相關研究章節明示 benchmark 遷移現象。**加分項**：官方 HTK/AFE 基線數字
仍可引用，且「用現代模型回填經典 benchmark」本身有對照價值。

### 6.3 本論文方法定案與理由

依 §6.1–6.2 證據定案三條方法線（依優先序）：

1. **多條件 fine-tune ＋ MUSAN/SpecAugment（主方法）**
   證據最強、成本最低、工具鏈現成（HF recipe＋SpeechBrain/ESPnet 內建增強）。
   E2/E3 先以小規模先導比較 full FT vs LoRA，勝者跑完整矩陣。
2. **降噪前端對照實驗（回答「SE 何時有益/有害」）**
   選 DEMUCS（facebookresearch/denoiser）＋ CMGAN 兩個預訓練前端直接接 Whisper，
   在 Aurora-2 受控 SNR 檔位量化「SE 增益 × Whisper 尺寸 × SNR」，
   並以 Observation Adding（原始/增強加權混合）作低成本補救對照。
   預期結論方向（依文獻）：小模型受益、大模型受害——若 Aurora 上重現，
   即是在受控條件下驗證了 2025–2026 的爭議發現，論文論述價值高。
3. **wav2vec2-robust / WavLM + CTC fine-tune（第二基準線）**
   HF 預訓練權重直接可用；與 Whisper 同資料同協定比較，
   呼應 WavLM denoising 預訓練優勢的文獻主張，也支撐論文題目的模型對比軸。

**論文貢獻主張（暫定）**：
(i) 首次以現代大型 ASR（Whisper）系統性回填 Aurora-2/3 基準（待 Phase 0 補查確認）；
(ii) 受控 SNR 下的「降噪前端 × 模型尺寸」增益/傷害地圖；
(iii) 人工加噪（Aurora-2）結論對真實車內噪音（Aurora-3）的可轉移性檢驗；
(iv) 數字串評分的正規化協定與 hallucination 分離報告方法。

## 7. 風險與對策

| 風險 | 對策 |
|---|---|
| Whisper 對 8 kHz 窄帶音訊效果差 | Phase 1 先量化；必要時比較不同上採樣/帶寬擴展 |
| 低 SNR / 純噪音段 hallucination 汙染 WER | 固定解碼參數、no-speech 門檻、逐句人工抽查極端值 |
| 數字正規化規則爭議影響數據可信度 | 正規化器凍結＋單元測試＋論文中明文列出規則 |
| 降噪前端 artifacts 反傷 ASR | 文獻已知問題，實驗中保留「原始 vs 增強」對照組 |
| Aurora-3 語言版本不齊 | Phase 0 盤點後即調整範圍，不影響 Aurora-2 主線 |
| 算力不足以 full FT large 模型 | 以 small/medium full FT ＋ large PEFT（LoRA）替代 |

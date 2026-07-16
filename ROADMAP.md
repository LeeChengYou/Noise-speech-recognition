# 實驗路徑規劃書（ROADMAP）：Aurora-2/3 噪音 ASR 碩士論文

> 版本：v1.0（§4–§6 已依三份文獻調查補齊）
> 日期：2026-07-16
> 上位文件：`PLAN.md`（研究設計與方法選型）——本文件負責「執行順序、分工、風險排雷、未來方向」。

---

## 1. 現況與硬約束

**手上已有**：
- Aurora-2（英文數字串，人工加噪，8 kHz）。
- Aurora-3 四語言：**芬蘭語、德語、西班牙語、丹麥語**（SpeechDat-Car 真實車內錄音）。

**硬約束**：
- **訓練資料尚未到位**（待補上）。→ 路徑規劃的第一原則：
  **凡是不需要訓練的實驗全部前置**，fine-tune 實驗先把程式與規格備妥、等資料到位即開跑。
- 「訓練資料待補」的具體所指（官方 train split vs 額外真實資料）已排入 **S0.0**
  作為 Stage 0 第一項工作，其結果定義 Stage 1 範圍。
- 算力假設：學術單卡（≤24GB）環境。已查明：Whisper-large full FT ≈24GB（貼上限）、
  LoRA 微調餘裕充足；wav2vec2/WavLM 下游微調推斷 12–16GB；小模型 full FT 無虞
  （出處：paper/notes/lit-landscape.md 子問題 5）。
  → 若卡為 24GB：**large 由 VRAM 限制預先定案走 LoRA**；
  S1.1 先導實驗只裁決 small/medium 的 full FT vs LoRA，兩個決策不衝突。

**Aurora-3 四語言的分析價值**（現在就能規劃）：
Whisper 訓練資料量：德語、西班牙語 = 高資源；芬蘭語、丹麥語 = 相對低資源。
→ 四語言天然構成「Whisper 語言資源量 × 真實噪音強健性」的雙軸分析，
zero-shot 階段就能產出論文素材。

---

## 2. 實驗路徑圖（依資料可得性分段）

### Stage 0 — 立即可做（不需任何訓練資料）

| # | 工作 | 產出 | 依賴 |
|---|------|------|------|
| S0.0 | **釐清「訓練資料待補」所指**：官方 train split 未取得？或另需真實場景資料？（問使用者＋盤點對照） | Stage 1 範圍定義 | 無 |
| S0.1 | 資料盤點：兩資料集目錄結構、句數、標註格式、SNR/條件分佈清點腳本 | 盤點報告 + 統計表 | 無 |
| S0.2 | Eval pipeline：8k→16k 重採樣、數字正規化器（含四語言數字詞表）＋單元測試、WER 工具定案 | 可重複執行的 eval 程式 | S0.1 |
| S0.3 | 文獻空白確認：IEEE Xplore / ISCA Archive 手動補查（PLAN §6.1d） | 貢獻主張成立與否 | 無 |
| S0.4 | **Whisper zero-shot 全矩陣**：Aurora-2 Test A/B/C × 7 SNR × ≥3 尺寸 | RQ1 完整數據 | S0.2 |
| S0.5 | **Aurora-3 四語言 zero-shot**：WM/MM/HM 測試分割 × 尺寸 × 語言 | 語言資源量 × 噪音分析 | S0.2 |
| S0.6 | 降噪前端 zero-shot 對照（E4）：DEMUCS/CMGAN + Whisper，無需訓練 | RQ3 第一批數據 | S0.4 |
| S0.7 | Hallucination 分析：低 SNR 錯誤分類（insertion vs substitution） | 論文分析章素材 | S0.4/S0.5 |

**Stage 0 完成即有論文一整章的數據**（zero-shot 基準＋SE 前端效應＋hallucination 分析），
不受訓練資料延誤影響——這是路徑設計的關鍵保險。

### Gate G1（Stage 0 → Stage 1 的決策閘）

門檻為初始設定值，S0.4 數據出來後可修訂一次（修訂需記錄理由）：

- 若 large-v3 zero-shot 在 Aurora-2 **0–20 dB 平均 WER ≤ 5%**（接近天花板）→
  fine-tune 論述重心轉向「小模型 FT 能否追上大模型 zero-shot」（效率敘事）。
- 若 zero-shot 在 **0 dB 檔位或 Aurora-3 HM 條件 WER ≥ 30%**（崩壞）→
  fine-tune 敘事為「強健性補洞」。
- 若 SE 前端在 medium 以上尺寸使 WER 上升（文獻預期方向）→
  Observation Adding 補救實驗升優先級。

### Stage 1 — 訓練資料到位後（fine-tune 主線）

| # | 工作 | 對應 PLAN 實驗 |
|---|------|----------------|
| S1.1 | FT 先導實驗：full FT vs LoRA 小規模對比（單一條件），勝者定案 | E2/E3 先導 |
| S1.2 | Whisper FT-clean / FT-multi 全矩陣 | E2、E3 |
| S1.3 | SE 前端 + FT、動態噪音混合增強 FT | E5、E6 |
| S1.4 | wav2vec2-robust / WavLM + CTC FT（第二基準線） | E7 |
| S1.5 | Aurora-3 四語言 FT（WM/MM/HM）＋ 第二基準線 | A2、A4 |

### Gate G2：Aurora-2 勝出方法確定後才進入 A3（方法移植），避免全組合爆炸。

### Stage 2 — 整合分析

- A3 方法移植（RQ4：人工加噪 → 真實噪音可轉移性）。
- 統計檢定（bootstrap CI / MAPSSWE）、消融、錯誤分析、論文撰寫。

### Stage 3 — 延伸方向（選配，依 §6 未來方向盤點後挑 0–1 項）

（待 §6 補齊後定案，候選：LLM 辨識後糾錯、音訊 LLM 對比、test-time adaptation、
attention-head hallucination 修復移植。）

---

## 3. 過渡期策略（訓練資料未到位期間）

- Stage 0 全量推進（上表）。
- fine-tune 程式先寫好＋以極小量現有資料 dry-run（過擬合測試：能在 100 句上
  過擬合＝程式正確），資料到位即開跑。
- 替代資料策略（依 lit-pitfalls 調查定案）：
  - **Aurora-2（英文數字串）**：詞彙封閉、TTS 合成風險低 → 過渡期可用
    TTS 生成數字串＋動態加噪撐訓練資料（文獻：TTS 增強最高 14.3% 絕對 WER
    降幅, arXiv 2410.16726；傳統增強在 17–30h 語料上 34% 相對改善, arXiv 2501.00425）。
  - **Aurora-3（四語言真實車內）**：TTS 難模擬車內噪音＋口音真實分布 →
    過渡期以 cross-lingual curriculum（英→目標語言）為候選，但文獻警告
    遷移不一定優於直接用少量目標語真實資料（arXiv 2502.04883）——
    兩者都保留對照組，不預設遷移必勝。

---

## 4. 模型實作軌道與已知困難（依 lit-pitfalls 調查，完整來源見 paper/notes/lit-pitfalls.md）

### 4.1 Whisper fine-tune 的已知失敗模式與對策

| 坑 | 證據 | Aurora 對策（寫入 S1.1 先導規格） |
|---|---|---|
| 災難性遺忘（小模型更嚴重，會誤判語言） | 論文（Adapter Integration 2023; arXiv 2408.10680） | 只需英+芬/德/西/丹 → 風險可接受；跨語言共用 checkpoint 時用 LoRA＋保留原語言驗證集監控 |
| 小資料過擬合／LR 敏感 | 論文（Springer 2024：凍結底層 10–20 層改善 4–6%） | LR 1e-5 起、held-out 早停；**不照搬官方 5000-step 步數** |
| **短句（<2–3s）FT 是 hallucination 高風險場景** | 論文（Calm-Whisper 2025：靜音分布不匹配、EOS 過早） | Aurora 數字串全是短句，正中此坑 → 先導實驗必測「逐句餵入 vs 多句拼接成長音檔」兩種餵法 |
| LoRA alpha 預設 heuristic（α=2r）會加劇幻覺 | 論文（arXiv 2412.15726：α/r=0.2 消除幻覺並改善 WER） | LoRA 先掃 α/r 比值，不用預設 |
| Timestamp token 的 vocab 坑；靜音開頭 bias | 社群（HF #20225；whisper #620） | 不需詞級時間戳 → 一律 `<|notimestamps|>`；推論時開頭靜音裁到 <0.3s；**語言 token 顯式指定**（噪音下自動偵測不穩） |

### 4.2 低資源語言（芬蘭/丹麥）的實務困難

- 兩語言都在 Whisper「原生 WER<50% 可用門檻」的 57 語言內，fine-tune ROI 高
  （丹麥語 medium FT 後約 16–17% WER）。
- **丹麥語特殊現象**：LoRA 下 substitution/deletion 下降但 **insertion 不降反升**
  （arXiv 2603.27981）→ 分析丹麥語結果時必須看錯誤類型分解，不能只看整體 WER。
- 芬蘭語為附著語，數詞有格變化（yksi/yhden…）→ S0.2 正規化器需涵蓋變格形；
  另檢查 tokenizer 對芬蘭語數詞的切分合理性。

### 4.3 wav2vec2/WavLM + CTC 的已知坑

- CTC 單卡訓練本身收斂不穩（HF #13660）；凍結 feature extractor 換穩定性、
  犧牲部分效能（arXiv 2501.09459）→ 先凍結求穩，再視結果解凍。
- **8 kHz 上採樣的效能損失查無直接量化論文（推斷：4–8 kHz 頻段資訊不可恢復，
  摩擦音受損）** → 這是本論文可以自己補上的量化空白，
  「8kHz 上採 vs 頻寬影響」列入必做 ablation（Whisper 與 SSL 模型都測）。
- <10h 小資料可 FT 的文獻數字多為同分布樂觀值，跨頻寬/跨域要打折看待。

### 4.4 降噪前端整合的工程注意事項

- 核心：SE artifact 對 ASR 的傷害大於原噪音（cost function mismatch；
  artifact 與語音/干擾/噪音三者正交——arXiv 2404.14860、2403.06387），
  與 PLAN §6.2(a) 相互印證。
- 實驗組設計：**「無前端 baseline」與「SE＋Observation Addition 混合」都必須在場**，
  不做「有無 SE」二選一。
- 工程 sanity check：SE 輸出的能量分布 histogram 與 clipping 檢查
  （clipping/能量偏移對 ASR 的量化影響查無論文，屬推斷，自行檢查成本低）。
- 取樣率在「資料→SE→ASR」全鏈路對齊（SE 模型多為 16 kHz，順序：先上採再 SE）。

## 5. 主流噪音 ASR 版圖：模型 × 資料集（依 lit-landscape 調查，完整來源見 paper/notes/lit-landscape.md）

### 5.1 現役模型版圖（2024–2026）

| 模型 | 定位 | 可微調 | 噪音公開結果 | 單卡 24GB |
|---|---|---|---|---|
| Whisper（本論文基準） | 弱監督大規模，事實標準 | 是 | 原論文加噪實驗；後續大量第三方 | full FT 貼上限；LoRA 綽綽有餘 |
| NVIDIA Parakeet-TDT-0.6B-v3 | 工業級，噪音 SNR 掃描最完整（−5dB 仍 12.2% WER, arXiv 2509.14128） | 是（CC-BY） | 最完整 | ✅ 最省 |
| NVIDIA Canary-1B-v2 | 多語 ASR+AST | 是 | SNR 掃描公開 | ❌ 需多卡 |
| OWSM v3.1/v4 | 全開源重現 Whisper 路線（ESPnet） | 是 | 無系統性噪音掃描（推斷） | ✅（<1B CTC 版） |
| Zipformer/icefall | 學術高效 baseline | 是 | 無原生噪音評測（推斷需自跑） | ✅ |
| SeamlessM4T v2 / w2v-BERT 2.0 | Meta 多語，噪音下比 Whisper-v2 少 56% 錯誤（官方 blog） | 是 | 有但來源為官方宣稱 | 邊界 |
| Google USM | 2B 閉源 | **否** | — | ❌ |

→ **對本論文的含義**：若要在 Whisper／wav2vec2 之外加第三個對照模型，
**Parakeet-TDT-0.6B** 是最合理選擇（噪音評測公開最完整、單卡最省、授權寬鬆）——
列為 Stage 3 選配，不進主線。

### 5.2 現役噪音資料集/benchmark

- **旗艦**：CHiME-8 DASR（真實遠場會議，英語，需申請）。
- **人工混噪標準件**：WHAM! / LibriMix / DNS Challenge（開源易取；DNS 2024 後
  未見新屆，推斷已停辦）。
- **車內場景（與 Aurora-3 最對口）**：ICMC-ASR（ICASSP 2024）、AISHELL-5
  （Interspeech 2025，首個公開車內多通道資料集）——**但均為中文**，
  語言與芬/德/西/丹不對齊；可在論文中引用作「車內 ASR 現況」對照，不做實驗。

### 5.3 本論文在版圖中的定位

- 主流已遷移 CHiME/車內中文資料集，**歐語系車內噪音＋窄詞彙受控 SNR 的組合
  是空缺**——Aurora-2/3 + Whisper 的實驗填的正是這個位置。
- 定位語（論文可用）：「在受控 SNR 與真實車內條件下，系統性量化現代大型 ASR
  的噪音強健性，並回填被現代文獻遺留的 Aurora 基準」。

## 6. 未來可走方向盤點（依 lit-landscape 調查，可行性含推斷）

| 方向 | 代表工作 | 可行性（單卡、碩論時程） |
|---|---|---|
| (a) LLM/GER 辨識後糾錯 | RobustGER（arXiv 2401.10446, 2024；WER 最高降 53.9%） | **高**——只需 Whisper N-best 輸出＋文字端 LLM，不動聲學模型，最適合接在本論文 baseline 之後 |
| (b) 音訊 LLM 直接 ASR | Qwen2-Audio、SALMONN、Gemini（arXiv 2407.10759） | 中——僅適合「推論比較」，微調成本高 |
| (c) Test-time adaptation | SUTA、Continual TTA（arXiv 2406.11064, EMNLP 2024） | **高**——逐句自適應、不改權重，低成本延伸 |
| (d) SE+ASR 聯合訓練 | 2025 特徵融合路線 | 低-中——文獻反覆證實前端降噪傷大型 Whisper，需先過消融 |
| (e) 大規模聲學模擬增強 | Mega-ASR（arXiv 2605.19833, 2026） | 中——資料擴增類對單卡友善，管線開發成本高 |

**建議**（Fable 裁決）：Stage 3 若只挑一項，選 **(a) GER 糾錯或 (c) TTA**——
兩者都直接復用 Stage 0/1 的產出（N-best 輸出、逐句推論流程），邊際成本最低，
且與「降噪前端有害」的主線發現形成「不動聲學模型的替代路線」敘事。

### 6.1 多語言分析軸（Aurora-3 專屬機會）

- 西/德 = Whisper Tier-1 高資源（Large-v3 MLS 西語 WER 2.92%）；
  芬蘭語官方無公開數字、第三方微調後 8.2%（Finnish-NLP）；丹麥語查無官方數字
  （推斷屬中低資源）。
- **「噪音強健性衰退幅度是否與語言資源層級相關」目前文獻未見專門研究**——
  Aurora-3 四語言 × WM/MM/HM 恰好能回答，列為論文新意點之一（寫入 PLAN 貢獻主張候選）。

---

## 7. 分工表：sonnet agent 執行 × Fable 審查監督

**原則**（依 orchestration 鐵律）：Fable 不下場做批量工作，只做決策、規格、驗收；
所有執行類工作派 agent，且執行者不自驗——驗收一律由 fresh-context agent read-back。

| 工作類型 | 執行者 | Fable 的角色 |
|---|---|---|
| 文獻掃描/調查 | sonnet（general-purpose） | 出題（三件套）、驗證來源、整合進文件 |
| 資料盤點腳本與統計 | sonnet | 定義驗收條件（句數對官方文件）、抽查 |
| Eval pipeline / 正規化器實作 | sonnet | 寫規格與測試案例、審查邊界情況 |
| 批次推論執行（zero-shot 矩陣） | sonnet（長任務落檔） | 定義 config 規格、抽查極端 WER 句子 |
| Fine-tune 訓練 | sonnet（依定案 recipe） | 決策超參與先導設計、審 loss 曲線 |
| 結果表格/圖表生成 | haiku（機械性）或 sonnet | 數據合理性審查、統計檢定把關 |
| 文件/程式驗收 | **另派 fresh sonnet**（不用原執行者） | 收驗收報告、裁決退回或通過 |
| 實驗設計決策、論文論述、風險裁決 | — | **Fable 親自做** |

**升級規則**：sonnet 同一子任務連錯兩次 → 升 opus（附完整失敗軌跡）；
機械性批量活降 haiku。

---

## 8. 里程碑總覽（含論文章節對應）

| 里程碑 | 內容 | 論文章節 |
|---|---|---|
| M1 | Stage 0 完成：zero-shot 全數據＋SE 效應＋hallucination 分析 | 實驗一章＋分析 |
| M2 | G1 決策記錄＋FT 規格凍結 | 方法章定稿 |
| M3 | Stage 1 完成：FT 全矩陣＋第二基準線 | 實驗二章 |
| M4 | Stage 2 完成：RQ4 可轉移性＋統計檢定 | 討論章 |
| M5 | （選配）Stage 3 延伸實驗 | 加分章節 |

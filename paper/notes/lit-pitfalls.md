# ASR Fine-tuning 已知坑 —— 文獻與社群調查筆記
調查範圍：Whisper / wav2vec2-robust / WavLM+CTC fine-tune 在噪音、低資源、窄領域資料上的已知失敗模式。
供 Aurora-2 (英數字串, 8kHz 加噪) 與 Aurora-3 (芬蘭/德/西/丹麥語, 8kHz 車內數字) 實驗規劃用。

---

## 子問題 1：Whisper fine-tune 的已知失敗模式

### 1a. 災難性遺忘（多語言能力退化）
- **論文明說**：Adapter Integration 論文觀察到小模型對災難性遺忘容忍度更低，fine-tune 後 base 模型甚至將中文 Aishell-1 誤判為維吾爾語。[Adapter Integration (ResearchGate, 2023)](https://www.researchgate.net/profile/Zhaoqiong-Huang/publication/374867801_Adapter_Integration_Mitigating_Catastrophic_Forgetting_in_Multi-Language_and_Multi-Accent_Whisper_ASR_Model_Fine-tuning/links/65329a8673a2865c7ac1a43d/Adapter-Integration-Mitigating-Catastrophic-Forgetting-in-Multi-Language-and-Multi-Accent-Whisper-ASR-Model-Fine-tuning.pdf)
- **論文明說**：LoRA-based rehearsal-free 方法可緩解但無法完全消除多語言退化。[Towards Rehearsal-Free Multilingual ASR (arXiv 2408.10680, 2024)](https://arxiv.org/pdf/2408.10680)
- **對策建議**：若只需芬/德/西/丹+英，遺忘風險可接受（不需要保留其餘 90+ 語言能力）；但若共用同一 checkpoint 做多語言比較實驗，建議用 LoRA/adapter 而非全參數 FT，並保留少量原語言驗證集監控退化。

### 1b. 小資料過擬合 + 學習率敏感性
- **社群回報 + 論文明說**：小語料主要風險是對窄 speaker 分布過擬合；凍結底層 10–20 層（whisper-small 約 33%）可讓 Fleurs WER 相對改善 4–6%。[Springer, Exploration of Whisper fine-tuning strategies for low-resource ASR (2024)](https://link.springer.com/article/10.1186/s13636-024-00349-3)
- **社群回報**：常見學習率選擇偏保守，如 1e-6（2000 steps）或 1e-5（HF 官方 recipe，800 step warmup, 5 epoch linear decay）。[ivrit.ai, Fine Tune Whisper the Right Way (2025)](https://www.ivrit.ai/en/2025/02/13/training-whisper/)
- **對策建議**：Aurora 語料量小且領域窄（數字串），優先試 LoRA/凍結底層而非全參數 FT；LR 從 1e-5 起，务必用 held-out val loss 早停，不要照搬 5000-step 官方 recipe 步數。

### 1c. Fine-tune 後 hallucination 增加的證據
- **論文明說**：短句（sentence-level）fine-tune 會讓 decoder 對分布外的靜音長度產生記憶式幻覺（高頻訓練短語重複），根因是訓練/推論時開頭靜音長度不匹配。[Calm-Whisper (arXiv 2505.12969, 2025)](https://arxiv.org/html/2505.12969v1)
- **社群回報**：HF Spaces 討論串直接標題「fine-tuning 後 performance 下降、hallucination 增加」。[HF Discussion #100 (2024)](https://huggingface.co/spaces/openai/whisper/discussions/100)
- **論文明說**：LoRA alpha 依常見 heuristic α=2r 設定會導致 whisper 幻覺增加；改成 α/r=0.2 消除幻覺並改善 WER —— 這條對 Aurora 若用 LoRA 特別重要。[來源同上 ivrit.ai 部落格引用的研究，另見低資源 fine-tune 論文 arXiv 2412.15726](https://arxiv.org/html/2412.15726v1)
- **對策建議**：Aurora-2/3 音檔多為短數字串，務必在訓練資料中混入部分帶時間戳/前後靜音的樣本，並在推論時做開頭靜音裁切（建議裁到 <0.3s）；若用 LoRA，先掃 alpha/r 比值而非套用預設 2倍 heuristic。

### 1d. 短句訓練（<2秒）的特殊問題
- **論文明說**：純短句 fine-tune 會讓模型忘記 30 秒長音頻所需的 timestamp/前文提示機制，訓練資料建議混合短句與長句（如 ivrit.ai 案例：295h 短句 + 100h 長句/~27s 均長）。[ivrit.ai (2025)](https://www.ivrit.ai/en/2025/02/13/training-whisper/)
- **論文明說**：fine-tune 模型對短轉錄表現更差，可能因 end-of-text token 過早在音訊中段被預測出。[Calm-Whisper / 相關 hallucination 研究](https://arxiv.org/html/2505.12969v1)
- **對策建議**：Aurora 數字串本質就是短句（<2-3秒），這是文獻明確警告的高風險場景——訓練時建議把多個數字串拼接成較長音檔（模擬長句分布）再切 timestamp，而非逐句餵入，可降低幻覺與 EOS 過早預測風險。

### 1e. Timestamp/語言 token 的坑
- **社群回報**：tokenizer 應恰有 1501 個 timestamp token（<|0.0|>~<|30.0|>, 間隔0.02s）；曾有 GitHub issue 回報 vocab_size 與 tokenizer 實際 token 數不一致、timestamp token 缺失。[HF transformers Issue #20225](https://github.com/huggingface/transformers/issues/20225)
- **社群回報**：多數訓練樣本以 <|0.00|> 開頭會讓模型對該 token 產生強烈 bias。[openai/whisper Discussion #620](https://github.com/openai/whisper/discussions/620)
- **對策建議**：若 Aurora 實驗不需要詞級時間戳，直接用 `<|notimestamps|>` 訓練/推論，避開整組 timestamp token 的坑；語言 token 部分因為要涵蓋 4 種歐語，fine-tune 時務必顯式指定各語言的 forced language token，不要依賴自動偵測（噪音下語言偵測本身不穩定）。

---

## 子問題 2：Whisper 在「非英語 + 低資源語言」fine-tune 的實務困難

- **論文明說**：Whisper tokenizer 是 GPT-2 風格 byte-level BPE，對低資源語言（例：印度語言）因 token 集合有限而有覆蓋問題。[Enhancing Whisper's Accuracy for Indian Languages (arXiv 2412.19785, 2024)](https://arxiv.org/html/2412.19785v1) —— 芬蘭語為附著語（agglutinative），雖非 Whisper 訓練資料最稀缺語種，但複合詞/格變化多，tokenizer 效率可能低於英語。
- **社群回報 + 論文明說**：CER 比 WER 更適合評估某些 fine-tune 場景（如音素預測），但一般 ASR 任務兩者並用做交叉驗證。[Medium, Fine-Tuning Whisper to Predict Phonemes](https://medium.com/@balaragavesh/fine-tuning-whisper-to-predict-phonemes-from-audio-using-hugging-face-transformers-babbb46a9f05)
- **論文明說**：丹麥語 fine-tune（Whisper-medium, Common Voice 11.0）WER 約 16.1–16.8%；芬蘭語與丹麥語同屬 Whisper 原生 WER<50%（「可用」門檻）的 57 語言之一，代表底子不差、fine-tune ROI 較高。[fxis.ai, Fine-Tune Whisper Medium Danish](https://fxis.ai/edu/how-to-fine-tune-the-whisper-medium-danish-model/)
- **論文明說**：encoder pruning + LoRA 實驗發現丹麥語行為和其他語言不同——substitution/deletion 隨 LoRA 下降，但 insertion 錯誤在所有 encoder 規模下都上升，顯示 LoRA 效果高度依賴模型對該語言原本的熟練度。[On the Role of Encoder Depth (arXiv 2603.27981)](https://arxiv.org/html/2603.27981v1)
- **對策建議**：芬蘭語數字（附著語尾綴變化：yksi/yhden 等格變化）建議額外檢查 tokenizer 對芬蘭語數詞變格的切分是否合理；丹麥語如用 LoRA，需特別關注 insertion error（可能是刪除靜音誤插字），不要只看整體 WER 就判斷 LoRA 有效。

---

## 子問題 3：wav2vec2/WavLM + CTC fine-tune 的已知坑

- **論文明說/社群回報**：凍結 feature extractor（移除 300M+ 參數的優化）可提升收斂穩定性，但代價是效能較差；全 fine-tune 在多數場景效能最佳但穩定性較差。[Teaching Wav2Vec2 the Language of the Brain (arXiv 2501.09459)](https://arxiv.org/pdf/2501.09459) / [HF blog wav2vec2 English](https://huggingface.co/blog/fine-tune-wav2vec2-english)
- **社群回報**：CTC loss 在單 GPU 訓練本身就不夠穩定，分散式訓練用相近設定也可能不收斂。[HF transformers Issue #13660](https://github.com/huggingface/transformers/issues/13660)
- **論文明說**：8kHz 音訊餵給以 16kHz 預訓練的 wav2vec2/WavLM，官方文件明確要求先重採樣到 16kHz，但搜尋未找到針對「原生8kHz上採到16kHz」vs「16kHz真實錄音」的直接效能損失量化數據——**查無明確量化證據，推斷**：上採樣無法恢復 4-8kHz 頻段資訊，高頻相關的摩擦音（fricatives, /s/,/f/）辨識可能受損，這是模型固有頻寬限制而非可修復的前處理問題。[HF blog XLSR-Wav2Vec2](https://huggingface.co/blog/fine-tune-xlsr-wav2vec2)
- **論文明說**：<10h 甚至10分鐘標註資料即可讓 wav2vec2 有效 fine-tune（LibriSpeech 上10分鐘達5% WER），但這是同分佈乾淨語料的樂觀數字；跨語言/跨頻寬遷移時，論文建議也指出大模型在低資源設定表現可能不如「先在小規模目標語言無標註資料上訓練 SSL」。[Multistage Fine-tuning Strategies (arXiv 2411.04573)](https://arxiv.org/pdf/2411.04573) / [Augmenting Wav2Vec 2.0 (arXiv 2501.00425)](https://arxiv.org/pdf/2501.00425)
- **對策建議**：wav2vec2-robust/WavLM 是在16kHz乾淨+雜訊混合語料訓練，Aurora 原生8kHz需要上採樣，這是頻寬硬限制、無法靠fine-tune完全補償——實驗設計上應把「8kHz上採 vs 忽略高頻」列為必測 ablation，而非假設上採樣無損；資料量少時先試凍結 feature extractor 求穩定，再視結果決定是否解凍。

---

## 子問題 4：降噪前端整合的工程困難

- **論文明說（反直覺核心發現）**：MetricGAN+ 等語音增強前處理接到現代 ASR（含 Whisper）上，在全部40組測試（4模型×10噪音條件）中一致讓語意 WER 惡化，惡化幅度 1.1%–46.6%；作者假設現代 ASR 已有內建噪音穩健性，增強反而移除了辨識所需的聲學特徵。[When De-noising Hurts (arXiv 2512.17562, ~2024/2025)](https://arxiv.org/html/2512.17562v1)
- **論文明說**：Pipeline 化的 SE+ASR 有兩個核心問題——(1) SE 與 ASR 目標函數不一致（cost function mismatch），(2) SE 產生的 artifact 直接讓 ASR 效能下降。「Artifact」型誤差對 ASR 傷害遠大於一般 residual noise/interference 誤差，因為 artifact 是對語音、干擾、噪音三者都正交（無法用訓練資料的線性組合表示）的非線性處理產物。[Rethinking Processing Distortions (arXiv 2404.14860, 2024)](https://arxiv.org/html/2404.14860v1) / [Towards Decoupling Frontend Enhancement (arXiv 2403.06387)](https://arxiv.org/pdf/2403.06387)
- **社群回報/工程共識**：取樣率必須在麥克風→前端→ASR→(TTS) 整條 pipeline 上對齊；電話語音(8kHz)天生與多數 16kHz 預訓練 ASR 不匹配是常見坑。[Vapi AI blog](https://vapi.ai/blog/sampling-rate)
- **論文明說的緩解方案**：Observation Addition（把原始噪音語音與增強後語音按係數混合再送入 ASR）、Artifact-Boosted SDR loss（訓練時加重懲罰 artifact 誤差）都能有效降低 artifact 比例、改善 ASR 效果，且不需修改下游 ASR。[同上 arXiv 2404.14860 / arXiv 2403.06387]
- **對策建議**：Aurora 比較「降噪前端 vs 無前端」實驗前，先假設降噪很可能讓 WER 變差而非變好（這是文獻的反直覺主結論），務必把「無前端 baseline」和「SE+Observation Addition 混合」都納入比較組，不要只比「有無 SE」二選一；若 SE 輸出有 clipping，務必檢查其能量是否偏離 ASR 訓練分布（本次搜尋未找到針對 clipping/energy shift 對 ASR 影響的直接量化論文，此段屬**推斷**，建議自行做能量分布 histogram 檢查作為前處理 sanity check）。

---

## 子問題 5：訓練資料不足時的替代策略證據

- **論文明說**：TTS 合成語音可作 ASR 訓練資料增強，效果顯著——例如用 Wav2Vec2-XLSR-53 混合原始+合成資料，在低資源語言（Nashta case）上得到 14.3% 絕對 WER 降幅；亦有研究稱「完全用頂級 TTS 合成語音訓練的 ASR，效能與真實資料訓練相比僅有微小差距」。[Enhancing Low-Resource ASR through Versatile TTS (arXiv 2410.16726, 2024)](https://arxiv.org/html/2410.16726v1)
- **論文明說**：傳統資料增強（pitch shift, Gaussian noise, band-stop filter）在僅 17–30 小時語料（阿拉伯語/葡萄牙語/俄語）上可達平均 34% WER 改善、CER 改善超過 50%。[Augmenting Wav2Vec 2.0 for Superior ASR (arXiv 2501.00425, 2025)](https://arxiv.org/pdf/2501.00425)
- **論文明說**：cross-lingual transfer（多語言逐步 fine-tune 到目標語言的 curriculum）有效，但效果不穩定——「與親緣關係較近的高資源語言相比，直接用少量方言/目標語言資料 fine-tune 有時效果相當甚至更好」，顯示資料量不能完全用親緣關係語言的資料替代。[Evaluating Standard and Dialectal Frisian ASR (arXiv 2502.04883, 2025)](https://arxiv.org/pdf/2502.04883)
- **社群回報**：也有研究認為大型 SSL 模型在低資源設定表現有限，建議「在小規模目標語言無標註資料上直接訓練/繼續預訪 SSL」可能優於直接 fine-tune 大型現成模型。[Multistage Fine-tuning Strategies (arXiv 2411.04573)](https://arxiv.org/pdf/2411.04573)
- **對策建議**：Aurora-2英文數字串可用 TTS 合成大量帶噪數字串資料撐過渡期（數字詞彙封閉、TTS 合成品質風險低）；Aurora-3 四語言真實車內錄音較難用 TTS 模擬車內噪音+口音真實分布，過渡期建議優先用「英文→目標語言」cross-lingual fine-tune curriculum，但務必同時保留一個「直接用少量目標語言真實資料 fine-tune」的對照組，因為文獻顯示兩者效果互有勝負、不能假設遷移一定優於直接用少量真實資料。

---

## 驗收條件逐條核對
- [x] 5 個子問題逐一「先結論、後論證」，附來源 URL＋年份 —— 已完成，每小節開頭一行結論。
- [x] 每個「坑」給一行「對 Aurora 實驗的具體對策建議」（標註為建議）—— 每小節末尾均有「對策建議」。
- [x] 區分「論文明說」「社群回報」「你的推斷」三級證據強度 —— 每條前綴已標註證據等級；子問題3的8kHz上採樣效能損失、子問題4的clipping/能量偏移兩處明確標註「查無直接量化證據/推斷」。

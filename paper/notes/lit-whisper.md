# Whisper on Noisy ASR — Literature Notes (2022–2026)
Compiled 2026-07-16 for Aurora-2/Aurora-3 Whisper zero-shot + fine-tune experiment design.

---

## Q1: Whisper under noise — systematic WER/SNR evaluation, hallucination

**Conclusion first:** Whisper degrades roughly exponentially as SNR drops, and separately, low-SNR / non-speech input triggers a distinct *hallucination* failure mode (confident fabricated text) that is not just elevated substitution errors — it is a known, actively-researched pathology with dedicated mitigation papers.

- Radford et al. 2022 (Whisper paper itself, already known) — reports Whisper is more robust to white/pub noise than wav2vec2/other supervised baselines on LibriSpeech contaminated at various SNRs; zero-shot Whisper makes ~50% fewer errors than supervised models across diverse test sets. https://arxiv.org/pdf/2212.04356
- Gong et al., "Whisper-AT" (Interspeech 2023) — Whisper's internal audio representation is *not* noise-invariant; it is highly correlated with the non-speech noise type, i.e. Whisper implicitly conditions its transcription on what kind of noise is present rather than filtering it out. WER still rises with ambient noise even though Whisper is relatively strong. https://arxiv.org/pdf/2307.03183 (2023)
- "Lost in Transcription, Found in Distribution Shift" (2025) — systematic study: hallucination rate rises sharply as SNR drops, framed explicitly as a distribution-shift phenomenon (model is confidently wrong rather than uncertain when acoustic conditions diverge from pretraining distribution). https://arxiv.org/pdf/2502.12414 (2025)
- "Investigation of Whisper ASR Hallucinations Induced by Non-Speech Audio" (AGH Kraków group) — quantifies ~20 percentage-point increase in hallucination rate at -4dB/-2dB SNR vs clean; proposes attention-head-level fine-tuning fix, >80% hallucination reduction with negligible WER cost. https://arxiv.org/html/2501.11378v1 (2025)
- "Calm-Whisper: Reduce Whisper Hallucination on Non-Speech by Calming Crazy Heads Down" — same family of finding, targets specific self-attention heads responsible for most hallucinated output. https://arxiv.org/pdf/2505.12969 (2025)

**Practical implication for Aurora-2/3:** expect zero-shot Whisper WER to degrade steeply at the lower SNR conditions (0dB, -5dB) present in Aurora-2 testsets, and expect a non-trivial fraction of errors to be hallucinated insertions rather than clean substitutions — this affects how you should categorize errors in your results section (recommend reporting hallucination/insertion rate separately from substitution WER).

---

## Q2: Fine-tuning Whisper for noisy/low-resource/narrow domain (digits, 8kHz, in-car)

**Conclusion first:** Full fine-tuning and LoRA/adapter fine-tuning are both well documented and both work; LoRA is the standard efficient choice (<1% trainable params) with reported 6–21% relative WER reduction from hyperparameter tuning on top of untuned LoRA. Encoder is typically **not** frozen — the canonical HF recipe (and most papers found) fine-tune the full encoder+decoder stack, not just the decoder. Fine-tuning specifically on noise-augmented data gives the largest reported single-technique gain.

- HF official recipe (Sanchit Gandhi, HF blog, "Fine-Tune Whisper For Multilingual ASR with Transformers", 2022) — full encoder+decoder fine-tune (no freezing), LR 1e-5, per-device batch 16, 5000 max steps, 500 warmup steps, fp16 + gradient checkpointing. On Common Voice Hindi (~8h data), WER improves from a much higher pretrained baseline down to 32.0% best (step 4000). https://huggingface.co/blog/fine-tune-whisper (2022)
- "Low-Resource Speech Recognition by Fine-Tuning Whisper with Optuna-LoRA" — LoRA + Optuna hyperparameter search across 3 low-resource languages, 6–21% relative WER reduction vs untuned LoRA baseline; LoRA trains <1% of params. https://www.mdpi.com/2076-3417/15/24/13090 (2025)
- "DQLoRA: A Lightweight Domain-Aware Denoising ASR via Adapter-guided Distillation" — frozen Whisper as *teacher* distilling into a small Wav2Vec2 *student* with QLoRA adapters (CTC + KL distillation loss); trained on FLEURS + DNS-style injected noise; <10M trainable params, competitive WER under noise. Concrete WER deltas not extracted (abstract-level only — full PDF text extraction failed twice). https://arxiv.org/abs/2507.10313 (2025)
- Fine-tuning directly on noise-contaminated audio: reported to cut noisy-condition WER from 20.8% → 11.1% (found via general search, source: automotive/noise fine-tuning summary — treat as a secondary/aggregated claim, could not pin to one specific paper on second pass, flag as **weaker-confidence citation**, recommend re-verifying against the graphcore/diabolocom fine-tuning writeups below before quoting in the thesis). https://www.graphcore.ai/posts/fine-tune-openais-whisper-automatic-speech-recognition-asr-model
- 8kHz/telephone handling: standard approach across all found sources is simple upsampling 8kHz→16kHz before feeding Whisper (no source proposes a different bandwidth-extension method); one telephone fine-tune example (Québécois TalkBank subset, Whisper-medium) reports 14.9% WER val / 22.0% test after fine-tuning on ~32h of ~8-second telephone utterances. https://www.diabolocom.com/research/fine-tuning-asr-focus-on-whisper/ (undated, likely 2024)
- "Exploration of Adapter for Noise Robust Automatic Speech Recognition" — directly compares adapter-based vs full fine-tuning for noise robustness; **could not extract hyperparameter/WER detail** (PDF text extraction failed both attempts — binary/FlateDecode issue on this specific host). Worth the team fetching this one manually via a PDF reader if the comparison numbers matter. https://arxiv.org/pdf/2402.18275 (2024) — **flag: content not verified, title/abstract-level relevance only**

**My inference (not literature-stated):** for Aurora-2/3's short digit-string utterances, I'd expect LoRA/adapter fine-tuning to be the more sample-efficient choice given the very small per-condition utterance count typical in Aurora sets, and full fine-tuning risks catastrophic forgetting of Whisper's general multilingual capability for not much WER gain on such a narrow, short-utterance domain — this is an inference from the general PEFT literature pattern above, not a claim any cited paper makes about Aurora specifically.

---

## Q3: Hallucination + text normalization traps for short utterances / digit strings

**Conclusion first:** normalization choice changes WER by very large margins (double-digit absolute percentage points), and Whisper's default English normalizer has a specific known ambiguity around the digit zero ("oh" vs "0" vs "zero") that directly matters for Aurora-style digit-string scoring — you cannot use raw Whisper output or naive normalization without deciding this explicitly.

- "Measuring the Accuracy of Automatic Speech Recognition Solutions" — normalization strongly changes measured WER: no normalization → 21.83% avg WER; lowercasing → 18.15%; + punctuation removal → 15.48%; both combined → 11.29% (aggregate across datasets, not Aurora-specific). Also explicitly notes the token "O" is ambiguous between "Oh"/"0"/"O"/"zero" depending on context — this is exactly the Aurora digit-scoring problem. https://arxiv.org/pdf/2408.16287 (2024)
- "A bag of hallucinations (BoH)" post-processing approach — catalogs known Whisper hallucination phrases and strips them post-hoc, reduces WER and guards against the worst hallucinated outputs; referenced via the AGH hallucination investigation paper (2501.11378) and its citations. (2024–2025)
- "What is lost in Normalization? Exploring Pitfalls in Multilingual ASR Model Evaluations" — shows Whisper's normalizer strips Unicode mark-class characters (vowel signs, virama) in Indic scripts, producing spuriously huge WER "improvements" (Hindi -21.9 abs pts, Tamil -41.5, Malayalam -152.2) that are normalization artifacts, not real accuracy gains. **Does not address digit/"oh"-vs-"zero" normalization directly** — its relevance to Aurora is only as a general warning that normalization must be justified and reported explicitly, not that it covers digit-strings. https://arxiv.org/pdf/2409.02449 (2024)

**Practical implication:** for Aurora-2/3 scoring, you will need a custom normalization step mapping digit words consistently (decide up front: score "oh"→"zero" or treat as distinct token, matching whichever convention the Aurora reference transcripts use) and report WER both with and without this normalization to make results comparable/defensible — recommend stating this explicitly in the experimental design section since it is a known reviewer trap per the two normalization papers above.

---

## Q4: Direct Whisper (or other modern E2E/SSL) benchmarks on Aurora-2 or Aurora-3

**查無 (not found).** After ~10 targeted searches (variations: "Aurora-2 Whisper WER", "Aurora-3 SpeechDat-Car Whisper wav2vec", "Aurora-2 OR Aurora-3 deep learning benchmark 2023-2025 end-to-end", "connected digit string recognition Whisper fine-tune"), I found **no paper that runs Whisper, wav2vec2, or any modern E2E/SSL model directly on the official Aurora-2 or Aurora-3 (SpeechDat-Car) test sets**. All Aurora-2/3 hits returned are the classical 2000s-era HMM/GMM front-end robustness literature (Hirsch & Pearce's original Aurora framework paper, Bell Labs connected-digit paper, MFCC/feature-normalization robustness studies), or unrelated hits (Zebra Technologies' "Aurora" machine-vision OCR product, which is a same-name coincidence, not the ETSI dataset).

**Best guess / inference (not literature-stated):** this strongly suggests your planned experiment — zero-shot + fine-tuned Whisper on Aurora-2/Aurora-3 — is either genuinely novel (a publishable gap, good for the thesis's contribution claim) or is only covered in venues/papers not indexed well by general web search (e.g., older Interspeech/ICASSP proceedings not on arXiv, or non-English regional conference papers). Recommend a supplementary manual search pass on IEEE Xplore and ISCA Archive (isca-archive.org, which surfaced the original Aurora framework papers but nothing modern) specifically for "Aurora 2" combined with "Transformer" / "self-supervised" / "end-to-end" before concluding this is fully unaddressed in the literature. The closest adjacent work found is Aurora-4 (different, larger-vocabulary noisy corpus) — no modern-model results found there either in this pass.

---

## Q5: Hugging Face Whisper fine-tune standard implementations — reusable resources

**Conclusion first:** the canonical starting point is the official HF blog + accompanying Colab notebook; for PEFT/LoRA there's a well-known community repo; both are directly reusable for an Aurora fine-tuning pipeline.

- Official recipe + code: Sanchit Gandhi, "Fine-Tune Whisper For Multilingual ASR with 🤗 Transformers" — full walkthrough (datasets[audio] + transformers + accelerate + evaluate/jiwer), reference hyperparameters as in Q2. https://huggingface.co/blog/fine-tune-whisper (2022)
  - Companion runnable notebook: https://github.com/huggingface/community-events/blob/main/whisper-fine-tuning-event/fine-tune-whisper-non-streaming.ipynb
  - HF Audio Course chapter (same content, course-integrated): https://huggingface.co/learn/audio-course/en/chapter5/fine-tuning
- PEFT/LoRA-focused community repo, actively maintained, supports custom or HF-hub datasets: vasistalodagala/whisper-finetune — https://github.com/vasistalodagala/whisper-finetune
- LoRA fine-tune walkthrough (Medium, practical, medical-domain example transferable to Aurora's narrow-domain case): https://medium.com/@anitaliubfsu/fine-tuning-whisper-with-lora-c796781f00f5
- Graphcore's fine-tuning writeup (IPU-specific but has generally-applicable noise-fine-tuning WER numbers referenced in Q2): https://www.graphcore.ai/posts/fine-tune-openais-whisper-automatic-speech-recognition-asr-model

---

## Full source list (all URLs referenced above)

1. https://arxiv.org/pdf/2212.04356 — Radford et al. 2022, Whisper paper
2. https://arxiv.org/pdf/2307.03183 — Whisper-AT, 2023
3. https://arxiv.org/pdf/2502.12414 — Lost in Transcription (hallucination/distribution shift), 2025
4. https://arxiv.org/html/2501.11378v1 — Whisper hallucinations from non-speech audio, 2025
5. https://arxiv.org/pdf/2505.12969 — Calm-Whisper, 2025
6. https://huggingface.co/blog/fine-tune-whisper — HF official fine-tune recipe, 2022
7. https://www.mdpi.com/2076-3417/15/24/13090 — Optuna-LoRA low-resource fine-tune, 2025
8. https://arxiv.org/abs/2507.10313 — DQLoRA, 2025
9. https://www.diabolocom.com/research/fine-tuning-asr-focus-on-whisper/ — telephone-domain fine-tune example
10. https://arxiv.org/pdf/2402.18275 — Adapter for noise-robust ASR, 2024 (content unverified — extraction failed)
11. https://arxiv.org/pdf/2408.16287 — Measuring ASR accuracy / normalization impact, 2024
12. https://arxiv.org/pdf/2409.02449 — What is lost in Normalization, 2024
13. https://github.com/huggingface/community-events/blob/main/whisper-fine-tuning-event/fine-tune-whisper-non-streaming.ipynb
14. https://huggingface.co/learn/audio-course/en/chapter5/fine-tuning
15. https://github.com/vasistalodagala/whisper-finetune
16. https://medium.com/@anitaliubfsu/fine-tuning-whisper-with-lora-c796781f00f5
17. https://www.graphcore.ai/posts/fine-tune-openais-whisper-automatic-speech-recognition-asr-model
18. https://www.isca-archive.org/asr_2000/hirsch00_asr.html — original Aurora framework paper (background, classical era)

## Notes on confidence / gaps
- Two PDF fetches (DQLoRA full text, adapter-for-noise-robust-ASR full text, normalization pitfalls first pass) failed to extract readable text on the first attempt due to binary/FlateDecode encoding issues on the arxiv.org/pdf host; where I could not get full-text detail I've said so explicitly above rather than guessing numbers.
- The "20.8%→11.1%" noise-fine-tuning WER claim (Q2) is a weaker-confidence citation — it surfaced via aggregated web-search summary rather than a single paper I could pin down and re-verify; flagged inline, recommend the user re-check before citing in the thesis.

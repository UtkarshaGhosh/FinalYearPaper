# Phonetic Prompt Decoding for Frozen LLMs

Code, matched `N = 500` evaluation logs, diagnostic tools, and `pdfLaTeX` manuscript for:

> **Masked Phonetic-to-Lexical Prompt Decoding on Micro-Compute: A Diagnostic Study of Token Fertility and Hubness in Frozen Multilingual LLMs**

## Overview

Byte-Pair Encoding (BPE) tokenizers heavily penalize non-Latin scripts: on our 500-prompt Hindi benchmark, native Devanagari requires **66.30 tokens/prompt** on frozen `Qwen/Qwen1.5-4B-Chat` versus **16.86 tokens** for parallel English (**3.93x token fertility penalty**).

This repository implements and diagnoses a lightweight, non-autoregressive (NAR) **Cross-Attentive Phonetic Adapter** trained directly against Qwen's frozen embedding matrix (`7.64 min`, `<2.5 GB VRAM` on a single 15 GB T4 GPU, zero LLM backpropagation) to bypass Devanagari tokenization.

![Unified Outcome Distribution](paper/Images/fig2_outcomes.png)

## Key Findings (Matched N = 500 Test Split, Frozen `Qwen1.5-4B-Chat`)

### 1. Token Fertility Audit
| Input Representation (Tokenizer) | Mean Tokens | Median | Ratio vs. EN |
| :--- | :---: | :---: | :---: |
| English Reference (Qwen BPE) | 16.86 | 13.0 | 1.00x |
| Native Devanagari (Qwen BPE) | 66.30 | 57.0 | 3.93x |
| Raw IPA String (Qwen BPE) | 57.41 | 49.0 | 3.40x |
| Romanized ITRANS (Qwen BPE) | 33.93 | 28.0 | 2.01x |
| Translate-Test OpusMT (Qwen BPE) | 14.53 | 12.0 | 0.86x |
| Raw IPA Front-End (mBERT Encoder) | 37.49 | 32.0 | 2.22x |
| **Snapped Prefix (Ours, Qwen Input)** | **8.87** | **9.0** | **0.53x** |

### 2. Unified Outcomes & Verifiable Accuracy
| Condition (`N = 500`) | Active English [95% Wilson CI] | Abstention | Script / Lang Drift | Collapse | Verif. Acc. (`n = 20`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B1: Native Devanagari (Direct BPE) | 3.80% [2.5, 5.9] | 0.20% | 95.60% | 0.40% | 10.0% (2/20) |
| B2: Raw IPA Text (No Adapter) | 20.40% [17.1, 24.2] | 63.20% | 15.60% | 0.80% | 5.0% (1/20) |
| B3: Romanized Hindi (ITRANS Bypass) | 36.40% [32.3, 40.7] | 6.40% | 56.60% | 0.60% | 15.0% (3/20) |
| A1: Unmasked Quantized (No Mask) | 0.20% [0.0, 1.1] | 95.40% | 4.40% | 0.00% | 0.0% (0/20) |
| **Ours: Masked Direct Lexical** | **43.60% [39.3, 48.0]** | **54.40%** | **0.00%\*** | **2.00%** | **0.0% (0/20)** |
| B4: Translate-Test (`opus-mt-hi-en`, 76M) | 82.40% [78.8, 85.5] | 16.60% | 0.20% | 0.80% | 55.0% (11/20) |

*\*Zero non-ASCII token drift is largely enforced by construction of the English ASCII codebook mask.*

### 3. Core Diagnostic Discovery: Intra-English Function-Word Hubness
Although ASCII codebook masking eliminates cross-lingual script drift and recovers **46.00%** of leading action verbs, fine-grained diagnostics isolate why fixed-slot NAR snapping drops rare entities and trails external translation:
- **Prompt Reconstruction:** All-Token F1 `30.80%` | Content-Word F1 (no stop-words) `18.46%` | mBERT Semantic Cosine `0.5264`
- **Radovanović Occurrence Skewness ($S_{N_1}$):** `293.40`
- **Top-10 Token Share:** `64.45%` of all emitted tokens across only `142` unique tokens (`' the'`: 1,276; `' of'`: 345; `'Human'`: 329; `' and'`: 159; `"',"`: 156).

## Repository Structure

```text
phonetic-prompt-decoding/
├── CLAUDE.md                                   # Agent/LLM project context & Major Revision tracker
├── README.md                                   # Project overview & verified N=500 results
├── requirements.txt                            # Python dependencies
├── .gitignore                                  # Excludes .pth weights, HF cache, and LaTeX temp files
├── data/
│   ├── g2p_manifest.json                       # G2P version, settings and split hashes
│   ├── train_4k.json                           # 4,000 pairs: en / hi_native / hi_ipa / hi_ipa_legacy
│   ├── val_500.json                            # 500 validation pairs
│   └── test_500.json                           # 500 held-out test pairs
├── src/
│   ├── phonetic_prompt_decoding_pipeline.py    # CLI entry point
│   └── ppd/                                    # g2p, data, model, train, metrics, eval, timing, hubness, report, cli
├── notebooks/
│   └── t4_runner.ipynb                         # Colab T4: train, evaluate, save JSON
├── results/
│   ├── unified_500_b1_devanagari.json
│   ├── unified_500_b2_raw_ipa.json
│   ├── unified_500_b4_translate_test.json
│   ├── test_500_results_quantized.json
│   ├── test_results_direct_aligned.json
│   └── phase0/                                 # New runs, one folder per LLM and precision
└── paper/
    ├── main.tex                                # pdfLaTeX-compatible manuscript
    └── Images/
        └── fig2_outcomes.png                   # fig2_architecture.png still has to be added
```

## Setup & Reproduction

```bash
# Install dependencies (using uv or pip)
uv pip install -r requirements.txt
# or: pip install -r requirements.txt

# 1. Offline verification (no GPU or dataset required)
python src/phonetic_prompt_decoding_pipeline.py self-test

# 2. Reproduce unified N=500 tables, Wilson 95% CIs, fidelity, and Figure 2
python src/phonetic_prompt_decoding_pipeline.py reproduce

# 3. Token fertility audit on data/test_500.json
python src/phonetic_prompt_decoding_pipeline.py fertility

# 4. Essential 1: Curate Natural Hindi benchmarks (Aya-200 & Dolly-200) + split overlap check
python src/phonetic_prompt_decoding_pipeline.py curate-natural

# 5. Essential 2: Train adapter with CE, IDF-weighted CE, or InfoNCE (GPU)
python src/phonetic_prompt_decoding_pipeline.py train --loss ce --seed 42
python src/phonetic_prompt_decoding_pipeline.py train --loss idf_ce --save-path adapter_idf.pth --seed 42
python src/phonetic_prompt_decoding_pipeline.py train --loss infonce --save-path adapter_infonce.pth --seed 42

# 6. Text baselines incl. B1-EN / B3-EN, or a saved checkpoint (GPU; writes to results/phase0/)
python src/phonetic_prompt_decoding_pipeline.py baselines --llm Qwen/Qwen1.5-4B-Chat --quant none
python src/phonetic_prompt_decoding_pipeline.py eval-adapter --checkpoint direct_aligned_ipa_adapter.pth

# 7. Hubness against gold and frequency-matched references; latency at equal batch size (GPU)
python src/phonetic_prompt_decoding_pipeline.py hubness
python src/phonetic_prompt_decoding_pipeline.py latency --checkpoint direct_aligned_ipa_adapter.pth

# 8. Rebuild hi_ipa with the pinned Epitran
python src/phonetic_prompt_decoding_pipeline.py regen-ipa
```

Published numbers and checkpoints trained before Phase 0 use `hi_ipa_legacy`; new runs use `hi_ipa` (Epitran 1.36.0, `hin-Deva`, word by word). Two published inputs are missing from the repository: the raw B3 log and `fig2_architecture.png`.

## Model Checkpoints
Adapter checkpoints (`*.pth`) are excluded from Git history to avoid repository bloat and are published under **GitHub Releases**.

## Major Revision Roadmap
- [x] Unified `N = 500` evaluation across B1–B4, A1, and Ours with Wilson 95% CIs
- [x] Token fertility audit, Content-Word F1, and Radovanović $S_{N_1}$ hubness calculation
- [x] CLI pipeline (`src/phonetic_prompt_decoding_pipeline.py`, modules in `src/ppd/`)
- [x] **Phase 0:** single pinned G2P, EN-instruction baselines, matched hubness references, latency parity tooling (GPU runs pending)
- [ ] **Essential 1:** Natural Hindi evaluation (`aya_dataset` & `aya_evaluation_suite`), 5-way drift breakdown, and `data/DATASET_CARD.md`
- [ ] **Essential 2:** Controlled hubness mitigation (`idf_ce` & `infonce`) and multi-$k$ ($k \in \{1, 5, 10\}$) skewness analysis
- [ ] **Essential 3:** Expand verifiable evaluation to 100–200 items, add BERTScore, and complete `results/human_eval_50.csv`
- [ ] **Recommended 4 & 5:** 3-seed variance, second LLM family, IndicTrans2 baseline, and end-to-end latency profiling

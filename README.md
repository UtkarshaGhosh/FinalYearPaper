# Phonetic Prompt Decoding for Frozen LLMs

Code, matched `N = 500` evaluation logs, diagnostic tools, and `pdfLaTeX` manuscript for:

> **Masked Phonetic-to-Lexical Prompt Decoding on Micro-Compute: A Diagnostic Study of Token Fertility and Hubness in Frozen Multilingual LLMs**

## Overview

On 500 Hindi prompts, `Qwen/Qwen1.5-4B-Chat` needs **66.30 tokens per Devanagari prompt** against **16.86** for parallel English (**3.93x**). This repository asks whether shortening the input helps a frozen LLM, and what limits a small non-autoregressive **phonetic-to-lexical prompt decoder** that reads IPA and predicts English prompt tokens (9.4 min of training on one T4, 4.26 GB, no backpropagation through the LLM).

![Outcome classes in both prompt settings](paper/Images/fig2_outcomes.png)

## Key Findings (500 test prompts, frozen `Qwen1.5-4B-Chat`)

| Condition | Tokens vs. EN | Active, default (%) | Active, instructed (%) | On-topic*, instructed (%) | Verifiable, instructed |
| :--- | :---: | :---: | :---: | :---: | :---: |
| B1: Devanagari | 3.93x | 3.8 (95.4 reply in Hindi) | 96.4 | 91.0 | 6/20 |
| B2: Raw IPA | 3.49x | 27.4 | 89.6 | 15.8 | 1/20 |
| B3: Romanized (ITRANS) | 2.01x | 37.6 | 96.8 | 46.4 | 1/20 |
| B4: Translate-test (`opus-mt-hi-en`) | 0.86x | 82.4 | 91.2 | 71.4 | 8/20 |
| Adapter, mean of 3 seeds | 0.50x | 43.3 (SD 4.7) | 50.7 (SD 4.8) | 18.7 | 0/20 |

*\*Exploratory proxy: active replies that share a content word with the English prompt. "Instructed" gives every condition the same system message.*

- **Fertility does not predict usefulness.** The longest input works best once English is requested; the shortest loses most of the content (content-word F1 18.7%, translation 59.5%).
- **Hubness needs a reference.** `S_N1` is 201-212 over three seeds, but English token frequency alone gives about 147.
- **`Human` is masked padding.** Half of all slots correctly predict "empty", but the mask turns them into words.
- **The mask excludes digits**, so 18 of the 20 verifiable items cannot be copied. "Zero drift" is largely a property of the mask.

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
│   └── ppd/                                    # g2p, data, model, train, metrics, eval, timing, hubness, report, paper, figures, cli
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
        └── fig2_architecture.png, fig2_outcomes.png
```

## Setup & Reproduction

```bash
# Install dependencies (using uv or pip)
uv pip install -r requirements.txt
# or: pip install -r requirements.txt

# 1. Offline verification (no GPU or dataset required)
python src/phonetic_prompt_decoding_pipeline.py self-test

# 2. Recompute the paper's scores, tests and both figures from the Phase 0 logs (about 2 min on a CPU)
python src/phonetic_prompt_decoding_pipeline.py paper

# 2b. Recompute the first-draft tables from the original logs
python src/phonetic_prompt_decoding_pipeline.py reproduce

# 3. Token fertility audit on data/test_500.json
python src/phonetic_prompt_decoding_pipeline.py fertility

# 4. Essential 1: Curate Natural Hindi benchmarks (Aya-200 & Dolly-200) + split overlap check
python src/phonetic_prompt_decoding_pipeline.py curate-natural

# 5. Essential 2: Train adapter with CE, IDF-weighted CE, or InfoNCE (GPU)
python src/phonetic_prompt_decoding_pipeline.py train --loss ce --seed 42 --pad-target eos \
  --variant results/phase0/qwen1.5-4b-chat_fp16/checkpoint_probe.json   # the architecture in the paper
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

The paper uses `hi_ipa` (Epitran 1.36.0, `hin-Deva`, word by word). First-draft numbers and older checkpoints use `hi_ipa_legacy`; the first-draft B3 log is missing and was replaced by a rerun.

## Model Checkpoints
Adapter checkpoints (`*.pth`) are excluded from Git history to avoid repository bloat and are published under **GitHub Releases**.

## Major Revision Roadmap
- [x] Unified `N = 500` evaluation across B1–B4, A1, and Ours with Wilson 95% CIs
- [x] Token fertility audit, Content-Word F1, and Radovanović $S_{N_1}$ hubness calculation
- [x] CLI pipeline (`src/phonetic_prompt_decoding_pipeline.py`, modules in `src/ppd/`)
- [x] **Phase 0:** single pinned G2P, EN-instruction baselines, matched hubness references, latency parity, three seeds, equal-instruction runs; paper rewritten from these logs
- [ ] **Essential 1:** Natural Hindi evaluation (`aya_dataset` & `aya_evaluation_suite`), 5-way drift breakdown, and `data/DATASET_CARD.md`
- [ ] **Essential 2:** Controlled hubness mitigation (`idf_ce` & `infonce`); multi-$k$ skewness analysis is done
- [ ] **Essential 3:** Expand verifiable evaluation to 100–200 items, add BERTScore, and complete `results/human_eval_50.csv`
- [ ] **Recommended 4 & 5:** second LLM family and IndicTrans2 baseline (3 seeds and latency are done)

# CLAUDE.md — Phonetic Prompt Decoding for Frozen LLMs

## 1. Project Identity & Framing
- **Paper:** *Masked Phonetic-to-Lexical Prompt Decoding on Micro-Compute: A Diagnostic Study of Token Fertility and Hubness in Frozen Multilingual LLMs*
- **Status:** `paper/main.tex` rewritten from the Phase 0 logs; **Phase 1 (cross-LLM): step 1 is built and its plan approved; steps 2 and 3 are done; no scored Phase 1 run yet** (Section 6). It covers most of the open reviewer points A-J.
- **Framing Rule:** Always frame the adapter honestly as a **non-autoregressive (NAR) phonetic-to-lexical prompt decoder** in a diagnostic study—never as a pure continuous latent projector or an NMT replacement.

## 2. Repo Layout & Verification Commands
- `src/phonetic_prompt_decoding_pipeline.py`: CLI entry point. Code is in `src/ppd/`: `g2p`, `data`, `model`, `train`, `metrics` (scoring), `eval` (baselines, adapter, latency), `timing`, `hubness`, `report` (first-draft tables), `paper` (paper numbers), `figures`, `probe` (checkpoint identification), `verifiable` (150-prompt set and checkers), `grading` (blind sheets), `drift` (reply language), `crossmodel` (tokenizer audit, gate), `noise` (hubness of noisy correct embeddings), `decoder` (decoder and loss choice on `val_500`), `stats`, `selftest`, `cli`, `config`.
- `data/`: `train_4k.json`, `val_500.json`, `test_500.json` (schema: `item["prompts"]` with keys `en`, `hi_native`, `hi_ipa`, `hi_ipa_legacy` — NOT `hi`), `g2p_manifest.json`. `hi_ipa` is Epitran 1.36.0 `hin-Deva`, word by word; published numbers and older checkpoints used `hi_ipa_legacy`. Edit splits only through `regen-ipa`. Phase 1 test sets, sources and limits: `data/DATASET_CARD.md`. Change the Hindi in `verifiable_150.json` only through `verifiable apply-review`.
- `results/`: published `N=500` logs, never overwritten. **Missing:** `unified_500_b3_romanized.json`, `human_eval_50.csv`. New runs go to `results/phase1/<llm>_<precision>/`; existing logs are skipped or refused, never overwritten.
- `notebooks/t4_runner.ipynb`: Colab T4 train/eval runner (Phase 0 branch and folders). `notebooks/phase1_gate.ipynb`: the step 2 gate.
- `paper/`: `main.tex` (`pdfLaTeX`-strict, compiles), `main.pdf`, and `Images/fig2_{architecture,outcomes}.png`. `paper` recomputes `results/phase0/paper_numbers.json` and both figures; edit numbers in `main.tex` only from that file, `hubness_ce_hi_ipa_seed*.json`, `latency_bs8.json` and the training logs.

Run these checks after code edits before declaring work complete:
- Offline sanity test: `python src/phonetic_prompt_decoding_pipeline.py self-test`
- Paper numbers and figures: `python src/phonetic_prompt_decoding_pipeline.py paper`
- First-draft tables: `python src/phonetic_prompt_decoding_pipeline.py reproduce`
- Fertility audit: `python src/phonetic_prompt_decoding_pipeline.py fertility`
- Hubness, k=1 on the published log: `python src/phonetic_prompt_decoding_pipeline.py hubness`
- Verifiable set, checkers and overlap: `python src/phonetic_prompt_decoding_pipeline.py verifiable check`

## 3. Architecture & Compute Constraints
- **Frozen LLM:** `Qwen/Qwen1.5-4B-Chat` (`d_q=2560`, `|V|=151,936`, 32 layers, 100% frozen).
- **Phonetic Encoder:** `bert-base-multilingual-cased` (`d_m=768`, `L_ipa=96`; layers 1–10 frozen, 11–12 trainable).
- **Adapter (`CrossAttentivePhoneticAdapter`, variant in `checkpoint_probe.json`):** interpolation prior (96 -> 36) added to 36 learned queries -> one post-norm decoder layer (8 heads, FFN 2048, ReLU, IPA padding hidden) -> `Linear 768->1024, GELU, LayerNorm, Linear 1024->2560` -> L2 norm. 25.5M trainable parameters. The code's `DEFAULT_VARIANT` differs: pass `--variant` and `--pad-target eos`.
- **Training:** scaled cosine CE (`tau=20.0`) over all 151,936 normalized input embeddings, position by position, padded with `<|im_end|>` (`w_pad=0.05`), lr 4e-4, 15 epochs, T4: 9.4 min, 4.26 GB, loss `5.25 / 5.24 / 5.27` (seeds 42/43/44).
- **Inference:** mask `letters_quote_min2` (76,252 tokens, no digits) -> cosine `argmax` -> merge adjacent repeats (max 24) -> ChatML. Default setting has no system message; the instructed one uses `INSTRUCTIONS["keywords"]` for every condition.

## 4. First-Draft Metrics (superseded; the paper now uses `results/phase0/paper_numbers.json`)
- **Token Fertility (Qwen BPE mean):** EN `16.86` (`1.00x`) | Devanagari `66.30` (`3.93x`) | Raw IPA `57.41` (`3.40x`) | ITRANS `33.93` (`2.01x`) | OpusMT `14.53` (`0.86x`) | Snapped prefix `8.87` (`0.53x`). Upfront mBERT IPA input: `37.49` (`2.22x`).
- **Outcomes (Active [95% Wilson CI] / Abstention / Drift / Collapse | Verif. Acc. n=20):**
  - B1 Devanagari: `3.80% [2.5, 5.9] / 0.20% / 95.60% / 0.40%` | `10.0%` (2/20)
  - B2 Raw IPA: `20.40% [17.1, 24.2] / 63.20% / 15.60% / 0.80%` | `5.0%` (1/20)
  - B3 Romanized ITRANS: `36.40% [32.3, 40.7] / 6.40% / 56.60% / 0.60%` | `15.0%` (3/20)
  - A1 Unmasked Quantized: `0.20% [0.0, 1.1] / 95.40% / 4.40% / 0.00%` | `0.0%` (0/20)
  - Ours Masked Direct Lexical: `43.60% [39.3, 48.0] / 54.40% / 0.00% / 2.00%` | `0.0%` (0/20)
  - B4 Translate-Test (`opus-mt-hi-en`, 76M): `82.40% [78.8, 85.5] / 16.60% / 0.20% / 0.80%` | `55.0%` (11/20)
- **Fidelity & Hubness (Ours):** All-Token F1 `30.80%` | Content-Word F1 `18.46%` | Leading Action-Verb Match `46.00%` | mBERT Cosine `0.5264` | `S_N1 = 293.40` | Top-10 Share `64.45%` | Unique Tokens `142`.

## 5. Non-Negotiable Rules
1. **No Test-Set Leakage:** Never blacklist tokens observed on `test_500.json`. Frequency filters and IDF weights must use `train_4k.json` / `val_500.json` only, or pure ASCII regex.
2. **Metric Separation:** Always report **Prompt Reconstruction Quality** separately from **Downstream Task Execution**. Never pool collapsed outputs (`2.00%`) into Active English Execution (`43.60%`).
3. **Drift Wording:** Describe `0.00%` as *zero non-ASCII token drift under the imposed mask* until full 5-way language-ID/Hinglish validation is complete.
4. **Fair Comparisons:** Never compare Causal LM loss (`1.85`) directly against Direct CE loss (`5.48`). Label OpusMT as a *strong external baseline*, not an absolute upper bound.
5. **LaTeX & Git Hygiene:** Keep `paper/main.tex` 100% `pdfLaTeX`-safe (ASCII only, no `fontspec`, forward slashes `/` in paths, `%` escaped as `\%`). Never commit `.pth`, `.bin`, or `.safetensors` weights.

## 6. Major Revision Tracker (Reviewer Points A–J)
- [ ] **A (Essential 1):** (translation placeholder replaced; `data/DATASET_CARD.md` and the Aya set done; model runs in Phase 1, step 5) Evaluate on Natural Hindi (`aya_dataset` + `aya_evaluation_suite`).
- [ ] **B (Essential 1 & 3):** (separation done in the paper; blind sheets built, no grades yet) Separate prompt reconstruction vs. downstream accuracy; add BERTScore/E5 + graded `results/human_eval_50.csv`.
- [ ] **C (Essential 2):** (k = 1, 5, 10 done in Phase 0; losses in Phase 1, step 4) Formalize `S_Nk` across `k in {1,5,10}` vs. random/frequency baselines; run `--loss idf_ce` and `--loss infonce`.
- [ ] **D (Rec. 5):** (latency done in Phase 0; IndicTrans2 deferred) Full end-to-end latency/throughput/VRAM comparison (including mBERT cost); add IndicTrans2 and a Hindi-capable LLM.
- [ ] **E (Essential 1):** (language ID, Romanized Hindi, second script and known English words measured on all Phase 0 logs with `drift`; semantic fidelity is only word overlap so far; not in the paper yet) Report 5-way drift breakdown (non-Latin, Hinglish, English lexical validity, lang-ID, semantic fidelity).
- [ ] **F (Manuscript):** (documented in the paper; slot ablation deferred) Document slot alignment, pad/EOS, 36->24 cutoff, CTC difference, tied/untied Qwen embeddings, `tau=20`, and `24/36/48` slot ablation.
- [ ] **G (Rec. 4):** (seeds done in Phase 0; losses in Phase 1, step 4; rest deferred) Complete unified N=500 ablation matrix (no mask, no CTC, no L2, frozen mBERT 11–12, no cross-attn, slots, losses, seeds).
- [ ] **H (Essential 3):** (seeds and McNemar done in Phase 0; 150 prompts written, Hindi unchecked) Expand verifiable test set to 100–200 prompts; run 3+ seeds; add paired statistical tests (McNemar / bootstrap).
- [ ] **I (Rec. 4):** (Phase 1, step 5) Validate on a newer Qwen model + another family (Llama or Gemma) + an Indic LLM.
- [ ] **J (Manuscript):** (Airavata and Muller et al. corrected, availability added; declarations need the author) Audit citations/DOIs; add venue declarations (data/code availability, funding, COI, contributions).

### Phase 1 (cross-LLM fertility vs. hubness) — step 1 built, plan approved; steps 2 and 3 done
**Question:** does the Qwen1.5 result hold for other frozen LLMs? There, prompt length did not predict usefulness, and about 70% of the k = 1 skew was ordinary token frequency.

**Models.** Mean tokens on `test_500.json` (English / Devanagari / `hi_ipa`), measured from the tokenizers:

| Model | Tokens | Devanagari ratio | Role |
| :--- | :---: | :---: | :--- |
| `Qwen/Qwen1.5-4B-Chat` | 16.9 / 66.3 / 58.9 | 3.93x | done in Phase 0 |
| `Qwen/Qwen3-4B` | 16.9 / 66.3 / 58.9 | 3.93x | same fertility, newer model |
| `meta-llama/Llama-3.2-3B-Instruct` | 16.6 / 37.2 / 73.7 | 2.24x | medium fertility; first new run |
| `google/gemma-2-2b-it` | 16.6 / 26.9 / 53.3 | 1.62x | low fertility |
| `microsoft/Phi-3.5-mini-instruct` | 18.8 / 79.3 / 60.8 | 4.21x | optional, high fertility |
| `sarvamai/sarvam-1` | 19.1 / 18.9 / 85.9 | 0.99x | embedding analysis only (believed to be a base model; verify) |

Llama and Gemma were measured on the ungated `unsloth/` copies; the official repositories are gated and the author must accept their licences. `Qwen2.5-3B-Instruct` has the same mean token counts as Qwen1.5, so it adds no fertility contrast. `ai4bharat/Airavata` (6.9B, gated) would need `--quant 4bit` on a T4; decide last.

**Steps, in order:**
- [ ] **1. Evaluation first (A, B, E, H).** Built: `verifiable_150.json`, the Aya set, `grading` with a pilot sheet, `drift`, the dataset card and the analysis plan below. The author approved the plan. Open: two readers check the 150 Hindi prompts and grade the pilot.
- [x] **2. Cross-model code.** **The gate passed on all four models** (T4, FP16, transformers 5.24.1): Qwen3-4B, Gemma-2-2B, Qwen1.5-4B and Llama-3.2-3B each gave 32/32 identical replies with and without the instruction, all finite, none empty. Only the Llama file is in the repo; the other three are known from pasted output. Those files lack the model revision; later runs log it. Llama sometimes answers Hindi prompts in Hindi despite the English instruction: report `drift` beside accuracy. `gate --llm <id>` (T4) feeds the same `val_500` prompts as token ids and as `inputs_embeds`, with repetition penalty 1.0, and passes only if all greedy replies are identical, all first-token scores are finite, and at most 10% are empty. Phi was tested only with random weights. Gemma did not overflow in FP16. Findings (`results/phase1/tokenizer_audit.json`; Llama and Gemma from the `unsloth/` copies):
  - Llama's template inserts today's date; it is fixed to `26 Jul 2024`. Gemma-2 has no system role, so its instruction opens the user turn. Qwen3 gets an empty thinking block.
  - Gemma-2 scales its embeddings inside its embedding layer (transformers 5), which our code calls, so nothing extra is needed. FP16 passed the gate; `--quant bf16` remains as a fallback.
  - Decoding a token alone loses its leading space only on Phi (72% of gold tokens); `token_text` restores it. Masks do not depend on it, and Qwen1.5 masks are unchanged.
  - `letters_quote_min2` blocks 23-24% of the training target tokens on every model (full stops, commas, `' a'`, digits); the `ascii` mask blocks about 3%. Relevant to step 4.
- [x] **3. Separate hubness from frequency** (`noise --llm <id>`, `src/ppd/noise.py`; logs in `results/phase1/noise/`, T4, 5 x 5,000 queries per level, `letters_quote_min2`). Correct embeddings are moved to a set cosine and snapped to the mask at calibrated hit rates; the queried tokens are the reference. No training. Hit rates are calibrated on frequency-drawn words, so evenly drawn words have other rates at the same level: read `hit_pct`.
  - **Adapter, Qwen1.5 only** (6,125 real slots of `test_500`, analysis only; padding and forbidden targets removed; hit rate 19-20%). `S_N1` over reference: adapter `1.53 / 1.58 / 1.56` (seeds 42/43/44), random noise `0.68-0.70`, vocabulary-shaped `0.71-0.79`, centre pull `1.42`, average-word pull `1.78`. Errors on the 100 most common words: adapter `95-97%`, random and vocabulary-shaped about `1%`, centre `0%`, average-word `100%`. The pattern matches hedging towards frequent words. It is not proof of the cause: the average-word pull is built from frequency, so it lands on `' the'` almost by design.
  - **The embedding tables differ.** Evenly drawn words, vocabulary-shaped noise at `hit_50`, `S_N1` against its reference: Qwen1.5 `4.1` vs `3.9` (no hubs); Qwen3 `39.5` vs `3.9`; Gemma-2 `82.1` vs `5.8`; Llama `114.2` vs `3.9`. Actual hit rates 48 / 38 / 44 / 44%. The hubs of the last three include common words (`' in'`, `' the'`, `' and'`) and rare junk tokens. So "the hubs come from the decoder, not the space" is supported for Qwen1.5 only. On the others, common-word hubs can come from the space too: rerun `noise` with `--adapter-log` for each new adapter (step 5).
  - Purely random noise makes no hubs on any model. Pulling towards the centre makes hubs of odd tokens on every model once errors are frequent.
  - Qwen1.5 is also the only one of the four with untied input and output embeddings. That is a possible reason, not tested.
- [ ] **4. Decoder fixes on Qwen1.5 (C, G).** Code done (`src/ppd/decoder.py`); `ce` and `idf_ce` trained, `infonce` pending on T4. `train` 3 losses x 3 seeds, `decoder-slots` (stores slot winners on `val_500`, no LLM), then `decoder-compare`. Everything else as in Phase 0 (`--variant` from `checkpoint_probe.json`, `--pad-target eos`, 15 epochs). `val_500` only; the chosen setup is then fixed for every model.
  - **Selection rule (written before any step 4 run).** Measure: content-word F1 (numbers count as content words), seeds 42/43/44 averaged within each prompt, paired bootstrap. (1) With `ce`, start from the published decoder and try in this order, each on top of what was kept: allow empty slots; `ascii` mask (digits, punctuation); never merge repeated digits; 36 instead of 24 tokens. Keep a change only if its 95% interval is above zero. (2) With that decoder, `idf_ce` or `infonce` replaces `ce` only if its 97.5% interval against `ce` is above zero; if both do, the larger mean wins. Also reported, not used to choose: all-token F1, number recall, length, unique tokens, top-10 share, `S_N1` over frequency.
  - **`ce` done (part 1 of the rule), seeds 42/43/44.** Train loss `5.24 / 5.24 / 5.26`, as in Phase 0. Content F1 on `val_500`: published decoder `17.62`; empty slots `19.03` (`+1.42 [1.22, 1.62]`, **kept**); digits and punctuation on top `18.48` (`-0.55 [-0.85, -0.27]`, **dropped**, although all-token F1 rises `34.2 -> 36.5`); number recall is only `1.9%` even when digits are allowed; the other two changes alter nothing. **Decoder: `letters_quote_min2`, `--allow-empty`, 24 tokens.** So the adapter still cannot write digits: report the 101 verifiable prompts without digits beside the full set. It still uses only about 139 different tokens, with 63% of output from ten.
  - **`idf_ce` done, seeds 42/43/44: not chosen.** With the chosen decoder, content F1 `17.59` against `19.03` for `ce` (`-1.45`, 97.5% interval `[-2.33, -0.61]`). It leans less on the commonest words (top-10 share `54.2%` vs `62.9%`, `S_N1` over frequency `1.27` vs `1.38`, 151 vs 139 different tokens) but rebuilds prompts less well: less hubness did not mean better prompts.
  - Limit: F1 measures the rebuilt prompt, not the LLM's answers.
  - Neither alternative loss had been run before, and both were changed first. `infonce` ignored empty slots, so it could not learn them; they now weigh `w_pad` as in `ce`. `idf_ce` weights are scaled to a mean of 1 per training token (was: per word type), so empty slots keep the same weight.
  - Checkpoints now store only the trained weights (about 100 MB instead of 700); the frozen mBERT layers are reloaded from the public model. `train` refuses to overwrite a checkpoint.
  - In step 5, pass the chosen setup to `eval-adapter` (`--codebook`, `--allow-empty`, `--keep-digits`, `--max-injected`).
- [ ] **5. Run the models (I).** B0 (sets with English), B1-B4, B1-EN, B3-EN, default and instructed prompts, adapter seeds 42/43/44. Llama first; review it with the author before running the rest.
- [ ] **6. Update the paper,** whichever way the results go.

**Analysis plan (written 2026-12-28, before any Phase 1 run; approved by the author, with B0).** Change it only before the first run, and record later changes as deviations.
- **Main metrics, per model:**
  1. *Verifiable accuracy:* share of the 150 prompts answered correctly by `verifiable score`, in English or Hindi. Unlike the Phase 0 `n=20` score, it does not require the reply to be `active`, because "85" is a full answer.
  2. *Human grade:* mean 0-2 score of two blind readers on 50 prompts drawn with seed 42 from the Aya set, after dropping prompts a reader marks as making no request. The two grades are averaged; originals are never edited.
- **Main setting:** `--instruction keywords` for every condition, 64 new tokens, greedy. The default prompt is secondary. Repetition penalty: each model's own default (author's decision, before any run), so do not pass `--repetition-penalty`. Only Qwen1.5 sets one (1.1; Qwen3, Llama, Gemma-2 and Phi set none). There it penalizes words of text prompts but cannot see the adapter's embeddings: state this as a limitation of adapter-vs-baseline results on Qwen1.5. Its Phase 0 logs on `test_500` stay usable; the new sets still need runs.
- **Conditions:** B1, B2, B3, B4 and the adapter (seeds 42/43/44, averaged within each prompt). Readers grade adapter seed 42 only. B0, the English prompt itself, is a reference for what each model can do (verifiable set only; Aya has no English). It enters no test.
- **Main comparisons, per model and metric:** adapter vs B3, adapter vs B4, B1 vs B3, B1 vs B4. Holm correction over these four; alpha 0.05, two-sided.
- **Tests:** exact McNemar for two single runs; paired bootstrap over prompts (10,000 draws) when the adapter's seeds are averaged and for grades. Report every difference with a 95% interval, and Wilson intervals for shares.
- **Fertility question:** per model, list each condition's mean input tokens beside its two main metrics. Across models this is described, not tested: too few models.
- **Agreement:** quadratic-weighted kappa and exact agreement. If kappa is below 0.6 on the pilot, clarify the instructions and grade a new pilot before the main sheet. If it is below 0.6 on the main sheet, say so and treat the grades as weak evidence.
- **References:** shuffled accuracy (each prompt scored with replies to other prompts of its category) beside every accuracy; frequency-matched hubness as in Phase 0.
- **Secondary:** accuracy per category and on the 101 prompts without digits, language classes from `drift`, active rate, on-topic proxy, prompt F1, hubness, latency. No claims from these alone.
- **Checker audit:** before reading any accuracy, hand-check 50 random replies with the condition hidden. Fix a checker only for a clear error, for all conditions at once, and record it.
- **Power:** with 150 prompts and 25-35% of pairs disagreeing, a 15-point difference is found 70-89% of the time and a 10-point one only 28-40% (simulated McNemar at 0.05/4). A null result is therefore not evidence of equality.

**Reply language in the Phase 0 logs** (`results/phase1/language_phase0_logs.json`, GlotLID v4; recall on `val_500` text of known language: English 99.2%, Hindi 99.6%, our Romanized Hindi 96.8%):
- Adapter, all masked runs: 92.6-98.8% English, 0% Hindi or Romanized Hindi, at most 0.4% another language, the rest undetermined (mostly replies of one or two words). This supports "no Hindi drift" for this model; it does not show that replies are useful.
- Raw B3: 63.4% Romanized Hindi. 42 of its 188 `active` replies are Romanized Hindi, so its 37.6% active rate is too high by about 8 points. B3-EN: 15 of 417. Paper comparisons of the adapter with raw B3's active rate need this caveat.
- Raw B2: 13.4% another language (often Turkish, Azerbaijani, or copied IPA) and 12.8% undetermined.
- Limits: the identifier's rules were corrected once after reading Phase 0 replies (English lists had been called "other language"). Natural Hinglish recall is not measured, only our own romanization.

**Phase 1 rules:**
- Work goes to `revision/phase1` (approved). New logs go to `results/phase1/<llm>_<precision>/`; Phase 0 logs are never overwritten.
- Never tune on `test_500.json` or on the new evaluation sets.
- Give every condition the same instruction, and report frequency-matched and shuffled references.
- Do not compare raw `S_Nk` across models: vocabulary and mask sizes differ. Compare each model with its own matched reference.
- A handful of models can show a pattern, not a general law. Say so in the paper.
- Every Colab cell that produces results must end by zipping and downloading its result files (`files.download`), so nothing is lost when the session ends.
- The author runs GPU work in Colab from supplied cells: about 2 h of T4 per new model (estimate from the Qwen1.5 logs), plus the new sets and step 4.

**Needed from the author:** Llama and Gemma licences, two Hindi readers (ideally one who is not the author) who also check the new Hindi prompts, and the declarations listed under Phase 0.

**Deferred:** IndicTrans2, the 24/36/48 slot comparison, the full ablation matrix.

### Phase 0 (integrity fixes) — complete; paper updated
Direction: analysis paper on fertility vs. hubness across frozen LLMs.
- [x] One pinned G2P for all splits: Epitran 1.36.0 `hin-Deva`, word by word, punctuation kept. Raw-IPA fertility `58.87` (`3.49x`); mBERT input `39.01` (`2.31x`).
- [x] B1-EN / B3-EN ("Answer in English."); Hindi replies to raw B1/B3 are `hindi_response`. Published B1 rescored: `95.20%` Hindi response, `0.40%` drift.
- [x] Matched hubness, k=1, population = 89,853 ASCII-mask ids: published log `S_N1 = 225.63`; gold tokens at equal n `123.64`; train-frequency-matched `121.63 [114.6, 128.4]`. So about half of the skew is ordinary English token frequency. Gold tokens match the frequency baseline at k = 5 (`70.63` vs `70.95`) and k = 10 (`63.26` vs `64.32`). Report: `results/phase0/qwen1.5-4b-chat_fp16/hubness_published_log.json`.
- [x] `'Human'` (id 33975): 329 emissions, 0 occurrences in train/val/test targets, mean relative position `0.95`. It is the **nearest ASCII-mask token to `<|im_end|>`** (rank 1 of 89,853, cosine 0.193), and the authors' notebooks pad targets with `<|im_end|>` (`pad_token = eos_token`). The checkpoint probe confirms it: in the three finalist variants, every slot that became `'Human'` wanted `<|im_end|>` before the mask. It is masked padding, not a word prior. (This repo's trainer pads with `<|endoftext|>`; `train --pad-target eos` matches the original.)
- [x] Latency parity tooling: one batch size, synchronized per-stage timing, fixed decode length.
- [x] `--llm` / `--quant`; modules split with identical results.
- [x] T4 run (FP16, batch 8, seed 42), logs in `results/phase0/qwen1.5-4b-chat_fp16/` (new-IPA runs superseded, see below). Active / abstention / drift / collapse, verifiable:
  - B1-EN `90.60% [87.7, 92.9] / 5.60% / 3.20% / 0.60%`, 10/20. B3-EN `83.40% [79.9, 86.4] / 14.80% / 1.80% / 0.00%`, 3/20.
  - B1, B3 and B4 match the published rows (B4 exactly). B2 on the new IPA: `22.80%` active.
  - **Retrained adapter on the new `hi_ipa`: `9.20% [7.0, 12.1]` active, `90.80%` abstention, 1/20** (published: `43.60%`). Content-word F1 `5.59%`, 29 unique tokens. Cause unknown: IPA change, seed, or a published checkpoint made by different code. Training took 9.74 min and 4.29 GB (published: 7.64 min, <2.5 GB).
  - Its `S_N1` is `147.66`, *lower* than the published log's `225.63` although it is far worse. `S_N` alone does not track quality; report unique tokens and top-10 share with it.
  - Padding won 48% of slots before the mask, mostly becoming `'.'`. `'Human'` is never emitted by this checkpoint, so its origin in the published one is still unproven.
  - Latency at 64 forced tokens (ms/prompt): B1-EN 508.5, B4 510.4, B3-EN 480.6, adapter 478.6. Decoding is about 90% of every total, so fertility savings only show in prefill (51.3 vs 13.8 ms).
- [x] Neither the old IPA nor another seed reproduces it. Final train loss / active / content-word F1: legacy IPA seed 42 `6.01 / 15.60% / 11.41%`; new IPA seed 43 `5.94 / 20.80% / 11.36%`; new IPA seed 42 `6.23 / 9.20% / 5.59%` (published `5.48 / 43.60% / 18.46%`). A model that ignores its input reaches about `6.63`.
- [x] **The published checkpoint was not the architecture first documented.** `direct_aligned_ipa_adapter.pth` (2026-11-18) has cross-attention feed-forward width 2048 (not 3072) and projector `Linear -> activation -> LayerNorm(1024) -> Linear` (not `LayerNorm -> Linear -> GELU -> Dropout -> Linear`). mBERT layers 11-12 were trained, as stated. Section 3 and the paper are corrected.
- [x] **Published run identified** (`results/phase0/qwen1.5-4b-chat_fp16/checkpoint_probe.json`). The original checkpoint reproduces 494 of 500 published snapped prompts exactly; the other 6 differ by one or two tokens. Setup: ReLU, post-norm, FFN 2048, projector `Linear -> GELU -> LayerNorm -> Linear`, prior added to queries, IPA padding hidden, `hi_ipa_legacy`, 96 tokens, targets padded with `<|im_end|>`, cosine argmax, CTC dedup. Learning rate, seed and training code remain unknown.
- [x] **Its inference mask was not the documented one.** It allows letters and `. , '` in tokens of at least two characters, and no double quotes or parentheses (`--codebook letters_quote_min2`; whether `! ? : ; - /` were allowed cannot be told from the log). So the published model could not emit a digit, a lone comma or full stop, or `' a'`: 95 of 500 gold prompts and 18 of the 20 verifiable ones contain digits. Same checkpoint, all-token / content F1: published mask `30.8 / 18.5`, documented mask `33.8 / 17.0`. Section 3 and the paper are corrected; the paper reports the mask as an offline ablation.
- [x] Padding: 8,984 of 18,000 slots want `<|im_end|>` before the mask, against 9,991 true padding slots; the predicted prompt length correlates 0.90 with the true one. The published decoder snapped these slots to junk (`'Human'`, `"',"`) instead of dropping them. Dropping them gives F1 `32.4 / 19.3` and removes `'Human'`. Offline reconstruction only; downstream effect not measured.
- [x] Matched hubness with the true mask (population 76,252): emitted `S_N1 = 207.85`; gold at equal n `151.39 [143.9, 158.3]`; train-frequency-matched `147.43 [135.9, 158.8]`. About 71% of the skew is ordinary English token frequency; use this instead of the 225.63 figures above (`results/phase0/qwen1.5-4b-chat_fp16/hubness_published_log_true_mask.json`).
- [x] Training reproduces (identified setup, `hi_ipa_legacy`, lr 4e-4, T4). Final train loss `5.45 / 5.89 / 5.41` for seeds 42 / 43 / 44 (published `5.48`); content F1 `17.4 / 13.2 / 18.5` (published `18.5`). Seed variance is large.
- [x] **The published 43.60% used a different prompt from the paper's and the baselines'.** With the documented ChatML prompt the original checkpoint gives `28.00% [24.2, 32.1] / 72.00% / 0.00% / 0.00%`, 0/20, although 494 snapped prompts are identical (paired McNemar on those: 120 vs 44, p = 2e-9). 126 published replies say "intended task" and 71 say "keyword", while no run made with the documented prompt says "intended task"; 24 replies exceed 70 tokens (max 99) against the stated limit of 64. The user has since supplied the instruction (`INSTRUCTIONS["keywords"]` in `src/ppd/eval.py`: infer the task from keywords, answer in English, never apologize or ask for clarification). With it, 6 of 12 sampled replies match the published ones word for word on a CPU (BF16), against at most 1 without its line breaks. The published limit was 96 new tokens (21 replies stop at exactly 96), not 64. Telling the model never to apologize also lowers measured abstention directly, since abstention is detected from apologies. B1-B3 did not have it, so 43.60% vs 36.40% (B3) is not a fair comparison: under the same prompt the adapter is below B3. Active rate with the documented prompt, seeds 42 / 43 / 44: `39.20 / 19.80 / 42.80%`.
- [ ] Active rate is a weak proxy for quality: the original checkpoint and seed 44 have the same content F1 (18.45 vs 18.47) but 28.0% vs 42.8% active.
- [x] **43.60% is confirmed as a result of the undocumented instruction.** With it, the original checkpoint gives `44.40% [40.1, 48.8] / 53.40% / 0.00% / 2.20%` at 64 and at 96 tokens (vs published on the same prompts: McNemar p = 0.48); without it, 28.00%.
- [x] **Under equal instructions the adapter loses to every baseline** (`--instruction keywords`, 64 tokens; active / verifiable): B1 `96.40%`, 6/20; B2 `89.60%`, 1/20; B3 `96.80%`, 1/20; B4 `91.20%`, 8/20; adapter seeds 42/43/44 `55.20 / 51.20 / 45.60%`, 0/20 (each vs B3: p < 1e-50). Paper must state the instruction and report both prompts.
- [ ] Active rate saturates under an instruction, so it cannot be the main metric. Exploratory proxy, active and sharing a content word with the gold English prompt, with instruction: B1 `91.0%`, B4 `71.4%`, B3 `46.4%`, B2 `15.8%`, adapter `17.0-20.8%`. Needs a graded human or judge evaluation (B, H).
- [x] Adapter on the corrected `hi_ipa` (identified setup, documented prompt, `letters_quote_min2`, seeds 42/43/44): train loss `5.25 / 5.24 / 5.27`, content F1 `18.7 / 19.0 / 18.6`, active `48.80 / 40.40 / 40.80%` (mean 43.3, SD 4.7), 0/20 each. On `hi_ipa_legacy`: mean 33.9, SD 12.4. The corrected IPA (which keeps punctuation) gives lower loss and steadier seeds; three seeds only. Against B3 without instruction (37.6%): seed 42 higher (p = 4e-4), seeds 43 and 44 not significant.
- [x] Hubness is stable across these seeds: `S_N1 = 201.2 / 212.0 / 205.0` vs frequency-matched about 147; 138-147 unique tokens; top-10 share 63-64%.
- [x] Latency, final adapter (T4, batch 8, 64 forced tokens, ms/prompt): B1 505.3, B1-EN 500.0, B2 500.8, B3 471.6, B3-EN 475.4, B4 503.0, adapter 476.1. Prefill: B1 51.3, B4 18.4, adapter 14.9 plus 15.2 for encoding and snapping. The adapter's `g2p` stage (0.03 ms) was timed with warm caches; the real cost is about 0.3 ms. Fixed for later runs.
- [x] G2P defect fixed. The first Phase 0 `hi_ipa` passed whole sentences to Epitran, leaving a final schwa on 38% of words; regenerated word by word it is 7.3%, equal to `hi_ipa_legacy`. The B2 and two adapter runs on the old strings are superseded (`superseded_sentence_g2p/`). B2 is rerun: `27.40% [23.7, 31.5] / 54.40% / 17.80% / 0.40%`, 1/20. `eval-adapter` rejects the old checkpoints. Runs on `hi_ipa_legacy`, B1, B3 and B4 stand. "New IPA" elsewhere in this list means the superseded strings.
- [x] Dataset provenance (from the authors' notebooks, checked): English = first 5,000 rows of `tatsu-lab/alpaca`, instruction plus input (5,000/5,000 identical); Hindi = `facebook/nllb-200-distilled-600M` (stated in the notebook, not re-run); splits = `train_test_split(random_state=42)`, 4000/500/500 (order reproduced exactly). No English prompt is shared between train and val/test. Use for reviewer point A.
- [ ] The uploaded notebooks are earlier experiments (frozen mBERT, no cross-attention; InfoNCE, MSE and causal losses). Neither trains the published checkpoint. At test time they convert Hindi with a rule-based G2P that differs from the Epitran training data. The probe finds the published log closest to `hi_ipa_legacy`, not to that G2P.
- [x] B3 rerun (CPU, BF16, same inputs as published): `36.60% [32.5, 40.9] / 6.40% / 56.20% / 0.80%`, 3/20 verifiable; revised scoring `56.00%` Hindi response, `0.20%` drift. Log in `results/phase0/qwen1.5-4b-chat_cpu-bf16/`. The original log is still missing.
- [x] `fig2_architecture.png` drawn for the identified architecture (`src/ppd/figures.py`).
- [x] Final adapters, traced slots: 50-51% of slots want `<|im_end|>` before the mask; every `'Human'` (269-385 per seed) and 51-58% of `' the'` come from them. Dropping them (offline) raises content F1 `18.7 -> 20.4` but leaves `S_N1` at 212-218. Without the mask as well: all-token F1 `36.7`, content F1 `20.5`.
- [x] Multi-k, final adapters vs frequency-matched: k=5 `112-120` vs `76`; k=10 `76-80` vs `80` (no excess).
- [x] Shuffled control for mBERT cosine: adapter `0.541` matched, `0.462` with unrelated prompts; B4 `0.832 / 0.500`.
- [x] First-draft claims removed from the results because no log supports them: 188.07 min causal baseline, 78.6% soft-prompt abstention, 7.64 min / <2.5 GB. A1 also differed in training, so it does not isolate the mask.
- [ ] Author input still needed: real e-mail address, funding, competing interests, contributions, AI-assistance statement. The title says "LLMs" but only one is studied.

Known issues to handle in the text:
- The published baselines truncated inputs at 256 tokens, cutting the assistant header off 6 B1 and 3 B2 prompts. New runs allow 1024.
- The Hinglish lexicon has low recall, so some Romanized Hindi replies may count as `active`.
- Qwen1.5's default `repetition_penalty` (1.1) is kept even under greedy decoding; it sees text prompts but not `inputs_embeds`. Each run logs its value.

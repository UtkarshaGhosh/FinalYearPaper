"""Offline reports: fertility audit, published tables and Figure 2."""
from __future__ import annotations

import csv
import glob
import json
import os
from collections import Counter
from typing import Dict, List, Tuple

import numpy as np

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_FIG_PATH,
    DEFAULT_RESULTS_DIR,
    DEFAULT_LLM,
    MBERT_MODEL_NAME,
)
from .data import get_prompt_fields, load_split
from .g2p import devanagari_to_roman
from .metrics import (
    classify_outcome,
    classify_outcome_revised,
    classify_task_bucket,
    score_verifiable,
    token_f1,
    tokenize_clean,
    wilson_ci,
)

def run_fertility_audit(
    data_dir: str = DEFAULT_DATA_DIR,
    results_dir: str = DEFAULT_RESULTS_DIR,
    llm: str = DEFAULT_LLM,
) -> None:
    """Compute exact LLM BPE + mBERT fertility table on test_500.json."""
    from transformers import AutoTokenizer

    test_rows = load_split(os.path.join(data_dir, "test_500.json"))
    qwen_tok = AutoTokenizer.from_pretrained(llm)
    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)

    en_lens, hi_lens, ipa_q_lens, ipa_m_lens, rom_lens = [], [], [], [], []
    new_q_lens, new_m_lens = [], []
    for r in test_rows:
        en, hi, ipa = get_prompt_fields(r, "hi_ipa_legacy")
        ipa_new = get_prompt_fields(r)[2]
        new_q_lens.append(len(qwen_tok.encode(ipa_new, add_special_tokens=False)))
        new_m_lens.append(len(mbert_tok.encode(ipa_new, add_special_tokens=False)))
        en_lens.append(len(qwen_tok.encode(en, add_special_tokens=False)))
        hi_lens.append(len(qwen_tok.encode(hi, add_special_tokens=False)))
        ipa_q_lens.append(len(qwen_tok.encode(ipa, add_special_tokens=False)))
        ipa_m_lens.append(len(mbert_tok.encode(ipa, add_special_tokens=False)))
        rom_lens.append(len(qwen_tok.encode(devanagari_to_roman(hi), add_special_tokens=False)))

    rows = [
        ("English Reference (LLM)", en_lens),
        ("Native Devanagari (LLM)", hi_lens),
        ("Raw IPA, legacy (published row)", ipa_q_lens),
        ("Raw IPA, pinned Epitran", new_q_lens),
        ("Romanized ITRANS (LLM)", rom_lens),
        ("mBERT on legacy IPA (published row)", ipa_m_lens),
        ("mBERT on pinned Epitran", new_m_lens),
    ]

    ours_path = os.path.join(results_dir, "test_results_direct_aligned.json")
    if llm == DEFAULT_LLM and os.path.exists(ours_path):
        ours = load_split(ours_path)
        inj_lens = [len(qwen_tok.encode(r.get("snapped_keywords", ""), add_special_tokens=False)) for r in ours]
        rows.append(("Snapped Prefix (Ours, LLM Input)", inj_lens))

    mt_path = os.path.join(results_dir, "unified_500_b4_translate_test.json")
    if os.path.exists(mt_path):
        mt = load_split(mt_path)
        mt_lens = [len(qwen_tok.encode(r.get("input", ""), add_special_tokens=False)) for r in mt]
        rows.append(("Translate-Test OpusMT (LLM)", mt_lens))

    mean_en = float(np.mean(en_lens))
    print("\n" + "=" * 78)
    print(f"TOKEN FERTILITY AUDIT | {llm} (N = {len(en_lens)})")
    print("=" * 78)
    for name, arr in rows:
        print(f"{name:<38} | Mean: {np.mean(arr):5.2f} | Med: {np.median(arr):4.1f} | Ratio: {np.mean(arr)/mean_en:4.2f}x")


def plot_unified_outcomes(plot_rows: Dict[str, List[float]], out_path: str = DEFAULT_FIG_PATH) -> None:
    """Render the watermark-free 300-DPI Figure 2 directly from evaluated counts."""
    import matplotlib.pyplot as plt

    labels = list(plot_rows.keys())
    data = np.array([plot_rows[k] for k in labels], dtype=np.float64)
    colors = ["#2b7bba", "#f2b857", "#d6453d", "#8c8c8c"]
    cat_names = [
        "Active English Execution",
        "Confusion-Driven Abstention",
        "Script / Language Drift",
        "Decoding Collapse",
    ]

    plt.rcParams.update({"font.family": "serif", "font.size": 9.5})
    fig, ax = plt.subplots(figsize=(8.6, 4.4), dpi=300)
    y = np.arange(len(labels), dtype=np.float64)
    if len(labels) == 6:
        y[-1] += 0.25  # Extra breathing room before external Translate-Test baseline
    left = np.zeros(len(labels))

    for j in range(4):
        vals = data[:, j]
        ax.barh(
            y, vals, left=left, height=0.62,
            color=colors[j], edgecolor="white", linewidth=0.8,
            label=cat_names[j], zorder=3,
        )
        for i, v in enumerate(vals):
            if v >= 5.5:
                txt_color = "white" if j in (0, 2) else "#1a1a1a"
                ax.text(
                    left[i] + v / 2.0, y[i], f"{v:.1f}%",
                    va="center", ha="center",
                    fontsize=8.5, fontweight="bold", color=txt_color, zorder=4,
                )
        left += vals

    if len(labels) == 6:
        ax.axhline(4.62, color="#666666", linestyle=":", linewidth=1.0, zorder=2)
        ax.barh([y[4]], [100.0], left=[0.0], height=0.62, facecolor="none", edgecolor="#111111", linewidth=1.2, zorder=5)

    ax.set_yticks(y)
    ticks = ax.set_yticklabels(labels, fontsize=9.2)
    if len(ticks) >= 5:
        ticks[4].set_fontweight("bold")

    ax.set_xlim(0, 100)
    ax.set_xticks(np.arange(0, 101, 10))
    ax.set_xticklabels([f"{x}%" for x in range(0, 101, 10)])
    ax.set_xlabel("Percentage of Evaluated Prompts (N = 500 Matched Test Set)")
    ax.set_title("Unified Outcome Distribution on Frozen Qwen1.5-4B-Chat (N = 500)", fontweight="bold", pad=28)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", color="#cccccc", alpha=0.6, zorder=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=4, frameon=False, fontsize=8.5)

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"Saved publication figure -> {out_path}")


# The B3 log was never committed. These are its aggregates as printed in the paper.
B3_LABEL = "B3: Romanized Hindi\n(ITRANS Bypass)"
B3_PUBLISHED_PCT = [36.40, 6.40, 56.60, 0.60]


def reproduce_all_tables_and_fig(
    results_dir: str = DEFAULT_RESULTS_DIR,
    fig_path: str = DEFAULT_FIG_PATH,
    export_human_csv: bool = False,
    b3_from_paper: bool = False,
) -> None:
    """Reproduce all unified tables, Wilson CIs, 5-way drift, fidelity, and Figure 2."""
    conditions = [
        ("B1: Native Devanagari\n(Direct BPE)", "unified_500_b1_devanagari.json"),
        ("B2: Raw IPA Text\n(No Adapter)", "unified_500_b2_raw_ipa.json"),
        (B3_LABEL, "unified_500_b3_romanized.json"),
        ("A1: Unmasked Quantized\n(No Mask)", "test_500_results_quantized.json"),
        ("Ours: Masked Direct\nLexical Alignment", "test_results_direct_aligned.json"),
        ("B4: Translate-Test\n(OpusMT 76M Baseline)", "unified_500_b4_translate_test.json"),
    ]

    print("\n" + "=" * 108)
    print(f"{'Condition':<34} | {'N':>3} | {'Active [95% CI]':>19} | {'Abst':>6} | {'Drift':>6} | {'Coll':>5} | {'Verif (n=20)':>14}")
    print("=" * 108)

    plot_rows: Dict[str, List[float]] = {}
    for label, fname in conditions:
        path = os.path.join(results_dir, fname)
        if not os.path.exists(path):
            print(f"{label.replace(chr(10), ' '):<34} | [MISSING: {path}]")
            if b3_from_paper and label == B3_LABEL:
                plot_rows["B3: Romanized Hindi\n(paper aggregate, no log)"] = B3_PUBLISHED_PCT
            continue
        data = load_split(path)
        n = len(data)
        cats = [classify_outcome(r.get("generated", "")) for r in data]
        a, ab, dr, co = (cats.count(k) for k in ("active", "abstention", "drift", "collapse"))
        lo, hi = wilson_ci(a, n)
        vc, vf = score_verifiable(data)
        v_str = f"{vc:2d}/{vf} ({vc/vf*100:4.1f}%)" if vf > 0 else "N/A"
        print(
            f"{label.replace(chr(10), ' '):<34} | {n:3d} | {a/n*100:5.2f}% [{lo:4.1f}, {hi:4.1f}] | "
            f"{ab/n*100:5.2f}% | {dr/n*100:5.2f}% | {co/n*100:4.2f}% | {v_str:>14}"
        )
        plot_rows[label] = [a / n * 100.0, ab / n * 100.0, dr / n * 100.0, co / n * 100.0]

    # Prompt Reconstruction Fidelity + Task Breakdown for Ours
    ours_path = os.path.join(results_dir, "test_results_direct_aligned.json")
    if os.path.exists(ours_path):
        ours = load_split(ours_path)
        all_f1 = [token_f1(r.get("snapped_keywords", ""), r.get("prompt_en", ""), False) for r in ours]
        cnt_f1 = [token_f1(r.get("snapped_keywords", ""), r.get("prompt_en", ""), True) for r in ours]
        verb_m = [
            1.0 if (tokenize_clean(r.get("prompt_en", ""))[:1] and
                    tokenize_clean(r.get("prompt_en", ""))[0] in tokenize_clean(r.get("snapped_keywords", ""))[:2])
            else 0.0
            for r in ours
        ]
        print("\n" + "=" * 78)
        print(f"PROMPT RECONSTRUCTION FIDELITY (Ours, N = {len(ours)})")
        print("=" * 78)
        print(f"All-Token F1           : {np.mean(all_f1)*100:.2f}%")
        print(f"Content-Word F1 (no sw): {np.mean(cnt_f1)*100:.2f}%")
        print(f"Leading Action-Verb    : {np.mean(verb_m)*100:.2f}%")

        buckets: Dict[str, List[Tuple[float, float]]] = {}
        for r, f1a, f1c in zip(ours, all_f1, cnt_f1):
            buckets.setdefault(classify_task_bucket(r.get("prompt_en", "")), []).append((f1a, f1c))
        print("-" * 78)
        print(f"{'Task Bucket':<18} | {'N':>4} | {'All-F1':>8} | {'Content-F1':>10}")
        for b_name, vals in sorted(buckets.items()):
            print(f"{b_name:<18} | {len(vals):4d} | {np.mean([v[0] for v in vals])*100:7.1f}% | {np.mean([v[1] for v in vals])*100:9.1f}%")

        if export_human_csv:
            rng = np.random.default_rng(42)
            idxs = rng.choice(len(ours), size=min(50, len(ours)), replace=False)
            csv_path = os.path.join(results_dir, "human_eval_50.csv")
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["idx", "task_type", "prompt_en", "snapped_keywords", "generated", "intent_preserved_0_1_2", "task_correct_0_1_2"])
                for idx in idxs:
                    r = ours[idx]
                    w.writerow([int(idx), classify_task_bucket(r.get("prompt_en", "")), r.get("prompt_en", ""), r.get("snapped_keywords", ""), r.get("generated", ""), "", ""])
            print(f"Exported human evaluation sheet -> {csv_path}")

    print_revised_scoring(results_dir)

    if plot_rows:
        plot_unified_outcomes(plot_rows, out_path=fig_path)


def _rescore_row(name: str, records: List[Dict], hindi_ok: bool) -> str:
    n = len(records)
    cats = Counter(classify_outcome_revised(r.get("generated", ""), hindi_ok) for r in records)
    lo, hi = wilson_ci(cats["active"], n)
    correct, found = score_verifiable(records, hindi_ok)
    shares = " | ".join(f"{cats[c] / n * 100:6.2f}%" for c in ("hindi_response", "abstention", "drift", "collapse"))
    return f"{name:<20} | {n:3d} | {cats['active'] / n * 100:6.2f}% [{lo:4.1f}, {hi:4.1f}] | {shares} | {correct:2d}/{found}"


RESCORE_HEADER = (
    f"{'Condition':<20} | {'N':>3} | {'Active EN [95% CI]':>20} | {'Hindi':>7} | {'Abst':>7} | {'Drift':>7} | {'Coll':>7} | Verif"
)


def print_revised_scoring(results_dir: str = DEFAULT_RESULTS_DIR) -> None:
    """Published B1/B3 logs with Hindi replies counted as hindi_response, not drift."""
    print("\nREVISED SCORING of published logs (not yet in the paper)")
    print(RESCORE_HEADER)
    for name, fname in (("B1 raw", "unified_500_b1_devanagari.json"), ("B3 raw", "unified_500_b3_romanized.json")):
        path = os.path.join(results_dir, fname)
        print(_rescore_row(name, load_split(path), True) if os.path.exists(path) else f"{name:<20} | [MISSING: {path}]")


def summarize_runs(run_dir: str) -> None:
    """One line per new-format run file: revised outcomes, then latency."""
    runs = []
    for path in sorted(glob.glob(os.path.join(run_dir, "*.json"))):
        with open(path, encoding="utf-8") as f:
            payload = json.load(f)
        if isinstance(payload, dict) and {"meta", "records"} <= payload.keys():
            runs.append((payload["meta"], payload["records"]))
    if not runs:
        raise SystemExit(f"no run files in {run_dir}")
    print(RESCORE_HEADER)
    for meta, records in runs:
        print(_rescore_row(meta["condition"], records, meta["hindi_ok"]))
    print(f"\n{'Condition':<20} | {'batch':>5} | {'in tok':>7} | {'new tok':>7} | {'ms/prompt':>9} | {'VRAM GB':>7}")
    for meta, _ in runs:
        print(
            f"{meta['condition']:<20} | {meta['batch_size']:>5} | {meta['mean_input_tokens']:>7} | {meta['mean_new_tokens']:>7} | "
            f"{meta['latency_ms_per_prompt']['total']:>9.1f} | {meta['peak_vram_gb']!s:>7}"
        )
    print("Answer lengths differ here; use the `latency` command to compare speed.")

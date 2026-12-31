"""Command-line interface."""
from __future__ import annotations

import argparse
import json
import os

from .config import (
    DEFAULT_DATA_DIR,
    CODEBOOKS,
    DEFAULT_LLM,
    PAD_TARGETS,
    DEFAULT_MAX_INJECTED,
    DEFAULT_NUM_SLOTS,
    DEFAULT_RESULTS_DIR,
    DEFAULT_TAU,
    QUANT_CHOICES,
)
from .data import curate_natural_hindi, regenerate_ipa
from .crossmodel import audit_tokenizers, run_gate
from .drift import run_drift_report
from .eval import (
    CONDITIONS,
    DEFAULT_BATCH_SIZE,
    DEFAULT_MAX_INPUT_TOKENS,
    DEFAULT_NEW_TOKENS,
    DEFAULT_TEST,
    INSTRUCTIONS,
    evaluate_adapter_checkpoint,
    run_latency,
    run_unified_baselines,
)
from .grading import export_sheets, score_sheets
from .hubness import run_hubness_report
from .decoder import compare_decoders, export_slots
from .noise import run_noise_report
from .paper import write_paper_assets
from .probe import probe_checkpoint
from .report import reproduce_all_tables_and_fig, run_fertility_audit, summarize_runs
from .selftest import run_self_test
from .train import train_adapter
from .verifiable import apply_hindi_review, export_hindi_review, print_check, score_runs

IPA_FIELDS = ("hi_ipa", "hi_ipa_legacy")


def _add_llm(p: argparse.ArgumentParser) -> None:
    p.add_argument("--llm", default=DEFAULT_LLM, help="Hugging Face id or local path of the frozen LLM.")


def _add_run_args(p: argparse.ArgumentParser) -> None:
    _add_llm(p)
    p.add_argument("--quant", choices=QUANT_CHOICES, default="none", help="none = FP16; bf16 for models that overflow in FP16; 8bit/4bit need bitsandbytes.")
    p.add_argument("--dataset", default=DEFAULT_TEST)
    p.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Shared by every stage and condition.")
    p.add_argument("--limit", type=int, default=None, help="Use only the first N prompts.")


def _variant(text: str) -> dict:
    """Adapter wiring: inline JSON, or a probe-checkpoint report whose best match is used."""
    if text.lstrip().startswith("{"):
        return json.loads(text)
    with open(text, encoding="utf-8") as f:
        best = json.load(f)["best"]
    if not best["identified"]:
        raise argparse.ArgumentTypeError(f"{text} did not identify the original variant")
    return best["variant"]


def _add_variant_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument("--variant", type=_variant, default=None, help="Adapter wiring: JSON or a probe-checkpoint report.")


def _add_prompt_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--instruction", choices=tuple(INSTRUCTIONS), default="none", help="System instruction for Qwen.")
    p.add_argument("--max-new-tokens", type=int, default=DEFAULT_NEW_TOKENS)
    p.add_argument("--repetition-penalty", type=float, default=None, help="Default: the model's own, as in Phase 1.")


def _condition_list(value: str) -> list:
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [v for v in names if v not in CONDITIONS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(CONDITIONS)}")
    return names


def _named_run(text: str) -> tuple:
    """NAME=log.json, or NAME=a.json,b.json for several seeds of one condition."""
    name, sep, paths = text.partition("=")
    if not (name and sep and paths):
        raise argparse.ArgumentTypeError("write NAME=path.json")
    return name, paths.split(",")


def _pair(text: str) -> tuple:
    a, sep, b = text.partition(":")
    if not (a and sep and b):
        raise argparse.ArgumentTypeError("write A:B")
    return a, b


def _add_phase1_commands(sub) -> None:
    p_ver = sub.add_parser("verifiable", help="Check, review and score data/verifiable_150.json.")
    ver = p_ver.add_subparsers(dest="action", required=True)
    v = ver.add_parser("check", help="Test every checker and audit overlap with the splits.")
    v.add_argument("--extra", nargs="*", default=["natural_hindi_aya_200.json", "human_edited_dolly_hi_200.json"])
    v = ver.add_parser("export-review", help="Write the CSV in which a Hindi reader checks the prompts.")
    v.add_argument("--out", required=True)
    v = ver.add_parser("apply-review", help="Copy a finished review CSV into the set.")
    v.add_argument("csv")
    v.add_argument("--reader", required=True, help="Initials or a code, stored in the set.")
    v = ver.add_parser("score", help="Accuracy per condition and the planned paired tests.")
    v.add_argument("--run", type=_named_run, action="append", required=True, metavar="NAME=LOG[,LOG]")
    v.add_argument("--compare", type=_pair, action="append", default=[], metavar="A:B")
    v.add_argument("--out", required=True)
    for v in ver.choices.values():
        v.add_argument("--data-dir", default=DEFAULT_DATA_DIR)

    p_grade = sub.add_parser("grading", help="Blind grading sheets for two readers.")
    grade = p_grade.add_subparsers(dest="action", required=True)
    g = grade.add_parser("export", help="Write two shuffled sheets and a separate key.")
    g.add_argument("--run", type=_named_run, action="append", required=True, metavar="NAME=LOG")
    g.add_argument("--dataset", required=True)
    g.add_argument("--n", type=int, required=True, help="Number of prompts to sample.")
    g.add_argument("--sheet-dir", required=True)
    g.add_argument("--key", required=True, help="Must be outside --sheet-dir.")
    g.add_argument("--seed", type=int, default=42)
    g = grade.add_parser("score", help="Agreement and mean grade per run.")
    g.add_argument("sheets", nargs=2)
    g.add_argument("--key", required=True)
    g.add_argument("--out", required=True)

    p_tok = sub.add_parser("tokenizer-audit", help="Chat format, lost spaces and mask coverage per model (no GPU).")
    p_tok.add_argument("llms", nargs="+")
    p_tok.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_tok.add_argument("--out", required=True)

    p_noise = sub.add_parser("noise", help="Hubness of noisy correct embeddings against word frequency (no training).")
    _add_llm(p_noise)
    p_noise.add_argument("--codebook", choices=tuple(CODEBOOKS), default="letters_quote_min2")
    p_noise.add_argument("--n", type=int, default=5000, help="Queries per noise draw.")
    p_noise.add_argument("--draws", type=int, default=5)
    p_noise.add_argument("--adapter-log", nargs="*", default=[], help="Compare with these adapter runs on test_500.")
    p_noise.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_noise.add_argument("--out", default=None, help="Default: results/phase1/noise/<llm>.json")

    p_slots = sub.add_parser("decoder-slots", help="Store a checkpoint's slot winners on val_500 (no LLM is loaded).")
    _add_llm(p_slots)
    p_slots.add_argument("--checkpoint", nargs="+", required=True)
    p_slots.add_argument("--data-dir", default=DEFAULT_DATA_DIR)

    p_cmp = sub.add_parser("decoder-compare", help="Score decoder setups and losses on val_500 and apply the selection rule.")
    p_cmp.add_argument("runs", nargs="+", help="Files written by decoder-slots.")
    p_cmp.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_cmp.add_argument("--out", default=None)

    p_gate = sub.add_parser("gate", help="Do token ids and inputs_embeds give the same greedy replies?")
    _add_llm(p_gate)
    p_gate.add_argument("--quant", choices=QUANT_CHOICES, default="none")
    p_gate.add_argument("--n", type=int, default=16, help="Prompts from val_500, each in English and Hindi.")
    p_gate.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    p_gate.add_argument("--max-new-tokens", type=int, default=32)
    p_gate.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_gate.add_argument("--out", default=None, help="Default: results/phase1/<llm>_<precision>/gate.json")

    p_drift = sub.add_parser("drift", help="Five-way reply language with GlotLID (781 MB download).")
    p_drift.add_argument("logs", nargs="+")
    p_drift.add_argument("--out", required=True)
    p_drift.add_argument("--data-dir", default=DEFAULT_DATA_DIR)


def _run_phase1_command(args: argparse.Namespace) -> None:
    if args.command == "tokenizer-audit":
        audit_tokenizers(args.llms, args.out, args.data_dir)
    elif args.command == "noise":
        run_noise_report(args.llm, args.out, args.codebook, args.n, args.draws, args.adapter_log, args.data_dir)
    elif args.command == "decoder-slots":
        for checkpoint in args.checkpoint:
            export_slots(checkpoint, None, args.llm, args.data_dir)
    elif args.command == "decoder-compare":
        compare_decoders(args.runs, args.out, args.data_dir)
    elif args.command == "gate":
        ok = run_gate(args.llm, args.quant, args.n, args.batch_size, args.max_new_tokens, args.data_dir, args.out)
        if not ok:
            raise SystemExit("GATE FAILED")
    elif args.command == "drift":
        run_drift_report(args.logs, args.out, args.data_dir)
    elif args.command == "grading" and args.action == "export":
        runs = dict(args.run)
        if len(runs) != len(args.run) or any(len(p) != 1 for p in runs.values()):
            raise SystemExit("grading export needs one log per distinct run name")
        export_sheets({k: p[0] for k, p in runs.items()}, args.dataset, args.n, args.sheet_dir, args.key, args.seed)
    elif args.command == "grading":
        score_sheets(*args.sheets, args.key, args.out)
    elif args.action == "check":
        print_check(args.data_dir, args.extra)
    elif args.action == "export-review":
        export_hindi_review(args.out, args.data_dir)
    elif args.action == "apply-review":
        apply_hindi_review(args.csv, args.reader, args.data_dir)
    else:
        score_runs(dict(args.run), args.compare, args.out, args.data_dir)


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified pipeline for Masked Phonetic-to-Lexical Prompt Decoding."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("self-test", help="Run fast offline verification of G2P, CI, drift, and hubness.")

    p_rep = sub.add_parser("reproduce", help="Recompute the first-draft tables from the original logs.")
    p_rep.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p_rep.add_argument("--fig-path", default=None, help="Also draw the first-draft figure here.")
    p_rep.add_argument("--export-human-csv", action="store_true")
    p_rep.add_argument(
        "--b3-from-paper", action="store_true",
        help="If the B3 log is missing, draw its published percentages in Figure 2, labelled as such.",
    )

    sub.add_parser("paper", help="Recompute every logged number in the paper and redraw its two figures.")

    p_sum = sub.add_parser("summarize", help="Tabulate every new-format run in a directory.")
    p_sum.add_argument("run_dir")

    p_hub = sub.add_parser("hubness", help="S_Nk of emitted vs gold tokens over the ASCII-mask vocabulary.")
    _add_llm(p_hub)
    p_hub.add_argument("--results", default=os.path.join(DEFAULT_RESULTS_DIR, "test_results_direct_aligned.json"))
    p_hub.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_hub.add_argument("--ks", type=int, nargs="+", default=[1, 5, 10], choices=range(1, 11), metavar="K")
    p_hub.add_argument("--embeddings", action="store_true", help="Load the LLM's embedding matrix (needed for k > 1).")
    p_hub.add_argument("--codebook", choices=tuple(CODEBOOKS), default=None, help="Default: the mask the log records, else ascii.")
    p_hub.add_argument("--out", default=None)

    p_fert = sub.add_parser("fertility", help="Run Qwen BPE + mBERT token fertility audit.")
    _add_llm(p_fert)
    p_fert.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_fert.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)

    p_ipa = sub.add_parser("regen-ipa", help="Rebuild hi_ipa in all splits with the pinned Epitran.")
    p_ipa.add_argument("--data-dir", default=DEFAULT_DATA_DIR)

    p_nat = sub.add_parser("curate-natural", help="Curate Natural Hindi Aya-200 & Dolly-200 + dedup audit.")
    p_nat.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_nat.add_argument("--n-aya", type=int, default=200)
    p_nat.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train", help="Train CrossAttentivePhoneticAdapter (ce / idf_ce / infonce).")
    _add_llm(p_tr)
    p_tr.add_argument("--ipa-field", choices=IPA_FIELDS, default="hi_ipa")
    p_tr.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_tr.add_argument("--save-path", default="direct_aligned_ipa_adapter.pth")
    p_tr.add_argument("--loss", choices=["ce", "idf_ce", "infonce"], default="ce")
    p_tr.add_argument("--epochs", type=int, default=15)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=4e-4)
    p_tr.add_argument("--tau", type=float, default=DEFAULT_TAU)
    p_tr.add_argument("--num-slots", type=int, default=DEFAULT_NUM_SLOTS)
    p_tr.add_argument("--unfreeze-layers", type=int, default=2)
    _add_variant_arg(p_tr)
    p_tr.add_argument("--pad-target", choices=tuple(PAD_TARGETS), default="pad", help="Token that fills unused slots.")
    p_tr.add_argument("--no-cross-attn", action="store_true")
    p_tr.add_argument("--no-l2", action="store_true")
    p_tr.add_argument("--seed", type=int, default=42)

    p_base = sub.add_parser("baselines", help="Run text baselines (B0, B1, B1-EN, B2, B3, B3-EN, B4) on GPU.")
    _add_run_args(p_base)
    p_base.add_argument("--conditions", type=_condition_list, default=list(CONDITIONS), help="Comma-separated subset.")
    _add_prompt_args(p_base)
    p_base.add_argument("--ipa-field", choices=IPA_FIELDS, default="hi_ipa")
    p_base.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    p_base.add_argument("--results-dir", default=None, help="Default: results/phase1/<llm>_<precision>/")

    p_eval = sub.add_parser("eval-adapter", help="Evaluate a trained adapter checkpoint on GPU.")
    _add_run_args(p_eval)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--ipa-field", choices=IPA_FIELDS, default=None, help="Default: what the checkpoint used.")
    p_eval.add_argument("--out", default=None, help="Default: results/phase1/<llm>_<precision>/adapter_<set>_<checkpoint>.json")
    _add_variant_arg(p_eval)
    _add_prompt_args(p_eval)
    p_eval.add_argument("--codebook", choices=tuple(CODEBOOKS), default="ascii", help="Inference mask.")
    p_eval.add_argument("--no-mask", action="store_true")
    p_eval.add_argument("--allow-empty", action="store_true", help="Let slots stay empty instead of forcing a word.")
    p_eval.add_argument("--keep-digits", action="store_true", help="Never merge repeated digits.")
    p_eval.add_argument("--no-ctc", action="store_true")
    p_eval.add_argument("--max-injected", type=int, default=DEFAULT_MAX_INJECTED)

    p_probe = sub.add_parser("probe-checkpoint", help="Find which adapter variant produced the published log.")
    p_probe.add_argument("--checkpoint", required=True)
    p_probe.add_argument("--published", default=os.path.join(DEFAULT_RESULTS_DIR, "test_results_direct_aligned.json"))
    p_probe.add_argument("--dataset", default=DEFAULT_TEST)
    p_probe.add_argument("--limit", type=int, default=None)
    p_probe.add_argument("--out", default=os.path.join(DEFAULT_RESULTS_DIR, "phase0", "checkpoint_probe.json"))

    p_lat = sub.add_parser("latency", help="Per-stage latency at equal batch size and decode length (GPU).")
    _add_run_args(p_lat)
    p_lat.set_defaults(limit=96)
    p_lat.add_argument("--checkpoint", default=None, help="Also time the adapter.")
    p_lat.add_argument("--codebook", choices=tuple(CODEBOOKS), default="ascii", help="Adapter inference mask.")
    p_lat.add_argument("--conditions", type=_condition_list, default=list(CONDITIONS))
    p_lat.add_argument("--out", default=None)

    _add_phase1_commands(sub)
    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command in ("verifiable", "grading", "drift", "gate", "noise", "tokenizer-audit", "decoder-slots", "decoder-compare"):
        _run_phase1_command(args)
    elif args.command == "self-test":
        run_self_test()
    elif args.command == "reproduce":
        reproduce_all_tables_and_fig(args.results_dir, args.fig_path, args.export_human_csv, args.b3_from_paper)
    elif args.command == "fertility":
        run_fertility_audit(args.data_dir, args.results_dir, args.llm)
    elif args.command == "regen-ipa":
        regenerate_ipa(args.data_dir)
    elif args.command == "curate-natural":
        curate_natural_hindi(args.data_dir, args.n_aya, args.seed)
    elif args.command == "train":
        train_adapter(
            data_dir=args.data_dir,
            save_path=args.save_path,
            loss_type=args.loss,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            tau=args.tau,
            num_slots=args.num_slots,
            unfreeze_layers=args.unfreeze_layers,
            use_cross_attention=not args.no_cross_attn,
            use_l2_norm=not args.no_l2,
            seed=args.seed,
            llm=args.llm,
            ipa_field=args.ipa_field,
            variant=args.variant,
            pad_target=args.pad_target,
        )
    elif args.command == "baselines":
        run_unified_baselines(
            dataset_path=args.dataset,
            results_dir=args.results_dir,
            batch_size=args.batch_size,
            llm=args.llm,
            quant=args.quant,
            conditions=args.conditions,
            ipa_field=args.ipa_field,
            max_input_tokens=args.max_input_tokens,
            limit=args.limit,
            instruction=args.instruction,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
        )
    elif args.command == "eval-adapter":
        evaluate_adapter_checkpoint(
            checkpoint_path=args.checkpoint,
            dataset_path=args.dataset,
            out_path=args.out,
            use_mask=not args.no_mask,
            use_ctc=not args.no_ctc,
            max_injected=args.max_injected,
            batch_size=args.batch_size,
            llm=args.llm,
            quant=args.quant,
            ipa_field=args.ipa_field,
            limit=args.limit,
            variant=args.variant,
            codebook=args.codebook,
            instruction=args.instruction,
            max_new_tokens=args.max_new_tokens,
            repetition_penalty=args.repetition_penalty,
            allow_empty=args.allow_empty,
            keep_digits=args.keep_digits,
        )
    elif args.command == "probe-checkpoint":
        probe_checkpoint(args.checkpoint, args.published, args.dataset, args.out, args.limit)
    elif args.command == "latency":
        run_latency(
            checkpoint_path=args.checkpoint,
            dataset_path=args.dataset,
            batch_size=args.batch_size,
            llm=args.llm,
            quant=args.quant,
            conditions=args.conditions,
            n=args.limit,
            out_path=args.out,
            codebook=args.codebook,
        )
    elif args.command == "summarize":
        summarize_runs(args.run_dir)
    elif args.command == "paper":
        write_paper_assets()
    elif args.command == "hubness":
        run_hubness_report(args.results, args.data_dir, args.llm, args.ks, args.embeddings, args.out, codebook=args.codebook)

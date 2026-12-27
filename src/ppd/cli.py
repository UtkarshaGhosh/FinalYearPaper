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
from .hubness import run_hubness_report
from .paper import write_paper_assets
from .probe import probe_checkpoint
from .report import reproduce_all_tables_and_fig, run_fertility_audit, summarize_runs
from .selftest import run_self_test
from .train import train_adapter

IPA_FIELDS = ("hi_ipa", "hi_ipa_legacy")


def _add_llm(p: argparse.ArgumentParser) -> None:
    p.add_argument("--llm", default=DEFAULT_LLM, help="Hugging Face id or local path of the frozen LLM.")


def _add_run_args(p: argparse.ArgumentParser) -> None:
    _add_llm(p)
    p.add_argument("--quant", choices=QUANT_CHOICES, default="none", help="none = FP16; others need bitsandbytes.")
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


def _condition_list(value: str) -> list:
    names = [v.strip() for v in value.split(",") if v.strip()]
    unknown = [v for v in names if v not in CONDITIONS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"choose from {', '.join(CONDITIONS)}")
    return names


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

    p_base = sub.add_parser("baselines", help="Run text baselines (B1, B1-EN, B2, B3, B3-EN, B4) on GPU.")
    _add_run_args(p_base)
    p_base.add_argument("--conditions", type=_condition_list, default=list(CONDITIONS), help="Comma-separated subset.")
    _add_prompt_args(p_base)
    p_base.add_argument("--ipa-field", choices=IPA_FIELDS, default="hi_ipa")
    p_base.add_argument("--max-input-tokens", type=int, default=DEFAULT_MAX_INPUT_TOKENS)
    p_base.add_argument("--results-dir", default=None, help="Default: results/phase0/<llm>_<precision>/")

    p_eval = sub.add_parser("eval-adapter", help="Evaluate a trained adapter checkpoint on GPU.")
    _add_run_args(p_eval)
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--ipa-field", choices=IPA_FIELDS, default=None, help="Default: what the checkpoint used.")
    p_eval.add_argument("--out", default=None, help="Default: results/phase0/<llm>_<precision>/adapter_direct_aligned.json")
    _add_variant_arg(p_eval)
    _add_prompt_args(p_eval)
    p_eval.add_argument("--codebook", choices=tuple(CODEBOOKS), default="ascii", help="Inference mask.")
    p_eval.add_argument("--no-mask", action="store_true")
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

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command == "self-test":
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

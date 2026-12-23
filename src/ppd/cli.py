"""Command-line interface."""
from __future__ import annotations

import argparse
import os

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_FIG_PATH,
    DEFAULT_MAX_INJECTED,
    DEFAULT_NUM_SLOTS,
    DEFAULT_RESULTS_DIR,
    DEFAULT_TAU,
)
from .data import curate_natural_hindi, regenerate_ipa
from .eval import evaluate_adapter_checkpoint, run_unified_baselines
from .report import reproduce_all_tables_and_fig, run_fertility_audit
from .selftest import run_self_test
from .train import train_adapter

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Unified pipeline for Masked Phonetic-to-Lexical Prompt Decoding."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("self-test", help="Run fast offline verification of G2P, CI, drift, and hubness.")

    p_rep = sub.add_parser("reproduce", help="Reproduce N=500 tables, Wilson CIs, fidelity, and Figure 2.")
    p_rep.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p_rep.add_argument("--fig-path", default=DEFAULT_FIG_PATH)
    p_rep.add_argument("--export-human-csv", action="store_true")

    p_fert = sub.add_parser("fertility", help="Run Qwen BPE + mBERT token fertility audit.")
    p_fert.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_fert.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)

    p_ipa = sub.add_parser("regen-ipa", help="Rebuild hi_ipa in all splits with the pinned Epitran.")
    p_ipa.add_argument("--data-dir", default=DEFAULT_DATA_DIR)

    p_nat = sub.add_parser("curate-natural", help="Curate Natural Hindi Aya-200 & Dolly-200 + dedup audit.")
    p_nat.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_nat.add_argument("--n-aya", type=int, default=200)
    p_nat.add_argument("--seed", type=int, default=42)

    p_tr = sub.add_parser("train", help="Train CrossAttentivePhoneticAdapter (ce / idf_ce / infonce).")
    p_tr.add_argument("--data-dir", default=DEFAULT_DATA_DIR)
    p_tr.add_argument("--save-path", default="direct_aligned_ipa_adapter.pth")
    p_tr.add_argument("--loss", choices=["ce", "idf_ce", "infonce"], default="ce")
    p_tr.add_argument("--epochs", type=int, default=15)
    p_tr.add_argument("--batch-size", type=int, default=16)
    p_tr.add_argument("--lr", type=float, default=4e-4)
    p_tr.add_argument("--tau", type=float, default=DEFAULT_TAU)
    p_tr.add_argument("--num-slots", type=int, default=DEFAULT_NUM_SLOTS)
    p_tr.add_argument("--unfreeze-layers", type=int, default=2)
    p_tr.add_argument("--no-cross-attn", action="store_true")
    p_tr.add_argument("--no-l2", action="store_true")
    p_tr.add_argument("--seed", type=int, default=42)

    p_base = sub.add_parser("baselines", help="Run unified B1-B4 baselines on GPU.")
    p_base.add_argument("--dataset", default=os.path.join(DEFAULT_DATA_DIR, "test_500.json"))
    p_base.add_argument("--results-dir", default=DEFAULT_RESULTS_DIR)
    p_base.add_argument("--batch-size", type=int, default=8)

    p_eval = sub.add_parser("eval-adapter", help="Evaluate trained adapter checkpoint on GPU.")
    p_eval.add_argument("--checkpoint", required=True)
    p_eval.add_argument("--dataset", default=os.path.join(DEFAULT_DATA_DIR, "test_500.json"))
    p_eval.add_argument("--out", default=os.path.join(DEFAULT_RESULTS_DIR, "test_results_direct_aligned.json"))
    p_eval.add_argument("--no-mask", action="store_true")
    p_eval.add_argument("--no-ctc", action="store_true")
    p_eval.add_argument("--max-injected", type=int, default=DEFAULT_MAX_INJECTED)

    return parser


def main() -> None:
    args = build_arg_parser().parse_args()
    if args.command == "self-test":
        run_self_test()
    elif args.command == "reproduce":
        reproduce_all_tables_and_fig(args.results_dir, args.fig_path, args.export_human_csv)
    elif args.command == "fertility":
        run_fertility_audit(args.data_dir, args.results_dir)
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
        )
    elif args.command == "baselines":
        run_unified_baselines(args.dataset, args.results_dir, args.batch_size)
    elif args.command == "eval-adapter":
        evaluate_adapter_checkpoint(
            checkpoint_path=args.checkpoint,
            dataset_path=args.dataset,
            out_path=args.out,
            use_mask=not args.no_mask,
            use_ctc=not args.no_ctc,
            max_injected=args.max_injected,
        )

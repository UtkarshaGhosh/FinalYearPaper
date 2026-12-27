"""The two figures of paper/main.tex."""
from __future__ import annotations

from typing import Any, Dict

INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"
CLASSES = (  # key, legend, fill, label ink
    ("active", "Active English", "#257de0", "#ffffff"),
    ("hindi_response", "Hindi reply", "#f47230", "#ffffff"),
    ("abstention", "Abstention", "#00b894", "#ffffff"),
    ("drift", "Other drift", "#f2a600", "#0b0b0b"),
    ("collapse", "Collapse", "#ee7fac", "#ffffff"),
)
ROWS = (
    ("B1", "B1 Devanagari"), ("B1-EN", "B1-EN (+ \"Answer in English.\")"), ("B2", "B2 Raw IPA"),
    ("B3", "B3 Romanized"), ("B3-EN", "B3-EN (+ \"Answer in English.\")"), ("B4", "B4 Translate-Test"),
    ("adapter-mean", "Adapter (mean of 3 seeds)"),
)


def _style():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "text.color": INK})
    return plt


def plot_outcomes(outcomes: Dict[str, Dict[str, Any]], out_path: str) -> None:
    plt = _style()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 2.9), sharey=True)
    for ax, prompt, title in zip(axes, ("none", "keywords"), ("Default prompt", "With the task instruction")):
        for y, (key, _) in enumerate(ROWS):
            row = outcomes[prompt].get(key)
            if row is None:
                ax.text(1, y, "not run", va="center", color=MUTED, fontsize=7)
                continue
            left = 0.0
            for name, _, color, ink in CLASSES:
                share = row[name]
                ax.barh(y, share, left=left, height=0.62, color=color, edgecolor="white", linewidth=1.2, zorder=3)
                if share >= 9:
                    ax.text(left + share / 2, y, f"{share:.1f}", va="center", ha="center", color=ink, fontsize=7, zorder=4)
                left += share
        ax.set_title(title, fontsize=8.5, loc="left", color=INK)
        ax.set_xlim(0, 100)
        ax.set_xlabel("Share of the 500 test prompts (%)", color=MUTED)
        ax.tick_params(length=0, colors=MUTED)
        ax.grid(axis="x", color=GRID, linewidth=0.6, zorder=0)
        for side in ax.spines.values():
            side.set_visible(False)
    axes[0].set_yticks(range(len(ROWS)), [label for _, label in ROWS], color=INK)
    axes[0].invert_yaxis()
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c, _ in CLASSES]
    fig.legend(handles, [c[1] for c in CLASSES], loc="upper center", ncol=5, frameon=False, handlelength=1, handleheight=1)
    fig.tight_layout(rect=(0, 0, 1, 0.93), w_pad=2)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_architecture(out_path: str) -> None:
    plt = _style()
    from matplotlib.patches import FancyBboxPatch

    frozen, trained, rule = ("#efefef", "#9c9c9c"), ("#cce3fd", "#257de0"), ("#ffffff", "#666666")
    fig, ax = plt.subplots(figsize=(7.6, 3.35))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 44)
    ax.axis("off")

    def box(x, y, w, h, title, body, kind):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=kind[0], ec=kind[1], lw=1))
        ax.text(x + w / 2, y + h - 1.4, title, ha="center", va="top", fontsize=7, fontweight="bold")
        ax.text(x + w / 2, y + h - 4.3, body, ha="center", va="top", fontsize=6.1, linespacing=1.35)

    def arrow(x0, y0, x1, y1, style="-"):
        ax.annotate("", (x1, y1), (x0, y0), arrowprops=dict(arrowstyle="-|>", color=INK, lw=0.9, ls=style, shrinkA=0, shrinkB=0))

    top, height, mid = 26, 13, 32.5
    box(0, top, 14, height, "G2P", "Devanagari prompt\nEpitran hin-Deva,\nword by word\n-> IPA string", rule)
    box(17, top, 17, height, "mBERT encoder", "96 IPA subwords\nlayers 1-10 frozen,\nlayers 11-12 trained\n96 x 768", trained)
    box(37, top, 17, height, "36 slot queries", "learned queries\n+ encoder states\ninterpolated 96 -> 36\n36 x 768", trained)
    box(57, top, 18, height, "Decoder layer", "slot self-attention,\ncross-attention to IPA\n8 heads, FFN 2048,\nReLU, post-norm", trained)
    box(78, top, 22, height, "Projector", "Linear 768 -> 1024, GELU,\nLayerNorm,\nLinear 1024 -> 2560,\nL2 normalization", trained)
    for x0, x1 in ((14, 17), (34, 37), (54, 57), (75, 78)):
        arrow(x0, mid, x1, mid)

    box(0, 3, 22, 13, "Training", "cosine logits (tau = 20)\nover all 151,936 embeddings,\ncross-entropy, padding\nweight 0.05", rule)
    box(28, 3, 16, 13, "Snapping", "token mask, then\nnearest embedding\nby cosine", rule)
    box(47, 3, 16, 13, "Deduplication", "merge equal\nneighbours,\nkeep at most 24", rule)
    box(66, 3, 15, 13, "Chat template", "embeddings of the\nchosen tokens in\nQwen's ChatML", rule)
    box(84, 3, 16, 13, "Qwen1.5-4B-Chat", "32 layers,\nall weights frozen\n-> reply", frozen)
    for x0, x1 in ((44, 47), (63, 66), (81, 84)):
        arrow(x0, 9.5, x1, 9.5)
    ax.plot([89, 89], [top, 21], color=INK, lw=0.9)
    ax.plot([89, 36], [21, 21], color=INK, lw=0.9)
    ax.plot([36, 11], [21, 21], color=INK, lw=0.9, ls="--")
    arrow(36, 21, 36, 16)
    arrow(11, 21, 11, 16, "--")
    ax.text(37, 18.3, "inference", fontsize=6.5, color=MUTED, va="center")
    ax.text(12, 18.3, "training only", fontsize=6.5, color=MUTED, va="center")
    for x, (kind, label) in zip((0, 20, 34), ((trained, "contains trained weights"), (frozen, "fully frozen"), (rule, "no weights"))):
        ax.add_patch(FancyBboxPatch((x, 41.5), 2, 1.6, boxstyle="square,pad=0", fc=kind[0], ec=kind[1], lw=1))
        ax.text(x + 2.8, 42.3, label, fontsize=6.3, va="center", color=MUTED)
    fig.subplots_adjust(0.01, 0.01, 0.99, 0.99)
    fig.savefig(out_path, dpi=300, facecolor="white")
    plt.close(fig)
    print(f"Saved {out_path}")

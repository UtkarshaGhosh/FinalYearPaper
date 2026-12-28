"""Split loading, overlap audit and natural-Hindi curation."""
from __future__ import annotations

import csv
import hashlib
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .config import DEFAULT_DATA_DIR, devanagari_ratio, normalize_ws
from .g2p import EPITRAN_CODE, EPITRAN_VERSION, devanagari_to_ipa

SPLIT_FILES = ("train_4k.json", "val_500.json", "test_500.json")
MANIFEST_FILE = "g2p_manifest.json"
# Dataset revisions behind the committed natural-Hindi files.
AYA_DATASET_REVISION = "f9ea04583f02a8f86404ff6c58bf75fe637df8a2"
AYA_SUITE_REVISION = "e69f652e99144bf9e5019caa6c940fa1e9a24ba3"

def load_split(path: str) -> List[Dict[str, Any]]:
    """Load JSON split supporting standard list-of-dicts schema (`item['prompts']`)."""
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    if isinstance(data, dict):
        for val in data.values():
            if isinstance(val, list):
                return val
    return data


def get_prompt_fields(item: Dict[str, Any], ipa_field: str = "hi_ipa") -> Tuple[str, str, str]:
    """
    Extract (en, hi_native, ipa) across dataset schemas.

    `ipa_field="hi_ipa_legacy"` selects the strings behind the published numbers
    and pre-Phase-0 checkpoints; it never falls back to a different G2P.
    """
    p = item.get("prompts", item)
    en = p.get("en", p.get("prompt_en", ""))
    hi_native = p.get("hi_native", p.get("hi", ""))
    ipa = p.get(ipa_field, "")
    if not ipa and hi_native:
        if ipa_field != "hi_ipa":
            raise KeyError(f"item {item.get('id')} has no {ipa_field}")
        ipa = devanagari_to_ipa(hi_native)
    return en, hi_native, ipa


def _sha256(path: str) -> str:
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def regenerate_ipa(data_dir: str = DEFAULT_DATA_DIR) -> None:
    """
    Rebuild `hi_ipa` in every split with the pinned G2P. The first run moves the
    shipped strings to `hi_ipa_legacy`; later runs never touch that field.
    """
    splits: Dict[str, Any] = {}
    for fname in SPLIT_FILES:
        path = os.path.join(data_dir, fname)
        rows = load_split(path)
        for row in rows:
            p = row["prompts"]
            p.setdefault("hi_ipa_legacy", p["hi_ipa"])
            p["hi_ipa"] = devanagari_to_ipa(p["hi_native"])
        with open(path, "w", encoding="utf-8") as f:
            json.dump(rows, f, ensure_ascii=False, indent=2)
        changed = sum(r["prompts"]["hi_ipa"] != r["prompts"]["hi_ipa_legacy"] for r in rows)
        splits[fname] = {"rows": len(rows), "rows_differing_from_legacy": changed, "sha256": _sha256(path)}
        print(f"{fname}: {len(rows)} rows, {changed} differ from hi_ipa_legacy")
    manifest = {
        "hi_ipa": {
            "tool": "epitran",
            "version": EPITRAN_VERSION,
            "code": EPITRAN_CODE,
            "preprocessing": "NFC",
            "unit": "each Devanagari word separately",
            "postprocessing": "danda and double danda -> '.'",
        },
        "hi_ipa_legacy": (
            "Strings shipped before Phase 0 and used for all published numbers. Epitran hin-Deva "
            "applied to each whitespace-separated word after stripping its punctuation. Release 1.36.0 "
            "used that way reproduces 4,898 of 5,000 rows; the inspected mismatches involve the vowel "
            "U+0911, which the original release left untranscribed."
        ),
        "splits": splits,
    }
    with open(os.path.join(data_dir, MANIFEST_FILE), "w", encoding="utf-8") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")


def verify_g2p_manifest(data_dir: str = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """Raise if any split is not the file the pinned G2P produced."""
    with open(os.path.join(data_dir, MANIFEST_FILE), encoding="utf-8") as f:
        manifest = json.load(f)
    if manifest["hi_ipa"]["version"] != EPITRAN_VERSION:
        raise ValueError("G2P manifest version differs from the pinned version; run regen-ipa")
    for fname, info in manifest["splits"].items():
        if _sha256(os.path.join(data_dir, fname)) != info["sha256"]:
            raise ValueError(f"{fname} does not match the G2P manifest; run regen-ipa")
    return manifest


def audit_split_overlaps(data_dir: str = DEFAULT_DATA_DIR, extra_files: Sequence[str] = ()) -> None:
    """Audit internal duplicates and cross-split overlaps (Reviewer Point A #6)."""
    print("\n" + "=" * 76)
    print("DEDUPLICATION & CROSS-SPLIT OVERLAP AUDIT")
    print("=" * 76)
    splits: Dict[str, Tuple[int, set, set]] = {}
    for fname in [*SPLIT_FILES, *extra_files]:
        path = fname if os.path.exists(fname) else os.path.join(data_dir, fname)
        if not os.path.exists(path):
            continue
        rows = load_split(path)
        en_set, hi_set = set(), set()
        for r in rows:
            en, hi, _ = get_prompt_fields(r)
            if en:
                en_set.add(normalize_ws(en))
            if hi:
                hi_set.add(normalize_ws(hi))
        tag = os.path.basename(path)
        splits[tag] = (len(rows), en_set, hi_set)
        print(f"{tag:<32} | Rows: {len(rows):4d} | Unique EN: {len(en_set):4d} | Unique HI: {len(hi_set):4d}")

    names = list(splits.keys())
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            n1, n2 = names[i], names[j]
            en_ov = len(splits[n1][1] & splits[n2][1])
            hi_ov = len(splits[n1][2] & splits[n2][2])
            print(f"Overlap {n1} vs {n2}: EN={en_ov}, HI={hi_ov}")


def curate_natural_hindi(data_dir: str = DEFAULT_DATA_DIR, n_aya: int = 200, seed: int = 42) -> None:
    """
    Essential 1: Curate real human-written Hindi (CohereLabs/aya_dataset) and
    human-post-edited parallel Hindi-English (CohereLabs/aya_evaluation_suite).
    """
    from datasets import get_dataset_config_names, load_dataset

    os.makedirs(data_dir, exist_ok=True)

    # Track 1: Pure Native Human-Written Hindi (CohereLabs/aya_dataset)
    print("Streaming CohereLabs/aya_dataset (hin, original-annotations)...")
    aya_stream = load_dataset("CohereLabs/aya_dataset", split="train", streaming=True, revision=AYA_DATASET_REVISION)
    candidates, seen = [], set()
    for row in aya_stream:
        if row.get("language_code") != "hin":
            continue
        ann_type = str(row.get("annotation_type", "")).lower()
        if ann_type and "original" not in ann_type:
            continue
        inp = (row.get("inputs") or "").strip()
        words = inp.split()
        if not (5 <= len(words) <= 45) or devanagari_ratio(inp) < 0.70:
            continue
        norm = normalize_ws(inp)
        if norm in seen:
            continue
        seen.add(norm)
        candidates.append({
            "id": f"aya_hi_{len(candidates):04d}",
            "source": "CohereLabs/aya_dataset (hin, original-annotations)",
            "prompts": {
                "en": "",
                "hi_native": inp,
                "hi_ipa": devanagari_to_ipa(inp),
            },
            "reference_response_hi": (row.get("targets") or "").strip(),
            "word_count": len(words),
        })
        if len(candidates) >= max(600, n_aya * 3):
            break

    rng = np.random.default_rng(seed)
    if len(candidates) > n_aya:
        idxs = sorted(rng.choice(len(candidates), size=n_aya, replace=False).tolist())
        aya_selected = [candidates[i] for i in idxs]
    else:
        aya_selected = candidates

    aya_out = os.path.join(data_dir, f"natural_hindi_aya_{len(aya_selected)}.json")
    with open(aya_out, "w", encoding="utf-8") as f:
        json.dump(aya_selected, f, ensure_ascii=False, indent=2)
    print(f"Saved {aya_out} (N = {len(aya_selected)})")

    # Export expert-review CSV
    csv_out = os.path.join(data_dir, "natural_hindi_for_expert_review.csv")
    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "hi_native", "hi_ipa", "word_count", "naturalness_1_to_5", "domain_tag", "expert_notes"])
        for x in aya_selected:
            w.writerow([x["id"], x["prompts"]["hi_native"], x["prompts"]["hi_ipa"], x["word_count"], "", "", ""])
    print(f"Saved {csv_out}")

    # Track 2: Human-Edited Parallel Hindi-English (CohereLabs/aya_evaluation_suite)
    configs = get_dataset_config_names("CohereLabs/aya_evaluation_suite", revision=AYA_SUITE_REVISION)
    print("Detected aya_evaluation_suite configs:", configs)
    dolly_hi: List[Dict[str, Any]] = []
    try:
        cfg_edit = [c for c in configs if "human_edited" in c or "human-edited" in c][0]
        cfg_mt = [c for c in configs if "machine_translated" in c or "machine-translated" in c][0]
        ds_edit = load_dataset("CohereLabs/aya_evaluation_suite", cfg_edit, split="test", revision=AYA_SUITE_REVISION)
        ds_mt = load_dataset("CohereLabs/aya_evaluation_suite", cfg_mt, split="test", revision=AYA_SUITE_REVISION)

        en_by_sid = {
            r["source_id"]: (r.get("inputs") or "").strip()
            for r in ds_mt if r.get("language") == "eng"
        }
        for r in ds_edit:
            if r.get("language") == "hin":
                sid = r.get("source_id")
                hi_txt = (r.get("inputs") or "").strip()
                en_txt = en_by_sid.get(sid, "")
                if hi_txt and en_txt:
                    dolly_hi.append({
                        "id": f"aya_dolly_hi_{r.get('id', len(dolly_hi))}",
                        "source_id": sid,
                        "source": f"CohereLabs/aya_evaluation_suite ({cfg_edit}, hin)",
                        "prompts": {
                            "en": en_txt,
                            "hi_native": hi_txt,
                            "hi_ipa": devanagari_to_ipa(hi_txt),
                        },
                    })
    except Exception as exc:
        print(f"[Warning] Could not assemble dolly_human_edited: {exc}")

    dolly_out = os.path.join(data_dir, f"human_edited_dolly_hi_{len(dolly_hi)}.json")
    with open(dolly_out, "w", encoding="utf-8") as f:
        json.dump(dolly_hi, f, ensure_ascii=False, indent=2)
    print(f"Saved {dolly_out} (N = {len(dolly_hi)})")

    audit_split_overlaps(data_dir, extra_files=[aya_out, dolly_out])

"""
Blind grading sheets for two readers.

`export_sheets` mixes the replies of several runs to the same prompts, hides which
run each came from, and writes one CSV per reader in a different order. The key is
a separate file that readers must not open. `score_sheets` joins them again.
Identical replies to the same prompt are shown once and counted for every run.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from .data import get_prompt_fields, load_split
from .stats import agreement, paired_bootstrap

COLUMNS = ["grade_id", "prompt_hindi", "reply", "score_0_1_2", "notes"]
READERS = ("reader_1.csv", "reader_2.csv")


def _cell(text: str) -> str:
    """Spreadsheets run cells starting with these characters as formulas; a space stops that."""
    text = (text or "").strip() or "[empty reply]"
    return " " + text if text[0] in "=+-@" else text


def _digest(prompt: str, reply: str) -> str:
    """Ignores whitespace, which spreadsheet programs may change when saving."""
    joined = "|".join("".join(t.split()) for t in (prompt, reply))
    return hashlib.sha256(joined.encode("utf-8")).hexdigest()[:16]


def _replies(path: str, items: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    """Replies by prompt id. Phase 0 logs have no ids, so they are matched by position and checked."""
    records = load_split(path)
    if all(r.get("id") is not None for r in records):
        return {r["id"]: r["generated"] for r in records}
    if len(records) != len(items):
        raise ValueError(f"{path}: {len(records)} replies for {len(items)} prompts")
    for x, r in zip(items, records):
        if r["prompt_en"] != get_prompt_fields(x)[0]:
            raise ValueError(f"{path}: replies are not in dataset order ({x['id']})")
    return {x["id"]: r["generated"] for x, r in zip(items, records)}


def export_sheets(runs: Dict[str, str], dataset: str, n: int, sheet_dir: str, key_path: str, seed: int = 42) -> int:
    """Write both reader sheets and the key; return the number of rows per reader."""
    if os.path.dirname(os.path.abspath(key_path)) == os.path.abspath(sheet_dir):
        raise ValueError("keep the key outside the folder that readers receive")
    targets = [os.path.join(sheet_dir, r) for r in READERS]
    for path in (*targets, key_path):
        if os.path.exists(path):
            raise FileExistsError(f"{path} exists and may hold grades; move it first")
    items = load_split(dataset)
    replies = {name: _replies(path, items) for name, path in runs.items()}
    rng = np.random.default_rng(seed)
    chosen = [items[i] for i in sorted(rng.choice(len(items), size=min(n, len(items)), replace=False).tolist())]

    cells: Dict[Tuple[str, str], Dict[str, Any]] = {}
    for x in chosen:
        for name in runs:
            if x["id"] not in replies[name]:
                raise ValueError(f"{runs[name]} has no reply to {x['id']}")
            text = replies[name][x["id"]].strip()
            row = cells.setdefault((x["id"], text), {
                "prompt_id": x["id"], "prompt": _cell(get_prompt_fields(x)[1]), "reply": _cell(text), "runs": [],
            })
            row["runs"].append(name)
    rows = list(cells.values())
    for k, i in enumerate(rng.permutation(len(rows)), 1):
        rows[i]["grade_id"] = f"G{k:04d}"

    os.makedirs(sheet_dir, exist_ok=True)
    os.makedirs(os.path.dirname(key_path) or ".", exist_ok=True)
    for path in targets:
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(COLUMNS)
            for i in rng.permutation(len(rows)):
                w.writerow([rows[i]["grade_id"], rows[i]["prompt"], rows[i]["reply"], "", ""])
    key = {
        "dataset": dataset, "seed": seed, "runs": runs, "prompts": len(chosen),
        "items": {
            r["grade_id"]: {"prompt_id": r["prompt_id"], "runs": r["runs"], "sha": _digest(r["prompt"], r["reply"])}
            for r in sorted(rows, key=lambda r: r["grade_id"])
        },
    }
    with open(key_path, "w", encoding="utf-8") as f:
        json.dump(key, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(f"{len(rows)} rows per reader ({len(chosen)} prompts, {len(runs)} runs) -> {sheet_dir}; key -> {key_path}")
    return len(rows)


def _read_grades(path: str, key: Dict[str, Any]) -> Dict[str, int]:
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if sorted(r["grade_id"] for r in rows) != sorted(key["items"]):
        raise ValueError(f"{path}: rows are missing, repeated or not from this key")
    grades, bad = {}, []
    for r in rows:
        if _digest(r["prompt_hindi"], r["reply"]) != key["items"][r["grade_id"]]["sha"]:
            raise ValueError(f"{path}: the text of {r['grade_id']} was changed")
        grade = r["score_0_1_2"].strip()
        if grade in ("0", "1", "2"):
            grades[r["grade_id"]] = int(grade)
        else:
            bad.append(r["grade_id"])
    if bad:
        raise ValueError(f"{path}: {len(bad)} rows have no 0, 1 or 2, e.g. {', '.join(bad[:5])}")
    return grades


def score_sheets(sheet_1: str, sheet_2: str, key_path: str, out_path: str) -> Dict[str, Any]:
    """Agreement first, then the mean of both readers per run. Original grades are never edited."""
    if os.path.exists(out_path):
        raise FileExistsError(out_path)
    with open(key_path, encoding="utf-8") as f:
        key = json.load(f)
    a, b = _read_grades(sheet_1, key), _read_grades(sheet_2, key)
    ids = sorted(key["items"])
    runs: Dict[str, Dict[str, float]] = {name: {} for name in key["runs"]}
    for g in ids:
        for name in key["items"][g]["runs"]:
            runs[name][key["items"][g]["prompt_id"]] = (a[g] + b[g]) / 2
    prompts: List[str] = sorted({key["items"][g]["prompt_id"] for g in ids})
    summary = {}
    for name, by_prompt in runs.items():
        values = [by_prompt[p] for p in prompts]
        ci = paired_bootstrap(values, [0.0] * len(values))
        summary[name] = {
            "mean_grade": round(ci["diff"], 3), "ci95": [round(ci["lo95"], 3), round(ci["hi95"], 3)],
            "both_gave_2_pct": round(100 * float(np.mean([v == 2 for v in values])), 1),
        }
    report = {
        "agreement": agreement([a[g] for g in ids], [b[g] for g in ids], [key["items"][g]["prompt_id"] for g in ids]),
        "runs": summary, "prompt_ids": prompts,
        "per_prompt": {name: [by_prompt[p] for p in prompts] for name, by_prompt in runs.items()},
        "two_point_disagreements": [g for g in ids if abs(a[g] - b[g]) == 2],
    }
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps({k: report[k] for k in ("agreement", "runs")}, indent=1))
    return report

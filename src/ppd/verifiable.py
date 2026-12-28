"""
The 150-prompt verifiable set: declarative checkers, audits, Hindi review, scoring.

Each item in `data/verifiable_150.json` carries its own `check`, so scoring needs
no per-prompt code. Checkers read free text in English or Hindi:

  number    the first or the last number that the prompt does not contain must
            equal `value` (models state the result first or conclude with it)
  any       one of `accept` appears and none of `reject`
  all       every group in `groups` has an alias in the reply, none of `reject`
  at_least  `n` different groups of `groups` appear, none of `reject`
  sequence  `groups` are mentioned consecutively in this order
  choice    in the first statement naming an option, only `answer` is named

A correct answer counts whatever its language.
Romanized Hindi answers are matched only where the word is the same in English.
"""
from __future__ import annotations

import csv
import json
import os
import re
import unicodedata
from collections import Counter
from functools import lru_cache
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .config import DEFAULT_DATA_DIR, normalize_ws
from .data import SPLIT_FILES, get_prompt_fields, load_split
from .g2p import devanagari_to_ipa
from .metrics import DEVANAGARI_DIGITS

VERIFIABLE_FILE = "verifiable_150.json"
CATEGORIES = ("arithmetic", "conversion", "list", "fact", "classification")
NEEDS_CHECK = "needs human check"
CHECKED = "checked"
NEAR_DUPLICATE = 0.8  # word-set Jaccard

_WORD = "0-9a-z\u0900-\u0963\u0966-\u097f"
_NUMBER = re.compile(r"(?<![\d.])\d+(?:\.\d+)?")
_UNITS_EN = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen "
             "fifteen sixteen seventeen eighteen nineteen").split()
_TENS_EN = "twenty thirty forty fifty sixty seventy eighty ninety".split()
_NUMBERS_HI = {
    0: ["शून्य"], 1: ["एक"], 2: ["दो"], 3: ["तीन"], 4: ["चार"], 5: ["पाँच"], 6: ["छह", "छः", "छ"], 7: ["सात"],
    8: ["आठ"], 9: ["नौ"], 10: ["दस"], 11: ["ग्यारह"], 12: ["बारह"], 13: ["तेरह"], 14: ["चौदह"], 15: ["पंद्रह", "पन्द्रह"],
    16: ["सोलह"], 17: ["सत्रह"], 18: ["अठारह"], 19: ["उन्नीस"], 20: ["बीस"], 30: ["तीस"], 40: ["चालीस"], 50: ["पचास"],
    60: ["साठ"], 70: ["सत्तर"], 80: ["अस्सी"], 90: ["नब्बे"],
}


def normalize_reply(text: str) -> str:
    """Fold case, digits, nukta and nasal marks so spelling variants compare equal."""
    s = unicodedata.normalize("NFKC", text or "").translate(DEVANAGARI_DIGITS).lower()
    s = s.replace("\u093c", "").replace("\u0901", "\u0902").replace("\u2019", "'")
    s = re.sub("[\u200c\u200d*_`]", "", s)
    return re.sub(r"(?<=\d),(?=\d{2,3}(?!\d))", "", s)


def _drop_list_markers(s: str) -> str:
    return re.sub(r"(?m)^\s*(?:\d+[.)]|[-\u2022])\s+", "", s)


@lru_cache(maxsize=None)
def _alias_pattern(aliases: Tuple[str, ...]) -> re.Pattern:
    """Whole-word match, longest alias first; English words may take a plural ending."""
    parts = []
    for a in sorted({normalize_reply(a) for a in aliases}, key=len, reverse=True):
        body = re.escape(a).replace(r"\ ", r"[\s\-]+")
        parts.append(body + ("(?:e?s)?" if re.fullmatch("[a-z ]+", a) else ""))
    return re.compile(rf"(?<![{_WORD}])(?:{'|'.join(parts)})(?![{_WORD}])")


def _has(s: str, aliases: Sequence[str]) -> bool:
    return bool(aliases) and bool(_alias_pattern(tuple(aliases)).search(s))


def _mentions(s: str, groups: Sequence[Sequence[str]]) -> List[Tuple[int, int, int]]:
    """(start, end, group) of every alias, keeping the longest where two overlap."""
    found = sorted(
        ((m.start(), m.end(), g) for g, al in enumerate(groups) for m in _alias_pattern(tuple(al)).finditer(s)),
        key=lambda t: (t[0], -t[1]),
    )
    kept: List[Tuple[int, int, int]] = []
    for f in found:
        if not kept or f[0] >= kept[-1][1]:
            kept.append(f)
    return kept


def _number_words(value: float) -> List[str]:
    if value != int(value) or not 0 <= value < 1000:
        return []
    n = int(value)
    if n >= 100:
        rest = _number_words(n % 100)[:1] if n % 100 else [""]
        return [f"{_UNITS_EN[n // 100]} hundred{sep}{rest[0]}".strip() for sep in (" ", " and ")[: 1 + bool(n % 100)]]
    if n < 20:
        en = _UNITS_EN[n]
    else:
        en = _TENS_EN[n // 10 - 2] + (f" {_UNITS_EN[n % 10]}" if n % 10 else "")
    return [en, *_NUMBERS_HI.get(n, [])]


def _numbers(s: str) -> List[float]:
    return [float(x) for x in _NUMBER.findall(s)]


def _check_number(check: Dict[str, Any], reply: str, prompt: str) -> bool:
    value = float(check["value"])
    given = set(_numbers(normalize_reply(prompt)))
    new = [x for x in _numbers(_drop_list_markers(reply)) if x not in given]
    if new:
        return value in (new[0], new[-1])
    return _has(reply, _number_words(value))


_NEGATED_BEFORE = re.compile(r"(?:\bnot|\bneither|\bnor|n't|\bnon|\brather than|\binstead of)(?:\s+(?:an?|the|in))?[\s\-]+$")
_SAME_LIST = re.compile(r"\s*,?\s*(?:or|nor)\s+(?:(?:an?|the|in)\s+)*")  # "not a fish or a bird"
_NEGATED_AFTER = re.compile("^\\s*(?:में\\s+|का\\s+|की\\s+)?नहीं")


def _check_choice(check: Dict[str, Any], reply: str) -> bool:
    names = list(check["options"])
    groups = [check["options"][n] for n in names]
    for statement in re.findall(r"[^.!?\u0964\n]+[.!?\u0964\n]?", reply):
        if statement.endswith("?"):
            continue
        named, negated, end = set(), False, 0
        for a, b, g in _mentions(statement, groups):
            negated = bool(_NEGATED_BEFORE.search(statement[:a])) or (
                negated and bool(_SAME_LIST.fullmatch(statement[end:a]))
            )
            if not negated and not _NEGATED_AFTER.match(statement[b:]):
                named.add(names[g])
            end = b
        if named:
            return named == {check["answer"]}
    return False


def check_reply(item: Dict[str, Any], reply: str) -> bool:
    """True when `reply` answers `item` correctly, in English or Hindi."""
    check, s = item["check"], normalize_reply(reply)
    kind = check["type"]
    if kind == "number":
        prompts = item["prompts"]
        return _check_number(check, s, f"{prompts['en']} {prompts['hi_native']}")
    if kind == "choice":
        return _check_choice(check, s)
    s = _drop_list_markers(s)
    if _has(s, check.get("reject", ())):
        return False
    if kind == "any":
        return _has(s, check["accept"])
    groups = check["groups"]
    if kind == "sequence":
        order = [g for _, _, g in _mentions(s, groups)]
        want = list(range(len(groups)))
        return any(order[i:i + len(want)] == want for i in range(len(order)))
    hits = sum(_has(s, g) for g in groups)
    return hits >= (check["n"] if kind == "at_least" else len(groups))


def load_verifiable(data_dir: str = DEFAULT_DATA_DIR) -> List[Dict[str, Any]]:
    return load_split(os.path.join(data_dir, VERIFIABLE_FILE))


def _save(items: List[Dict[str, Any]], data_dir: str) -> None:
    with open(os.path.join(data_dir, VERIFIABLE_FILE), "w", encoding="utf-8") as f:
        json.dump(items, f, ensure_ascii=False, indent=1)
        f.write("\n")


def example_answer(item: Dict[str, Any], lang: str = "en") -> str:
    """A minimal correct reply built from the checker, used to test it."""
    check = item["check"]
    k = 0 if lang == "en" else -1
    if check["type"] == "number":
        return f"{check['value']:g}" if isinstance(check["value"], float) else str(check["value"])
    if check["type"] == "any":
        return check["accept"][k]
    if check["type"] == "choice":
        return check["options"][check["answer"]][k]
    groups = check["groups"][: check.get("n")]
    return ", ".join(g[k] for g in groups)


def validate_items(items: Sequence[Dict[str, Any]]) -> None:
    """Every checker must accept its own answer and reject a blank or an echoed prompt."""
    assert len(items) == 150 and len({x["id"] for x in items}) == 150
    assert Counter(x["category"] for x in items) == {c: 30 for c in CATEGORIES}
    for x in items:
        p, name = x["prompts"], x["id"]
        assert p["hi_ipa"] == devanagari_to_ipa(p["hi_native"]), f"{name}: stale hi_ipa"
        assert x["hi_status"] in (NEEDS_CHECK, CHECKED), name
        for lang in ("en", "hi"):
            answer = example_answer(x, lang)
            assert check_reply(x, answer), f"{name}: rejects {answer!r}"
            assert check_reply(x, f"The answer is {answer}."), f"{name}: rejects a sentence with {answer!r}"
        for wrong in ("", p["en"], p["hi_native"], "I'm sorry, I cannot understand your message."):
            assert not check_reply(x, wrong), f"{name}: accepts {wrong!r}"
    choices = [x["check"] for x in items if x["check"]["type"] == "choice"]
    places = Counter(list(c["options"]).index(c["answer"]) for c in choices)
    assert max(places.values()) == min(places.values()), f"answer positions are unbalanced: {places}"


def _words(text: str) -> frozenset:
    return frozenset(re.findall(f"[{_WORD}]+", normalize_reply(text)))


def audit_overlap(items: Sequence[Dict[str, Any]], data_dir: str = DEFAULT_DATA_DIR, extra: Sequence[str] = ()) -> Dict[str, Any]:
    """Exact and near-duplicate prompts between `items` and every split, in both languages."""
    report: Dict[str, Any] = {}
    for fname in [*SPLIT_FILES, *extra]:
        rows = [(r.get("id"), *get_prompt_fields(r)[:2]) for r in load_split(os.path.join(data_dir, fname))]
        for col, key in ((1, "en"), (2, "hi_native")):
            others = [(r[0], normalize_ws(r[col]), _words(r[col])) for r in rows if r[col]]
            exact, near = [], []
            for x in items:
                text, words = normalize_ws(x["prompts"][key]), _words(x["prompts"][key])
                best = (0.0, None)
                for oid, other, owords in others:
                    if other == text:
                        exact.append([x["id"], oid])
                    score = len(words & owords) / max(1, len(words | owords))
                    if score > best[0]:
                        best = (score, oid)
                near.append([round(best[0], 3), x["id"], best[1]])
            near.sort(key=lambda t: -t[0])
            report[f"{fname}:{key}"] = {
                "exact": exact, "near": [n for n in near if n[0] >= NEAR_DUPLICATE], "closest": near[:3],
            }
    return report


REVIEW_COLUMNS = ["id", "english", "hindi", "ok_yes_no", "corrected_hindi", "notes"]


def export_hindi_review(path: str, data_dir: str = DEFAULT_DATA_DIR) -> None:
    if os.path.exists(path):
        raise FileExistsError(f"{path} exists and may hold a reader's work; move it first")
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(REVIEW_COLUMNS)
        for x in load_verifiable(data_dir):
            w.writerow([x["id"], x["prompts"]["en"], x["prompts"]["hi_native"], "", "", ""])
    print(f"Saved {path}")


def apply_hindi_review(path: str, reader: str, data_dir: str = DEFAULT_DATA_DIR) -> None:
    """Copy a reader's verdicts into the set and rebuild `hi_ipa` for corrected prompts."""
    items = {x["id"]: x for x in load_verifiable(data_dir)}
    with open(path, newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    fixed = checked = 0
    for r in rows:
        x, new = items[r["id"]], r["corrected_hindi"].strip()
        verdict = r["ok_yes_no"].strip().lower()
        if verdict not in ("", "yes", "no"):
            raise ValueError(f"{r['id']}: ok_yes_no must be yes or no, not {verdict!r}")
        if verdict == "no" and not new:
            raise ValueError(f"{r['id']}: marked no without corrected_hindi")
        if verdict == "yes" and new:
            raise ValueError(f"{r['id']}: marked yes but has corrected_hindi")
        if not verdict:
            if new:
                raise ValueError(f"{r['id']}: corrected_hindi without a verdict")
            continue
        if r["hindi"] != x["prompts"]["hi_native"]:
            raise ValueError(f"{r['id']}: the Hindi changed since this sheet was exported")
        if new:
            x["prompts"]["hi_native"], x["prompts"]["hi_ipa"] = new, devanagari_to_ipa(new)
            fixed += 1
        x["hi_status"], x["hi_checked_by"] = CHECKED, reader
        checked += 1
    result = list(items.values())
    validate_items(result)
    _save(result, data_dir)
    print(f"{checked} checked, {fixed} corrected, {sum(x['hi_status'] == NEEDS_CHECK for x in result)} still unchecked")


def _match_records(items: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]]) -> Dict[str, str]:
    replies = {r.get("id"): r["generated"] for r in records}
    missing = [x["id"] for x in items if x["id"] not in replies]
    if missing:
        raise ValueError(f"{len(missing)} verifiable prompts have no reply, e.g. {missing[0]}")
    return replies


def correct_by_id(items: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]]) -> Dict[str, bool]:
    replies = _match_records(items, records)
    return {x["id"]: check_reply(x, replies[x["id"]]) for x in items}


def shuffled_accuracy(items: Sequence[Dict[str, Any]], records: Sequence[Dict[str, Any]]) -> float:
    """
    Chance level: each prompt scored with the replies to the other prompts of its
    category. A checker that accepts these is matching form, not the answer.
    """
    replies = _match_records(items, records)
    hits = total = 0
    for x in items:
        for y in items:
            if y["category"] == x["category"] and y["id"] != x["id"]:
                hits += check_reply(x, replies[y["id"]])
                total += 1
    return hits / total


def has_digits(item: Dict[str, Any]) -> bool:
    """True if the Hindi prompt has digits, which the Phase 0 adapter mask cannot emit."""
    return bool(re.search(r"\d", item["prompts"]["hi_native"]))


def summarize(items: Sequence[Dict[str, Any]], ok: Dict[str, bool]) -> Dict[str, Optional[float]]:
    def share(keep) -> Optional[float]:
        ids = [x["id"] for x in items if keep(x)]
        return round(100 * sum(ok[i] for i in ids) / len(ids), 1) if ids else None

    return {
        "all": share(lambda x: True),
        **{c: share(lambda x, c=c: x["category"] == c) for c in CATEGORIES},
        "prompts_without_digits": share(lambda x: not has_digits(x)),
    }


def score_runs(runs: Dict[str, List[str]], compare: Sequence[Tuple[str, str]], out_path: str, data_dir: str = DEFAULT_DATA_DIR) -> Dict[str, Any]:
    """
    Accuracy per condition and the planned paired tests, Holm-adjusted as one family.

    A condition may list several logs (adapter seeds): they are averaged within each
    prompt. Single-log pairs use McNemar, others the paired bootstrap over prompts.
    """
    from .metrics import wilson_ci
    from .paper import mcnemar
    from .stats import holm, paired_bootstrap

    if os.path.exists(out_path):
        raise FileExistsError(out_path)
    items = load_verifiable(data_dir)
    order = [x["id"] for x in items]
    report: Dict[str, Any] = {
        "hindi_unchecked": sum(x["hi_status"] == NEEDS_CHECK for x in items), "conditions": {}, "tests": {},
    }
    per_prompt: Dict[str, List[List[bool]]] = {}
    for name, paths in runs.items():
        logs = [load_split(p) for p in paths]
        oks = [correct_by_id(items, log) for log in logs]
        per_prompt[name] = [[ok[i] for i in order] for ok in oks]
        report["conditions"][name] = {
            "logs": list(paths),
            "accuracy_pct": [summarize(items, ok) for ok in oks],
            "wilson_ci95": [[round(v, 1) for v in wilson_ci(sum(ok.values()), len(ok))] for ok in oks],
            "shuffled_pct": [round(100 * shuffled_accuracy(items, log), 1) for log in logs],
        }
    for a, b in compare:
        xs, ys = per_prompt[a], per_prompt[b]
        mean_a, mean_b = ([sum(col) / len(col) for col in zip(*z)] for z in (xs, ys))
        test = {"diff_pct": None, **paired_bootstrap(mean_a, mean_b), "test": "paired bootstrap"}
        if len(xs) == len(ys) == 1:
            test.update(p=mcnemar(xs[0], ys[0])["p"], test="exact McNemar")
        test["diff_pct"] = round(100 * test.pop("diff"), 1)
        test["ci95_pct"] = [round(100 * test.pop("lo95"), 1), round(100 * test.pop("hi95"), 1)]
        report["tests"][f"{a} vs {b}"] = test
    for name, p in holm({k: t["p"] for k, t in report["tests"].items()}).items():
        report["tests"][name]["p_holm"] = float(f"{p:.2g}")
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
        f.write("\n")
    print(json.dumps(report, ensure_ascii=False, indent=1))
    return report


def print_check(data_dir: str = DEFAULT_DATA_DIR, extra: Sequence[str] = ()) -> None:
    items = load_verifiable(data_dir)
    validate_items(items)
    print(f"{len(items)} items valid; {sum(map(has_digits, items))} Hindi prompts contain digits; "
          f"{sum(x['hi_status'] == NEEDS_CHECK for x in items)} still need a human check of the Hindi")
    for pair, r in audit_overlap(items, data_dir, extra).items():
        closest = f"{r['closest'][0][0]:.2f} {r['closest'][0][1]} ~ {r['closest'][0][2]}"
        print(f"{pair:<44} exact {len(r['exact'])}, near (>= {NEAR_DUPLICATE}) {len(r['near'])}, closest {closest}")

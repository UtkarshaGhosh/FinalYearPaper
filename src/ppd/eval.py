"""
GPU inference: text baselines, adapter evaluation and the latency benchmark.

Every condition goes through `_generate_all` with one shared batch size, so
timings are comparable. Translation and adapter encoding use that same size.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any, Callable, Dict, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from .config import (
    DEFAULT_DATA_DIR,
    DEFAULT_LLM,
    DEFAULT_MAX_INJECTED,
    DEFAULT_MAX_IPA_LEN,
    DEFAULT_NUM_SLOTS,
    MBERT_MODEL_NAME,
    OPUS_MT_MODEL_NAME,
    cached_revision,
    default_run_dir,
    get_device,
    load_llm,
)
from .data import get_prompt_fields, load_split
from .g2p import G2P_ID, devanagari_to_ipa, devanagari_to_roman, reset_g2p_cache
from .metrics import analyze_five_way_drift, classify_outcome, classify_outcome_revised
from .model import build_adapter_model, build_ascii_codebook_mask, ctc_deduplicate_ids, digit_token_ids, empty_token_id
from .timing import StageTimer, cuda_sync, first_token_clock

DEFAULT_TEST = os.path.join(DEFAULT_DATA_DIR, "test_500.json")
DEFAULT_BATCH_SIZE = 8
DEFAULT_NEW_TOKENS = 64
# The published baselines used 256, which cut the assistant header off 6 B1 and 3 B2 prompts.
DEFAULT_MAX_INPUT_TOKENS = 1024
EN_INSTRUCTION = "Answer in English."
TOP_K_LOGGED = 10

CHATML_PREFIX = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n"
CHATML_SUFFIX = "<|im_end|>\n<|im_start|>assistant\n"

# Optional system instructions. "keywords" is the authors' text behind the published
# adapter row (43.60%); the published baselines ran without it. Compare conditions
# only under the same instruction.
INSTRUCTIONS = {
    "none": None,
    "keywords": (
        "You are an expert task execution engine. The user prompt is reconstructed from a phonetic adapter "
        "and may contain slightly unordered English keywords. Infer the intended task from the keywords and "
        "answer directly in English. Never apologize or ask for clarification."
    ),
}


# Llama's template writes today's date into every prompt, so replies would change from day
# to day. This is the fallback date in its own template.
TEMPLATE_DATE = "26 Jul 2024"


class Condition(NamedTuple):
    tag: str
    source: str  # "en", "hi", "ipa", "roman" or "mt"
    ask_english: bool = False
    hindi_ok: bool = False  # raw Hindi input: a Hindi reply is not drift


CONDITIONS: Dict[str, Condition] = {
    "b0": Condition("b0_english", "en"),  # ceiling: the English prompt itself
    "b1": Condition("b1_devanagari", "hi", hindi_ok=True),
    "b1_en": Condition("b1_en_devanagari", "hi", ask_english=True),
    "b2": Condition("b2_raw_ipa", "ipa"),
    "b3": Condition("b3_romanized", "roman", hindi_ok=True),
    "b3_en": Condition("b3_en_romanized", "roman", ask_english=True),
    "b4": Condition("b4_translate_test", "mt"),
}


def with_english_instruction(prompt: str) -> str:
    return f"{prompt.rstrip()}\n\n{EN_INSTRUCTION}"


def left_pad_embeddings(seqs: Sequence[Any]):
    """Left-pad (L_i, D) embedding sequences with zeros; return (B, L, D) and the mask."""
    import torch

    width = max(s.shape[0] for s in seqs)
    batch = seqs[0].new_zeros((len(seqs), width, seqs[0].shape[1]))
    mask = torch.zeros((len(seqs), width), dtype=torch.long, device=seqs[0].device)
    for i, s in enumerate(seqs):
        batch[i, width - s.shape[0] :] = s
        mask[i, width - s.shape[0] :] = 1
    return batch, mask


def chat_sandwich(tok, llm: str, instruction: str = "none") -> Tuple[str, str]:
    """
    Text before and after the user message. The published ChatML strings are kept
    for the default LLM; other models use their own chat template, with a fixed date
    (Llama) and thinking off (Qwen3). Models without a system role (Gemma-2) get the
    instruction at the start of the user message.
    """
    system = INSTRUCTIONS[instruction]
    if llm == DEFAULT_LLM:
        if system:  # the line breaks before <|im_end|> are part of the published format
            return f"<|im_start|>system\n{system}\n<|im_end|>\n<|im_start|>user\n", "\n" + CHATML_SUFFIX
        return CHATML_PREFIX, CHATML_SUFFIX
    slot = "USERPROMPTSLOT"
    options = dict(tokenize=False, add_generation_prompt=True, enable_thinking=False, date_string=TEMPLATE_DATE)
    messages = [{"role": "user", "content": slot}]
    if system:
        try:
            text = tok.apply_chat_template([{"role": "system", "content": system}, *messages], **options)
        except Exception as exc:  # the template itself raises, as a jinja2 TemplateError
            if "system" not in str(exc).lower():
                raise
            text = tok.apply_chat_template([{"role": "user", "content": f"{system}\n\n{slot}"}], **options)
        if system not in text:
            raise ValueError(f"the chat template of {llm} drops the instruction")
    else:
        text = tok.apply_chat_template(messages, **options)
    prefix, suffix = text.split(slot)
    return prefix, suffix


def run_name(dataset_path: str, n: int) -> str:
    """`500` for the Phase 0 test set, the file name for others, so that sets of equal size do not collide."""
    stem = os.path.splitext(os.path.basename(dataset_path))[0]
    if stem == "test_500":
        return str(n)
    return stem if stem.endswith(f"_{n}") else f"{stem}_{n}"


def _load_tokenizer(name: str):
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return tok


def _generate_all(
    model,
    tok,
    n: int,
    make_inputs: Callable[[int, int], Dict[str, Any]],
    timer: StageTimer,
    batch_size: int,
    max_new_tokens: int,
    fixed_length: bool,
    desc: str,
    repetition_penalty: Optional[float] = None,
) -> Tuple[List[str], List[int], List[int]]:
    """Greedy decoding of prompts [0, n). Returns texts, input lengths, new-token counts."""
    import torch
    from tqdm.auto import tqdm
    from transformers import StoppingCriteriaList

    texts: List[str] = []
    n_in: List[int] = []
    n_new: List[int] = []
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {tok.pad_token_id}
    extra: Dict[str, Any] = {"min_new_tokens": max_new_tokens} if fixed_length else {}
    if repetition_penalty is not None:
        extra["repetition_penalty"] = repetition_penalty
    with torch.no_grad():
        for lo in tqdm(range(0, n, batch_size), desc=desc):
            inputs = make_inputs(lo, min(lo + batch_size, n))
            clock = first_token_clock()
            timer_start = time.perf_counter()  # make_inputs left the GPU drained
            gen = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tok.pad_token_id,
                stopping_criteria=StoppingCriteriaList([clock]),
                **extra,
            )
            _finish_generate(timer, clock, timer_start)
            # With inputs_embeds, generate returns only the new tokens.
            new = gen[:, inputs["input_ids"].shape[1] :] if "input_ids" in inputs else gen
            with timer.stage("detokenize"):
                texts.extend(tok.batch_decode(new, skip_special_tokens=True))
            n_in.extend(inputs["attention_mask"].sum(dim=1).tolist())
            for row in new.tolist():
                end = next((i for i, t in enumerate(row) if t in stop_ids), len(row))
                n_new.append(len(row) if fixed_length else end)
    return texts, n_in, n_new


def _finish_generate(timer: StageTimer, clock, start: float) -> None:
    cuda_sync()
    timer.seconds["llm_prefill"] += clock.at - start
    timer.seconds["llm_decode"] += time.perf_counter() - clock.at


def _text_inputs(tok, device, formatted: List[str], timer: StageTimer, max_input_tokens: int):
    def make(lo: int, hi: int) -> Dict[str, Any]:
        with timer.stage("llm_tokenize"):
            # Chat templates already contain any BOS token.
            enc = tok(
                formatted[lo:hi],
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=max_input_tokens,
                add_special_tokens=False,
            )
            return {k: enc[k].to(device) for k in ("input_ids", "attention_mask")}

    return make


def _versions() -> Dict[str, str]:
    import torch
    import transformers

    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    return {"torch": torch.__version__, "transformers": transformers.__version__, "gpu": gpu}


def _run_meta(model, tag: str, llm: str, quant: str, batch_size: int, n_in, n_new, timer, repetition_penalty=None, **extra) -> Dict[str, Any]:
    import torch

    n = len(n_in)
    gen_cfg = model.generation_config
    return {
        "condition": tag,
        "llm": llm,
        "llm_revision": cached_revision(llm),
        "quant": quant,
        "n": n,
        "dtype": str(model.dtype),
        "batch_size": batch_size,
        # Above 1.0 it penalizes text prompts but not inputs_embeds, which it cannot see.
        "repetition_penalty": repetition_penalty or getattr(gen_cfg, "repetition_penalty", None),
        "mean_input_tokens": round(float(np.mean(n_in)), 2),
        "mean_new_tokens": round(float(np.mean(n_new)), 2),
        "latency_ms_per_prompt": timer.ms_per_prompt(n),
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1024**3, 2) if torch.cuda.is_available() else None,
        **_versions(),
        **extra,
    }


def write_run(path: str, meta: Dict[str, Any], records: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump({"meta": meta, "records": records}, f, ensure_ascii=False, indent=1)
    print(f"Saved {path} | {meta['latency_ms_per_prompt']}")


def _reset_peak() -> None:
    import torch

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def _translate(texts: List[str], batch_size: int, timer: StageTimer) -> List[str]:
    import torch
    from tqdm.auto import tqdm
    from transformers import MarianMTModel, MarianTokenizer

    device = get_device()
    tok = MarianTokenizer.from_pretrained(OPUS_MT_MODEL_NAME)
    model = MarianMTModel.from_pretrained(OPUS_MT_MODEL_NAME).to(device).eval()

    def translate(batch: List[str]) -> List[str]:
        enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=128).to(device)
        return tok.batch_decode(model.generate(**enc, max_new_tokens=96), skip_special_tokens=True)

    out: List[str] = []
    with torch.no_grad():
        translate(texts[:batch_size])  # warm-up, untimed
        for lo in tqdm(range(0, len(texts), batch_size), desc="OpusMT hi->en"):
            with timer.stage("translate"):
                out.extend(translate(texts[lo : lo + batch_size]))
    return out


def run_unified_baselines(
    dataset_path: str = DEFAULT_TEST,
    results_dir: Optional[str] = None,
    batch_size: int = DEFAULT_BATCH_SIZE,
    llm: str = DEFAULT_LLM,
    quant: str = "none",
    conditions: Sequence[str] = tuple(CONDITIONS),
    ipa_field: str = "hi_ipa",
    max_input_tokens: int = DEFAULT_MAX_INPUT_TOKENS,
    limit: Optional[int] = None,
    fixed_length: bool = False,
    instruction: str = "none",
    max_new_tokens: int = DEFAULT_NEW_TOKENS,
    repetition_penalty: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """
    Evaluate text-input conditions on one split and return their run metadata.

    With `fixed_length` every prompt decodes exactly DEFAULT_NEW_TOKENS tokens and
    no outputs are written: that is the latency mode, where answer length must not
    differ between conditions. Conditions whose log already exists are skipped, so an
    interrupted run can be restarted and no log is overwritten.
    """
    results_dir = results_dir or default_run_dir(llm, quant)
    items = load_split(dataset_path)[:limit]
    ids = [r.get("id") for r in items]
    rows = [get_prompt_fields(r, ipa_field) for r in items]
    en_list = [r[0] for r in rows]
    hi_list = [r[1] for r in rows]

    def tag_of(name: str) -> str:
        return CONDITIONS[name].tag if instruction == "none" else f"{CONDITIONS[name].tag}_{instruction}"

    def log_path(name: str) -> str:
        return os.path.join(results_dir, f"unified_{run_name(dataset_path, len(rows))}_{tag_of(name)}.json")

    if not all(en_list):
        conditions = [c for c in conditions if CONDITIONS[c].source != "en"]
        print(f"{dataset_path} has no English prompts: B0 is not run")
    if not fixed_length:
        done = [c for c in conditions if os.path.exists(log_path(c))]
        for c in done:
            print(f"[Skip] {log_path(c)} exists")
        conditions = [c for c in conditions if c not in done]
    if not conditions:
        return []

    # Text preprocessing is timed live; stored IPA is what the model sees.
    sources: Dict[str, List[str]] = {"en": en_list, "hi": hi_list, "ipa": [r[2] for r in rows]}
    timers = {name: StageTimer() for name in conditions}
    needed = {CONDITIONS[c].source for c in conditions}
    if "ipa" in needed:
        reset_g2p_cache()
    for name in conditions:
        source = CONDITIONS[name].source
        if source == "ipa":
            with timers[name].stage("g2p"):
                for s in hi_list:
                    devanagari_to_ipa(s)
        elif source == "roman":
            with timers[name].stage("romanize"):
                sources["roman"] = [devanagari_to_roman(s) for s in hi_list]
        elif source == "mt":
            _reset_peak()
            sources["mt"] = _translate(hi_list, batch_size, timers[name])

    tok = _load_tokenizer(llm)
    model = load_llm(llm, quant)
    metas: List[Dict[str, Any]] = []
    for name in conditions:
        cond = CONDITIONS[name]
        prompts = sources[cond.source]
        if cond.ask_english:
            prompts = [with_english_instruction(p) for p in prompts]
        prefix, suffix = chat_sandwich(tok, llm, instruction)
        formatted = [prefix + p + suffix for p in prompts]
        tag = tag_of(name)
        truncated = [
            len(ids) > max_input_tokens for ids in tok(formatted, add_special_tokens=False)["input_ids"]
        ]
        if any(truncated):
            print(f"[Warning] {cond.tag}: {sum(truncated)} prompts exceed {max_input_tokens} tokens and lose their ending")

        _reset_peak()
        warm = StageTimer()
        _generate_all(
            model, tok, min(batch_size, len(prompts)),
            _text_inputs(tok, model.device, formatted, warm, max_input_tokens),
            warm, batch_size, 8, False, f"{cond.tag} warm-up", repetition_penalty,
        )
        timer = timers[name]
        outs, n_in, n_new = _generate_all(
            model, tok, len(prompts),
            _text_inputs(tok, model.device, formatted, timer, max_input_tokens),
            timer, batch_size, max_new_tokens, fixed_length, tag, repetition_penalty,
        )
        meta = _run_meta(
            model, tag, llm, quant, batch_size, n_in, n_new, timer,
            repetition_penalty=repetition_penalty, hindi_ok=cond.hindi_ok, dataset=dataset_path, fixed_length=fixed_length,
            instruction=instruction, max_new_tokens=max_new_tokens,
            max_input_tokens=max_input_tokens, truncated_prompts=sum(truncated),
            ipa_field=ipa_field if cond.source == "ipa" else None,
        )
        metas.append(meta)
        if fixed_length:
            continue
        records = [
            {
                "id": item_id,
                "prompt_en": en,
                "input": prompt,
                "generated": out,
                "outcome": classify_outcome(out),
                "outcome_revised": classify_outcome_revised(out, cond.hindi_ok),
                "truncated": cut,
            }
            for item_id, en, prompt, out, cut in zip(ids, en_list, prompts, outs, truncated)
        ]
        write_run(log_path(name), meta, records)
    return metas


# Module names used by the original (pre-repo) training code.
_ORIGINAL_NAMES = {"target_queries": "slot_queries", "cross_attn.": "resampler.", "projection.": "projector."}


def _current_name(key: str) -> str:
    for old, new in _ORIGINAL_NAMES.items():
        if key.startswith(old):
            return new + key[len(old):]
    return key


def _load_adapter(
    checkpoint_path: str, llm: str, ipa_field: Optional[str], qwen_dim: int, device, variant: Optional[Dict[str, Any]] = None
):
    """
    Rebuild the adapter; refuse a checkpoint that does not match this LLM or architecture.

    Feed-forward width and projector layout are read from the weights. The other
    `variant` settings leave no trace there, so checkpoints that did not save them
    need them passed in.
    """
    import torch

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    wrapped = isinstance(ckpt, dict) and "state_dict" in ckpt
    cfg = ckpt.get("config", {}) if wrapped else {}
    state = {_current_name(k): t for k, t in (ckpt["state_dict"] if wrapped else ckpt).items()}

    trained_llm = cfg.get("llm", DEFAULT_LLM)
    if trained_llm != llm:
        raise ValueError(f"checkpoint was trained against {trained_llm}, not {llm}")
    trained_ipa = cfg.get("ipa_field", "hi_ipa_legacy")  # unrecorded means pre-Phase-0
    if ipa_field and ipa_field != trained_ipa:
        print(f"[Warning] checkpoint was trained on {trained_ipa}, evaluating on {ipa_field}")

    if (ipa_field or trained_ipa) == trained_ipa == "hi_ipa" and cfg.get("g2p") != G2P_ID:
        raise ValueError(f"checkpoint was trained on superseded IPA ({cfg.get('g2p')}); retrain it on {G2P_ID}")

    variant = {**cfg.get("variant", {}), **(variant or {})}
    if "resampler.linear1.weight" in state:
        variant["ffn_dim"] = state["resampler.linear1.weight"].shape[0]
    variant["proj_norm"] = "before" if state["projector.0.weight"].dim() == 1 else "after"
    adapter = build_adapter_model(
        num_slots=cfg.get("num_slots", DEFAULT_NUM_SLOTS),
        qwen_dim=qwen_dim,
        unfreeze_last_k_layers=cfg.get("unfreeze_layers", 2),
        use_cross_attention=cfg.get("use_cross_attention", True),
        use_l2_norm=cfg.get("use_l2_norm", True),
        variant=variant,
    )
    missing, unexpected = adapter.load_state_dict(state, strict=False)
    if wrapped and ckpt.get("trained_only"):  # frozen mBERT layers keep their public weights
        trained = {k for k, p in adapter.named_parameters() if p.requires_grad}
        missing = [k for k in missing if k in trained]
    # position_ids buffers come and go between transformers versions; weights must not.
    bad = [k for k in [*missing, *unexpected] if not k.endswith("position_ids")]
    if bad:
        raise ValueError(f"checkpoint does not match the adapter architecture: {bad[:5]}")
    return adapter.to(device).eval(), cfg, ipa_field or trained_ipa


def evaluate_adapter_checkpoint(
    checkpoint_path: str,
    dataset_path: str = DEFAULT_TEST,
    out_path: Optional[str] = None,
    use_mask: bool = True,
    use_ctc: bool = True,
    max_injected: int = DEFAULT_MAX_INJECTED,
    batch_size: int = DEFAULT_BATCH_SIZE,
    llm: str = DEFAULT_LLM,
    quant: str = "none",
    ipa_field: Optional[str] = None,
    limit: Optional[int] = None,
    fixed_length: bool = False,
    variant: Optional[Dict[str, Any]] = None,
    codebook: str = "ascii",
    instruction: str = "none",
    max_new_tokens: int = DEFAULT_NEW_TOKENS,
    repetition_penalty: Optional[float] = None,
    allow_empty: bool = False,
    keep_digits: bool = False,
) -> Dict[str, Any]:
    """
    Evaluate an adapter through the embedding sandwich and return run metadata.

    Records also hold what the hubness report needs: the top-k codebook ids per
    slot, and each slot's argmax before masking (which shows where the adapter
    wanted to emit padding but the ASCII mask forbade it). With `allow_empty` the
    padding token may win a slot and is dropped; `keep_digits` never merges repeated digits.
    """
    import torch
    import torch.nn.functional as F
    from transformers import AutoTokenizer

    if out_path is None:
        ckpt_name = os.path.splitext(os.path.basename(checkpoint_path))[0]
        suffix = "" if instruction == "none" else f"_{instruction}"
        name = f"adapter_{run_name(dataset_path, len(load_split(dataset_path)[:limit]))}_{ckpt_name}{suffix}.json"
        out_path = os.path.join(default_run_dir(llm, quant), name)
    if not fixed_length and os.path.exists(out_path):
        raise FileExistsError(f"{out_path} exists; logs are never overwritten")
    device = get_device()
    mbert_tok = AutoTokenizer.from_pretrained(MBERT_MODEL_NAME)
    tok = _load_tokenizer(llm)
    model = load_llm(llm, quant)
    emb_layer = model.get_input_embeddings()
    norm_emb = F.normalize(emb_layer.weight.detach().float(), p=2, dim=-1).to(device)
    vocab_size, qwen_dim = norm_emb.shape
    adapter, cfg, ipa_field = _load_adapter(checkpoint_path, llm, ipa_field, qwen_dim, device, variant)
    blocked = ~build_ascii_codebook_mask(tok, vocab_size, codebook).to(device)

    empty_id = empty_token_id(tok, cfg)
    if allow_empty:
        blocked[empty_id] = False
    digits = digit_token_ids(tok, vocab_size) if keep_digits else ()

    items = load_split(dataset_path)[:limit]
    rows = [get_prompt_fields(r, ipa_field) for r in items]
    prefix, suffix = chat_sandwich(tok, llm, instruction)
    with torch.no_grad():
        prefix_emb, suffix_emb = (
            emb_layer(tok.encode(t, add_special_tokens=False, return_tensors="pt").to(model.device))[0]
            for t in (prefix, suffix)
        )

    def adapter_inputs(timer: StageTimer, slots: List[Dict[str, Any]]):
        def make(lo: int, hi: int) -> Dict[str, Any]:
            with timer.stage("adapter_encode"):
                enc = mbert_tok(
                    [r[2] for r in rows[lo:hi]],
                    padding="max_length", truncation=True, max_length=DEFAULT_MAX_IPA_LEN, return_tensors="pt",
                ).to(device)
                h = adapter(enc["input_ids"], enc["attention_mask"])  # (B, S, D)
            with timer.stage("snap_dedup"):
                sims = torch.matmul(F.normalize(h.float(), p=2, dim=-1), norm_emb.t())
                if use_mask:
                    unmasked = sims.argmax(dim=-1)
                    sims = sims.masked_fill(blocked, -1e9)
                raw = sims.argmax(dim=-1)
                if not use_mask:
                    unmasked = raw
                snapped = []
                fallback = sims[:, 0].clone()  # used only when every slot is empty
                fallback[:, empty_id] = -1e9
                fallback = fallback.argmax(dim=-1).tolist()
                for i, ids in enumerate(raw.tolist()):
                    if use_ctc:
                        keep = ctc_deduplicate_ids(ids, tok.pad_token_id, tok.eos_token_id, max_injected, digits)
                    else:
                        keep = ids[:max_injected]
                    snapped.append(keep or [fallback[i]])
                batch, mask = left_pad_embeddings([
                    torch.cat([prefix_emb, emb_layer(torch.tensor(ids, device=model.device)), suffix_emb])
                    for ids in snapped
                ])
            topk = sims.topk(TOP_K_LOGGED, dim=-1).indices.tolist()  # logging only, untimed
            for i, ids in enumerate(snapped):
                slots.append({
                    "snapped_ids": ids,
                    "slot_topk_ids": topk[i],
                    "slot_unmasked_ids": unmasked[i].tolist(),
                })
            return {"inputs_embeds": batch, "attention_mask": mask}

        return make

    _reset_peak()
    warm = StageTimer()
    _generate_all(
        model, tok, min(batch_size, len(rows)), adapter_inputs(warm, []), warm, batch_size, 8, False, "adapter warm-up",
        repetition_penalty,
    )
    timer = StageTimer()
    reset_g2p_cache()
    with timer.stage("g2p"):
        for r in rows:
            devanagari_to_ipa(r[1])
    slots: List[Dict[str, Any]] = []
    outs, n_in, n_new = _generate_all(
        model, tok, len(rows), adapter_inputs(timer, slots), timer, batch_size, max_new_tokens, fixed_length, "adapter",
        repetition_penalty,
    )
    meta = _run_meta(
        model, "adapter" if instruction == "none" else f"adapter_{instruction}", llm, quant, batch_size, n_in, n_new, timer,
        repetition_penalty=repetition_penalty, instruction=instruction, max_new_tokens=max_new_tokens,
        hindi_ok=False, dataset=dataset_path, fixed_length=fixed_length, ipa_field=ipa_field,
        g2p=G2P_ID if ipa_field == "hi_ipa" else "legacy",
        checkpoint=os.path.basename(checkpoint_path), checkpoint_config=cfg, variant=variant, codebook=codebook if use_mask else None,
        use_mask=use_mask, use_ctc=use_ctc, max_injected=max_injected, pad_token_id=tok.pad_token_id,
        allow_empty=allow_empty, keep_digits=keep_digits, empty_token_id=empty_id,
    )
    if fixed_length:
        return meta
    records = [
        {
            "id": item.get("id"),
            "prompt_en": r[0],
            "snapped_keywords": tok.decode(slot["snapped_ids"], skip_special_tokens=True).strip(),
            "generated": out.strip(),
            "outcome": classify_outcome(out),
            "outcome_revised": classify_outcome_revised(out),
            "drift_5way": analyze_five_way_drift(out, r[0]),
            **slot,
        }
        for item, r, slot, out in zip(items, rows, slots, outs)
    ]
    write_run(out_path, meta, records)
    return meta


def run_latency(
    checkpoint_path: Optional[str] = None,
    dataset_path: str = DEFAULT_TEST,
    batch_size: int = DEFAULT_BATCH_SIZE,
    llm: str = DEFAULT_LLM,
    quant: str = "none",
    conditions: Sequence[str] = tuple(CONDITIONS),
    n: int = 96,
    out_path: Optional[str] = None,
    codebook: str = "ascii",
) -> None:
    """
    Latency parity benchmark: same prompts, batch size and decode length for every
    condition, a warm-up batch before each, and per-stage synchronized timings.
    """
    import gc

    import torch

    out_path = out_path or os.path.join(default_run_dir(llm, quant), f"latency_bs{batch_size}.json")
    metas = run_unified_baselines(
        dataset_path, batch_size=batch_size, llm=llm, quant=quant, conditions=conditions, limit=n, fixed_length=True
    )
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if checkpoint_path:
        metas.append(evaluate_adapter_checkpoint(
            checkpoint_path, dataset_path, batch_size=batch_size, llm=llm, quant=quant, limit=n, fixed_length=True,
            codebook=codebook,
        ))
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(metas, f, indent=1)

    stages = list(dict.fromkeys(k for m in metas for k in m["latency_ms_per_prompt"] if k != "total")) + ["total"]
    print(f"\nms/prompt | batch {batch_size} | {DEFAULT_NEW_TOKENS} new tokens | n = {n}")
    print(f"{'stage':<16}" + "".join(f"{m['condition'][:17]:>19}" for m in metas))
    for stage in stages:
        print(f"{stage:<16}" + "".join(f"{m['latency_ms_per_prompt'].get(stage, 0.0):>19.2f}" for m in metas))
    print(f"Saved {out_path}")

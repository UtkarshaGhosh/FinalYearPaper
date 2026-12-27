"""Devanagari G2P (IPA) and ITRANS-style romanization."""
from __future__ import annotations

import unicodedata
from functools import lru_cache
from importlib.metadata import PackageNotFoundError, version
from typing import Dict, List

EPITRAN_VERSION = "1.36.0"
EPITRAN_CODE = "hin-Deva"

ITRANS_INDEP_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ee", "उ": "u", "ऊ": "oo", "ऋ": "ri",
    "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au", "ऑ": "o", "ऍ": "e",
}
ITRANS_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ee", "ु": "u", "ू": "oo", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॉ": "o", "ॅ": "e",
}
ITRANS_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh", "ष": "sh",
    "स": "s", "ह": "h",
    "क़": "q", "ख़": "kh", "ग़": "gh", "ज़": "z", "ड़": "r", "ढ़": "rh",
    "फ़": "f", "ळ": "l",
}
ITRANS_MISC = {
    "ं": "n", "ँ": "n", "ः": "h", "।": ".", "॥": ".",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}


def _convert_devanagari(
    text: str,
    vowels: Dict[str, str],
    matras: Dict[str, str],
    consonants: Dict[str, str],
    misc: Dict[str, str],
    schwa: str,
) -> str:
    out: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        ch = text[i]
        # Handle nukta consonant ligatures (e.g., क + \u093c)
        if i + 1 < n and text[i + 1] == "\u093c" and (ch + "\u093c") in consonants:
            ch = ch + "\u093c"
            i += 1

        if ch in consonants:
            base = consonants[ch]
            if i + 1 < n and text[i + 1] == "\u094d":  # virama / halant
                out.append(base)
                i += 2
                continue
            elif i + 1 < n and text[i + 1] in matras:
                out.append(base + matras[text[i + 1]])
                i += 2
                continue
            else:
                # Word-final schwa deletion
                end_of_word = (i + 1 == n) or not ("\u0900" <= text[i + 1] <= "\u097F")
                out.append(base if end_of_word else base + schwa)
        elif ch in vowels:
            out.append(vowels[ch])
        elif ch in misc:
            out.append(misc[ch])
        elif ch != "\u094d":
            out.append(ch)
        i += 1
    return "".join(out)


@lru_cache(maxsize=1)
def _epitran():
    try:
        installed = version("epitran")
    except PackageNotFoundError as exc:
        raise RuntimeError(f"G2P needs epitran=={EPITRAN_VERSION}: pip install -r requirements.txt") from exc
    if installed != EPITRAN_VERSION:
        raise RuntimeError(
            f"epitran {installed} is installed but the data was built with {EPITRAN_VERSION}; "
            "releases transcribe Hindi differently, so mixing them would break split parity."
        )
    import epitran

    return epitran.Epitran(EPITRAN_CODE)


def devanagari_to_ipa(text: str) -> str:
    """
    The project's only G2P: Epitran `hin-Deva`, pinned to EPITRAN_VERSION.

    Input is NFC-normalized. Epitran passes the danda through as Devanagari, so
    it is mapped to "."; nothing else is post-processed. Epitran
    deletes final schwas only at the end of its input, so passing whole sentences
    keeps them on most words. See "G2P defect" in CLAUDE.md.
    """
    ipa = _epitran().transliterate(unicodedata.normalize("NFC", text))
    return ipa.replace("\u0964", ".").replace("\u0965", ".")


def devanagari_to_roman(text: str) -> str:
    """Rule-based deterministic Devanagari -> ITRANS-style Romanized Hindi."""
    return _convert_devanagari(
        text, ITRANS_INDEP_VOWELS, ITRANS_MATRAS, ITRANS_CONSONANTS, ITRANS_MISC, schwa="a"
    )

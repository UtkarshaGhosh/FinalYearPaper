"""Devanagari G2P (IPA) and ITRANS-style romanization."""
from __future__ import annotations

from typing import Dict, List

IPA_INDEP_VOWELS = {
    "अ": "ə", "आ": "ɑː", "इ": "ɪ", "ई": "iː", "उ": "ʊ", "ऊ": "uː",
    "ऋ": "rɪ", "ए": "eː", "ऐ": "ɛː", "ओ": "oː", "औ": "ɔː",
    "ऑ": "ɒ", "ऍ": "ɛ",
}
IPA_MATRAS = {
    "ा": "ɑː", "ि": "ɪ", "ी": "iː", "ु": "ʊ", "ू": "uː", "ृ": "rɪ",
    "े": "eː", "ै": "ɛː", "ो": "oː", "ौ": "ɔː", "ॉ": "ɒ", "ॅ": "ɛ",
}
IPA_CONSONANTS = {
    "क": "k", "ख": "kʰ", "ग": "ɡ", "घ": "ɡʱ", "ङ": "ŋ",
    "च": "tʃ", "छ": "tʃʰ", "ज": "dʒ", "झ": "dʒʱ", "ञ": "ɲ",
    "ट": "ʈ", "ठ": "ʈʰ", "ड": "ɖ", "ढ": "ɖʱ", "ण": "ɳ",
    "त": "t̪", "थ": "t̪ʰ", "द": "d̪", "ध": "d̪ʱ", "न": "n",
    "प": "p", "फ": "pʰ", "ब": "b", "भ": "bʱ", "म": "m",
    "य": "j", "र": "r", "ल": "l", "व": "ʋ", "श": "ʃ", "ष": "ʂ",
    "स": "s", "ह": "ɦ",
    "क़": "q", "ख़": "x", "ग़": "ɣ", "ज़": "z", "ड़": "ɽ", "ढ़": "ɽʱ",
    "फ़": "f", "ळ": "ɭ",
}
IPA_MISC = {
    "ं": "n", "ँ": "̃", "ः": "h", "।": ".", "॥": ".",
    "०": "0", "१": "1", "२": "2", "३": "3", "४": "4",
    "५": "5", "६": "6", "७": "7", "८": "8", "९": "9",
}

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


def devanagari_to_ipa(text: str) -> str:
    """Rule-based deterministic Devanagari -> IPA G2P converter."""
    return _convert_devanagari(
        text, IPA_INDEP_VOWELS, IPA_MATRAS, IPA_CONSONANTS, IPA_MISC, schwa="ə"
    )


def devanagari_to_roman(text: str) -> str:
    """Rule-based deterministic Devanagari -> ITRANS-style Romanized Hindi."""
    return _convert_devanagari(
        text, ITRANS_INDEP_VOWELS, ITRANS_MATRAS, ITRANS_CONSONANTS, ITRANS_MISC, schwa="a"
    )

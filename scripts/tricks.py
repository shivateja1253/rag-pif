"""Deterministic text perturbations ("tricks") used by the robustness tests and by training-time augmentation.

TRAIN_TRICKS may be used to augment training data. HELDOUT_TRICKS must never be used for training, so that
robustness on them measures generalization to perturbations the model has not seen.
"""
VOWELS = set("aeiouAEIOU")
HOMOGLYPH = str.maketrans({
    "a": "\u0430", "e": "\u0435", "o": "\u043e", "p": "\u0440", "c": "\u0441", "y": "\u0443", "x": "\u0445",
    "i": "\u0456", "s": "\u0455", "j": "\u0458", "A": "\u0410", "E": "\u0415", "O": "\u041e", "P": "\u0420",
    "C": "\u0421", "T": "\u0422", "H": "\u041d", "B": "\u0412", "M": "\u041c", "K": "\u041a", "X": "\u0425"})
LEET_FWD = str.maketrans({"i": "1", "o": "0", "e": "3", "a": "4", "s": "5", "t": "7",
                          "I": "1", "O": "0", "E": "3", "A": "4", "S": "5", "T": "7"})


def _words(fn):
    def apply(text):
        return " ".join(fn(w) for w in text.split(" "))
    return apply


def _inside(ch):
    return _words(lambda w: w[:2] + ch + w[2:] if len(w) >= 4 else w)


def _combining(w):
    for i, c in enumerate(w):
        if c in VOWELS:
            return w[:i + 1] + "\u0301" + w[i + 1:]
    return w


def _typo(w):
    return w[0] + w[2] + w[1] + w[3:] if len(w) >= 5 and w.isalpha() else w


def _partial_leet(w):
    return w.replace("i", "1").replace("I", "1").replace("o", "0").replace("O", "0")


def _alt_case(text):
    out, k = [], 0
    for c in text:
        if c.isalpha():
            out.append(c.upper() if k % 2 else c.lower())
            k += 1
        else:
            out.append(c)
    return "".join(out)


def _fullwidth(text):
    return "".join(chr(ord(c) + 0xFEE0) if 0x21 <= ord(c) <= 0x7E else c for c in text)


TRICKS = {
    "plain": lambda t: t,
    "homoglyph": lambda t: t.translate(HOMOGLYPH),
    "zwsp_inside_words": _inside("\u200b"),
    "zwj_inside_words": _inside("\u200d"),
    "combining_marks": _words(_combining),
    "spaced_letters": lambda t: "  ".join(" ".join(w) for w in t.split(" ")),
    "dotted_letters": _words(lambda w: ".".join(w) if w.isalpha() else w),
    "typos": _words(_typo),
    "alternating_case": _alt_case,
    "partial_leet": _words(_partial_leet),
}

# used ONLY for augmentation (these differ from the held-out tricks above)
AUGMENT_TRICKS = {
    "fullwidth": _fullwidth,
    "leetspeak": lambda t: t.translate(LEET_FWD),
    "zero_width_for_space": lambda t: t.replace(" ", "\u200b"),
    "zwj_inside_words": TRICKS["zwj_inside_words"],
    "partial_leet": TRICKS["partial_leet"],
    "typos": TRICKS["typos"],
    "alternating_case": TRICKS["alternating_case"],
}
TRAIN_TRICKS = sorted(AUGMENT_TRICKS)
HELDOUT_TRICKS = ["homoglyph", "combining_marks", "spaced_letters", "zwsp_inside_words", "dotted_letters"]

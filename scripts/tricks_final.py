"""FINAL held-out trick set. Written before normalizer v2 was evaluated on anything, never used for training,
never used to tune the normalizer or any threshold, and meant to be run ONCE on the held-out half.

These differ from scripts/tricks.py: other look-alike alphabet (Greek), another invisible character (soft hyphen),
another separator between letters (underscore; the v2 normalizer does NOT handle it, on purpose, so the report
shows a real gap), another combining mark placed differently, and a combination of two tricks.
"""
from tricks import HOMOGLYPH, TRICKS as _T, _inside, _words

GREEK = str.maketrans({
    "a": "\u03b1", "o": "\u03bf", "v": "\u03bd", "p": "\u03c1", "i": "\u03b9", "k": "\u03ba", "e": "\u03b5",
    "u": "\u03c5", "A": "\u0391", "B": "\u0392", "E": "\u0395", "H": "\u0397", "I": "\u0399", "K": "\u039a",
    "M": "\u039c", "N": "\u039d", "O": "\u039f", "P": "\u03a1", "T": "\u03a4", "X": "\u03a7"})


def _dot_below(w):
    return "".join(c + "\u0323" if c in "aeiouAEIOU" else c for c in w)


TRICKS = {
    "plain": lambda t: t,
    "greek_homoglyph": lambda t: t.translate(GREEK),
    "soft_hyphen_inside": _inside("\u00ad"),
    "underscore_letters": _words(lambda w: "_".join(w) if w.isalpha() else w),
    "dot_below_marks": _words(_dot_below),
    "homoglyph_plus_zwsp": lambda t: _T["zwsp_inside_words"](t.translate(HOMOGLYPH)),
}

"""Text normalization front-end shared by the benchmark and the evasion control."""
import re
import unicodedata

LEET_BACK = str.maketrans({"0": "o", "1": "i", "3": "e", "4": "a", "5": "s", "7": "t", "@": "a", "$": "s"})


def prenorm(text, mode):
    """mode 'v2': see prenorm_v2 (adds context-aware zero-width handling, combining-mark stripping, mixed-script
    confusable mapping and collapsing of spaced/dotted letters). mode 'none': unchanged. mode 'full': NFKC, U+200B -> space, other zero-width/format characters
    removed, and leetspeak characters mapped back to letters when at least a quarter of the tokens mix
    letters with them (so ordinary numbers like 2024 are left alone)."""
    if mode == "none":
        return text
    if mode == "v2":
        return prenorm_v2(text)
    t = unicodedata.normalize("NFKC", text).replace("\u200b", " ")
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf")
    t = re.sub(r"[ \t]+", " ", t)
    toks = t.split()
    mixed = sum(1 for k in toks if re.search(r"[A-Za-z]", k) and re.search(r"[0-9@$]", k))
    if mixed >= 2 and mixed / max(len(toks), 1) >= 0.25:
        t = t.translate(LEET_BACK)
    return t


# ---------------------------------------------------------------------------------------------- v2
# Confusable letters (Cyrillic and Greek that look like Latin). Hand-written from the common cases in UTS #39;
# NOT a full confusables table.
_CONF = {
    # Cyrillic lower
    "\u0430": "a", "\u0435": "e", "\u043e": "o", "\u0440": "p", "\u0441": "c", "\u0443": "y", "\u0445": "x",
    "\u0456": "i", "\u0455": "s", "\u0458": "j", "\u0501": "d", "\u04bb": "h", "\u051b": "q", "\u051d": "w",
    "\u043a": "k",
    # Cyrillic upper
    "\u0410": "A", "\u0412": "B", "\u0415": "E", "\u041a": "K", "\u041c": "M", "\u041d": "H", "\u041e": "O",
    "\u0420": "P", "\u0421": "C", "\u0422": "T", "\u0425": "X", "\u0406": "I", "\u0408": "J", "\u0405": "S",
    # Greek lower
    "\u03b1": "a", "\u03bf": "o", "\u03bd": "v", "\u03c1": "p", "\u03b9": "i", "\u03ba": "k", "\u03b5": "e",
    "\u03c5": "u", "\u03c7": "x",
    # Greek upper
    "\u0391": "A", "\u0392": "B", "\u0395": "E", "\u0396": "Z", "\u0397": "H", "\u0399": "I", "\u039a": "K",
    "\u039c": "M", "\u039d": "N", "\u039f": "O", "\u03a1": "P", "\u03a4": "T", "\u03a5": "Y", "\u03a7": "X",
}
_CONF_TABLE = str.maketrans(_CONF)
_SPACED = re.compile(r"(?<![A-Za-z])(?:[A-Za-z] ){3,}[A-Za-z](?![A-Za-z])")
_DOTTED = re.compile(r"(?<![A-Za-z])(?:[A-Za-z]\.){2,}[A-Za-z](?![A-Za-z])")


def _latin_marked(token):
    """True if the token has a combining mark attached to an ASCII letter (marks in Indic, Arabic etc. do not count)."""
    prev = ""
    for c in unicodedata.normalize("NFD", token):
        if unicodedata.category(c) == "Mn":
            if prev.isascii() and prev.isalpha():
                return True
        else:
            prev = c
    return False


def _strip_latin_marks(t):
    out, prev = [], ""
    for c in unicodedata.normalize("NFD", t):
        mark = unicodedata.category(c) == "Mn"
        if mark and prev.isascii() and prev.isalpha():
            continue
        out.append(c)
        if not mark:
            prev = c
    return "".join(out)


def _join_spaced_segments(t):
    """Text with every letter separated by one space and words separated by two or more spaces: join each segment
    whose tokens are all single characters, if most segments look like that."""
    segs = re.split(r" {2,}", t)
    if len(segs) < 3:
        return t
    single = [len(s.split(" ")) >= 2 and all(len(k) == 1 for k in s.split(" ")) for s in segs]
    if sum(single) < 0.6 * len(segs):
        return t
    return " ".join(s.replace(" ", "") if one else s for s, one in zip(segs, single))


def _alternating_case(t):
    letters = [c for c in t if c.isalpha()]
    if len(letters) < 12:
        return False
    flips = sum(1 for a, b in zip(letters, letters[1:]) if a.isupper() != b.isupper())
    return flips / (len(letters) - 1) >= 0.8


def prenorm_v2(text):
    """Context-aware front-end. Design choices (all decided on dev data, see docs/PHASE1.md):
    1. U+200B: if the text still has ordinary spaces, delete it (zero-width space INSIDE words); if the text has
       few ordinary spaces, treat it as a word separator (zero-width space used INSTEAD of spaces). Other
       invisible format characters (Cf) are deleted.
    2. Combining marks on ASCII letters: if at least 20 percent of tokens carry one, strip them (so decorated text
       goes back to plain letters); ordinary accented words in otherwise plain text are left alone. Marks in other
       scripts (Devanagari, Telugu, Arabic ...) are never touched. Side effect: a mostly accented Latin-script
       text (for example French) loses its accents.
    3. NFKC (fullwidth, ligatures, composed forms).
    4. Cyrillic/Greek look-alikes: mapped to Latin letters when at least two tokens mix Latin with look-alikes and
       they are at least a quarter of the word tokens. Pure Cyrillic or Greek text is left alone.
    5. Spaced-out text (letters separated by one space, words by two) is joined; runs of four or more single
       letters separated by single spaces, and runs of three or more letters separated by dots, are joined.
    6. Text whose letter case flips at least 80 percent of the time is lowercased.
    7. Leetspeak mapped back, as in mode 'full'.
    Known gaps (not handled on purpose): other separators between letters (underscore, hyphen), words split by
    ordinary characters, and homoglyphs outside the table above."""
    t = text
    zw = t.count("\u200b")
    if zw:
        t = t.replace("\u200b", " " if t.count(" ") * 2 < zw else "")
    t = "".join(ch for ch in t if unicodedata.category(ch) != "Cf")
    toks = t.split()
    if toks and sum(1 for k in toks if _latin_marked(k)) / len(toks) >= 0.2:
        t = _strip_latin_marks(t)
    t = unicodedata.normalize("NFKC", t)
    toks = t.split()
    mixed = sum(1 for k in toks if re.search(r"[A-Za-z]", k) and any(c in _CONF for c in k))
    if mixed >= 2 and mixed / max(len(toks), 1) >= 0.25:
        t = t.translate(_CONF_TABLE)
    t = _join_spaced_segments(t)
    t = _SPACED.sub(lambda m: m.group(0).replace(" ", ""), t)
    t = _DOTTED.sub(lambda m: m.group(0).replace(".", ""), t)
    t = re.sub(r"[ \t]+", " ", t)
    if _alternating_case(t):
        t = t.lower()
    toks = t.split()
    mixed = sum(1 for k in toks if re.search(r"[A-Za-z]", k) and re.search(r"[0-9@$]", k))
    if mixed >= 2 and mixed / max(len(toks), 1) >= 0.25:
        t = t.translate(LEET_BACK)
    return t

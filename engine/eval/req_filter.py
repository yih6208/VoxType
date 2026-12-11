"""Request construction experiments (app side, evaluated in Python): send only the vocabulary terms and replacement
   rules that are relevant to this transcript instead of all of them.
   relevant_terms(text, uncertain, terms, replacements) -> terms
     a term is sent when (1) it already occurs in the transcript (case / spaces ignored), (2) it is a "maybe"
     candidate of an uncertain span, (3) it looks like a latin word or a 2-3 word latin chunk of the transcript
     (similar_terms: spelling similarity, >= 4 letters; off with similar=False), or (4) it is the target of a rule that is sent.
   relevant_rules(text, replacements) -> rules whose `from` occurs in the transcript (case / spaces ignored) or
     nearly occurs (difflib ratio >= 0.75 against a same-length window, latin `from` only; a Chinese `from` must
     occur exactly - similar-sounding Chinese spellings share no characters).
   Cost: microseconds per request for ~250 terms; no model needed."""
import re, difflib, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from server import term_candidates

key = lambda s: re.sub(r"\s+", "", s).lower()
LAT = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-_.]*")


def _latin_chunks(text: str) -> list[str]:
    words = LAT.findall(text)
    out = []
    for n in (1, 2, 3):
        for i in range(len(words) - n + 1):
            out.append(" ".join(words[i:i + n]))
    return out


def _near(needle: str, hay: str, ratio: float = 0.75) -> bool:
    n = len(needle)
    if n < 3 or not needle.isascii():
        return False
    for i in range(0, max(1, len(hay) - n + 1)):
        for w in (n - 1, n, n + 1):
            if difflib.SequenceMatcher(None, needle, hay[i:i + w]).ratio() >= ratio:
                return True
    return False


def relevant_rules(text: str, replacements: list) -> list:
    t = key(text)
    return [r for r in replacements if r.get("from") and (key(r["from"]) in t or _near(key(r["from"]), t))]


def similar_terms(chunk: str, terms: list, ratio: float = 0.8) -> list:
    """Stricter than server.term_candidates (which is meant for low-confidence spans): >= 4 letters, lengths
    within 30 %, difflib ratio >= 0.8 on letters / digits."""
    k = "".join(c for c in chunk.lower() if c.isascii() and c.isalnum())
    out = []
    if len(k) < 4:
        return out
    for t in terms:
        kt = "".join(c for c in t.lower() if c.isascii() and c.isalnum())
        if len(kt) < 4 or kt == k or abs(len(kt) - len(k)) > 0.3 * max(len(k), len(kt)):
            continue
        if difflib.SequenceMatcher(None, k, kt).ratio() >= ratio:
            out.append(t)
    return out


def relevant_terms(text: str, uncertain: list, terms: list, replacements: list = (), similar: bool = True) -> list:
    t, low = key(text), text.lower()
    want = set()
    for term in terms:
        k = key(term)
        if len(k) < 2:
            continue
        if not k.isascii():
            hit = k in t
        else:      # latin term: whole word(s), spaces optional ("menu bar" / "menubar")
            pat = r"\s*".join(re.escape(c) for c in k)
            hit = re.search(r"(?<![a-z0-9])" + pat + r"(?![a-z0-9])", low) is not None
        if hit:
            want.add(term)
    for u in uncertain or []:
        want.update(u.get("candidates") or [])
        want.update(term_candidates(u.get("text", ""), terms))
    if similar:
        for chunk in _latin_chunks(text):
            want.update(similar_terms(chunk, terms))
    for r in relevant_rules(text, list(replacements)):
        want.add(r["to"])
    return [x for x in terms if x in want]

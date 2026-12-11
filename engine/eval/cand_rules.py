"""Candidate rules for uncertain spans (server.term_candidates): the old rule and stricter variants, plus a study
   of what each rule suggests on every uncertain span we have (TTS, dataset dev / test samples, ASCEND, the user's
   history), counted against the reference text.
   .venv/bin/python eval/cand_rules.py            (study; needs the ASR caches in $DS_CACHE)
   A suggestion is "right" when the term occurs in the reference (letters / digits only, case-insensitive) and
   not in the ASR text; every other suggestion is "wrong" (the dataset sets contain none of the user's terms, so
   there every suggestion is wrong; the history has no reference: the final text is shown instead)."""
import difflib, json, os, re, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import server  # noqa: E402

key = lambda x: "".join(c for c in x.lower() if c.isascii() and c.isalnum())
LATW = re.compile(r"[A-Za-z0-9][A-Za-z0-9'\-_.]*")


def v1(span, terms, limit=3):
    """the rule of v0.3.1 (kept for comparison)"""
    k = key(span)
    if len(k) < 3:
        return []
    scored = []
    for t in terms:
        kt = key(t)
        if len(kt) < 2 or kt == k:
            continue
        r = difflib.SequenceMatcher(None, k, kt).ratio()
        if (kt in k or k in kt) and min(len(k), len(kt)) >= 3 and min(len(k), len(kt)) / max(len(k), len(kt)) >= 0.6:
            r = max(r, 0.8)
        if len(kt) <= 2 or abs(len(kt) - len(k)) > max(2, len(k) // 2):
            r -= 0.2
        if r >= 0.65:
            scored.append((r, t))
    scored.sort(key=lambda x: -x[0])
    out = []
    for _, t in scored:
        if t not in out:
            out.append(t)
    return out[:limit]


def _prefix(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[n] == b[n]:
        n += 1
    return n


def make(ratio=0.8, prefix_ratio=0.65, prefix=3, first=True, words=True, contain=True, maxdiff=0.3, minlen=3,
         limit=3, skip_present=True, cratio=0.6):
    """Stricter rule. Units: the whole span (letters / digits only) and, with words, each latin word of it.
    A term matches a unit when both have >= minlen letters, lengths differ by <= maxdiff of the longer, and
      (same first letter or not first) and (ratio >= `ratio` or (common prefix >= `prefix` and ratio >= prefix_ratio)),
      or (contain) the unit is inside the term (cap -> pcap) with lengths within 0.6.
    skip_present: a term that already is a word of the span (or the whole span) is not suggested."""
    def f(span, terms, limit=limit):
        units = [key(span)] + ([key(w) for w in LATW.findall(span)] if words else [])
        units = [u for i, u in enumerate(units) if len(u) >= minlen and u not in units[:i]]
        if not units:
            return []
        words_ = {key(w) for w in LATW.findall(span)} | {key(span)}
        scored = []
        for n, t in enumerate(terms):
            kt = key(t)
            if len(kt) < minlen or (skip_present and kt in words_):
                continue
            best = 0.0
            for u in units:
                if abs(len(u) - len(kt)) > maxdiff * max(len(u), len(kt)):
                    if not (contain and u in kt and len(u) / len(kt) >= cratio):
                        continue
                r = difflib.SequenceMatcher(None, u, kt).ratio()
                ok = (not first or u[0] == kt[0]) and (r >= ratio or (_prefix(u, kt) >= prefix and r >= prefix_ratio))
                if contain and u in kt and len(u) / len(kt) >= cratio:
                    ok, r = True, max(r, 0.8)
                if ok:
                    best = max(best, r)
            if best:
                scored.append((-best, n, t))
        scored.sort()
        out = []
        for _, _, t in scored:
            if t not in out:
                out.append(t)
        return out[:limit]
    return f


RULES = {
    "v1": v1,
    "r08": make(first=False, prefix=99, words=False, contain=False, minlen=4),          # req_filter.similar_terms
    "r08_3": make(first=False, prefix=99, words=False, contain=False),
    "r08c": make(first=False, prefix=99, words=False),
    "F": make(words=False),
    "FW": make(),
    "FW2": make(limit=2),
    "FW75": make(ratio=0.75),
    "FWnc": make(contain=False),
    "FWd4": make(maxdiff=0.4),
    "FWp0": make(prefix=99),
    "W": make(first=False),
    "FWc75": make(cratio=0.75),
    "FWc75p4": make(cratio=0.75, prefix=4),
}


def sources():
    """(source, ref or None, asr text, final text or None, span text) for every uncertain span we have."""
    sys.path.insert(0, os.path.dirname(__file__))
    from ds_common import sample_spec, ref_of, CACHE, jload
    here = os.path.dirname(__file__)
    truth = [l.strip() for l in open(f"{here}/tts_sentences.txt") if l.strip()]
    for i, a in enumerate(jload(f"{CACHE}/asr_tts.json", [])):
        for u in a["uncertain"]:
            yield "tts", truth[i], a["text"], None, u["text"]
    for spec in ("ml2021:dev:300", "talcs:dev:200", "ml2021:test:250:20261210:250+250@20261209@250", "talcs:test:150:20261210:150+150@20261209@150",
                 "ascend:test:250:20261208"):
        try:
            name, split, items = sample_spec(spec)
        except Exception:
            continue
        asr = jload(f"{CACHE}/asr_{name}_{split}.json", {})
        for it in items:
            a = asr.get(f"{it['id']}|T")
            if a:
                for u in a["uncertain"]:
                    yield f"{name}_{split}", it["ref"], a["text"], None, u["text"]
    hist = os.path.expanduser("~/Library/Application Support/VoxType/history.json")
    for it in jload(hist, []):
        for u in it.get("uncertain") or []:
            m = re.match(r"(.*) \(([\d.]+)\)$", u)
            yield "history", None, it["raw"], it["text"], m.group(1) if m else u


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(__file__))
    from ds_common import app_vocab
    terms = [t.strip() for t in app_vocab()[1]["terms"] if t.strip()]
    rows = list(sources())
    names = sys.argv[1].split(",") if len(sys.argv) > 1 else list(RULES)
    print(f"{len(rows)} spans, {len(terms)} terms")
    srcs = sorted({r[0] for r in rows})
    print(f"{'rule':7} " + " ".join(f"{s[:12]:>14}" for s in srcs) + "   (spans with a suggestion: right/wrong terms)")
    for nm in names:
        f = RULES[nm]
        cells = []
        for s in srcs:
            right = wrong = sp = 0
            for src, ref, asr, final, span in rows:
                if src != s:
                    continue
                c = f(span, terms)
                sp += bool(c)
                for t in c:
                    if ref is not None and key(t) in key(ref) and key(t) not in key(asr):
                        right += 1
                    else:
                        wrong += 1
            cells.append(f"{sp:3} {right:2}/{wrong:<3}")
        print(f"{nm:7} " + " ".join(f"{c:>14}" for c in cells))
    if "-v" in sys.argv:
        for src, ref, asr, final, span in rows:
            out = {nm: RULES[nm](span, terms) for nm in names}
            if any(out.values()):
                print(f"{src:12} {span!r:22} " + "  ".join(f"{nm}:{','.join(c) or '-'}" for nm, c in out.items())
                      + f"   | {ref or final}")

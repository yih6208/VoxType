"""Shared helpers for the real-speech dataset evals (~/datasets/code-switch-asr): sampling consecutive utterances,
   MER scoring, the app-like LLM request.
   Sets: ml2021 (Traditional, NTU ML2021 lectures, code-switch) and talcs (Simplified, 1-on-1 English lessons).
   An item is {"set", "id", "wav", "ref", "prev": [ids of the 1-2 utterances spoken just before, oldest first]}.
   ML2021: same lecture, index-1 / index-2 (truly consecutive). TALCS: the same session's previous labelled
   utterances (session = id without the last _N; the labelled utterances of a session are sparse)."""
import json, os, random, re, sys, functools
ROOT = os.path.expanduser("~/datasets/code-switch-asr")
APP = os.path.expanduser("~/Library/Application Support/VoxType/")
CACHE = os.environ.get("DS_CACHE", "/tmp/voxtype_ds")   # ASR / LLM caches (big, not committed)
os.makedirs(CACHE, exist_ok=True)


@functools.lru_cache(None)
def load_set(name: str, split: str) -> dict:
    """{id: (wav, ref)} plus order list, in spoken order."""
    rows = []
    if name == "ascend":   # ASCEND test (Hong Kong Mandarin-English conversation), utterances >= 1.5 s
        d = f"{ROOT}/ascend"
        for line in open(f"{d}/{split}/transcripts.tsv", encoding="utf-8").read().splitlines()[1:]:
            p = line.split("\t")
            if len(p) >= 5 and p[0] and float(p[4]) >= 1.5:
                rows.append((p[0], f"{d}/{p[1]}", p[2], p[3]))
        return rows
    if name == "ml2021":
        d = f"{ROOT}/ml2021/{split}"
        for line in open(f"{d}/transcripts.tsv", encoding="utf-8").read().splitlines()[1:]:
            p = line.split("\t")
            if len(p) >= 3 and p[0]:
                rows.append((p[0], p[1], p[2]))
    else:
        d = f"{ROOT}/talcs/TALCS_corpus/{'dev_set' if split == 'dev' else 'test_set'}"
        for line in open(f"{d}/label.txt", encoding="utf-8").read().splitlines():
            i, _, text = line.partition(" ")
            if i:
                rows.append((i, f"{d}/wav/{i}.wav", text))
    return rows


def session(name: str, uid: str) -> tuple[str, int]:
    if name == "ml2021":
        n, _, lec = uid.partition("-")
        return lec, int(n)
    s, _, n = uid.rpartition("_")
    return s, int(n)


def sample(name: str, split: str, n: int, seed: int = 20261208, need_prev: int = 2) -> list[dict]:
    """n random utterances that have `need_prev` earlier utterances of the same lecture / session."""
    rows = load_set(name, split)
    if name == "ascend":   # no context: 200 mixed + 50 Chinese-only utterances (same sample as Experiments/qwen3-asr)
        out = []
        for lang, k in (("mixed", n * 4 // 5), ("zh", n - n * 4 // 5)):
            pool = sorted(r for r in rows if r[3] == lang)
            out += [{"set": name, "split": split, "id": r[0], "wav": r[1], "ref": r[2], "prev": []}
                    for r in random.Random(seed).sample(pool, k)]
        return out
    by = {}
    for uid, wav, ref in rows:
        s, k = session(name, uid)
        by.setdefault(s, []).append((k, uid, wav, ref))
    pool = []
    for s, items in by.items():
        items.sort()
        for j in range(need_prev, len(items)):
            k, uid, wav, ref = items[j]
            if name == "ml2021" and items[j - need_prev][0] != k - need_prev:
                continue   # not consecutive
            pool.append({"set": name, "split": split, "id": uid, "wav": wav, "ref": ref,
                         "prev": [items[j - m][1] for m in range(need_prev, 0, -1)]})
    rnd = random.Random(seed)
    pool.sort(key=lambda x: x["id"])
    return rnd.sample(pool, min(n, len(pool)))


def sample_spec(spec: str) -> tuple[str, str, list[dict]]:
    """"name:split:n[:seed[:exclude]]" -> (name, split, items). A seed other than the round-1 default draws a
    fresh sample; exclude removes earlier samples from the pool first (so a fresh test sample shares nothing with
    them): "+"-separated, each "N" (the round-1 sample: default seed, N items) or "N@SEED[@EXCL_N]" (the sample of
    spec name:split:N:SEED[:EXCL_N]), e.g. 150+150@20261209@150 = the round-1 and round-2 test samples."""
    p = spec.split(":")
    name, split, n = p[0], p[1], int(p[2])
    if len(p) < 4:
        return name, split, sample(name, split, n)
    seed = int(p[3])
    if name == "ascend":
        return name, split, sample(name, split, n, seed)
    excl = set()
    for e in (p[4].split("+") if len(p) > 4 else []):
        q = e.split("@")
        if len(q) == 1:
            excl |= {it["id"] for it in sample(name, split, int(q[0]))}
        else:
            excl |= {it["id"] for it in sample_spec(":".join([name, split] + q))[2]}
    rows = sample(name, split, 10 ** 6, seed)
    return name, split, [it for it in rows if it["id"] not in excl][:n]


def ref_of(name: str, split: str) -> dict:
    return {r[0]: (r[1], r[2]) for r in load_set(name, split)}


# ---- MER: CJK characters + English words (digits as words), Simplified/Traditional normalized (OpenCC t2s) ----
@functools.lru_cache(None)
def _t2s():
    import opencc
    return opencc.OpenCC("t2s")


TOK = re.compile(r"[a-z0-9']+|[\u3400-\u9fff\uf900-\ufaff]")


def tokens(s: str) -> list[str]:
    s = _t2s().convert(s).lower().replace("’", "'")
    return [t.strip("'") for t in TOK.findall(s) if t.strip("'")]


def edits(ref: str, hyp: str) -> tuple[int, int]:
    r, h = tokens(ref), tokens(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def mer(pairs) -> float:
    e = n = 0
    for ref, hyp in pairs:
        a, b = edits(ref, hyp); e += a; n += b
    return e / max(n, 1)


# cMER: "cleanup-aware" MER. The references are verbatim (fillers, stutters, repeated words), which the cleanup
# removes by design; cMER drops filler tokens (and 就是 / 那个) and collapses immediate repetitions (1-4 token n-grams) in BOTH
# reference and hypothesis, so it counts wrong / missing content only. Same normalization for ASR and LLM output.
FILLERS = set("嗯 呃 啊 哦 喔 哈 欸 诶 唉 额 噢 嘛 呀 啦 哎 吧 呢 um uh er hmm".split())


FILLER_PAIRS = {("就", "是"), ("那", "个")}   # 就是 / 那個: fillers the prompt removes (t2s form)


def ctokens(s: str) -> list[str]:
    t, raw = [], [x for x in tokens(s) if x not in FILLERS]
    i = 0
    while i < len(raw):
        if i + 1 < len(raw) and (raw[i], raw[i + 1]) in FILLER_PAIRS:
            i += 2; continue
        t.append(raw[i]); i += 1
    changed = True
    while changed:
        changed = False
        for n in (4, 3, 2, 1):
            i = 0
            while i + 2 * n <= len(t):
                if t[i:i + n] == t[i + n:i + 2 * n]:
                    del t[i + n:i + 2 * n]; changed = True
                else:
                    i += 1
    return t


def cedits(ref: str, hyp: str) -> tuple[int, int]:
    r, h = ctokens(ref), ctokens(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
            prev, d[j] = d[j], cur
    return d[len(h)], len(r)


def cmer(pairs) -> float:
    e = n = 0
    for ref, hyp in pairs:
        a, b = cedits(ref, hyp); e += a; n += b
    return e / max(n, 1)


# ---- the app's request (see audit_cases.py) ----
def app_vocab():
    v = json.load(open(APP + "vocabulary.json"))
    S = json.load(open(APP + "settings.json"))
    seen, llm_terms = set(), []
    for t in [t.strip() for t in v["terms"]] + [r["to"].strip() for r in v["replacements"]]:
        if t and t.lower() not in seen:
            seen.add(t.lower()); llm_terms.append(t)
    asr_terms = "、".join(t.strip() for t in v["terms"] if t.strip())
    return S, v, llm_terms, asr_terms


def jload(path, default):
    try:
        return json.load(open(path))
    except Exception:
        return default


def jsave(path, obj):
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"), ensure_ascii=False)
    os.replace(tmp, path)


# ---- error classes of a "made worse" LLM output (vs the raw ASR text), see ds_classify.py ----
LATIN = re.compile(r"[a-z][a-z0-9'\-]*")


def classify(ref: str, asr: str, out: str, terms) -> str:
    """pull: a vocabulary term appears in the output that is in neither the ASR text nor the reference.
    translation: English words of the ASR text that are in the reference are gone and the output has more CJK
    characters (or the reverse: Chinese turned into English).  drop / add: the output is clearly shorter / longer
    in content tokens.  rewrite: anything else (synonyms, reordering, wrong 'fix' of a correct word)."""
    lo = lambda s: s.lower()
    a, o, r = lo(asr), lo(out), lo(ref)
    for t in terms:
        tl = t.lower()
        if len(tl) >= 2 and tl in o and tl not in a and tl not in r:
            return "pull"
    ta, to_, tr = ctokens(asr), ctokens(out), ctokens(ref)
    en = lambda ts: [x for x in ts if LATIN.fullmatch(x)]
    cjk = lambda ts: [x for x in ts if not LATIN.fullmatch(x)]
    lost = [x for x in en(ta) if x in tr and x not in to_]
    if lost and len(cjk(to_)) > len(cjk(ta)):
        return "translation"
    gained = [x for x in en(to_) if x not in ta and x not in tr]
    if gained and len(cjk(to_)) < len(cjk(ta)):
        return "translation"
    if len(to_) <= len(ta) - 2:
        return "drop"
    if len(to_) >= len(ta) + 2:
        return "add"
    return "rewrite"

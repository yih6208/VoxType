"""Score ASR runs on an item set: MER / cMER per subset, better / worse vs a baseline run (per item, MER edits),
   error classes from the token alignment against the reference.
   .venv-tools/bin/python Experiments/qwen3-asr/score.py ITEMS BASE_TAG TAG [TAG ...] [--json OUT] [--examples N]
   TAG = a file name in $QW_WORK/runs without .json (e.g. breeze__q8__zh-T, mlxaudio__Qwen3-ASR-1.7B-8bit__zh-T).
   MER / cMER: engine/eval/ds_common (CJK chars + English words, t2s-normalized; cMER drops fillers / repetitions).
   Error classes (counts of reference-aligned edit operations, summed over items):
     en      edits that involve an English word (substitution / deletion / insertion of a Latin token)
     homo    CJK -> CJK substitutions with the same toneless pinyin (homophones)
     cjk     other CJK substitutions
     del     deletions (reference token missing), ins = insertions
     halluc  items with an insertion run of >= 6 tokens or a hypothesis > 1.5x + 4 the reference length
     empty   items with an empty hypothesis but a non-empty reference
     script  items whose final text is not in the expected script (tw: simplified-only chars left; cn: traditional)
     num     edits involving a digit or a Chinese numeral character (0.2 vs 零點二: inverse text normalization)
     lMER    lenient MER: runs of single Latin letters joined in reference and hypothesis ("S T" = "st",
             "A P I" = "api"), so letter-spelling style is not counted
     terms   vocabulary terms in the references that the hypothesis writes exactly (case-insensitive, spaces removed)"""
import json, os, re, sys, collections, functools
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402
import ds_common as D  # noqa: E402
from pypinyin import lazy_pinyin  # noqa: E402

args = [a for a in sys.argv[1:] if not a.startswith("--")]
opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
jout, nex = opt("--json"), int(opt("--examples", 0))
if jout: args.remove(jout)
if "--examples" in sys.argv: args.remove(opt("--examples"))
items_name, base_tag, tags = args[0], args[1], args[1:]
its = json.load(open(items_name if items_name.endswith(".json") else f"{Q.WORK}/items_{items_name}.json"))
LAT = re.compile(r"[a-z0-9'][a-z0-9'\-]*")


def run(tag):
    return json.load(open(f"{Q.WORK}/runs/{tag}.json"))


@functools.lru_cache(None)
def _cc(c):
    import opencc
    return opencc.OpenCC(c)


def align(r, h):
    n, m = len(r), len(h)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1): d[i][0] = i
    for j in range(m + 1): d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (r[i - 1] != h[j - 1]))
    ops, i, j = [], n, m
    while i or j:
        if i and j and d[i][j] == d[i - 1][j - 1] + (r[i - 1] != h[j - 1]):
            if r[i - 1] != h[j - 1]: ops.append(("S", r[i - 1], h[j - 1]))
            i, j = i - 1, j - 1
        elif i and d[i][j] == d[i - 1][j] + 1:
            ops.append(("D", r[i - 1], None)); i -= 1
        else:
            ops.append(("I", None, h[j - 1])); j -= 1
    return ops[::-1]


NUMCH = set("0123456789零〇一二两兩三四五六七八九十百千万萬点點")


def ltokens(s):
    t, out = D.tokens(s), []
    for x in t:
        if len(x) == 1 and x.isascii() and x.isalpha() and out and out[-1].isascii() and out[-1].isalpha() and getattr(ltokens, "_prev1", False):
            out[-1] += x
        else:
            out.append(x)
        ltokens._prev1 = len(x) == 1 and x.isascii() and x.isalpha()
    ltokens._prev1 = False
    return out


def lmer(pairs):
    e = n = 0
    for ref, hyp in pairs:
        r, h = ltokens(ref), ltokens(hyp)
        e += sum(1 for _ in align(r, h)); n += len(r)
    return e / max(n, 1)


def classes(ref, hyp, script, text):
    r, h = D.tokens(ref), D.tokens(hyp)
    ops = align(r, h)
    c = collections.Counter()
    run_ins = best = 0
    for o, a, b in ops:
        if o == "I":
            run_ins += 1; best = max(best, run_ins)
        else:
            run_ins = 0
        lat = (a and LAT.fullmatch(a)) or (b and LAT.fullmatch(b))
        if lat: c["en"] += 1
        if (a and any(ch in NUMCH for ch in a)) or (b and any(ch in NUMCH for ch in b)): c["num"] += 1
        if o == "S" and not lat:
            c["homo" if lazy_pinyin(a) == lazy_pinyin(b) else "cjk"] += 1
        elif o == "D": c["del"] += 1
        elif o == "I": c["ins"] += 1
    if r and (best >= 6 or len(h) > 1.5 * len(r) + 4): c["halluc"] += 1
    if r and not h: c["empty"] += 1
    if text:
        if script == "tw" and _cc("s2t").convert(text) != text: c["script"] += 1
        if script == "cn" and _cc("t2s").convert(text) != text: c["script"] += 1
    return c


TERMS = [t for t in Q.terms_all() if len(t) >= 2]
key = lambda s: re.sub(r"\s+", "", s.lower())


def terms_hit(ref, hyp):
    kr, kh = key(ref), key(hyp)
    present = [t for t in TERMS if key(t) in kr and not any(key(t) in key(u) and key(t) != key(u) and key(u) in kr for u in TERMS)]
    return len(present), sum(key(t) in kh for t in present)


base = run(base_tag)
res = {}
subsets = [s for s in ("ml2021", "talcs", "tts", "ascend") if any(it["set"] == s for it in its)] + ["all"]
print(f"{items_name}: n={len(its)}  base={base_tag}")
for tag in tags:
    R = run(tag)
    row = {}
    for s in subsets:
        sub = [it for it in its if (s == "all" or it["set"] == s) and it["key"] in R and it["key"] in base]
        if not sub: continue
        hyp = lambda it: R[it["key"]]["text"]
        m = D.mer((it["ref"], hyp(it)) for it in sub)
        cm = D.cmer((it["ref"], hyp(it)) for it in sub)
        better = worse = 0
        cls = collections.Counter()
        tp = th = 0
        for it in sub:
            e1, e0 = D.edits(it["ref"], hyp(it))[0], D.edits(it["ref"], base[it["key"]]["text"])[0]
            better += e1 < e0; worse += e1 > e0
            cls += classes(it["ref"], hyp(it), it["script"], hyp(it))
            a, b = terms_hit(it["ref"], hyp(it)); tp += a; th += b
        ms = sorted(R[it["key"]].get("ms", 0) for it in sub)
        lm = lmer((it["ref"], hyp(it)) for it in sub)
        row[s] = {"n": len(sub), "mer": round(m, 4), "cmer": round(cm, 4), "lmer": round(lm, 4), "better": better, "worse": worse,
                  "classes": dict(cls), "terms": [th, tp], "missing": len([it for it in its if (s == "all" or it["set"] == s)]) - len(sub)}
    res[tag] = row
    print(f"  {tag}")
    for s, x in row.items():
        c = x["classes"]
        print(f"    {s:7} n={x['n']:3} MER {x['mer']:6.2%} cMER {x['cmer']:6.2%} lMER {x['lmer']:6.2%}  vs base +{x['better']}/-{x['worse']}"
              f"  en {c.get('en',0)} homo {c.get('homo',0)} cjk {c.get('cjk',0)} del {c.get('del',0)} ins {c.get('ins',0)} num {c.get('num',0)}"
              f" halluc {c.get('halluc',0)} empty {c.get('empty',0)} script {c.get('script',0)} terms {x['terms'][0]}/{x['terms'][1]}")
if nex:
    R = run(tags[-1])
    diffs = [(D.edits(it["ref"], R[it["key"]]["text"])[0] - D.edits(it["ref"], base[it["key"]]["text"])[0], it)
             for it in its if it["key"] in R and it["key"] in base]
    diffs.sort(key=lambda x: x[0])
    for label, part in (("better", diffs[:nex]), ("worse", diffs[::-1][:nex])):
        print(f"\n{label} ({tags[-1]} vs {base_tag}):")
        for dlt, it in part:
            print(f"  [{dlt:+d}] {it['key']}\n     ref:  {it['ref']}\n     base: {base[it['key']]['text']}\n     run:  {R[it['key']]['text']}")
if jout:
    json.dump(res, open(jout, "w"), ensure_ascii=False, indent=1)

"""Offline: an app-side guard against rewrites. The reply's <check> pairs say what the LLM meant to fix; if the
   result differs from "transcript + those fixes" by more than K content tokens (fillers / repeats / punctuation
   ignored, ds_common.ctokens), fall back to "transcript + those fixes" (the app would then paste the transcript
   with the listed fixes, without the LLM's punctuation).
   .venv/bin/python eval/ds_guard.py VARIANT [subs]"""
import sys, re, statistics
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import _baseline_server as base
from ds_common import cmer, mer, ctokens, jload, ref_of, CACHE


def lev(a, b):
    d = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(b) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (a[i - 1] != b[j - 1])); prev, d[j] = d[j], cur
    return d[len(b)]


def expected(text, full, result):
    applied, fixed = base.parse_corrections(full, text, result, [])
    out = text
    for p in applied + fixed:
        a, _, b = p.partition(" => ")
        if a in out:
            out = out.replace(a, b)
        else:   # spacing differs: match ignoring spaces
            loc = base.locate_ignoring_spaces(out, a)
            if loc:
                out = out.replace(loc, b)
    return out


def guarded(text, o, k):
    if not text:
        return o[0], False
    exp = expected(text, o[2], o[0])
    if lev(ctokens(o[0]), ctokens(exp)) > k:
        return exp, True
    return o[0], False


if __name__ == "__main__":
    var = sys.argv[1]
    subs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ml2021_dev", "talcs_dev"]
    llm = jload(f"{CACHE}/llm_{var}.json", {})
    for sub in subs:
        parts = sub.split("@")[0].split("_")
        name, split, cond = parts[0], parts[1], parts[2] if len(parts) > 2 else "T"
        asr = jload(f"{CACHE}/asr_{name}_{split}.json", {}); refs = ref_of(name, split)
        rows = {}
        for key, o in llm.items():
            s, uid, r = key.rsplit("|", 2)
            if s == sub:
                rows.setdefault(int(r), []).append((refs[uid][1], asr[f"{uid}|{cond}"]["text"], o))
        if not rows:
            continue
        c0 = cmer((ref, a) for ref, a, _ in rows[min(rows)])
        print(f"{var} {sub} runs={len(rows)} n={len(rows[min(rows)])}  ASR cMER {c0:.2%}")
        for k in (None, 0, 1, 2, 3, 5):
            cm, fb = [], []
            for rs in rows.values():
                outs = [(ref, guarded(a, o, k) if k is not None else (o[0], False)) for ref, a, o in rs]
                cm.append(cmer((ref, g[0]) for ref, g in outs)); fb.append(sum(g[1] for _, g in outs) / len(outs))
            print(f"  K={k!s:4} fallback {statistics.mean(fb):5.1%}  cMER {statistics.mean(cm):.2%} [{min(cm):.2%}-{max(cm):.2%}]")

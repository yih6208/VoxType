"""Classify the dataset items an LLM variant made worse / better than the raw ASR (cMER edits), from the
   prompt_sweep.py caches.   .venv/bin/python eval/ds_classify.py VARIANT [sub,...] [--show N]
   sub = ml2021_dev / talcs_dev / ... (the cache key prefix); classes: see ds_common.classify."""
import sys, collections, json
sys.path.insert(0, "eval")
from ds_common import cedits, classify, app_vocab, jload, CACHE, sample

var = sys.argv[1]
subs = sys.argv[2].split(",") if len(sys.argv) > 2 and not sys.argv[2].startswith("--") else None
show = int(sys.argv[sys.argv.index("--show") + 1]) if "--show" in sys.argv else 0
S, v, llm_terms, _ = app_vocab()
llm = jload(f"{CACHE}/llm_{var}.json", {})
asr = {}
cnt, ex = collections.Counter(), collections.defaultdict(list)
for key, out in llm.items():
    if key.startswith(("set:", "tts:")):
        continue
    sub, uid, r = key.rsplit("|", 2)
    if subs and sub not in subs:
        continue
    parts = sub.split("@")[0].split("_")
    name, split = parts[:2]
    cond = parts[2] if len(parts) > 2 else "T"
    if (name, split) not in asr:
        asr[(name, split)] = jload(f"{CACHE}/asr_{name}_{split}.json", {})
        from ds_common import ref_of
        asr[(name, split, "ref")] = ref_of(name, split)
    a = asr[(name, split)].get(f"{uid}|{cond}")
    ref = asr[(name, split, "ref")][uid][1]
    e1, e0 = cedits(ref, out[0])[0], cedits(ref, a["text"])[0]
    if e1 > e0:
        k = classify(ref, a["text"], out[0], llm_terms)
        cnt["worse:" + k] += 1
        ex[k].append((ref, a["text"], out[0]))
    elif e1 < e0:
        cnt["better"] += 1
print(var, dict(sorted(cnt.items())))
for k, xs in ex.items():
    for ref, a, o in xs[:show]:
        print(f"[{k}]\n  REF {ref}\n  ASR {a}\n  OUT {o}")

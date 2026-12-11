"""Offline: what would skipping the LLM step do? From prompt_sweep.py caches, replace the LLM output by the raw
   ASR text for items matching a gate and recompute cMER / MER.
   .venv/bin/python eval/ds_gate.py VARIANT [subs]     subs default ml2021_dev,talcs_dev
   Gates: none (always LLM), no uncertain span, no span below 0.3, no span and <= N content tokens, always ASR.
   Caveat: a skipped dictation also gets no punctuation / filler removal (cMER ignores fillers, MER does not)."""
import sys, statistics
sys.path.insert(0, "eval")
from ds_common import cmer, mer, ctokens, jload, ref_of, CACHE

var = sys.argv[1]
subs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["ml2021_dev", "talcs_dev"]
llm = jload(f"{CACHE}/llm_{var}.json", {})
GATES = {
    "always LLM": lambda a: False,
    "skip: no span": lambda a: not a["uncertain"],
    "skip: no span <0.3": lambda a: not any(u["p"] < 0.3 for u in a["uncertain"]),
    "skip: no span & <=8 tok": lambda a: not a["uncertain"] and len(ctokens(a["text"])) <= 8,
    "skip: no span & <=15 tok": lambda a: not a["uncertain"] and len(ctokens(a["text"])) <= 15,
    "always ASR": lambda a: True,
}
for sub in subs:
    parts = sub.split("@")[0].split("_")
    name, split, cond = parts[0], parts[1], parts[2] if len(parts) > 2 else "T"
    asr = jload(f"{CACHE}/asr_{name}_{split}.json", {}); refs = ref_of(name, split)
    rows = {}
    for k, o in llm.items():
        s, uid, r = k.rsplit("|", 2)
        if s == sub:
            rows.setdefault(int(r), []).append((refs[uid][1], asr[f"{uid}|{cond}"], o[0]))
    if not rows:
        continue
    print(f"{var} {sub} runs={len(rows)} n={len(rows[0])}")
    for g, f in GATES.items():
        cm = [cmer((ref, a["text"] if f(a) else o) for ref, a, o in rs) for rs in rows.values()]
        mm = [mer((ref, a["text"] if f(a) else o) for ref, a, o in rs) for rs in rows.values()]
        frac = sum(f(a) for _, a, _ in rows[0]) / len(rows[0])
        print(f"  {g:26} skipped {frac:5.1%}  cMER {statistics.mean(cm):.2%} [{min(cm):.2%}-{max(cm):.2%}]"
              f"  MER {statistics.mean(mm):.2%}")

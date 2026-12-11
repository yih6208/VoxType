"""Uncertain spans of a run stored with per-char probabilities (qwen_run.py variant ...-s) at another threshold.
   .venv-tools/bin/python Experiments/qwen3-asr/rethresh.py TAG THRESHOLD   -> runs/TAG@THRESHOLD.json (same text)"""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402
from server import term_candidates  # noqa: E402

tag, th = sys.argv[1], float(sys.argv[2])
R = json.load(open(f"{Q.WORK}/runs/{tag}.json"))
items = {it["key"]: it for it in json.load(open(f"{Q.WORK}/items_all.json"))}
out = {}
for k, r in R.items():
    unc = Q.uncertain_spans([tuple(x) for x in r.get("stream", [])], r["raw"], threshold=th) if r["raw"] else []
    for u in unc:
        u["candidates"] = term_candidates(u["text"], Q.terms_all())
        u["text"] = Q.common.convert(u["text"], items[k]["script"])
    out[k] = {**{a: b for a, b in r.items() if a != "stream"}, "uncertain": unc}
json.dump(out, open(f"{Q.WORK}/runs/{tag}@{th}.json", "w"), ensure_ascii=False)
print(tag, th, sum(len(r["uncertain"]) for r in out.values()), "spans")

"""Swift post-processing parity: mwbench --post output (Swift joinText / uncertainSpans / termCandidates on the raw text)
vs common.postprocess (= server.py) applied to the same Swift decode.   post_parity.py RUN.jsonl"""
import json, sys
from common import read_run, postprocess, asr_terms, WORK

items = {it["id"]: it for it in json.load(open(f"{WORK}/items.json"))}
terms = [x for x in asr_terms().split("、") if x]
_, run = read_run(sys.argv[1])
bad = n = 0
for i, r in run.items():
    py = postprocess(r, "none", terms)            # no OpenCC: compare the raw text / spans
    sw = r["post"]
    n += 1
    if sw["raw"] != py["raw"] or sw["uncertain"] != py["uncertain"]:
        bad += 1
        print(i, "\n  swift ", sw, "\n  python", {"raw": py["raw"], "uncertain": py["uncertain"]})
print(f"post-processing mismatches: {bad}/{n}; spans {sum(len(r['post']['uncertain']) for r in run.values())}, "
      f"with candidates {sum(1 for r in run.values() for u in r['post']['uncertain'] if u['candidates'])}")

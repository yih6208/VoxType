"""Uncertain-span quality per ASR run: spans per item, share of items with spans, precision (span text not found in
   the reference = the span marks a real error) and recall (share of erroneous items that have a span).
   .venv-tools/bin/python Experiments/qwen3-asr/spans.py ITEMS TAG [TAG ...]"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402
import ds_common as D  # noqa: E402

its = json.load(open(f"{Q.WORK}/items_{sys.argv[1]}.json"))
norm = lambda s: "".join(D.tokens(s))
out = {}
for tag in sys.argv[2:]:
    R = json.load(open(f"{Q.WORK}/runs/{tag}.json"))
    sel = [it for it in its if it["key"] in R]
    spans = [(it, u) for it in sel for u in R[it["key"]]["uncertain"]]
    wrong = sum(norm(u["text"]) not in norm(it["ref"]) for it, u in spans)
    err_items = [it for it in sel if D.edits(it["ref"], R[it["key"]]["text"])[0] > 0]
    rec = sum(bool(R[it["key"]]["uncertain"]) for it in err_items)
    cand = sum(bool(u.get("candidates")) for _, u in spans)
    with_sp = sum(bool(R[it["key"]]["uncertain"]) for it in sel)
    out[tag] = {"n": len(sel), "spans": len(spans), "items_with_spans": with_sp, "precision": wrong / max(len(spans), 1),
                "err_items": len(err_items), "err_items_flagged": rec, "with_candidates": cand}
    print(f"{tag:48} n={len(sel)} spans {len(spans)} ({len(spans)/len(sel):.2f}/item, items with spans {with_sp/len(sel):.0%})"
          f"  precision {wrong/max(len(spans),1):.0%}  erroneous items flagged {rec}/{len(err_items)} ({rec/max(len(err_items),1):.0%})"
          f"  spans with term candidates {cand}")
json.dump(out, open(f"{Q.WORK}/spans_{sys.argv[1]}.json", "w"), indent=1)

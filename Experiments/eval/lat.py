"""Latency on the fixed 3 s / 10 s clips (items_lat.json, pass 2 only): lat.py RUN.jsonl [...]"""
import json, statistics, sys
from common import read_run


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


res = {}
for p in sys.argv[1:]:
    head, recs = read_run(p)
    tail = [json.loads(l) for l in open(p) if l.startswith('{"end"') or '"end": true' in l or '"end":true' in l]
    row = {"backend": head.get("backend"), "model": head.get("model"), "load_ms": head.get("load_ms"),
           "warmup_ms": head.get("warmup_ms"), **{k: v for k, v in (tail[-1] if tail else {}).items() if k != "end"}}
    for sec in ("3s", "10s"):
        ms = [r["ms"] for i, r in recs.items() if i.endswith(f"|{sec}|2")]
        row[sec] = {"n": len(ms), "median": round(statistics.median(ms)), "p90": round(pct(ms, .9))} if ms else None
    res[p] = row
    print(f"{p.split('/')[-1]:32} load {row['load_ms']} ms  warm-up {row['warmup_ms']} ms  3s {row['3s']}  10s {row['10s']}"
          f"  peak {row.get('footprint_mb_peak') or row.get('peak_mlx_mb')} MB")
if "--json" in sys.argv:
    pass
json.dump(res, open("/tmp/voxtype_phase1/lat_summary.json", "a"), ensure_ascii=False); open("/tmp/voxtype_phase1/lat_summary.json", "a").write("\n")

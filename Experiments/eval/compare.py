"""Compare backend runs against the Python mlx-whisper reference on the same items.
  compare.py REF.jsonl RUN.jsonl [RUN.jsonl ...] [--json OUT.json]"""
import json, statistics, sys
from common import read_run, postprocess, asr_terms, WORK
import ds_common as D

args = [a for a in sys.argv[1:] if not a.startswith("--")]
jout = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
if jout:
    args.remove(jout)
items = {it["id"]: it for it in json.load(open(f"{WORK}/items.json"))}
terms = [x for x in asr_terms().split("、") if x]


def load(path):
    head, recs = read_run(path)
    tail = recs.pop(None, None) if None in recs else None
    out = {}
    for i, r in recs.items():
        if i not in items:
            continue
        it = items[i]
        out[i] = {**postprocess(r, it["script"], terms), "ms": r["ms"], "audio_s": r.get("audio_s", 0)}
    return head, out


def pct(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))] if xs else 0


def span_set(u):
    return {D.tokens(x["text"]) and "".join(D.tokens(x["text"])) for x in u} - {""}


ref_head, ref = load(args[0])
results = {}
for path in args:
    head, run = load(path)
    tail = [json.loads(l) for l in open(path) if '"end"' in l[:12]]
    ids = [i for i in items if i in run and i in ref]
    row = {"backend": head.get("backend"), "model": head.get("model"), "units": head.get("units"), "n": len(ids),
           "load_ms": head.get("load_ms"), "warmup_ms": head.get("warmup_ms"), **(tail[0] if tail else {})}
    row.pop("end", None)
    for s in ("ml2021", "talcs", "tts", "all"):
        sid = [i for i in ids if s == "all" or items[i]["set"] == s]
        if not sid:
            continue
        m = D.mer([(items[i]["ref"], run[i]["text"]) for i in sid])
        vs = D.mer([(ref[i]["text"], run[i]["text"]) for i in sid])
        diff = sum(run[i]["text"] != ref[i]["text"] for i in sid)
        row[s] = {"n": len(sid), "MER_vs_truth": round(m, 4), "MER_vs_python": round(vs, 4), "differs": diff}
    # uncertain spans agreement (by normalized span text)
    a = b = inter = 0
    for i in ids:
        x, y = span_set(run[i]["uncertain"]), span_set(ref[i]["uncertain"])
        a += len(x); b += len(y); inter += len(x & y)
    row["uncertain"] = {"spans": a, "python_spans": b, "shared": inter}
    ms = {k: [run[i]["ms"] for i in ids if lo <= run[i]["audio_s"] < hi] for k, (lo, hi) in
          {"<4s": (0, 4), "4-8s": (4, 8), ">=8s": (8, 99)}.items()}
    row["latency_ms"] = {k: {"n": len(v), "median": round(statistics.median(v)) if v else None, "p90": round(pct(v, .9))}
                         for k, v in ms.items()}
    row["total_s"] = round(sum(run[i]["ms"] for i in ids) / 1000, 1)
    results[path] = row
    lat = "  ".join(f"{k} {v['median']}/{v['p90']}" for k, v in row["latency_ms"].items())
    print(f"{row['backend']:18} {str(row.get('units') or ''):3} {path.split('/')[-1]:34} n={row['n']}")
    for s in ("ml2021", "talcs", "tts", "all"):
        if s in row:
            r = row[s]
            print(f"    {s:7} MER {r['MER_vs_truth']:.2%}  vs-python {r['MER_vs_python']:.2%}  differs {r['differs']}/{r['n']}")
    print(f"    uncertain {row['uncertain']}  latency median/p90 ms: {lat}  total {row['total_s']}s  load {row['load_ms']} ms"
          + (f"  peak {row.get('footprint_mb_peak') or row.get('peak_mlx_mb')} MB" ))
if jout:
    json.dump(results, open(jout, "w"), ensure_ascii=False, indent=1)

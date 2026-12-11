"""Latency + memory on the phase-1 latency clips (20 x 3 s and 20 x 10 s ML2021 dev, each twice; pass 2 is measured),
   one fresh process per (engine, round), engines interleaved, ROUNDS rounds.
   .venv-tools/bin/python Experiments/qwen3-asr/latmem.py ROUNDS [engine ...]
   engines: breeze (vxcheck, the app's VoxASR, vocabulary prompt), swift-<model> (qwbench, mlx-audio-swift, context T,
   language Chinese, MLX cache limit 512 MB like the app), py-<model> (mlx-qwen3-asr via qwen_run.py moona, zh-T).  <model> = 1.7B-8bit | 0.6B-8bit | 1.7B-bf16 | 0.6B-bf16
   Memory: phys_footprint after load, after warm-up, lifetime peak (proc_pid_rusage) in the process itself, and
   /usr/bin/time -l 'peak memory footprint'. Output: $QW_WORK/latmem.jsonl (one line per process) + a summary."""
import json, os, re, statistics, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402

W = Q.WORK
rounds = int(sys.argv[1])
engines = sys.argv[2:] or ["breeze", "swift-1.7B-8bit", "swift-0.6B-8bit", "py-1.7B-8bit"]
items = json.load(open(f"{W}/items_lat.json"))
QB = f"{HERE}/qwen-swift-bench/.build/release/qwbench"
open(f"{W}/ctx_T.txt", "w").write(Q.context("T"))


def snap(repo):
    from huggingface_hub import snapshot_download
    return snapshot_download(repo, local_files_only=True)


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def time_l(cmd, env=None):
    p = subprocess.run(["/usr/bin/time", "-l"] + cmd, capture_output=True, text=True, env=env)
    m = re.search(r"(\d+)\s+peak memory footprint", p.stderr)
    return p, int(m.group(1)) // 1_000_000 if m else None


def run_breeze(r):
    fx = {"model": "david20571015/Breeze-ASR-25-mlx-q8", "items": [
        {"id": it["id"], "set": "lat", "wav": it["wav"], "language": "zh", "script": "tw", "text": "", "uncertain": []} for it in items]}
    json.dump(fx, open(f"{W}/lat_fixture.json", "w"))
    open(f"{W}/lat_prompt.txt", "w").write("、".join(Q.terms_all()))
    out = f"{W}/lat_breeze_{r}.jsonl"
    p, peak = time_l([f"{Q.WT}/.build/release/vxcheck", "asr", f"{W}/lat_fixture.json", "--prompt-file", f"{W}/lat_prompt.txt", "--out", out])
    ms = {json.loads(l)["id"]: json.loads(l)["ms"] for l in open(out)}
    load = re.search(r"load \+ warm-up (\d+) ms, footprint (\d+) MB", p.stderr)
    return ms, {"load_warmup_ms": int(load.group(1)), "fp_after_load_warmup": int(load.group(2)), "peak_time_l": peak}


def run_swift(model, r):
    out = f"{W}/lat_swift_{model}_{r}.jsonl"
    its = [{"key": it["id"], "wav": it["wav"]} for it in items]
    json.dump(its, open(f"{W}/lat_items_swift.json", "w"))
    p, peak = time_l([QB, snap(f"mlx-community/Qwen3-ASR-{model}"), f"{W}/lat_items_swift.json", out,
                      "--context-file", f"{W}/ctx_T.txt", "--language", "Chinese", "--cache-limit", "512"])
    lines = [json.loads(l) for l in open(out)]
    ms = {l["id"]: l["ms"] for l in lines if "id" in l}
    return ms, {**lines[0], **lines[-1], "peak_time_l": peak, "texts": {l["id"]: l["text"] for l in lines if "id" in l}}


def run_py(model, r):
    tagd = f"{W}/lat_py_{r}"
    env = {**os.environ, "QW_WORK": tagd, "QW_CACHE_LIMIT": "512"}
    os.makedirs(tagd, exist_ok=True)
    # qwen_run caches by key: a fresh dir per round; items copied
    for f in ("items_lat.json", "contexts.json"):
        if os.path.exists(f"{W}/{f}"):
            open(f"{tagd}/{f}", "w").write(open(f"{W}/{f}").read())
    for f in os.listdir(f"{tagd}/runs") if os.path.exists(f"{tagd}/runs") else []:
        os.remove(f"{tagd}/runs/{f}")
    p, peak = time_l([f"{Q.WT}/.venv-tools/bin/python", f"{HERE}/qwen_run.py", "moona", f"mlx-community/Qwen3-ASR-{model}", "lat", "zh-T"], env)
    meta = json.loads(p.stdout.strip().splitlines()[-1])
    res = json.load(open(f"{tagd}/runs/moona__Qwen3-ASR-{model}__zh-T.json"))
    return {k.split("|", 1)[1]: v["ms"] for k, v in res.items()}, {**meta, "peak_time_l": peak}


log = open(f"{W}/latmem.jsonl", "a")
allrows = []
for r in range(rounds):
    for e in engines:
        if e == "breeze":
            ms, meta = run_breeze(r)
        elif e.startswith("swift-"):
            ms, meta = run_swift(e[6:], r)
        else:
            ms, meta = run_py(e[3:], r)
        row = {"engine": e, "round": r, **{k: v for k, v in meta.items() if k != "texts"}}
        for sec in ("3s", "10s"):
            xs = [v for k, v in ms.items() if k.endswith(f"|{sec}|2")]
            row[sec] = {"median": statistics.median(xs), "p90": pct(xs, .9), "max": max(xs), "n": len(xs)}
        row["first_item_ms"] = ms.get(items[0]["id"])
        log.write(json.dumps(row) + "\n"); log.flush()
        allrows.append(row)
        print(json.dumps(row), flush=True)

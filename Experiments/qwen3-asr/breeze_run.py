"""Breeze-ASR-25 baseline with the app's own engine (v0.3.0 VoxASR via Tools/vxcheck: ASREngine.transcribe exactly as
   the app calls it, confidence on, OpenCC, uncertain spans + term candidates).
   .venv-tools/bin/python Experiments/qwen3-asr/breeze_run.py ITEMS [T|E ...]
   T = the user's vocabulary prompt (Vocabulary.asrPrompt = all terms joined by 、; the engine fits 220 tokens), E = none.
   Writes $QW_WORK/runs/breeze__q8__zh-<T|E>.json ({key: {text, uncertain, ms, audio_s}}) and
   runs/breeze__q8.meta.jsonl (load line, /usr/bin/time -l peak memory footprint of the vxcheck process)."""
import json, os, re, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402

WT = Q.WT
VX = f"{WT}/.build/release/vxcheck"
items_name = sys.argv[1]
variants = sys.argv[2:] or ["T"]
its = json.load(open(items_name if items_name.endswith(".json") else f"{Q.WORK}/items_{items_name}.json"))
os.makedirs(f"{Q.WORK}/runs", exist_ok=True)
for v in variants:
    out = f"{Q.WORK}/runs/breeze__q8__zh-{v}.json"
    cache = json.load(open(out)) if os.path.exists(out) else {}
    todo = [it for it in its if it["key"] not in cache]
    if not todo:
        continue
    fx = {"model": "david20571015/Breeze-ASR-25-mlx-q8", "items": [
        {"id": it["key"], "set": it["set"], "wav": it["wav"], "language": "zh", "script": it["script"], "text": "",
         "uncertain": []} for it in todo]}
    fpath, ppath, jl = f"{Q.WORK}/bz_fixture.json", f"{Q.WORK}/bz_prompt_{v}.txt", f"{Q.WORK}/bz_out.jsonl"
    json.dump(fx, open(fpath, "w"), ensure_ascii=False)
    open(ppath, "w").write("、".join(Q.terms_all()) if v == "T" else "")
    p = subprocess.run(["/usr/bin/time", "-l", VX, "asr", fpath, "--prompt-file", ppath, "--out", jl],
                       capture_output=True, text=True)
    err = p.stderr
    peak = re.search(r"(\d+)\s+peak memory footprint", err)
    load = re.search(r"load \+ warm-up (\d+) ms, footprint (\d+) MB", err)
    summ = [l for l in p.stdout.splitlines() if l.startswith("items ")]
    for line in open(jl):
        r = json.loads(line)
        it = next(x for x in todo if x["key"] == r["id"])
        cache[r["id"]] = {"text": r["text"], "uncertain": r["uncertain"], "ms": round(r["ms"]), "asr_ms": r["asr_ms"],
                          "audio_s": None}
    json.dump(cache, open(out, "w"), ensure_ascii=False)
    meta = {"variant": v, "items": items_name, "n": len(todo), "peak_footprint_mb": int(peak.group(1)) // 1_000_000 if peak else None,
            "load_warmup_ms": int(load.group(1)) if load else None, "footprint_after_load_mb": int(load.group(2)) if load else None,
            "summary": summ[-1] if summ else p.stdout[-300:]}
    open(f"{Q.WORK}/runs/breeze__q8.meta.jsonl", "a").write(json.dumps(meta) + "\n")
    print(json.dumps(meta))

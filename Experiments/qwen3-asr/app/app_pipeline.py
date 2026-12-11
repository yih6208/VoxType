"""Drive the dev app's pipeline hook (scripts/build_app.sh --dev, VoxTypeDebugHooks on) over a list of wavs and
collect the app.log result lines: ASR model, asr_ms, total ms, footprint, ASR text, LLM result or the guard note.
   python3 Experiments/qwen3-asr/app/app_pipeline.py ITEMS.json OUT.jsonl [--llm 0|1] [--limit N]
ITEMS = [{"key", "wav"}]. One item at a time: waits for the item's last log line (or 60 s)."""
import json, os, re, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
LOG = os.path.expanduser("~/Library/Logs/VoxType Dev/app.log")
POST = "/tmp/vxpost_qwen"
if not os.path.exists(POST):
    subprocess.run(["swiftc", "-O", os.path.join(HERE, "vxpost.swift"), "-o", POST], check=True)
items = json.load(open(sys.argv[1]))
out = open(sys.argv[2], "w")
llm = sys.argv[sys.argv.index("--llm") + 1] if "--llm" in sys.argv else "0"
limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else len(items)
for it in items[:limit]:
    start = os.path.getsize(LOG)
    subprocess.run([POST, os.environ.get("VOXTYPE_BUNDLE_ID", "io.github.yih6208.voxtype") + ".dev.pipelinetest", f"path={it['wav']}", f"llm={llm}", "hud=0"], check=True)
    t0 = time.time(); res = {"key": it["key"]}
    while time.time() - t0 < 60:
        time.sleep(0.2)
        with open(LOG, "rb") as f:
            f.seek(start); new = f.read().decode("utf-8", "replace")
        m = re.search(r"pipeline test: model (\S+) total (\d+) ms asr (\d+) ms llm (\d+) ms audio ([\d.]+) s footprint (\d+) MB .*? asr_text=(.*)", new)
        r = re.search(r"pipeline test: (ok|LLM FAILED[^-]*) -> (.*?) fixed=", new)
        n = re.search(r"asr: (qwen3: .*)", new)
        z = re.search(r"pipeline test: no speech \(model (\S+), asr (\d+) ms\)", new)
        if z:
            res.update(model=z.group(1), asr_ms=int(z.group(2)), asr_text="", final="", note=n.group(1) if n else "no speech")
            break
        if m and r:
            res.update(model=m.group(1), total_ms=int(m.group(2)), asr_ms=int(m.group(3)), llm_ms=int(m.group(4)),
                       audio_s=float(m.group(5)), footprint_mb=int(m.group(6)), asr_text=m.group(7), status=r.group(1), final=r.group(2))
            break
    else:
        res["timeout"] = True
    out.write(json.dumps(res, ensure_ascii=False) + "\n"); out.flush()
    print(json.dumps(res, ensure_ascii=False), flush=True)
    time.sleep(0.3)

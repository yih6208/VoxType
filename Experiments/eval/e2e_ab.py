"""End-to-end A/B of the dev build (native engine) against the installed app's Python engine.
  .venv-tools/bin/python Experiments/eval/e2e_ab.py OUT.json [--rounds 2] [--no-python]
Drives "VoxType Dev.app" (scripts/build_app.sh --dev, debug hooks on) with its pipeline hook (file audio -> ASR -> LLM,
nothing pasted) on the 24 TTS wavs + 30 dataset wavs of the phase-1 fixture, reads the timings / texts from its
app.log, and sends the same audio with the same prompt to the running Python engine (127.0.0.1:47823/transcribe,
read-only reference)."""
import json, os, re, subprocess, sys, time, urllib.parse, urllib.request
import numpy as np, soundfile as sf

WT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
LOG = os.path.expanduser("~/Library/Logs/VoxType Dev/app.log")
POST = "/tmp/vxpost/vxpost"
out_path = sys.argv[1]
rounds = int(sys.argv[sys.argv.index("--rounds") + 1]) if "--rounds" in sys.argv else 2
fx = json.load(open(f"{WT}/Experiments/fixtures/asr_python_q8.json"))["items"]
items = [i for i in fx if i["set"] == "tts"] + [i for i in fx if i["set"] == "ml2021"][:15] + [i for i in fx if i["set"] == "talcs"][:15]


def run_dev(wav):
    start = os.path.getsize(LOG)
    subprocess.run([POST, os.environ.get("VOXTYPE_BUNDLE_ID", "io.github.yih6208.voxtype") + ".dev.pipelinetest", f"path={wav}", "model="], check=True)
    t = time.time()
    while time.time() - t < 90:
        time.sleep(0.1)
        with open(LOG, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            new = f.read()
        if re.search(r"pipeline test: (ok|LLM FAILED).*", new) or "cannot read" in new:
            break
    m = re.search(r"pipeline test: total (\d+) ms asr (\d+) ms llm (\d+) ms audio ([\d.]+) s footprint (\d+) MB (?:role -?\d+ )?asr_text=(.*)", new)
    p = re.search(r"pipeline test: asr_prompt=(.*)", new)
    f = re.search(r"pipeline test: (ok|LLM FAILED \(.*?\)) -> (.*?) fixed=", new, re.S)
    time.sleep(2.0)                      # the HUD shows "done" for 1.6 s
    return {"total_ms": int(m[1]), "asr_ms": int(m[2]), "llm_ms": int(m[3]), "audio_s": float(m[4]),
            "footprint_mb": int(m[5]), "asr": m[6], "prompt": p[1], "status": f[1], "final": f[2]}


def run_python(wav, prompt, model, language, script):
    a, sr = sf.read(wav, dtype="float32")
    assert sr == 16000
    q = urllib.parse.urlencode({"model": model, "language": language, "script": script, "prompt": prompt,
                                "partial": "0", "confidence": "1"})
    req = urllib.request.Request(f"http://127.0.0.1:47823/transcribe?{q}", data=a.astype("<f4").tobytes(), method="POST",
                                 headers={"Content-Type": "application/octet-stream"})
    return json.loads(urllib.request.urlopen(req, timeout=120).read())


settings = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType Dev/settings.json")))
res = []
for r in range(rounds):
    for it in items:
        d = run_dev(it["wav"])
        row = {"id": it["id"], "set": it["set"], "round": r, "ref": it["ref"], **{k: v for k, v in d.items() if k != "prompt"}}
        if r == 0 and "--no-python" not in sys.argv:
            py = run_python(it["wav"], d["prompt"], settings["asrModel"], settings["language"], settings["script"])
            row["py_asr"] = py["text"]; row["py_asr_ms"] = py["asr_ms"]
        res.append(row)
        print(r, it["id"], d["total_ms"], "ms", "ASR==py" if row.get("py_asr") == d["asr"] else ("" if r else "ASR DIFF"), d["final"][:60], flush=True)
json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1)

"""In-app ASR latency vs vxcheck on the same clips, interleaved (step-2 wrap-up, item 1).
  .venv-tools/bin/python Experiments/eval/bench_asr.py OUT.json [--rounds 3] [--sets tts,ml2021,talcs] [--n 54] [--hook hud=0]
Per clip and round, in alternating order: the dev build's pipeline hook with llm=0 (ASR only, confidence on, as a
dictation with cleanup) and a persistent `vxcheck serve` process with the same prompt (the one the app logs). Both
report the engine-internal asr_ms (prompt fitting excluded, mel + Whisper + post-processing + OpenCC included).
Needs "VoxType Dev.app" running with debug hooks on, /tmp/vxpost/vxpost, and vxcheck built (release)."""
import json, os, re, statistics, subprocess, sys, time

WT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
LOG = os.path.expanduser("~/Library/Logs/VoxType Dev/app.log")
POST = "/tmp/vxpost/vxpost"
VX = f"{WT}/.build/out/Products/Release/vxcheck"
out_path = sys.argv[1]
opt = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
rounds = int(opt("--rounds", "3"))
fx = json.load(open(f"{WT}/Experiments/fixtures/asr_python_q8.json"))["items"]
items = [i for i in fx if i["set"] == "tts"] + [i for i in fx if i["set"] == "ml2021"][:15] + [i for i in fx if i["set"] == "talcs"][:15]
items = items[: int(opt("--n", str(len(items))))]
extra = opt("--hook", "").split(",") if "--hook" in sys.argv else []   # e.g. --hook hud=0


def run_app(wav):
    start = os.path.getsize(LOG)
    subprocess.run([POST, os.environ.get("VOXTYPE_BUNDLE_ID", "io.github.yih6208.voxtype") + ".dev.pipelinetest", f"path={wav}", "model=", "llm=0", *extra], check=True)
    t = time.time()
    new = ""
    while time.time() - t < 60:
        time.sleep(0.05)
        with open(LOG, encoding="utf-8", errors="replace") as f:
            f.seek(start)
            new = f.read()
        if re.search(r"pipeline test: (ok|LLM FAILED).*", new) or "cannot read" in new:
            break
    m = re.search(r"pipeline test: total (\d+) ms asr (\d+) ms llm (\d+) ms audio ([\d.]+) s footprint (\d+) MB (?:role -?\d+ )?asr_text=(.*)", new)
    p = re.search(r"pipeline test: asr_prompt=(.*)", new)
    time.sleep(1.9)                      # the HUD shows "done" for 1.6 s; the hook refuses while busy
    return {"asr_ms": int(m[2]), "text": m[6], "prompt": p[1]}


prompt = None
vx = None
res = []
for r in range(rounds):
    for k, it in enumerate(items):
        order = ["app", "vx"] if (k + r) % 2 == 0 else ["vx", "app"]
        row = {"id": it["id"], "set": it["set"], "round": r, "audio_s": None}
        for who in order:
            if who == "app":
                a = run_app(it["wav"])
                row["app_ms"], row["app_text"] = a["asr_ms"], a["text"]
                if vx is None:
                    prompt = a["prompt"]
                    vx = subprocess.Popen([VX, "serve"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                          stderr=open(os.environ["VX_STDERR"], "w") if "VX_STDERR" in os.environ else subprocess.DEVNULL)
                    assert json.loads(vx.stdout.readline())["ready"]
            else:
                if vx is None:
                    continue
                vx.stdin.write(json.dumps({"wav": it["wav"], "prompt": prompt, "language": "zh", "script": "tw",
                                           "confidence": True}) + "\n")
                vx.stdin.flush()
                v = json.loads(vx.stdout.readline())
                row["vx_ms"], row["vx_text"] = v["asr_ms"], v["text"]
                time.sleep(0.2)
        res.append(row)
        print(r, it["id"], row.get("app_ms"), row.get("vx_ms"), "" if row.get("app_text") == row.get("vx_text") else "TEXT DIFF", flush=True)

json.dump(res, open(out_path, "w"), ensure_ascii=False, indent=1)
both = [x for x in res if "vx_ms" in x]
med = lambda v: statistics.median(v)
print(f"n={len(both)}  app median {med([x['app_ms'] for x in both])} ms  vxcheck median {med([x['vx_ms'] for x in both])} ms  "
      f"paired median diff {med([x['app_ms'] - x['vx_ms'] for x in both])} ms  "
      f"ratio {med([x['app_ms'] / x['vx_ms'] for x in both]):.3f}")
for rr in range(rounds):
    b = [x for x in both if x["round"] == rr]
    print(f"  round {rr}: app {med([x['app_ms'] for x in b])} vx {med([x['vx_ms'] for x in b])}")

"""Check that common.postprocess(py_backend output) == server.Worker.transcribe (main venv, read-only).
  engine/.venv/bin/python ../Experiments/eval/check_harness.py N   (run from engine/)"""
import json, sys, subprocess
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server, soundfile as sf
from ds_common import app_vocab
n = int(sys.argv[1]); items = json.load(open("/tmp/voxtype_phase1/items.json"))[::max(1, 274 // n)][:n]
w = server.Worker(); asr = app_vocab()[3]
out = {}
for it in items:
    r = w.transcribe(sf.read(it["wav"], dtype="float32")[0], "david20571015/Breeze-ASR-25-mlx-q8", "zh", asr, it["script"], confidence=True)
    out[it["id"]] = {"text": r["text"], "uncertain": r["uncertain"]}
json.dump(out, open("/tmp/voxtype_phase1/worker_check.json", "w"), ensure_ascii=False)

"""Smoke test for server.py: python smoke_test.py PORT WAV"""
import json, sys, time, urllib.request, wave
import numpy as np
P = int(sys.argv[1]) if len(sys.argv) > 1 else 47823
B = f"http://127.0.0.1:{P}"
def get(p): return json.load(urllib.request.urlopen(B + p))
def post(p, data, ct="application/json"):
    r = urllib.request.Request(B + p, data=data, headers={"Content-Type": ct})
    return json.load(urllib.request.urlopen(r, timeout=600))
while get("/health")["status"] != "ready":
    time.sleep(1)
print("health", get("/health"))
import soundfile as sf
a, sr = sf.read(sys.argv[2], dtype="float32")
r = post("/transcribe?language=zh&script=tw&prompt=PyTorch,%20Docker", a.astype("<f4").tobytes(), "application/octet-stream")
print("asr", r)
for task in ("clean", "translate"):
    print(task, post("/llm", json.dumps({"task": task, "target": "English", "text": "呃 那個 " + r["text"], "terms": ["PyTorch", "Docker"], "script": "tw"}).encode()))

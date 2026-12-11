"""Python reference for the native engine: engine/server.py Worker.transcribe on wav files (no HTTP, no app).
  engine/.venv/bin/python Experiments/eval/worker_ref.py [--model M] [--prompt-file P] [--script tw]
      [--language zh] [--context TEXT] OUT.jsonl WAV...      (main engine venv, read-only; run from the worktree root)
One line per wav: {"wav", "text", "uncertain", "asr_ms", "audio_s"}."""
import argparse, json, os, sys
WT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
sys.path.insert(0, os.path.join(WT, "engine"))
import server  # noqa: E402
import soundfile as sf  # noqa: E402
import numpy as np  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="david20571015/Breeze-ASR-25-mlx-q8")
ap.add_argument("--prompt-file")
ap.add_argument("--script", default="tw")
ap.add_argument("--language", default="zh")
ap.add_argument("--context")
ap.add_argument("--no-confidence", action="store_true")
ap.add_argument("out")
ap.add_argument("wavs", nargs="+")
a = ap.parse_args()
prompt = open(a.prompt_file).read().strip() if a.prompt_file else None
w = server.Worker()
w.load(a.model, None)
with open(a.out, "w") as f:
    for p in a.wavs:
        audio, sr = sf.read(p, dtype="float32")
        assert sr == 16000, p
        if audio.ndim > 1:
            audio = audio.mean(axis=1).astype(np.float32)
        r = w.transcribe(audio, a.model, None if a.language == "auto" else a.language, prompt, a.script,
                         confidence=not a.no_confidence, context=a.context)
        f.write(json.dumps({"wav": p, **r}, ensure_ascii=False) + "\n")
        print(p, r["asr_ms"], "ms", r["text"][:80], file=sys.stderr)

"""Reference backend: mlx-whisper exactly as engine/server.py calls it (run with engine/.venv/bin/python,
read-only use of the main engine venv). Writes the common JSONL format (see common.py).
  py_backend.py ITEMS.json OUT.jsonl [model] [--load-only]"""
import json, sys, time, resource
import numpy as np, soundfile as sf
import mlx.core as mx
import mlx_whisper
from mlx_whisper import decoding

items_path, out_path = sys.argv[1], sys.argv[2]
model = sys.argv[3] if len(sys.argv) > 3 and not sys.argv[3].startswith("--") else "david20571015/Breeze-ASR-25-mlx-q8"
load_only = "--load-only" in sys.argv

STEPS = []
orig = decoding.GreedyDecoder.update


def update(self, tokens, logits, sum_logprobs):
    new_tokens, completed, new_sum = orig(self, tokens, logits, sum_logprobs)
    if new_tokens.shape[0] == 1:
        nxt = new_tokens[0, -1]
        STEPS.append((nxt, logits[0, nxt] - mx.logsumexp(logits[0], axis=-1)))
    return new_tokens, completed, new_sum


decoding.GreedyDecoder.update = update


def asr(audio, language, prompt_tokens):
    # server.py passes initial_prompt as text; mlx_whisper encodes " " + prompt.strip() -> identical to prompt_tokens.
    from mlx_whisper.tokenizer import get_tokenizer
    return mlx_whisper.transcribe(audio, path_or_hf_repo=model, language=language, task="transcribe", temperature=0.0,
                                  condition_on_previous_text=False,
                                  initial_prompt=get_tokenizer(True).decode(prompt_tokens).strip() or None if prompt_tokens else None,
                                  fp16=True, verbose=None)


t = time.perf_counter()
asr(np.zeros(16000, dtype=np.float32), "zh", [])
load_ms = int((time.perf_counter() - t) * 1000)
out = open(out_path, "w")
out.write(json.dumps({"backend": "python-mlx-whisper", "model": model, "load_ms": load_ms,
                      "peak_mlx_mb_load": int(mx.get_peak_memory() / 1e6)}) + "\n")
if not load_only:
    items = json.load(open(items_path))
    for it in items:
        audio = sf.read(it["wav"], dtype="float32")[0]
        STEPS.clear()
        t = time.perf_counter()
        r = asr(audio, None if it["language"] == "auto" else it["language"], it["prompt_tokens"])
        mx.eval([s for s, _ in STEPS] + [l for _, l in STEPS])
        ms = (time.perf_counter() - t) * 1000
        segs = [{"tokens": s["tokens"], "avg_logprob": s["avg_logprob"], "no_speech_prob": s["no_speech_prob"],
                 "compression_ratio": s["compression_ratio"], "start": s["start"], "end": s["end"]} for s in r["segments"]]
        out.write(json.dumps({"id": it["id"], "ms": round(ms, 1), "audio_s": len(audio) / 16000, "segments": segs,
                              "steps": [[int(s.item()), float(l.item())] for s, l in STEPS]}) + "\n")
        out.flush()
out.write(json.dumps({"end": True, "peak_mlx_mb": int(mx.get_peak_memory() / 1e6),
                      "maxrss_mb": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6)}) + "\n")

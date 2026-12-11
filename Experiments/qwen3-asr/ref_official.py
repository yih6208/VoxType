"""Official reference (QwenLM/Qwen3-ASR `qwen-asr` package, transformers backend, PyTorch) for a correctness spot check
   of the MLX runtimes.  Run with the separate venv (qwen-asr pins transformers 4.57.6):
   .venv-qwenref/bin/python Experiments/qwen3-asr/ref_official.py MODEL ITEMS VARIANTS [--limit N] [--device mps] [--dtype float32]
   Writes $QW_WORK/runs/official-<device>-<dtype>__<model>__<variant>.json in the same format as qwen_run.py
   (text after the app's OpenCC; no uncertain spans)."""
import json, os, sys, time
import numpy as np, soundfile as sf, torch, opencc
from qwen_asr import Qwen3ASRModel

WORK = os.environ.get("QW_WORK", "/tmp/voxtype_qwen")
model, items_name, variants = sys.argv[1], sys.argv[2], sys.argv[3].split(",")
arg = lambda k, d: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
limit, device, dtype = int(arg("--limit", 10 ** 9)), arg("--device", "mps"), arg("--dtype", "float32")
its = json.load(open(items_name if items_name.endswith(".json") else f"{WORK}/items_{items_name}.json"))[:limit]
ctxs = json.load(open(f"{WORK}/contexts.json"))     # written by qwen_run (qcommon.context) so both use the same strings
FIX = [("許可權", "權限")]
t2s, s2twp = opencc.OpenCC("t2s"), opencc.OpenCC("s2twp")


def convert(text, script):   # server._convert
    if not text:
        return text
    if script == "tw":
        if t2s.convert(text) != text:
            return text
        out = s2twp.convert(text)
        for a, b in FIX:
            out = out.replace(a, b)
        return out
    return t2s.convert(text) if script == "cn" else text


m = Qwen3ASRModel.from_pretrained(model, dtype=getattr(torch, dtype), device_map=device, max_inference_batch_size=1,
                                  max_new_tokens=512)
tagp = f"official-{device}-{dtype}__{model.split('/')[-1]}"
os.makedirs(f"{WORK}/runs", exist_ok=True)
caches = {}
for v in variants:
    p = f"{WORK}/runs/{tagp}__{v}.json"
    caches[v] = json.load(open(p)) if os.path.exists(p) else {}
for i, it in enumerate(its):
    audio = sf.read(it["wav"], dtype="float32")[0]
    for v in variants:
        if it["key"] in caches[v]:
            continue
        lang, ck = v.split("-")
        t = time.perf_counter()
        r = m.transcribe(audio=(audio, 16000), context=ctxs[ck], language="Chinese" if lang == "zh" else None)[0]
        raw = r.text.strip()
        caches[v][it["key"]] = {"raw": raw, "text": convert(raw, it["script"]), "lang": r.language or None,
                                "ms": round((time.perf_counter() - t) * 1000), "uncertain": []}
    if i % 10 == 9:
        print(i + 1, flush=True)
for v in variants:
    json.dump(caches[v], open(f"{WORK}/runs/{tagp}__{v}.json", "w"), ensure_ascii=False)
# the exact prompt ids of the official processor (for the token-level check of the MLX prompt builders)
msgs = m._build_text_prompt(context=ctxs["T"], force_language="Chinese")
json.dump({"prompt_text": msgs}, open(f"{WORK}/official_prompt.json", "w"), ensure_ascii=False)
print("done")

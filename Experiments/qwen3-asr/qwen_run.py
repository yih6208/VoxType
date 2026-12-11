"""Run Qwen3-ASR on an item set, cached per variant in $QW_WORK/runs/<tag>.json ({key: result}).
   .venv-tools/bin/python Experiments/qwen3-asr/qwen_run.py RUNTIME MODEL ITEMS VARIANTS [--limit N] [--tag-prefix X]
   RUNTIME: mlxaudio (mlx-audio, greedy, per-token log-probs -> uncertain spans) | moona (mlx-qwen3-asr) |
            gabri (qwen3-asr-mlx; language is not forced there, repetition_penalty 1.0 = greedy like the official code)
   MODEL:   HF repo, e.g. mlx-community/Qwen3-ASR-1.7B-8bit
   ITEMS:   p1 | dev | test | all | lat (items.py) or a json path
   VARIANTS: comma list of <lang>-<ctx>[-s] (-s: also store the per-char probabilities, for rethresh.py): lang zh (forced "language Chinese<asr_text>") | auto; ctx E | T | A | P (qcommon.context)
   Result per item: text (after the app's OpenCC), raw, lang (detected in auto), uncertain, ms (transcribe wall time,
   warm), ntok, audio_s. The run header (load ms, phys_footprint after load / warm-up / lifetime peak) is in
   runs/<tag>.meta.json. Variants of one model run interleaved per item (same machine state)."""
import json, os, sys, time, ctypes
import numpy as np, soundfile as sf
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402

# ---- phys_footprint (current and lifetime max) via proc_pid_rusage(RUSAGE_INFO_V4) ----
class RUsage(ctypes.Structure):
    _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(n, ctypes.c_uint64) for n in (
        "user_time", "system_time", "pkg_idle_wkups", "interrupt_wkups", "pageins", "wired_size", "resident_size",
        "phys_footprint", "proc_start_abstime", "proc_exit_abstime", "child_user_time", "child_system_time",
        "child_pkg_idle_wkups", "child_interrupt_wkups", "child_pageins", "child_elapsed_abstime", "diskio_bytesread",
        "diskio_byteswritten", "cpu_time_qos_default", "cpu_time_qos_maintenance", "cpu_time_qos_background",
        "cpu_time_qos_utility", "cpu_time_qos_legacy", "cpu_time_qos_user_initiated", "cpu_time_qos_user_interactive",
        "billed_system_time", "serviced_system_time", "logical_writes", "lifetime_max_phys_footprint", "instructions",
        "cycles", "billed_energy", "serviced_energy", "interval_max_phys_footprint", "runnable_time")]


_libc = ctypes.CDLL("/usr/lib/libSystem.dylib")


def footprint():
    r = RUsage()
    _libc.proc_pid_rusage(os.getpid(), 4, ctypes.byref(r))
    return {"mb": r.phys_footprint // 1_000_000, "peak_mb": r.lifetime_max_phys_footprint // 1_000_000}


def ms_since(t):
    return round((time.perf_counter() - t) * 1000)


# ------------------------------------------------------------------ runtimes
class MlxAudio:
    def __init__(self, model):
        from mlx_audio.stt.utils import load_model
        self.m = load_model(model)
        self.tok = self.m._tokenizer
        self.asr_text = self.tok.convert_tokens_to_ids("<asr_text>")

    def run(self, audio, lang, ctx):
        import mlx.core as mx
        toks, lps = [], []
        for token, logprobs in self.m.stream_generate(audio, language="Chinese" if lang == "zh" else None,
                                                      system_prompt=ctx or None, max_tokens=512):
            t = int(token)
            toks.append(t); lps.append(float(logprobs[t]))
        # auto: the output starts with "language X<asr_text>"
        start, det = 0, None
        if lang != "zh" and self.asr_text in toks:
            start = toks.index(self.asr_text) + 1
            head = self.tok.decode(toks[:start], skip_special_tokens=False)
            det = head.replace("language", "").replace("<asr_text>", "").strip() or None
        body, blp = toks[start:], lps[start:]
        raw = self.tok.decode(body, skip_special_tokens=True)
        strs = self.tok.convert_ids_to_tokens(body)
        pieces = [(Q.token_bytes(s), lp) for s, lp, t in zip(strs, blp, body) if t < 151643]   # no special tokens
        return raw, det, Q.char_stream(pieces), len(toks)


class Moona:
    """mlx-qwen3-asr (closest to the official code, see parity.py). Per-token log-probs: generate._sample is wrapped
    to record log_softmax(logits)[token] of every sampled (greedy) token."""
    def __init__(self, model):
        import mlx_qwen3_asr as M, mlx_qwen3_asr.generate as G, mlx.core as mx
        from huggingface_hub import snapshot_download
        self.M = M
        lm = M.load_model(model)
        self.m = lm[0] if isinstance(lm, tuple) else lm
        vocab = json.load(open(os.path.join(snapshot_download(model, local_files_only=True), "vocab.json")))
        self.id2tok = {i: t for t, i in vocab.items()}
        self.rec = []
        orig = G._sample

        def rec_sample(logits, temperature):
            t = orig(logits, temperature)
            lg = logits.reshape(-1).astype(mx.float32)
            self.rec.append((t, float(lg[t] - mx.logsumexp(lg))))
            return t
        G._sample = rec_sample
        self.ASR_TEXT = 151704   # <asr_text> (tokenizer_config added_tokens)

    def run(self, audio, lang, ctx):
        self.rec = []
        r = self.M.transcribe(audio, model=self.m, context=ctx, language="Chinese" if lang == "zh" else None)
        rec = self.rec
        ids = [t for t, _ in rec]
        if self.ASR_TEXT in ids:
            rec = rec[ids.index(self.ASR_TEXT) + 1:]
        pieces = [(Q.token_bytes(self.id2tok[t]), lp) for t, lp in rec if t < 151643 and t in self.id2tok]
        return r.text, getattr(r, "language", None), Q.char_stream(pieces), len(ids)


class Gabri:
    def __init__(self, model):
        from qwen3_asr_mlx import Qwen3ASR
        self.m = Qwen3ASR.from_pretrained(model)

    def run(self, audio, lang, ctx):
        r = self.m.transcribe(audio, language=None, context=ctx or None, repetition_penalty=1.0)
        return r.text, getattr(r, "language", None), None, 0


RUNTIMES = {"mlxaudio": MlxAudio, "moona": Moona, "gabri": Gabri}


def items_of(name):
    p = name if name.endswith(".json") else f"{Q.WORK}/items_{name}.json"
    return json.load(open(p))


def jload(p, d):
    try:
        return json.load(open(p))
    except Exception:
        return d


def jsave(p, o):
    json.dump(o, open(p + ".tmp", "w"), ensure_ascii=False); os.replace(p + ".tmp", p)


def tag(runtime, model, var):
    return f"{runtime}__{model.split('/')[-1]}__{var}"


if __name__ == "__main__":
    runtime, model, items_name, variants = sys.argv[1:5]
    limit = int(sys.argv[sys.argv.index("--limit") + 1]) if "--limit" in sys.argv else None
    variants = variants.split(",")
    os.makedirs(f"{Q.WORK}/runs", exist_ok=True)
    its = items_of(items_name)[:limit]
    caches = {v: jload(f"{Q.WORK}/runs/{tag(runtime, model, v)}.json", {}) for v in variants}
    todo = [it for it in its if any(it["key"] not in caches[v] for v in variants)]
    if not todo:
        print("cached"); sys.exit(0)
    if os.environ.get("QW_CACHE_LIMIT"):   # MB, like the app's Memory.cacheLimit (512)
        import mlx.core as mx
        mx.set_cache_limit(int(os.environ["QW_CACHE_LIMIT"]) * 1_000_000)
    meta = {"runtime": runtime, "model": model, "footprint_start": footprint()}
    t = time.perf_counter()
    rt = RUNTIMES[runtime](model)
    meta["load_ms"] = ms_since(t); meta["footprint_after_load"] = footprint()
    warm = np.zeros(16000, dtype=np.float32)
    t = time.perf_counter(); rt.run(warm, "zh", ""); meta["warmup_ms"] = ms_since(t)
    meta["footprint_after_warmup"] = footprint()
    t0 = time.time()
    for i, it in enumerate(todo):
        audio = sf.read(it["wav"], dtype="float32")[0]
        for v in variants:
            if it["key"] in caches[v]:
                continue
            lang, ctxk = v.split("-")[:2]   # optional 3rd part "s": also store the per-char probabilities
            t = time.perf_counter()
            raw, det, stream, ntok = rt.run(audio, lang, Q.context(ctxk))
            ms = ms_since(t)
            r = Q.postprocess(raw, it["script"], stream)
            caches[v][it["key"]] = {**r, "lang": det, "ms": ms, "ntok": ntok, "audio_s": round(len(audio) / 16000, 2)}
            if v.endswith("-s") and stream:
                caches[v][it["key"]]["stream"] = [[ch, round(p, 4)] for ch, p in stream]
        if i % 25 == 24:
            for v in variants:
                jsave(f"{Q.WORK}/runs/{tag(runtime, model, v)}.json", caches[v])
            print(f"{i+1}/{len(todo)} {time.time()-t0:.0f}s {footprint()}", flush=True)
    for v in variants:
        jsave(f"{Q.WORK}/runs/{tag(runtime, model, v)}.json", caches[v])
    meta["footprint_end"] = footprint()
    try:
        import mlx.core as mx
        meta["mlx_peak_mb"] = mx.get_peak_memory() // 1_000_000
    except Exception:
        pass
    mp = f"{Q.WORK}/runs/{runtime}__{model.split('/')[-1]}.meta.jsonl"
    open(mp, "a").write(json.dumps({**meta, "items": items_name, "n": len(todo), "variants": variants}) + "\n")
    print(json.dumps(meta))

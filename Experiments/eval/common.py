"""Shared harness for the phase-1 ASR backend comparison (run with ../.venv-tools/bin/python).

Every backend prototype reads   items.json  = [{"id", "wav", "language", "prompt_tokens": [...]}]
and writes JSONL: first line {"backend", "model", "load_ms", ...}, then one line per item
  {"id", "ms", "segments": [{"tokens", "avg_logprob", "no_speech_prob", "compression_ratio"}], "steps": [[token, logprob], ...]}
`steps` = every sampled token with its log-probability (after logit filters), like server.TokenRecorder.
The post-processing below is server.py's Worker.transcribe (segment filters, joining, hallucination filter,
uncertain_spans / term_candidates, OpenCC), applied identically to every backend."""
import base64, functools, json, math, os, sys, unicodedata, zlib

HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path.insert(0, os.path.join(WT, "engine/eval"))
sys.path.insert(0, os.path.join(WT, "engine"))
import ds_common  # noqa: E402
from server import term_candidates, locate_ignoring_spaces, HALLUCINATIONS, S2TWP_FIXUPS  # noqa: E402

ASSETS = os.path.join(WT, "Experiments/assets")
OUT = os.path.join(WT, "Experiments/results")
WORK = os.environ.get("VX_WORK", "/tmp/voxtype_phase1")
os.makedirs(WORK, exist_ok=True)
TTS_DIR = os.path.join(WT, "engine/eval/tts")   # engine/eval/make_tts.sh (wavs are not in git)
SPECIAL = json.load(open(os.path.join(ASSETS, "whisper_specials.json")))


@functools.lru_cache(None)
def enc():
    import tiktoken
    ranks = {}
    for line in open(os.path.join(ASSETS, "multilingual.tiktoken")):
        if line.strip():
            t, r = line.split()
            ranks[base64.b64decode(t)] = int(r)
    n = len(ranks)
    specials = ["<|endoftext|>", "<|startoftranscript|>", *[f"<|{l}|>" for l in SPECIAL["languages"]],
                "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>",
                "<|notimestamps|>", *[f"<|{i * 0.02:.2f}|>" for i in range(1501)]]
    sp = {}
    for s in specials:
        sp[s] = n; n += 1
    return tiktoken.Encoding(name="multilingual", explicit_n_vocab=n,
                             pat_str=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""",
                             mergeable_ranks=ranks, special_tokens=sp)


def decode(tokens):
    return enc().decode([t for t in tokens if t < SPECIAL["eot"]])


def fit_prompt(prompt, limit=220):
    if not prompt:
        return prompt
    acc = ""
    for term in prompt.split("、"):
        cand = f"{acc}、{term}" if acc else term
        if len(enc().encode(" " + cand)) > limit:
            break
        acc = cand
    return acc


@functools.lru_cache(None)
def _cc(cfg):
    import opencc
    return opencc.OpenCC(cfg)


def convert(text, script):
    cfg = {"tw": "s2twp", "cn": "t2s"}.get(script)
    if not cfg or not text:
        return text
    if cfg == "s2twp" and _cc("t2s").convert(text) != text:
        return text
    out = _cc(cfg).convert(text)
    if cfg == "s2twp":
        for a, b in S2TWP_FIXUPS:
            out = out.replace(a, b)
    return out


def uncertain_spans(steps, text, threshold=0.5, limit=6):
    """server.uncertain_spans with plain (token, logprob) pairs."""
    if not steps:
        return []
    e, eot = enc(), SPECIAL["eot"]
    stream, buf, probs = [], b"", []
    for t, lp in steps:
        t = int(t)
        if t >= eot:
            buf, probs = b"", []
            continue
        buf += e.decode_single_token_bytes(t)
        probs.append(math.exp(float(lp)))
        try:
            piece = buf.decode("utf-8")
        except UnicodeDecodeError:
            continue
        p = min(probs)
        stream += [(ch, p) for ch in piece]
        buf, probs = b"", []
    units, i = [], 0
    is_latin = lambda c: c.isascii() and (c.isalnum() or c in "-_'.")
    while i < len(stream):
        ch = stream[i][0]
        if is_latin(ch):
            j = i
            while j < len(stream) and is_latin(stream[j][0]):
                j += 1
            units.append((i, j, min(p for _, p in stream[i:j]))); i = j
        elif ch.isspace() or unicodedata.category(ch).startswith("P"):
            i += 1
        else:
            units.append((i, i + 1, stream[i][1])); i += 1
    spans, cur = [], None
    for st, en, p in units:
        if p < threshold:
            gap = "".join(c for c, _ in stream[cur[1]:st]) if cur else ""
            if cur and gap.strip() == "":
                cur = (cur[0], en, min(cur[2], p))
            else:
                if cur: spans.append(cur)
                cur = (st, en, p)
        elif cur:
            spans.append(cur); cur = None
    if cur: spans.append(cur)
    out = []
    for st, en, p in spans:
        t_ = locate_ignoring_spaces(text, "".join(c for c, _ in stream[st:en]))
        if t_:
            out.append({"text": t_, "p": round(p, 2)})
    out.sort(key=lambda d: d["p"])
    return out[:limit]


def postprocess(rec, script, prompt_terms):
    parts = []
    for s in rec.get("segments", []):
        if "compression_ratio" not in s:    # backends that do not report it: mlx_whisper's formula on the segment text
            b = decode(s["tokens"]).strip().encode()
            s = {**s, "compression_ratio": len(b) / len(zlib.compress(b)) if b else 0}
        if (s.get("no_speech_prob") or 0) > 0.6 and s.get("avg_logprob", 0) < -1.0:
            continue
        if s.get("compression_ratio", 0) > 2.6:
            continue
        txt = s["text"] if "text" in s and "tokens" not in s else decode(s["tokens"])
        parts.append(txt.strip())
    text = ""
    for p in parts:
        if text and p and text[-1].isascii() and text[-1].isalnum() and p[0].isascii():
            text += " "
        text += p
    text = text.strip()
    if any(h in text for h in HALLUCINATIONS):
        text = ""
    unc = uncertain_spans(rec.get("steps") or [], text) if text else []
    for u in unc:
        u["candidates"] = term_candidates(u["text"], prompt_terms)
    raw = text
    text = convert(text, script)
    if script in ("tw", "cn"):
        unc = [{**u, "text": convert(u["text"], script)} for u in unc]
    return {"raw": raw, "text": text, "uncertain": unc}


# ---------------------------------------------------------------- items
def asr_terms():
    return ds_common.app_vocab()[3]


def items():
    """The fixed sample: ML2021 dev 150 + TALCS dev 100 (ds_common.sample, seed 20261208) + the 24 TTS sentences."""
    out = []
    for name, n, script in (("ml2021", 150, "tw"), ("talcs", 100, "cn")):
        for it in ds_common.sample(name, "dev", n):
            out.append({"set": name, "id": it["id"], "wav": it["wav"], "ref": it["ref"], "script": script})
    truth = [l.strip() for l in open(os.path.join(WT, "engine/eval/tts_sentences.txt")) if l.strip()]
    for i, t in enumerate(truth):
        out.append({"set": "tts", "id": f"tts{i+1:02d}", "wav": f"{TTS_DIR}/{i+1:02d}.wav", "ref": t, "script": "tw"})
    return out


def write_items(path=None, terms=True):
    prompt = fit_prompt(asr_terms()) if terms else ""
    ptoks = enc().encode(" " + prompt.strip()) if prompt else []
    its = [{**it, "language": "zh", "prompt": prompt, "prompt_tokens": ptoks} for it in items()]
    path = path or f"{WORK}/items.json"
    json.dump(its, open(path, "w"), ensure_ascii=False)
    return path, its


def read_run(path):
    lines = [json.loads(l) for l in open(path) if l.strip()]
    return lines[0], {r["id"]: r for r in lines[1:] if "id" in r}


if __name__ == "__main__":
    p, its = write_items()
    import soundfile as sf
    durs = [sf.info(it["wav"]).duration for it in its]
    print(p, len(its), "prompt tokens", len(its[0]["prompt_tokens"]), "terms", its[0]["prompt"].count("、") + 1,
          "dur min/median/max %.1f/%.1f/%.1f" % (min(durs), sorted(durs)[len(durs) // 2], max(durs)))

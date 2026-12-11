"""Qwen3-ASR post-processing shared by all runtimes: the app's script conversion (server.py `_convert`, OpenCC
   s2twp / t2s + S2TWP_FIXUPS), uncertain spans from per-token log-probs (server.uncertain_spans logic, units = Latin
   words / single CJK chars, threshold 0.5, at most 6) and term candidates (server.term_candidates).
   Contexts: E = none, T = the Breeze prompt (Vocabulary.asrPrompt fitted to 220 Whisper tokens, 56 terms),
   A = all vocabulary terms (241), P = 'Terms: ' + all terms, comma separated, S / S56 = a Chinese sentence
   ('this speech may mention these proper nouns (use them only when really heard): ...') with all / the 56 terms."""
import functools, math, os, sys, unicodedata
HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path.insert(0, os.path.join(WT, "Experiments/eval"))
import common  # noqa: E402  (phase-1 harness: fit_prompt with the Whisper tokenizer, convert = server._convert)
from server import term_candidates, locate_ignoring_spaces  # noqa: E402

WORK = os.environ.get("QW_WORK", "/tmp/voxtype_qwen")


@functools.lru_cache(None)
def terms_all():
    return [x for x in common.asr_terms().split("、") if x]


@functools.lru_cache(None)
def context(kind):
    if kind == "E":
        return ""
    if kind == "T":
        return common.fit_prompt(common.asr_terms())
    if kind == "A":
        return "、".join(terms_all())
    if kind == "P":
        return "Terms: " + ", ".join(terms_all())
    if kind == "S":   # a sentence instead of a bare list
        return "這段語音可能會提到下列專有名詞（只在真的聽到時才使用）：" + ", ".join(terms_all()) + "。"
    if kind == "S56":
        return "這段語音可能會提到下列專有名詞（只在真的聽到時才使用）：" + context("T").replace("、", ", ") + "。"
    raise ValueError(kind)


@functools.lru_cache(None)
def _byte_decoder():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def token_bytes(tok_str):
    """byte-level BPE token string (convert_ids_to_tokens) -> bytes"""
    d = _byte_decoder()
    try:
        return bytes(d[c] for c in tok_str)
    except KeyError:
        return tok_str.encode()


def char_stream(pieces):
    """pieces = [(bytes, logprob)] of the transcript tokens -> [(char, p)] (p = min over the bytes of a char)"""
    stream, buf, probs = [], b"", []
    for b, lp in pieces:
        buf += b
        probs.append(math.exp(float(lp)))
        try:
            piece = buf.decode("utf-8")
        except UnicodeDecodeError:
            continue
        p = min(probs)
        stream += [(ch, p) for ch in piece]
        buf, probs = b"", []
    return stream


def uncertain_spans(stream, text, threshold=0.5, limit=6):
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


def postprocess(raw, script, stream=None):
    text = raw.strip()
    unc = uncertain_spans(stream, text) if (stream and text) else []
    for u in unc:
        u["candidates"] = term_candidates(u["text"], terms_all())
    out = common.convert(text, script)
    unc = [{**u, "text": common.convert(u["text"], script)} for u in unc]
    return {"raw": text, "text": out, "uncertain": unc}


def context_echo(raw, ctx, n=3):
    """True when the output repeats the context instead of transcribing (Qwen3-ASR does this on silence / noise
    when a term list is given): n consecutive context terms appear in the output in context order."""
    import re
    if not ctx or not raw:
        return False
    norm = lambda s: re.sub(r"[\s\W_]+", "", s.lower())
    terms = [norm(t) for t in re.split(r"[、,，:：]", ctx) if norm(t)]
    out = norm(raw)
    return any("".join(terms[i:i + n]) in out for i in range(len(terms) - n + 1))

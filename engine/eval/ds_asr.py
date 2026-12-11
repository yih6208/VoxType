"""ASR on a random dataset sample, with and without Whisper context, cached in $DS_CACHE (default /tmp/voxtype_ds).
   .venv/bin/python eval/ds_asr.py SET SPLIT N [variants]      e.g.  eval/ds_asr.py ml2021 dev 200
   N may be a sample spec tail "N:SEED[:EXCLUDE_N]" (ds_common.sample_spec), e.g. eval/ds_asr.py ml2021 test 250:20261209:250 T,E
   With only T / E variants the previous utterances are not transcribed.
   Variants (T = the user's vocabulary terms as the Whisper prompt, like the app; E = empty term list):
     T, E            no context (confidence on: uncertain spans for the LLM, like the app)
     T+c1, E+c1      context = previous utterance's ASR text (Worker.fit_context, 70 tokens; terms shortened
                     to make room, the code in server.py)
     T+c1s           same, context cut to 30 tokens (keeps more terms)
     T+c1k           context 70 tokens, terms NOT shortened beyond the normal 220-token fit (Whisper then
                     drops the FRONT of the prompt, i.e. the first terms)
     T+c2, E+c2      context = previous 2 utterances (oldest first), 70 tokens
   Prints MER per variant, made-worse vs no context, and context leaks (prev sentence copied into the output)."""
import sys, time
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server, soundfile as sf
from ds_common import sample, sample_spec, ref_of, edits, mer, tokens, app_vocab, jload, jsave, CACHE

name, split = sys.argv[1], sys.argv[2]
VARS = (sys.argv[4].split(",") if len(sys.argv) > 4 else ["T", "E", "T+c1", "T+c1s", "T+c1k", "T+c2", "E+c1", "E+c2"])
S, v, llm_terms, asr_terms = app_vocab()
script = "tw" if name == "ml2021" else "cn"
items = sample_spec(f"{name}:{split}:{sys.argv[3]}")[2]
need_prev = any("+" in x for x in VARS)
refs = ref_of(name, split)
path = f"{CACHE}/asr_{name}_{split}.json"
cache = jload(path, {})
w = server.Worker()
audio_cache = {}


def audio(uid):
    if uid not in audio_cache:
        audio_cache[uid] = sf.read(refs[uid][0], dtype="float32")[0]
    return audio_cache[uid]


def run(uid, var, ctx=None):
    k = f"{uid}|{var}"
    if k in cache:
        return cache[k]
    terms = "" if var.startswith("E") else asr_terms
    w.CONTEXT_TOKENS = 30 if var.endswith("c1s") else 70
    if var.endswith("c1k"):   # context appended to the full-length term prompt (no room made)
        full = (w.fit_prompt(terms) or "") + "。" + w.fit_context(ctx)
        fit = w.fit_prompt
        w.fit_prompt = lambda p, limit=220: p   # Whisper itself keeps the last ~223 tokens
        try:
            r = w.transcribe(audio(uid), S["asrModel"], "zh", full, script, confidence=False)
        finally:
            w.fit_prompt = fit
    else:
        r = w.transcribe(audio(uid), S["asrModel"], "zh", terms, script, confidence=var in ("T", "E"), context=ctx)
    cache[k] = {"text": r["text"], "uncertain": r["uncertain"], "ms": r["asr_ms"]}
    return cache[k]


t0 = time.time()
for i, it in enumerate(items):
    for base in ("T", "E"):
        for p in it["prev"] if need_prev else []:
            run(p, base)
        prev_txt = [cache[f"{p}|{base}"]["text"] for p in it["prev"]] if need_prev else []
        for var in VARS:
            if var[0] != base:
                continue
            ctx = None if var == base else (" ".join(prev_txt) if var.endswith("c2") else prev_txt[-1])
            run(it["id"], var, ctx)
    if i % 20 == 19:
        jsave(path, cache); print(f"{i+1}/{len(items)} {time.time()-t0:.0f}s", flush=True)
jsave(path, cache)
w.CONTEXT_TOKENS = 70

print(f"\n{name} {split} n={len(items)} (MER = CJK chars + English words, t2s-normalized)")
for var in VARS:
    base = var[0]
    pairs = [(it["ref"], cache[f"{it['id']}|{var}"]["text"]) for it in items]
    worse = better = leak = 0
    for it in items:
        e = edits(it["ref"], cache[f"{it['id']}|{var}"]["text"])[0]
        e0 = edits(it["ref"], cache[f"{it['id']}|{base}"]["text"])[0]
        worse += e > e0; better += e < e0
        if var != base:   # leak: >= 4 consecutive tokens of the previous ASR text that are not in the reference
            out = "".join(tokens(cache[f"{it['id']}|{var}"]["text"])); ref = "".join(tokens(it["ref"]))
            pt = tokens(cache[f"{it['prev'][-1]}|{base}"]["text"])
            leak += any("".join(pt[j:j + 4]) in out and "".join(pt[j:j + 4]) not in ref for j in range(len(pt) - 3))
    ms = sorted(cache[f"{it['id']}|{var}"]["ms"] for it in items)[len(items) // 2]
    extra = f"  vs {base}: better {better} worse {worse}  leak {leak}" if var != base else ""
    print(f"  {var:6} MER {mer(pairs):6.2%}  median asr {ms} ms{extra}")

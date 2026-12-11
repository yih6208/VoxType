"""ASR with vs without the previous dictation as Whisper context (TTS set).
   .venv/bin/python eval/asr_context.py
   'unrelated': context = the previous TTS sentence (checks that context does not hurt or leak);
   'related':   context = a sentence that mentions the misheard terms of this sentence (checks it helps)."""
import os
import json, re, sys
sys.path.insert(0, ".")
import server, soundfile as sf
S = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"settings.json"))
v = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"vocabulary.json"))
terms = "、".join(t.strip() for t in v["terms"] if t.strip())
truth = [l.strip() for l in open("eval/tts_sentences.txt") if l.strip()]
norm = lambda s: re.sub(r"[\s，。、？！,.?!：:；;「」\"'-]", "", s).lower()
def cer(ref, hyp):
    r, h = norm(ref), norm(hyp); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)], len(r)
w = server.Worker()
audio = [sf.read(f"eval/tts/{i+1:02d}.wav", dtype="float32")[0] for i in range(len(truth))]
tot = {"none": [0, 0], "unrelated": [0, 0]}; leaks = 0
for i, t in enumerate(truth):
    a = w.transcribe(audio[i], S["asrModel"], "zh", terms, "tw")["text"]
    ctx = truth[i - 1] if i else truth[-1]
    b = w.transcribe(audio[i], S["asrModel"], "zh", terms, "tw", context=ctx)["text"]
    for k, out in (("none", a), ("unrelated", b)):
        e, n = cer(t, out); tot[k][0] += e; tot[k][1] += n
    if norm(ctx)[:6] in norm(b) and norm(ctx)[:6] not in norm(t): leaks += 1
    if a != b: print(f"{i+1:02d} none: {a}\n   ctx : {b}")
for k, (e, n) in tot.items(): print(f"CER {k:10} {e/n:.1%} ({e}/{n})")
print("context leaked into output:", leaks)

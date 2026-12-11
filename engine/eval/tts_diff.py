"""TTS pipeline A/B per sentence: which sentences get worse / better with server.py (B) vs eval/_baseline_server.py (A).
   .venv/bin/python eval/tts_diff.py RUNS     (ASR once with the user's terms + confidence, like compare_prompts.py)"""
import os
import json, re, sys, collections, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server as B, _baseline_server as A, boto3, soundfile as sf
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 4
S = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"settings.json"))
v = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"vocabulary.json"))
terms = [t.strip() for t in v["terms"] if t.strip()]
llm_terms = list(dict.fromkeys(terms + [r["to"] for r in v["replacements"]]))
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")
norm = lambda s: re.sub(r"[\s，。、？！,.?!：:；;「」\"'-]", "", s).lower()


def cer(ref, hyp):
    r, h = norm(ref), norm(hyp); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)]


def call(mod, a):
    req = {"task": "clean", "terms": llm_terms, "replacements": v["replacements"], "script": "tw", "language": "zh",
           "uncertain": a["uncertain"]}
    st, dy = mod.build_system_prompt_parts(req)
    r = c.converse(modelId="us.anthropic.claude-haiku-5-5", system=[{"text": st}, {"cachePoint": {"type": "default"}}, {"text": dy}],
                   messages=[{"role": "user", "content": [{"text": mod.wrap_transcript(a["text"])}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    full = "".join(p.get("text", "") for p in r["output"]["message"]["content"])
    return mod.extract_result(full), full.split("<check>", 1)[-1].split("</check>", 1)[0] if "<check>" in full else ""


truth = [l.strip() for l in open("eval/tts_sentences.txt") if l.strip()]
w = B.Worker(); asr = []
for i in range(len(truth)):
    au, _ = sf.read(f"eval/tts/{i+1:02d}.wav", dtype="float32")
    asr.append(w.transcribe(au, S["asrModel"], "zh", "、".join(terms), "tw", confidence=True))
jobs = [(m, i) for _ in range(runs) for i in range(len(truth)) for m in (A, B)]
with cf.ThreadPoolExecutor(8) as ex:
    outs = list(ex.map(lambda j: (j[0], j[1], call(j[0], asr[j[1]])), jobs))
tot = {A: 0, B: 0}
for i, t in enumerate(truth):
    e0 = cer(t, asr[i]["text"])
    ea = [cer(t, o[0]) for m, k, o in outs if m is A and k == i]
    eb = [cer(t, o[0]) for m, k, o in outs if m is B and k == i]
    tot[A] += sum(ea); tot[B] += sum(eb)
    if sum(ea) != sum(eb):
        print(f"\n{i+1:02d} truth {t}\n   asr  (err {e0}) {asr[i]['text']}")
        for m, name in ((A, "old"), (B, "new")):
            for (o, ch), n in collections.Counter(o for mm, k, o in outs if mm is m and k == i).most_common():
                print(f"   {name} x{n} err {cer(t, o)}: {o}   <check>{ch}</check>")
print(f"\ntotal errors old {tot[A]} new {tot[B]} ({runs} runs)")

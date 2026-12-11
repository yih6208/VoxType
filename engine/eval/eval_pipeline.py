"""End-to-end eval on TTS audio with known text: ASR -> LLM, character error rate (CER).
   .venv/bin/python eval/eval_pipeline.py [runs]"""
import os
import json, re, sys, time, concurrent.futures as cf
sys.path.insert(0, "."); import server, boto3, soundfile as sf
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 2
MODEL = "us.anthropic.claude-haiku-5-5"
truth = [l.strip() for l in open("eval/tts_sentences.txt") if l.strip()]
S = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"settings.json"))
v = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"vocabulary.json"))
terms = [t.strip() for t in v["terms"] if t.strip()]
llm_terms = list(dict.fromkeys(terms + [r["to"] for r in v["replacements"]]))
norm = lambda s: re.sub(r"[\s，。、？！,.?!：:；;「」\"'-]", "", s).lower()

def cer(ref, hyp):
    r, h = norm(ref), norm(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)], len(r)

w = server.Worker()
asr = []
for i in range(len(truth)):
    a, _ = sf.read(f"eval/tts/{i+1:02d}.wav", dtype="float32")
    asr.append(w.transcribe(a, S["asrModel"], "zh", "、".join(terms), "tw", confidence=True))
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")

def llm(text, extra):
    req = {"task": "clean", "terms": llm_terms, "replacements": v["replacements"], "script": "tw", **extra}
    r = c.converse(modelId=MODEL, system=[{"text": server.build_system_prompt(req)}],
                   messages=[{"role": "user", "content": [{"text": server.wrap_transcript(text)}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    return server.extract_result("".join(p.get("text", "") for p in r["output"]["message"]["content"]))

variants = {"LLM": lambda i: {}, "LLM + uncertain": lambda i: {"uncertain": asr[i]["uncertain"]}}
e = n = 0
for i, t in enumerate(truth):
    a, b = cer(t, asr[i]["text"]); e += a; n += b
print(f"ASR only            CER {e / n:.1%}  ({e}/{n})")
for name, extra in variants.items():
    jobs = [(i, k) for i in range(len(truth)) for k in range(runs)]
    with cf.ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(lambda j: (j[0], llm(asr[j[0]]["text"], extra(j[0]))), jobs))
    e = n = 0; worse = []
    for i, out in outs:
        a, b = cer(truth[i], out); e += a; n += b
        if a > cer(truth[i], asr[i]["text"])[0]: worse.append((truth[i], out))
    print(f"{name:19} CER {e / n:.1%}  ({e}/{n})  made worse: {len(worse)}")
    for t, o in worse[:3]: print("      ", t, "->", o)
print("\nASR output with uncertain parts:")
for i, t in enumerate(truth):
    if norm(t) != norm(asr[i]["text"]): print(f"  {asr[i]['text']}   {[u['text'] + ':' + str(u['p']) for u in asr[i]['uncertain']]}")

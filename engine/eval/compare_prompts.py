"""A/B two prompt builders on the same requests (interleaved): cleanup dev + held-out sets and the TTS pipeline.
   Before changing the prompt: cp server.py eval/_baseline_server.py  (A = baseline, B = your edit).
   .venv/bin/python eval/compare_prompts.py RUNS 'NOTES'   (A = eval/_baseline_server.py, B = server.py)
   A builder with build_system_prompt_parts() is sent like the app does: [static, cachePoint, dynamic].
   SETS=eval/cleanup_hard.json scores the unscored hard cases (unrecoverable / ambiguous, see their "note").
   Full replies per case (<check> + result): eval/audit_cases.py."""
import json, re, sys, statistics, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server as B, _baseline_server as A, boto3, soundfile as sf
from case_score import passes, is_keep   # scoring rules of the case files (must / must_any / mustnot / same)
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
notes = sys.argv[2] if len(sys.argv) > 2 else ""
MODEL = "us.anthropic.claude-haiku-5-5"
S = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"settings.json"))
v = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"vocabulary.json"))
terms = [t.strip() for t in v["terms"] if t.strip()]
llm_terms = list(dict.fromkeys(terms + [r["to"] for r in v["replacements"]]))
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")
norm = lambda s: re.sub(r"[\s，。、？！,.?!：:；;「」\"'-]", "", s).lower()

def call(mod, text, extra):
    req = {"task": "clean", "terms": llm_terms, "replacements": v["replacements"], "script": "tw", **extra}
    if mod is B: req.update({"language": "zh", "user_notes": notes})
    if hasattr(mod, "build_system_prompt_parts"):   # as the app sends it: static part, cache point, dynamic part
        static, dynamic = mod.build_system_prompt_parts(req)
        system = [{"text": static}, {"cachePoint": {"type": "default"}}, {"text": dynamic}]
    else:
        system = [{"text": mod.build_system_prompt(req)}]
    r = c.converse(modelId=MODEL, system=system,
                   messages=[{"role": "user", "content": [{"text": mod.wrap_transcript(text)}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    return mod.extract_result("".join(p.get("text", "") for p in r["output"]["message"]["content"])), r["usage"]["outputTokens"]

def cer(ref, hyp):
    r, h = norm(ref), norm(hyp); d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            cur = min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1])); prev, d[j] = d[j], cur
    return d[len(h)], len(r)

# 1) cleanup sets
import os
SETS = os.environ.get("SETS", "eval/cleanup_cases.json,eval/cleanup_heldout.json,eval/cleanup_codeswitch.json").split(",")
for fname in [x for x in SETS if x]:
    cases = json.load(open(fname))
    jobs = [(m, cs) for _ in range(runs) for cs in cases for m in (A, B)]
    with cf.ThreadPoolExecutor(6) as ex: outs = list(ex.map(lambda j: (j[0], j[1], call(j[0], j[1]["raw"], {"uncertain": j[1].get("uncertain", [])})[0]), jobs))
    for m, name in ((A, "old"), (B, "new")):
        fix = [0, 0]; keep = [0, 0]
        for mm, cs, out in outs:
            if mm is not m: continue
            if is_keep(cs): keep[1] += 1; keep[0] += passes(cs, out)
            else: fix[1] += 1; fix[0] += passes(cs, out)
        print(f"{fname.split('/')[-1]:22} {name}: should fix {fix[0]}/{fix[1]}  should keep {keep[0]}/{keep[1]}")
# 2) TTS pipeline
if os.environ.get("NO_TTS"): sys.exit(0)
truth = [l.strip() for l in open("eval/tts_sentences.txt") if l.strip()]
w = B.Worker(); asr = []
for i in range(len(truth)):
    a, _ = sf.read(f"eval/tts/{i+1:02d}.wav", dtype="float32")
    asr.append(w.transcribe(a, S["asrModel"], "zh", "、".join(terms), "tw", confidence=True))
jobs = [(m, i) for _ in range(runs) for i in range(len(truth)) for m in (A, B)]
with cf.ThreadPoolExecutor(6) as ex: outs = list(ex.map(lambda j: (j[0], j[1], *call(j[0], asr[j[1]]["text"], {"uncertain": asr[j[1]]["uncertain"]})), jobs))
e0 = sum(cer(t, asr[i]["text"])[0] for i, t in enumerate(truth)); n0 = sum(cer(t, asr[i]["text"])[1] for i, t in enumerate(truth))
print(f"TTS pipeline  ASR only CER {e0/n0:.1%}")
for m, name in ((A, "old"), (B, "new")):
    e = n = worse = 0; toks = []
    for mm, i, out, tok in outs:
        if mm is not m: continue
        a, b = cer(truth[i], out); e += a; n += b; toks.append(tok); worse += a > cer(truth[i], asr[i]["text"])[0]
    print(f"TTS pipeline  {name}: CER {e/n:.1%} ({e}/{n})  made worse {worse}  median output {statistics.median(toks):.0f} tok")

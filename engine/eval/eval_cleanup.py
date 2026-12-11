"""Score the cleanup prompt on real transcripts.  .venv/bin/python eval/eval_cleanup.py [model] [runs]"""
import os
import json, re, sys, time, importlib, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval"); import server; importlib.reload(server)
from case_score import passes
import boto3
model = sys.argv[1] if len(sys.argv) > 1 else "us.anthropic.claude-haiku-5-5"
runs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
cases = json.load(open(sys.argv[3] if len(sys.argv) > 3 else "eval/cleanup_cases.json"))
v = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"vocabulary.json"))
terms = list(dict.fromkeys(v["terms"] + [r["to"] for r in v["replacements"]]))
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")

def one(case):
    req = {"task": "clean", "terms": terms, "replacements": v["replacements"], "script": "tw"}
    kw = dict(modelId=model, system=[{"text": server.build_system_prompt(req)}],
              messages=[{"role": "user", "content": [{"text": server.wrap_transcript(case["raw"])}]}],
              inferenceConfig={"maxTokens": 700}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    import re as _re
    if not _re.search(r"claude-(haiku|sonnet|opus)-5", model): kw["inferenceConfig"]["temperature"] = 0
    t = time.perf_counter(); r = c.converse(**kw); ms = int((time.perf_counter() - t) * 1000)
    out = server.extract_result("".join(p.get("text", "") for p in r["output"]["message"]["content"]))
    ok = passes(case, out)
    return case, out, ok, ms

score = {"fix": [0, 0], "keep": [0, 0]}; lat = []
with cf.ThreadPoolExecutor(6) as ex:
    for case, out, ok, ms in ex.map(one, [c for c in cases for _ in range(runs)]):
        k = "keep" if case.get("same") else "fix"; score[k][0] += ok; score[k][1] += 1; lat.append(ms)
        if not ok: print(f"  ✗ [{k}] {case['raw']}\n      -> {out}")
print(f"{model.split('.')[-1]}: should fix {score['fix'][0]}/{score['fix'][1]}  should keep {score['keep'][0]}/{score['keep'][1]}  "
      f"median {sorted(lat)[len(lat)//2]} ms")

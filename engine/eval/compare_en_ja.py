"""A/B (eval/_baseline_server.py vs server.py) on the small generic en / ja smoke set eval/cleanup_en_ja.json.
   .venv/bin/python eval/compare_en_ja.py RUNS     (request: no terms / rules, script none, the case's language)"""
import os
import json, sys, collections, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server as B, _baseline_server as A, boto3
from case_score import passes, is_keep
runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")
cases = json.load(open("eval/cleanup_en_ja.json"))


def call(mod, cs):
    st, dy = mod.build_system_prompt_parts({"task": "clean", "language": cs["language"], "script": "none"})
    r = c.converse(modelId="us.anthropic.claude-haiku-5-5", system=[{"text": st}, {"cachePoint": {"type": "default"}}, {"text": dy}],
                   messages=[{"role": "user", "content": [{"text": mod.wrap_transcript(cs["raw"])}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    return mod.extract_result("".join(p.get("text", "") for p in r["output"]["message"]["content"]))


jobs = [(m, cs) for _ in range(runs) for cs in cases for m in (A, B)]
with cf.ThreadPoolExecutor(8) as ex:
    outs = list(ex.map(lambda j: (j[0], j[1], call(*j)), jobs))
for m, name in ((A, "old"), (B, "new")):
    for lang in ("en", "ja"):
        f = [0, 0]; k = [0, 0]
        for mm, cs, o in outs:
            if mm is m and cs["language"] == lang:
                t = k if is_keep(cs) else f; t[0] += passes(cs, o); t[1] += 1
        print(f"{name} {lang}: should fix {f[0]}/{f[1]}  should keep {k[0]}/{k[1]}")
fails = collections.Counter((n, cs["raw"][:30], o) for mm, cs, o in outs for n in ["old" if mm is A else "new"] if not passes(cs, o))
for (n, raw, o), k in fails.most_common():
    print(f"  {n} x{k} {raw} -> {o}")

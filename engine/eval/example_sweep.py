"""One-off sweep (2026-12-07): zh <check> example variants on dev + held-out, 4 runs. Result: 陽昌而去 12/24, 一股作氣 4/24,
   按步就搬 5/24, 語音便是 4/24, 走頭無路+在見 7/24 (dev should-fix); held-out unchanged. Kept 陽昌而去."""
import os
import json, sys, concurrent.futures as cf, collections
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server, boto3
from case_score import passes, is_keep
v = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"vocabulary.json"))
seen=set(); terms=[]
for t in [t.strip() for t in v["terms"]]+[r["to"].strip() for r in v["replacements"]]:
    if t and t.lower() not in seen: seen.add(t.lower()); terms.append(t)
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")
rest = "; slap -> Slack (頻道); get hub -> GitHub (push)"
CANDS = {"A 陽昌而去": "陽昌而去 -> 揚長而去", "B 一股作氣": "一股作氣 -> 一鼓作氣", "C 按步就搬": "按步就搬 -> 按部就班",
         "D 語音便是": "語音便是 -> 語音辨識 (辨識)", "E 走頭無路+在見": "走頭無路 -> 走投無路; 在見 -> 再見"}
dev = json.load(open("eval/cleanup_cases.json")); held = json.load(open("eval/cleanup_heldout.json"))
cases = [("dev", x) for x in dev] + [("held", x) for x in held]
def call(check, cs):
    server.PROFILES["zh"]["check"] = check + rest   # not thread-safe per candidate -> build prompt with explicit profile
    return None
def run(check, cs):
    prof = dict(server.PROFILES["zh"]); prof["check"] = check + rest
    old = server.PROFILES["zh"]; 
    req = {"task": "clean", "terms": terms, "replacements": v["replacements"], "script": "tw", "language": "zh", "uncertain": cs.get("uncertain", [])}
    st, dy = build(prof, req)
    r = c.converse(modelId="us.anthropic.claude-haiku-5-5", system=[{"text": st}, {"cachePoint": {"type": "default"}}, {"text": dy}],
                   messages=[{"role": "user", "content": [{"text": server.wrap_transcript(cs["raw"])}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    return server.extract_result("".join(p.get("text", "") for p in r["output"]["message"]["content"]))
import threading; L = threading.Lock()
def build(prof, req):
    with L:
        saved = server.PROFILES["zh"]; server.PROFILES["zh"] = prof
        try: return server.build_system_prompt_parts(req)
        finally: server.PROFILES["zh"] = saved
RUNS = 4
jobs = [(k, s, cs) for _ in range(RUNS) for k in CANDS for s, cs in cases]
with cf.ThreadPoolExecutor(8) as ex: outs = list(ex.map(lambda j: (j[0], j[1], j[2], run(CANDS[j[0]], j[2])), jobs))
for k in CANDS:
    line = []
    for s in ("dev", "held"):
        f=[0,0]; kp=[0,0]
        for kk, ss, cs, o in outs:
            if kk!=k or ss!=s: continue
            if is_keep(cs): kp[1]+=1; kp[0]+=passes(cs,o)
            else: f[1]+=1; f[0]+=passes(cs,o)
        line.append(f"{s} fix {f[0]:2}/{f[1]} keep {kp[0]}/{kp[1]}")
    per = collections.Counter(cs["raw"][:6] for kk, ss, cs, o in outs if kk==k and ss=="dev" and not is_keep(cs) and passes(cs,o))
    print(f"{k:14} " + "  ".join(line) + "  dev passes: " + ", ".join(f"{a}:{b}" for a,b in per.items()))

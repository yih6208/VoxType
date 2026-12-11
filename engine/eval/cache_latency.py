"""Latency / token usage of the Bedrock cleanup call with and without the prompt-cache point.
   .venv/bin/python eval/cache_latency.py [RUNS=8] [TTL_WAIT_S=0]
Conditions, interleaved round by round after one warm-up each (same client, so TLS is reused):
  nocache  the joined prompt as one system block (as before prompt caching)
  hit      [static, cachePoint, dynamic], static part already cached
  write    same, but the static part gets a fresh nonce line each call -> forces a cache write
           (approximates the first call after the cache expired; the prompt differs by one short line)
With TTL_WAIT_S > 0 it then idles that long and sends the real prompt once more (cache expired -> write?).
Uses the real vocabulary and replacement rules (like Vocabulary.llmTerms); no history fixes, no notes."""
import os
import json, statistics, sys, time, uuid
sys.path.insert(0, ".")
import boto3, server

RUNS = int(sys.argv[1]) if len(sys.argv) > 1 else 8
TTL_WAIT = int(sys.argv[2]) if len(sys.argv) > 2 else 0
MODEL = "us.anthropic.claude-haiku-5-5"
v = json.load(open(os.path.expanduser("~/Library/Application Support/VoxType/")+"vocabulary.json"))
seen, terms = set(), []
for t in [t.strip() for t in v["terms"]] + [r["to"].strip() for r in v["replacements"]]:
    if t and t.lower() not in seen:
        seen.add(t.lower()); terms.append(t)
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")

SENTENCES = {
    "short": ("呃 那個 幫我確認一下 Docker 的設定", []),
    "typical": ("呃 那個 我已經把 log 傳到 slap 的頻道 然後 Micheal 說 pie torch 要改",
                [{"text": "slap", "p": 0.25, "candidates": ["Slack"]},
                 {"text": "Micheal", "p": 0.09, "candidates": ["Michael"]}]),
}


def call(name, cond):
    text, unc = SENTENCES[name]
    req = {"task": "clean", "style": "plain", "terms": terms, "replacements": v["replacements"], "script": "tw",
           "language": "zh", "uncertain": unc}
    static, dynamic = server.build_system_prompt_parts(req)
    if cond == "nocache":
        system = [{"text": static + dynamic}]
    else:
        if cond == "write":
            static += f"\n(session {uuid.uuid4().hex[:8]})"
        system = [{"text": static}, {"cachePoint": {"type": "default"}}, {"text": dynamic}]
    t = time.time()
    r = c.converse(modelId=MODEL, system=system,
                   messages=[{"role": "user", "content": [{"text": server.wrap_transcript(text)}]}],
                   inferenceConfig={"maxTokens": server_max_tokens(text)},
                   additionalModelRequestFields={"thinking": {"type": "disabled"}})
    u = r["usage"]
    out = server.extract_result("".join(p.get("text", "") for p in r["output"]["message"]["content"]))
    return dict(wall=int((time.time() - t) * 1000), server=r["metrics"]["latencyMs"], inp=u["inputTokens"],
                read=u.get("cacheReadInputTokens", 0), write=u.get("cacheWriteInputTokens", 0),
                out=u["outputTokens"], text=out)


def server_max_tokens(text):   # LLMPrompt.maxTokens
    return max(768, len(text) * 5 + 256)


conds = ["nocache", "hit", "write"]
res = {(n, k): [] for n in SENTENCES for k in conds}
for n in SENTENCES:
    for k in conds:
        call(n, k)                                   # warm-up (for "hit" this also writes the cache)
for i in range(RUNS):
    for n in SENTENCES:
        for k in (conds[i % 3:] + conds[:i % 3]):    # rotate the order every round
            res[(n, k)].append(call(n, k))

med = lambda xs: statistics.median(xs)
print(f"model {MODEL}, {RUNS} interleaved runs after 1 warm-up, medians (wall = client round trip, server = "
      f"Bedrock metrics.latencyMs)")
print(f"{'sentence':8} {'condition':8} {'wall ms':>8} {'min-max':>11} {'server ms':>9} {'input':>6} {'cacheRead':>9} "
      f"{'cacheWrite':>10} {'output':>6}")
for n in SENTENCES:
    for k in conds:
        rs = res[(n, k)]
        print(f"{n:8} {k:8} {med([r['wall'] for r in rs]):8.0f} {min(r['wall'] for r in rs):5}-{max(r['wall'] for r in rs):<5} "
              f"{med([r['server'] for r in rs]):9.0f} {med([r['inp'] for r in rs]):6.0f} {med([r['read'] for r in rs]):9.0f} "
              f"{med([r['write'] for r in rs]):10.0f} {med([r['out'] for r in rs]):6.0f}")
    for k in conds:
        print(f"  {n}/{k} outputs: {sorted(set(r['text'] for r in res[(n, k)]))}")

if TTL_WAIT:
    print(f"idle {TTL_WAIT} s ...", flush=True)
    time.sleep(TTL_WAIT)
    for n in SENTENCES:
        r = call(n, "hit")
        print(f"after {TTL_WAIT} s idle, {n}: wall {r['wall']} ms, server {r['server']} ms, input {r['inp']}, "
              f"cacheRead {r['read']}, cacheWrite {r['write']}, output {r['out']}")

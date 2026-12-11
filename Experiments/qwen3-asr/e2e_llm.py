"""End-to-end: the app's LLM cleanup (Bedrock Claude Haiku 5.5, engine/server.py prompt = Prompt.swift, parity 72/72)
   on the ASR output of several runs, same requests, interleaved, R runs each, cached.
   .venv-tools/bin/python Experiments/qwen3-asr/e2e_llm.py ITEMS RUNS TAG[:nounc] [TAG ...] [--json OUT]
   Request: the frozen app request of round 2 ($DS_CACHE/app_req.json: task clean, zh, the user's terms + rules +
   3 history fixes, no notes) with script tw (ML2021, TTS) / cn (TALCS) and the ASR run's uncertain spans
   (TAG:nounc = the same text without spans).  System = [static, cachePoint, dynamic], thinking off, maxTokens 800
   (prompt_sweep.call).  Cache: $QW_WORK/llm/<TAG>.json, key = item key|run.
   Output per subset: cMER / MER after the LLM (mean of runs [min-max]) vs the ASR text, better / worse per run,
   worse classes (ds_common.classify)."""
import json, os, sys, threading, statistics, collections, time, concurrent.futures as cf
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402
import ds_common as D  # noqa: E402
import server  # noqa: E402  (engine/server.py: build_system_prompt_parts, wrap_transcript, extract_result)
import boto3, botocore.config  # noqa: E402

MODEL = "us.anthropic.claude-haiku-5-5"
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2",
                                                       config=botocore.config.Config(max_pool_connections=16, retries={"max_attempts": 8},
                                                                                     connect_timeout=10, read_timeout=60))
APP_REQ = json.load(open(f"{D.CACHE}/app_req.json"))
llm_terms = D.app_vocab()[2]
args = [a for a in sys.argv[1:] if not a.startswith("--")]
jout = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
if jout: args.remove(jout)
items_name, runs, specs = args[0], int(args[1]), args[2:]
its = json.load(open(items_name if items_name.endswith(".json") else f"{Q.WORK}/items_{items_name}.json"))
os.makedirs(f"{Q.WORK}/llm", exist_ok=True)
L = threading.Lock()


def call(text, req):
    st, dy = server.build_system_prompt_parts(req)
    r = c.converse(modelId=MODEL, system=[{"text": st}, {"cachePoint": {"type": "default"}}, {"text": dy}],
                   messages=[{"role": "user", "content": [{"text": server.wrap_transcript(text)}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    full = "".join(p.get("text", "") for p in r["output"]["message"]["content"])
    return [server.extract_result(full), r["usage"]["outputTokens"], full]


asr = {s: json.load(open(f"{Q.WORK}/runs/{s.split(':')[0]}.json")) for s in specs}
caches = {s: (json.load(open(f"{Q.WORK}/llm/{s}.json")) if os.path.exists(f"{Q.WORK}/llm/{s}.json") else {}) for s in specs}
jobs = [(r, it, s) for r in range(runs) for it in its for s in specs if it["key"] in asr[s]]
done = [0]


def do(j):
    r, it, s = j
    k = f"{it['key']}|{r}"
    if k in caches[s]:
        return
    a = asr[s][it["key"]]
    if not a["text"].strip():
        out = ["", 0, ""]
    else:
        req = {**APP_REQ, "script": it["script"], "uncertain": [] if s.endswith(":nounc") else a.get("uncertain", [])}
        for attempt in range(6):
            try:
                out = call(a["text"], req); break
            except Exception:
                if attempt == 5: raise
                time.sleep(5 * (attempt + 1))
    with L:
        caches[s][k] = out
        done[0] += 1
        if done[0] % 300 == 0:
            for s2 in specs: json.dump(caches[s2], open(f"{Q.WORK}/llm/{s2}.json", "w"), ensure_ascii=False)
            print(f"  {done[0]} calls", flush=True)


todo = sum(1 for r, it, s in jobs if f"{it['key']}|{r}" not in caches[s])
print(f"{len(jobs)} jobs, {todo} calls", flush=True)
with cf.ThreadPoolExecutor(int(os.environ.get("PAR", 12))) as ex:
    list(ex.map(do, jobs))
for s in specs:
    json.dump(caches[s], open(f"{Q.WORK}/llm/{s}.json", "w"), ensure_ascii=False)

rng = lambda xs: f"{statistics.mean(xs):.2%} [{min(xs):.2%}-{max(xs):.2%}]"
res = {}
for s in specs:
    res[s] = {}
    print(f"  {s}")
    for sub in ("ml2021", "talcs", "tts", "ascend", "all"):
        sel = [it for it in its if (sub == "all" or it["set"] == sub) and it["key"] in asr[s]]
        if not sel: continue
        A = lambda it: asr[s][it["key"]]["text"]
        O = lambda it, r: caches[s][f"{it['key']}|{r}"][0]
        c0, m0 = D.cmer((it["ref"], A(it)) for it in sel), D.mer((it["ref"], A(it)) for it in sel)
        c1 = [D.cmer((it["ref"], O(it, r)) for it in sel) for r in range(runs)]
        m1 = [D.mer((it["ref"], O(it, r)) for it in sel) for r in range(runs)]
        b = w = 0; cls = collections.Counter()
        for it in sel:
            for r in range(runs):
                e1, e0 = D.cedits(it["ref"], O(it, r))[0], D.cedits(it["ref"], A(it))[0]
                if e1 > e0: w += 1; cls[D.classify(it["ref"], A(it), O(it, r), llm_terms)] += 1
                elif e1 < e0: b += 1
        res[s][sub] = {"n": len(sel), "runs": runs, "cmer_asr": c0, "mer_asr": m0, "cmer": c1, "mer": m1,
                       "better": b / runs, "worse": w / runs, "classes": dict(cls)}
        print(f"    {sub:7} n={len(sel):3} cMER {c0:.2%} -> {rng(c1)}  MER {m0:.2%} -> {rng(m1)}  better {b/runs:.1f} worse {w/runs:.1f}/run"
              f"  worse: " + " ".join(f"{k} {v}" for k, v in cls.most_common()))
if jout:
    json.dump(res, open(jout, "w"), ensure_ascii=False, indent=1)

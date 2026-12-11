"""LLM context A/B on consecutive dataset utterances: context = the final (LLM-cleaned) text of the previous 0 / 1 / 2
   utterances, as the app would have it (req["context"], oldest first).
   .venv/bin/python eval/ds_llm_context.py RUNS SET:SPLIT:N[,...] [ASRVAR] [PROMPT]
   ASRVAR: the ds_asr.py variant used for the current utterance (default T; e.g. T+c1 = with Whisper context too).
   PROMPT: 'base' (eval/_baseline_server.py) or 'server' (server.py, default).
   The previous utterances are cleaned without context (ASR variant T). Reports MER, better/worse vs no context,
   leaks (>= 4 consecutive context tokens in the output that are not in the reference) and input/output tokens."""
import os
import sys, statistics, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import boto3, botocore.config
from ds_common import sample, edits, mer, cedits, cmer, tokens, jload, jsave, CACHE
from audit_cases import BASE as APP_REQ

runs = int(sys.argv[1]); spec = sys.argv[2]
asrvar = sys.argv[3] if len(sys.argv) > 3 else "T"
which = sys.argv[4] if len(sys.argv) > 4 else "server"
mod = __import__("_baseline_server" if which == "base" else "server")
MODEL = "us.anthropic.claude-haiku-5-5"
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client(
    "bedrock-runtime", region_name="us-west-2",
    config=botocore.config.Config(max_pool_connections=16, retries={"max_attempts": 8}))
VERBOSE = bool(__import__("os").environ.get("VERBOSE"))
# CTX=strict: stricter wording of the context section (tested 2026-12-08, see report)
CTX_OLD = ("Use it only to understand the topic and to recognize misheard words; never repeat, correct or output it:")
CTX_NEW = ("It is NOT part of this transcript. Use it only to understand the topic and to pick between "
           "similar-sounding words; never copy words from it into the result, never repeat, correct or output it:")
strict = __import__("os").environ.get("CTX") == "strict"
cpath = f"{CACHE}/llmctx_{which}{'_strict' if strict else ''}.json"
cache = jload(cpath, {})


def clean(text, req, key):
    if key in cache:
        return cache[key]
    if not text.strip():
        return ["", 0, 0]
    st, dy = mod.build_system_prompt_parts(req)
    if strict and req.get("context"):
        assert CTX_OLD in dy
        dy = dy.replace(CTX_OLD, CTX_NEW)
    r = c.converse(modelId=MODEL, system=[{"text": st}, {"cachePoint": {"type": "default"}}, {"text": dy}],
                   messages=[{"role": "user", "content": [{"text": mod.wrap_transcript(text)}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    u = r["usage"]
    out = [mod.extract_result("".join(p.get("text", "") for p in r["output"]["message"]["content"])),
           u["outputTokens"], u["inputTokens"] + u.get("cacheReadInputTokens", 0) + u.get("cacheWriteInputTokens", 0)]
    cache[key] = out
    return out


for sp in spec.split(","):
    sname, split, n = sp.split(":")
    asr = jload(f"{CACHE}/asr_{sname}_{split}.json", {})
    items = [it for it in sample(sname, split, int(n)) if f"{it['id']}|{asrvar}" in asr]
    req0 = {**APP_REQ, "script": "tw" if sname == "ml2021" else "cn"}
    # 1) previous utterances, cleaned without context (run 0 only: the app has one history)
    prevs = sorted({p for it in items for p in it["prev"]})
    with cf.ThreadPoolExecutor(12) as ex:
        list(ex.map(lambda p: clean(asr[f"{p}|T"]["text"], {**req0, "uncertain": asr[f"{p}|T"]["uncertain"]},
                                    f"{sname}|{p}|T|prev"), prevs))
    # 2) current utterance with 0 / 1 / 2 previous final texts as context
    jobs = []
    for it in items:
        a = asr[f"{it['id']}|{asrvar}"]
        unc = a["uncertain"]   # only variant T/E records spans (confidence on)
        ctx_all = [cache[f"{sname}|{p}|T|prev"][0] for p in it["prev"]]
        for k in (0, 1, 2):
            for r in range(runs):
                ctx = [x for x in ctx_all[len(ctx_all) - k:] if x] if k else []
                jobs.append((it, k, r, a["text"], {**req0, "uncertain": unc, "context": ctx},
                             f"{sname}|{it['id']}|{asrvar}|ctx{k}|{r}"))
    with cf.ThreadPoolExecutor(12) as ex:
        res = list(ex.map(lambda j: (j, clean(j[3], j[4], j[5])), jobs))
    jsave(cpath, cache)
    print(f"\n{sname} {split} n={len(items)} runs={runs} ASR={asrvar} prompt={which}")
    m_asr = mer((it["ref"], asr[f"{it['id']}|{asrvar}"]["text"]) for it in items)
    c_asr = cmer((it["ref"], asr[f"{it['id']}|{asrvar}"]["text"]) for it in items)
    print(f"  ASR only          MER {m_asr:.2%}  cMER {c_asr:.2%}")
    cbase = {(j[0]["id"], j[2]): cedits(j[0]["ref"], out[0])[0] for j, out in res if j[1] == 0}
    base_err = {(j[0]["id"], j[2]): edits(j[0]["ref"], out[0])[0] for j, out in res if j[1] == 0}
    for k in (0, 1, 2):
        mine = [(j, out) for j, out in res if j[1] == k]
        m = mer((j[0]["ref"], out[0]) for j, out in mine)
        worse = sum(edits(j[0]["ref"], out[0])[0] > base_err[(j[0]["id"], j[2])] for j, out in mine)
        better = sum(edits(j[0]["ref"], out[0])[0] < base_err[(j[0]["id"], j[2])] for j, out in mine)
        vs_asr = sum(edits(j[0]["ref"], out[0])[0] > edits(j[0]["ref"], j[3])[0] for j, out in mine)
        leak = 0
        for j, out in mine:
            o, ref = "".join(tokens(out[0])), "".join(tokens(j[0]["ref"]))
            for cx in j[4]["context"]:
                t = tokens(cx)
                if any("".join(t[i:i + 4]) in o and "".join(t[i:i + 4]) not in ref for i in range(len(t) - 3)):
                    leak += 1; VERBOSE and print(f"    leak? ctx={j[4]['context']} asr={j[3]!r} out={out[0]!r} ref={j[0]['ref']!r}")
                    break
        cm = cmer((j[0]["ref"], out[0]) for j, out in mine)
        cw = sum(cedits(j[0]["ref"], out[0])[0] > cbase[(j[0]["id"], j[2])] for j, out in mine)
        cb = sum(cedits(j[0]["ref"], out[0])[0] < cbase[(j[0]["id"], j[2])] for j, out in mine)
        print(f"  LLM ctx={k}  cMER {cm:.2%} (vs ctx0 better {cb} worse {cw})  MER {m:.2%}  vs ctx0: better {better} worse {worse}  worse than ASR {vs_asr}"
              f"  leak {leak}  med in {statistics.median(o[2] for _, o in mine if o[2]):.0f} tok"
              f"  med out {statistics.median(o[1] for _, o in mine if o[1]):.0f} tok")

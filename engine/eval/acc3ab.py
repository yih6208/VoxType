"""Accuracy round 3a / 3b (2026-12-10): the app's LLM cleanup (Bedrock Claude Haiku 5.5, HEAD prompt = server.py =
   Prompt.swift) end to end on cached ASR output, with
     3b  a candidate rule for the uncertain spans (eval/cand_rules.RULES: v1 = v0.3.1, FWc75 = the new
         server.term_candidates; "none" = no candidates), and
     3a  the <check> guard (server.guard_result) applied offline to the same replies.
   .venv/bin/python eval/acc3ab.py run  CAND[,CAND] [SUBS]       LLM calls (cached), default all subsets
   .venv/bin/python eval/acc3ab.py score CAND[,CAND] [SUBS] [--guards G,G] [--json OUT] [--show N]
   .venv/bin/python eval/acc3ab.py import                       seed the cache with round 2's dev replies
   SUBS: ml2021_dev talcs_dev (dev samples of round 2), ml2021_test talcs_test (fresh: seed 20261210, without the
   round-1 and round-2 test samples), ascend (ASCEND test 250), tts (24 sentences), cases heldout codeswitch en_ja.
   Runs: datasets 3, tts / sets 6 (RUNS_<sub> env overrides). Datasets use the frozen app request of round 2
   ($DS_CACHE/app_req.json); tts and sets the frozen vocabulary of that request (terms, rules), no history.
   Cache: $DS_CACHE/acc3ab_llm.json, key = sha1(system static, dynamic, user) + run, so a request that a candidate
   rule does not change is not paid twice. Guards: none | g<K>[e][n] (K = max content-token edits; e = fallback to
   transcript + fixes instead of reverting the unlisted edits in the result; n = restarted phrases count as edits)."""
import hashlib, json, os, sys, threading, statistics, collections, time, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server
from ds_common import sample_spec, cedits, edits, cmer, mer, classify, jload, jsave, app_vocab, CACHE
from cand_rules import RULES
from case_score import passes, is_keep
from compare_prompts_cer import cer

MODEL = "us.anthropic.claude-haiku-5-5"
APP_REQ = json.load(open(f"{CACHE}/app_req.json"))
ASR_TERMS = [t.strip() for t in app_vocab()[1]["terms"] if t.strip()]   # the Whisper prompt terms (candidates)
SET_REQ = {"task": "clean", "terms": APP_REQ["terms"], "replacements": APP_REQ["replacements"], "script": "tw",
           "language": "zh"}
DS = {"ml2021_dev": "ml2021:dev:300", "talcs_dev": "talcs:dev:200",
      "ml2021_test": "ml2021:test:250:20261210:250+250@20261209@250",
      "talcs_test": "talcs:test:150:20261210:150+150@20261209@150", "ascend": "ascend:test:250:20261208"}
SETS = {"cases": "eval/cleanup_cases.json", "heldout": "eval/cleanup_heldout.json",
        "codeswitch": "eval/cleanup_codeswitch.json", "en_ja": "eval/cleanup_en_ja.json",
        "numbers": "eval/cleanup_numbers.json"}
# TTS through Qwen3-ASR (the app's ASREngine, whole term list as context; vxcheck qwen --out JSONL)
TTS_QWEN = os.environ.get("TTS_QWEN", "/tmp/vxqc/tts_all_cache.jsonl")
ALL = list(DS) + ["tts", "tts_qwen"] + list(SETS)
PATH = f"{CACHE}/acc3ab_llm.json"
L = threading.Lock()


def runs_of(sub):
    return int(os.environ.get(f"RUNS_{sub}", 3 if sub in DS else 6))


def digits_of(cand):
    """CAND + "d": the same with "Write numbers as digits" on (req digits); without: off (the old prompt)."""
    return (cand[:-1], True) if cand.endswith("d") and cand[:-1] in RULES else (cand, False)


def spans(unc, cand):
    f = RULES.get(digits_of(cand)[0])
    return [{"text": u["text"], "p": u["p"], "candidates": f(u["text"], ASR_TERMS) if f else []} for u in unc]


def items(sub, cand):
    """[(id, ref | case, asr text, request)]"""
    dig = digits_of(cand)[1]
    return [(a, b, c, {**d, "digits": dig}) for a, b, c, d in items0(sub, cand)]


def items0(sub, cand):
    out = []
    if sub in DS:
        name, split, its = sample_spec(DS[sub])
        asr = jload(f"{CACHE}/asr_{name}_{split}.json", {})
        for it in its:
            a = asr[f"{it['id']}|T"]
            out.append((it["id"], it["ref"], a["text"], {**APP_REQ, "script": "tw" if name == "ml2021" else "cn",
                                                          "uncertain": spans(a["uncertain"], cand)}))
    elif sub == "tts_qwen":
        truth = [l.strip() for l in open("eval/tts_sentences.txt") if l.strip()]
        for i, l in enumerate(open(TTS_QWEN)):
            a = json.loads(l)
            out.append((f"tts{i+1:02d}", truth[i], a["text"], {**SET_REQ, "uncertain": spans(a["uncertain"], cand)}))
    elif sub == "tts":
        truth = [l.strip() for l in open("eval/tts_sentences.txt") if l.strip()]
        for i, a in enumerate(jload(f"{CACHE}/asr_tts.json", [])):
            out.append((f"tts{i+1:02d}", truth[i], a["text"], {**SET_REQ, "uncertain": spans(a["uncertain"], cand)}))
    else:
        for i, cs in enumerate(json.load(open(SETS[sub]))):
            req = ({"task": "clean", "language": cs["language"], "script": "none"} if sub == "en_ja"
                   else {**SET_REQ, "uncertain": spans(cs.get("uncertain", []), cand)})
            out.append((f"{sub}{i}", cs, cs["raw"], req))
    return out


def rkey(text, req):
    st, dy = server.build_system_prompt_parts(req)
    return hashlib.sha1(json.dumps([st, dy, server.wrap_transcript(text)], ensure_ascii=False).encode()).hexdigest()[:20]


def client():
    import boto3, botocore.config
    return boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client(
        "bedrock-runtime", region_name="us-west-2",
        config=botocore.config.Config(max_pool_connections=16, retries={"max_attempts": 8}, connect_timeout=10, read_timeout=60))


def call(c, text, req):
    st, dy = server.build_system_prompt_parts(req)
    r = c.converse(modelId=MODEL, system=[{"text": st}, {"cachePoint": {"type": "default"}}, {"text": dy}],
                   messages=[{"role": "user", "content": [{"text": server.wrap_transcript(text)}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    full = "".join(p.get("text", "") for p in r["output"]["message"]["content"])
    u = r["usage"]
    return [server.extract_result(full), u["outputTokens"], full,
            u["inputTokens"] + u.get("cacheReadInputTokens", 0) + u.get("cacheWriteInputTokens", 0)]


def cmd_run(cands, subs):
    cache = jload(PATH, {})
    jobs, seen = [], set()
    for r in range(max(runs_of(s) for s in subs)):        # run r of every subset / rule together
        for sub in subs:
            if r >= runs_of(sub):
                continue
            for cand in cands:
                for iid, _, text, req in items(sub, cand):
                    k = f"{rkey(text, req)}|{r}"
                    if k not in cache and k not in seen and text.strip():
                        seen.add(k); jobs.append((k, text, req))
    print(f"{len(jobs)} calls", flush=True)
    if not jobs:
        return
    c = client()
    done = [0]

    def do(j):
        k, text, req = j
        for attempt in range(6):
            try:
                out = call(c, text, req); break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        with L:
            cache[k] = out
            done[0] += 1
            if done[0] % 200 == 0:
                jsave(PATH, cache); print(f"  {done[0]} calls", flush=True)

    with cf.ThreadPoolExecutor(int(os.environ.get("PAR", 12))) as ex:
        list(ex.map(do, jobs))
    jsave(PATH, cache)


def cmd_import():
    """round 2's SPF2MTKU replies = the HEAD prompt with the v1 candidates (verified: same prompt for all 500)"""
    old = jload(f"{CACHE}/llm_SPF2MTKU.json", {})
    cache = jload(PATH, {})
    n = bad = 0
    for sub in ("ml2021_dev", "talcs_dev"):
        name, split, its = sample_spec(DS[sub])
        asr = jload(f"{CACHE}/asr_{name}_{split}.json", {})
        for iid, _, text, req in items(sub, "v1"):
            req0 = {**req, "uncertain": asr[f"{iid}|T"]["uncertain"]}
            if server.build_system_prompt_parts(req0) != server.build_system_prompt_parts(req):
                bad += 1; continue
            for r in range(3):
                o = old.get(f"{sub}|{iid}|{r}")
                if o and text.strip():
                    cache[f"{rkey(text, req)}|{r}"] = o; n += 1
    jsave(PATH, cache)
    print(f"imported {n} replies, {bad} items whose recomputed v1 candidates differ from the cache")


def guard(g, text, o, req):
    """-> (output, fired info | None)"""
    if g == "none" or not text.strip():
        return o[0], None
    mode = "expected" if "e" in g[1:] else "revert"
    k = int(g[1:].rstrip("ern"))
    return server.guard_result(text, o[2], o[0], req.get("replacements", []), req.get("task", "clean"), k, mode,
                               false_starts="n" not in g[1:])


def numnorm(s):
    """--numnorm: every number as its digits (server._num_merge), so 十分鐘 / 10 分鐘 score the same against a
    reference that writes numbers in Chinese characters (ML2021 / TALCS / the TTS sentences)."""
    lead, toks = server._gtokens(s)
    out = lead
    for norm, text, gap in server._num_merge(toks):
        out += (f" {norm} " if norm != text.lower() and norm[:1].isdigit() else text) + gap
    return out


NUMNORM = "--numnorm" in sys.argv


def cmd_score(cands, subs, guards, show=0):
    cache = jload(PATH, {})
    llm_terms = APP_REQ["terms"]
    summary = {}
    rng = lambda xs: f"{statistics.mean(xs):.2%} [{min(xs):.2%}-{max(xs):.2%}]"
    examples = []
    for sub in subs:
        R = runs_of(sub)
        print(f"\n== {sub} (runs {R})")
        for cand in cands:
            its = items(sub, cand)
            outs = {}
            missing = 0
            for iid, ref, text, req in its:
                for r in range(R):
                    o = cache.get(f"{rkey(text, req)}|{r}") if text.strip() else ["", 0, "", 0]
                    if o is None:
                        missing += 1
                    outs[(iid, r)] = o
            if missing:
                print(f"  {cand}: {missing} replies missing (run first)"); continue
            ncand = sum(bool(u["candidates"]) for _, _, _, req in its for u in req.get("uncertain", []))
            for g in guards:
                tag = f"{cand}+{g}"
                per_run, fired, cls, cb, cw, toks = [], 0, collections.Counter(), 0, 0, []
                for r in range(R):
                    rows = []
                    for iid, ref, text, req in its:
                        o = outs[(iid, r)]
                        y, info = guard(g, text, o, req)
                        if info:
                            fired += 1
                            if show and len(examples) < 4000:
                                examples.append((sub, tag, iid, text, o[0], y, info, ref if isinstance(ref, str) else ""))
                        if NUMNORM:
                            ref, text, y = (numnorm(ref) if isinstance(ref, str) else ref), numnorm(text), numnorm(y)
                        rows.append((ref, text, y, o))
                        if o[1]:
                            toks.append(o[1])
                    per_run.append(rows)
                n = len(its)
                s = {"n": n, "runs": R, "fired": fired / (n * R), "med_out": statistics.median(toks) if toks else 0,
                     "spans_with_cands": ncand}
                if sub in DS:
                    c0 = cmer((ref, t) for ref, t, _, _ in per_run[0]); m0 = mer((ref, t) for ref, t, _, _ in per_run[0])
                    c1 = [cmer((ref, y) for ref, _, y, _ in rows) for rows in per_run]
                    m1 = [mer((ref, y) for ref, _, y, _ in rows) for rows in per_run]
                    for rows in per_run:
                        for ref, t, y, _ in rows:
                            e1, e0 = cedits(ref, y)[0], cedits(ref, t)[0]
                            if e1 > e0:
                                cw += 1; cls[classify(ref, t, y, llm_terms)] += 1
                            elif e1 < e0:
                                cb += 1
                    s.update(cmer_asr=c0, mer_asr=m0, cmer=c1, mer=m1, better=cb / R, worse=cw / R, classes=dict(cls))
                    line = (f"cMER {c0:.2%} -> {rng(c1)}  MER {m0:.2%} -> {statistics.mean(m1):.2%}  better {cb/R:.1f} "
                            f"worse {cw/R:.1f}/run  " + " ".join(f"{k} {v}" for k, v in cls.most_common()))
                elif sub in ("tts", "tts_qwen"):
                    e = sum(cer(ref, y)[0] for rows in per_run for ref, _, y, _ in rows)
                    nn = sum(cer(ref, y)[1] for rows in per_run for ref, _, y, _ in rows)
                    e0 = sum(cer(ref, t)[0] for rows in per_run for ref, t, _, _ in rows)
                    w = collections.Counter(y for rows in per_run for ref, t, y, _ in rows if cer(ref, y)[0] > cer(ref, t)[0])
                    b = sum(cer(ref, y)[0] < cer(ref, t)[0] for rows in per_run for ref, t, y, _ in rows)
                    s.update(cer_asr=e0 / nn, cer=e / nn, better=b, worse=sum(w.values()), n_out=n * R,
                             worse_out=dict(w.most_common(8)))
                    line = (f"CER {e0/nn:.1%} -> {e/nn:.1%}  better {b} worse {sum(w.values())}/{n*R}  "
                            + " | ".join(f"x{k} {o}" for o, k in w.most_common(4)))
                elif sub == "numbers":
                    nk = lambda x: x.replace(" ", "").replace(",", "").replace("，", "")
                    conv = [0, 0]; keep = [0, 0]; fails = collections.Counter()
                    for rows in per_run:
                        for cs, _, y, _ in rows:
                            for d in cs["digits"]:
                                ok = nk(d) in nk(y); conv[0] += ok; conv[1] += 1
                                if not ok: fails[(d, y[:40])] += 1
                            for kw in cs["keep"]:
                                ok = kw in y; keep[0] += ok; keep[1] += 1
                                if not ok: fails[(kw, y[:40])] += 1
                    s.update(conv=conv, keep=keep)
                    line = f"converted {conv[0]}/{conv[1]} kept {keep[0]}/{keep[1]}  fails: " + "; ".join(
                        f"{a} -> {b} x{k}" for (a, b), k in fails.most_common(6))
                else:
                    f = [0, 0]; kp = [0, 0]; fails = collections.Counter()
                    for rows in per_run:
                        for cs, _, y, _ in rows:
                            ok = passes(cs, y); t = kp if is_keep(cs) else f
                            t[0] += ok; t[1] += 1
                            if not ok:
                                fails[(cs["raw"][:18], y[:40])] += 1
                    s.update(fix=f, keep=kp)
                    line = f"fix {f[0]}/{f[1]} keep {kp[0]}/{kp[1]}  fails: " + "; ".join(
                        f"{a} -> {b} x{k}" for (a, b), k in fails.most_common(3))
                print(f"  {tag:14} fired {s['fired']:5.1%}  {line}  med out {s['med_out']:.0f} tok  cand-spans {ncand}")
                summary[f"{tag}|{sub}"] = s
    return summary, examples


def changed(sub, cands):
    """ids of the items whose request differs between the candidate rules"""
    reqs = [{iid: rkey(text, req) for iid, _, text, req in items(sub, c)} for c in cands]
    return {iid for iid in reqs[0] if len({r[iid] for r in reqs}) > 1}


def cmd_extra(cands, subs, runs):
    """more runs, only for the items a candidate rule changes (cheap, less noise on the 3b comparison)"""
    cache = jload(PATH, {})
    jobs = []
    for sub in subs:
        ch = changed(sub, cands)
        for cand in cands:
            for iid, _, text, req in items(sub, cand):
                if iid in ch and text.strip():
                    jobs += [(f"{rkey(text, req)}|{r}", text, req) for r in range(runs) if f"{rkey(text, req)}|{r}" not in cache]
    jobs = list({j[0]: j for j in jobs}.values())
    print(f"{len(jobs)} calls", flush=True)
    c = client()

    def do(j):
        for attempt in range(6):
            try:
                out = call(c, j[1], j[2]); break
            except Exception:
                if attempt == 5:
                    raise
                time.sleep(5 * (attempt + 1))
        with L:
            cache[j[0]] = out
    with cf.ThreadPoolExecutor(int(os.environ.get("PAR", 12))) as ex:
        list(ex.map(do, jobs))
    jsave(PATH, cache)


def cmd_diff(cands, subs, runs, g="none"):
    """the changed items only: content-token errors per run (datasets: cedits vs the reference; tts: CER edits),
    mean over `runs` runs, ASR for reference, and the outputs that differ"""
    cache = jload(PATH, {})
    for sub in subs:
        ch = changed(sub, cands)
        print(f"\n== {sub}: {len(ch)} changed items, {runs} runs")
        for cand in cands:
            e = e0 = 0; pulls = collections.Counter()
            for iid, ref, text, req in items(sub, cand):
                if iid not in ch:
                    continue
                f = (lambda a, b: cer(a, b)[0]) if sub == "tts" else (lambda a, b: cedits(a, b)[0])
                e0 += f(ref, text) * runs
                for r in range(runs):
                    o = cache[f"{rkey(text, req)}|{r}"]
                    y, _ = guard(g, text, o, req)
                    e += f(ref, y)
                    for u in req.get("uncertain", []):
                        for t in u["candidates"]:
                            if t.lower() in y.lower() and t.lower() not in text.lower() and t.lower() not in ref.lower():
                                pulls[t] += 1
            print(f"  {cand:6} errors/run {e/runs:6.1f} (ASR {e0/runs:.0f})  wrong terms pulled in: "
                  + ", ".join(f"{t} x{k}" for t, k in pulls.most_common()))


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    opt = lambda k, d=None: sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
    for k in ("--guards", "--json", "--show", "--runs"):
        if k in sys.argv:
            args.remove(opt(k))
    cmd = args[0]
    if cmd == "import":
        cmd_import(); sys.exit()
    cands = args[1].split(",")
    subs = args[2].split(",") if len(args) > 2 and args[2] != "all" else ALL
    if cmd == "run":
        cmd_run(cands, subs)
    elif cmd == "extra":
        cmd_extra(cands, subs, int(opt("--runs", 12)))
    elif cmd == "diff":
        cmd_diff(cands, subs, int(opt("--runs", 12)), opt("--guards", "none"))
    else:
        summ, ex = cmd_score(cands, subs, opt("--guards", "none").split(","), int(opt("--show", 0)))
        if opt("--json"):
            jsave(opt("--json"), summ)
        if opt("--show"):
            jsave(f"{CACHE}/acc3ab_examples.json", ex)
            for e in ex[:int(opt("--show"))]:
                print(f"\n[{e[0]} {e[1]} {e[2]}] d={e[6]['distance']}\n  asr: {e[3]}\n  llm: {e[4]}\n  out: {e[5]}\n  ref: {e[7]}")

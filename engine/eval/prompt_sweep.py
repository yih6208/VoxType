"""Sweep prompt variants of the zh cleanup prompt: cleanup case sets (dev / held-out / codeswitch) and LLM cleanup of
   real ASR output from a dataset sample (ds_asr.py cache), interleaved, same requests for every variant.
   .venv/bin/python eval/prompt_sweep.py RUNS DS_RUNS VARIANTS [ml2021:dev:200,talcs:dev:150]
   VARIANTS: comma list of names in VARIANTS below ("A" = eval/_baseline_server.py unchanged).
   A variant = profile overrides (per PROFILES key) + text replacements on the built (static, dynamic) prompt,
   applied to the baseline builder, so candidates can be compared before editing server.py.
   Sets use compare_prompts.py's request (terms, replacements, script tw, zh, no notes / history);
   datasets use the app's request (audit_cases.BASE-like: notes + history fixes, script tw for ml2021, cn for talcs)
   and the ASR variant T (user's terms as Whisper prompt, uncertain spans).
   Output: per-variant table + per-case dev passes; LLM outputs cached in $DS_CACHE/llm_<variant>.json
   (cache key = sub|id|run: change a variant's text => give it a new name).
   Round 2 (2026-12-09): eval/_baseline_server.py = HEAD after round 1 (H2), variant "R0"; the round-1 G*/H*/C*
   variants are defined against the round-1 baseline (git show 4563ba8:engine/eval/... / eb48e10^:engine/server.py)
   and no longer apply.  A variant is (profile overrides, text replacements) or a dict
   {"prof", "reps", "req": fn(req, text) -> req (request construction), "post": fn(st, dy, req) -> (st, dy)}.
   A replacement (old, new, "opt") may be missing from the prompt (e.g. the uncertain block).
   Dataset spec: name:split:n[:seed[:exclude_n]] (ds_common.sample_spec). DSV=T,E: T = the app's vocabulary
   (ASR with the user's terms, request with terms / rules / history), E = empty vocabulary (ASR without terms,
   request without terms / rules / notes / history); E results are listed as <sub>_E.
   Per dataset: cMER / MER mean over runs with [min-max] of the per-run values, better / worse items per run,
   worse classes (ds_common.classify, summed over runs), median output tokens."""
import json, os, sys, threading, statistics, collections, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import _baseline_server as base, boto3
from case_score import passes, is_keep
from ds_common import sample, edits, mer, cedits, cmer, app_vocab, jload, jsave, CACHE

MODEL = "us.anthropic.claude-haiku-5-5"
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2",
                                                       config=__import__("botocore.config").config.Config(
                                                           max_pool_connections=16, retries={"max_attempts": 8}, connect_timeout=10, read_timeout=60))
S, v, llm_terms, asr_terms = app_vocab()

# ---------------------------------------------------------------------------------------------------------------
EX_TW = "迫不急待 -> 迫不及待, 我因該可以 -> 我應該可以, 準時出系 -> 準時出席, 一石二鳥的效過 -> 一石二鳥的效果, "
EX_CN = "迫不急待 -> 迫不及待, 我因该可以 -> 我应该可以, 准时出系 -> 准时出席, 一石二鸟的效过 -> 一石二鸟的效果, "
ENG = "我想吃 I scream -> 我想吃 ice cream, 看一下 men you -> 看一下 menu"
UNC_OLD = '(e.g. "get lab" -> GitLab, "jay son" -> JSON)'
UNC_NEW = '(e.g. "men you" -> menu, "lap top" -> laptop)'
RULE_OLD = ("most plausibly said - one that sounds alike and fits the sentence.")
RULE_NEW = ("most plausibly said - one that sounds alike and fits the sentence. A phrase that is not normal Chinese, "
            "or a real word whose meaning does not fit, was misheard: replace it with the similar-sounding phrase "
            "that makes sense.")
CHK_OLD = "Write <check></check> if everything makes sense."
RULE4 = (" A phrase that does not read as normal Chinese was misheard: replace it with the similar-sounding "
         "phrase that makes sense.")
CHK_NEW = "Write <check></check> if everything makes sense. Apply every fix you list in <check> to the result."

TR_OLD = ("Never translate a correctly heard word into another language: an English word in a Chinese or Japanese "
          "sentence (log, bug, build, meeting ...) stays in English, and vice versa.")
TR_NEW = ("Never translate a correctly heard word, phrase or sentence into another language: English words in a "
          "Chinese or Japanese sentence (log, bug, build, meeting ...) and whole English sentences stay in English, "
          "and vice versa.")
TERM_OLD = "\n- Spell these terms exactly like this:"
TERM_NEW = ("\n- Use a term from the term list only where the speaker said that term (or something that sounds like "
            "it); never turn an ordinary word, a letter or a short abbreviation into a term."
            "\n- Spell these terms exactly like this:")


def P(tw_ex, tw_chk, cn_ex, cn_chk):
    return {"zh": {"examples": tw_ex, "check": tw_chk}, "zh-cn": {"examples": cn_ex, "check": cn_chk}}


G1B_P = P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
          EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)")

VARIANTS = {
    "A": ({}, []),
    # G1: generic examples, same lessons (homophone, idiom, misheard English phrase, unreadable idiom in <check>)
    "G1": (P(EX_TW + ENG, "新況神宜 -> 心曠神怡 (風景); I scream -> ice cream (吃)",
             EX_CN + ENG, "新况神宜 -> 心旷神怡 (风景); I scream -> ice cream (吃)"), [(UNC_OLD, UNC_NEW)]),
    "G1b": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
              EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)"), [(UNC_OLD, UNC_NEW)]),
    # G2: G1 + rule "unreadable phrase / wrong-meaning real word -> similar-sounding sensible phrase" + apply-all
    "G2": (P(EX_TW + ENG, "新況神宜 -> 心曠神怡 (風景); I scream -> ice cream (吃)",
             EX_CN + ENG, "新况神宜 -> 心旷神怡 (风景); I scream -> ice cream (吃)"),
           [(UNC_OLD, UNC_NEW), (RULE_OLD, RULE_NEW), (CHK_OLD, CHK_NEW)]),
    # G3: G2 + a same-sound-wrong-meaning example (在 / 再)
    "G3": (P(EX_TW + "請你在檢查一次 -> 請你再檢查一次, " + ENG, "新況神宜 -> 心曠神怡 (風景); I scream -> ice cream (吃)",
             EX_CN + "请你在检查一次 -> 请你再检查一次, " + ENG, "新况神宜 -> 心旷神怡 (风景); I scream -> ice cream (吃)"),
           [(UNC_OLD, UNC_NEW), (RULE_OLD, RULE_NEW), (CHK_OLD, CHK_NEW)]),
    "G2b": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
              EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)"),
            [(UNC_OLD, UNC_NEW), (RULE_OLD, RULE_NEW), (CHK_OLD, CHK_NEW)]),
    # milder rule (only phrases that are not normal Chinese; G2's "real word whose meaning does not fit" made it
    # translate / replace correct English words such as meeting)
    "G4": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
             EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)"),
           [(UNC_OLD, UNC_NEW), (RULE_OLD, RULE_OLD + RULE4), (CHK_OLD, CHK_NEW)]),
    "G5": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
             EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)"),
           [(UNC_OLD, UNC_NEW), (CHK_OLD, CHK_NEW)]),
    "G6": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
             EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)"),
           [(UNC_OLD, UNC_NEW), (RULE_OLD, RULE_OLD + RULE4)]),
    # C: G1b + fixes for what the dataset sample showed: whole English sentences translated into Chinese
    # (I think ... -> 我覺得..., At present -> 目前) and ordinary words / letters turned into terms (st -> Slack)
    "C1": (G1B_P, [(UNC_OLD, UNC_NEW), (TR_OLD, TR_NEW)]),
    "C2": (G1B_P, [(UNC_OLD, UNC_NEW), (TR_OLD, TR_NEW), (TERM_OLD, TERM_NEW)]),
    "C3": (G1B_P, [(UNC_OLD, UNC_NEW), (TERM_OLD, TERM_NEW)]),
    # G1 tweaks for the 講雜 -> 夾雜 case (Chinese non-word inside a Chinese + English sentence)
    "G1c": (P(EX_TW + "I scream -> ice cream, 看一下 men you -> 看一下 menu", "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
              EX_CN + "I scream -> ice cream, 看一下 men you -> 看一下 menu", "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)"),
            [(UNC_OLD, UNC_NEW)]),
    "G1d": (P(EX_TW + ENG, "穿流不吸 -> 川流不息; I scream -> ice cream (吃)",
              EX_CN + ENG, "穿流不吸 -> 川流不息; I scream -> ice cream (吃)"), [(UNC_OLD, UNC_NEW)]),
    "G1e": (P(EX_TW + "用 email 連落我 -> 用 email 聯絡我, " + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃)",
              EX_CN + "用 email 连落我 -> 用 email 联络我, " + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃)"),
            [(UNC_OLD, UNC_NEW)]),
    "G1f": (P(EX_TW + "用 email 連落我 -> 用 email 聯絡我, " + ENG, "穿流不吸 -> 川流不息; I scream -> ice cream (吃)",
              EX_CN + "用 email 连落我 -> 用 email 联络我, " + ENG, "穿流不吸 -> 川流不息; I scream -> ice cream (吃)"),
            [(UNC_OLD, UNC_NEW)]),
    # H: G1b with a <check> English example that is not sensible English (men you), so the example does not teach
    # replacing an English word that makes sense (TTS: ordinary English words replaced by vocabulary terms got more frequent with G1b)
    "H1": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); men you -> menu (點餐)",
             EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); men you -> menu (点餐)"), [(UNC_OLD, UNC_NEW)]),
    "H2": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); men you -> menu (點餐)",
             EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); men you -> menu (点餐)"), [(UNC_OLD, UNC_NEW), (TERM_OLD, TERM_NEW)]),
    "H3": (P(EX_TW + ENG, "穿流不吸 -> 川流不息; men you -> menu (點餐)",
             EX_CN + ENG, "穿流不吸 -> 川流不息; men you -> menu (点餐)"), [(UNC_OLD, UNC_NEW)]),
    "H4": (P(EX_TW + ENG, "穿流不吸 -> 川流不息 (車子); I scream -> ice cream (吃); men you -> menu (點餐)",
             EX_CN + ENG, "穿流不吸 -> 川流不息 (车子); I scream -> ice cream (吃); men you -> menu (点餐)"),
           [(UNC_OLD, UNC_NEW), (TERM_OLD, TERM_NEW)]),
}
VARIANTS["A"] = VARIANTS["R0"] = ({}, [])
# ---- round 2 (2026-12-09), against the H2 baseline (R0) ----------------------------------------------------------
from req_filter import relevant_terms, relevant_rules
R_FILL = "and add proper punctuation."
R_ONLY = ("Only change what is wrong: if a phrase already makes sense, keep the speaker's own wording. Do not "
          "rephrase, formalize or reorder sentences that are fine.")
R_TERMRULE = ("Use a term from the term list only where the speaker said that term (or something that sounds like "
              "it); never turn an ordinary word, a letter or a short abbreviation into a term.")
R_UNC = "often a term from the term list or a common English word that sounds similar"
R_CHK_END = "Write <check></check> if everything makes sense."
# F: keep every non-filler word (TALCS: the LLM drops 就可以了 / 這個 / 了 and shortens long sentences)
KEEP_WORDS = (R_FILL, R_FILL + " Keep every other word the speaker said, small words and particles too; do not "
              "shorten sentences.")
# M: stronger minimal-edit principle
MIN_EDIT = (R_ONLY, "Make the smallest possible edit: change only words that were misheard. Never replace a "
            "correct word with a synonym, never rephrase, reorder, formalize, shorten or add words, and keep numbers "
            "written the way they were heard. When unsure whether a word was misheard, keep it.")
# T: whole English sentences / phrases stay English (round 1 C1)
TR_ALL = (TR_OLD, TR_NEW)
# K: the result is the transcript + the listed fixes, nothing else
CHK_ONLY = (R_CHK_END, R_CHK_END + " The result must be the transcript with exactly these fixes applied, fillers and "
            "stutters removed and punctuation added - change nothing else.")
# K2: like K, and every heard part must be copied verbatim from the transcript
CHK_VERB = ("write ONE line with only the words that are really misheard",
            "write ONE line with only the words that are really misheard (copy each heard part verbatim from the "
            "transcript)")
# X: a phrase that makes no sense is a mishearing - fix it (counterweight to M; dev audit: 痛哭流涕 / 回復 missed)
SENSE_FIX = ("most plausibly said - one that sounds alike and fits the sentence.",
             "most plausibly said - one that sounds alike and fits the sentence. A phrase that makes no sense where it "
             "stands is a mishearing: fix it.")
# U: uncertain-span wording without the term-list nudge
UNC_NOTERM = (R_UNC, "often a common word or a term that sounds similar", "opt")


def _unc_thresh(th):
    def f(req, text):
        req["uncertain"] = [u for u in req.get("uncertain", []) if u["p"] < th]
        return req
    return f


def _rel(similar=True, rules=True):
    def f(req, text):
        reps = req.get("replacements", [])
        if rules:
            req["replacements"] = relevant_rules(text, reps)
        if req.get("terms"):
            req["terms"] = relevant_terms(text, req.get("uncertain", []), req["terms"], req["replacements"], similar)
        return req
    return f


def _rules_only(req, text):
    req["replacements"] = relevant_rules(text, req.get("replacements", []))
    return req


def _conf_note(st, dy, req):
    """dynamic note when the recognizer was confident about everything"""
    if req.get("uncertain"):
        return st, dy
    return st, ("\n\nThe recognizer was confident about every word of this transcript: change a word only if it "
                "clearly makes no sense." + dy)


# F2: keep words list made explicit (TALCS FMTK leftovers: sentence-opening 那 / 對 / 行, 的, 了 dropped)
KEEP_WORDS2 = (R_FILL, R_FILL + " Keep every other word the speaker said: words that open a sentence (so, then, "
               "right, OK ...), small words and particles too; do not shorten sentences.")
# NF: no "false starts" in the removal rule (a restarted phrase stays; the references keep them)
NO_FS = ("Remove filler words, stutters and false starts (e.g.", "Remove filler words and stutters (e.g.")

def _min_first(st, dy, req):
    """P: the minimal-edit rule first (right after 'Your job'), before the fix-errors rule"""
    lines = st.split("\n")
    i = next(k for k, l in enumerate(lines) if l.startswith("- Make the smallest possible edit"))
    j = next(k for k, l in enumerate(lines) if l.startswith("- ") and "filler" in l)
    lines.insert(j + 1, lines.pop(i))
    return "\n".join(lines), dy


UNC_KEEP = "Keep a part unchanged if it already makes sense."
CONF_REST = (UNC_KEEP, UNC_KEEP + " Everything else in the transcript was heard with high confidence: change it only if "
             "it clearly cannot be what the speaker said.", "opt")


def _conf_all(st, dy, req):
    """S: no uncertain part -> say the whole transcript was heard with high confidence"""
    if req.get("uncertain"):
        return st, dy
    return st, ("\n\nThe recognizer was confident about the whole transcript: change a word only if it clearly "
                "cannot be what the speaker said." + dy)


def _chain(*fs):
    def f(st, dy, req):
        for g in fs:
            st, dy = g(st, dy, req)
        return st, dy
    return f


NO_IDIOM = ("\n- Think about idioms (成語), common collocations and what the whole sentence is trying to say.", "")
NO_IDIOM_CN = ("\n- Think about idioms (成语), common collocations and what the whole sentence is trying to say.", "", "opt")
SP = [KEEP_WORDS2, MIN_EDIT, TR_ALL, CHK_ONLY, UNC_NOTERM, CONF_REST]
SP_POST = _chain(_min_first, _conf_all)

VARIANTS.update({
    # chosen prompt (SPF2MTKU) + request construction
    "SP_RT": {"reps": SP, "post": SP_POST, "req": _rel(True)},
    "SP_RR": {"reps": SP, "post": SP_POST, "req": _rules_only},
    # I: without the idioms / "whole sentence" rule (invites rewriting by meaning)
    "SPI": {"reps": SP + [(NO_IDIOM[0], "", "opt"), NO_IDIOM_CN], "post": SP_POST},
    "SPIK2": {"reps": SP + [(NO_IDIOM[0], "", "opt"), NO_IDIOM_CN, CHK_VERB], "post": SP_POST},
    "SF2MTK": {"reps": [KEEP_WORDS2, MIN_EDIT, TR_ALL, CHK_ONLY, CONF_REST], "post": _conf_all},
    "SPF2MTKU": {"reps": [KEEP_WORDS2, MIN_EDIT, TR_ALL, CHK_ONLY, UNC_NOTERM, CONF_REST],
                 "post": _chain(_min_first, _conf_all)},
    "F2MTKU": ({}, [KEEP_WORDS2, MIN_EDIT, TR_ALL, CHK_ONLY, UNC_NOTERM]),
    "F2NMTKU": ({}, [NO_FS, KEEP_WORDS2, MIN_EDIT, TR_ALL, CHK_ONLY, UNC_NOTERM]),
    "PF2MTKU": {"reps": [KEEP_WORDS2, MIN_EDIT, TR_ALL, CHK_ONLY, UNC_NOTERM], "post": _min_first},
    "F": ({}, [KEEP_WORDS]),
    "FMTKU": ({}, [KEEP_WORDS, MIN_EDIT, TR_ALL, CHK_ONLY, UNC_NOTERM]),
    "F2MTK": ({}, [KEEP_WORDS2, MIN_EDIT, TR_ALL, CHK_ONLY]),
    "NFMTK": ({}, [NO_FS, KEEP_WORDS, MIN_EDIT, TR_ALL, CHK_ONLY]),
    "M": ({}, [MIN_EDIT]),
    "T": ({}, [TR_ALL]),
    "K": ({}, [CHK_ONLY]),
    "K2": ({}, [CHK_ONLY, CHK_VERB]),
    "X": ({}, [SENSE_FIX]),
    "U": ({}, [UNC_NOTERM]),
    "FM": ({}, [KEEP_WORDS, MIN_EDIT]),
    "FMT": ({}, [KEEP_WORDS, MIN_EDIT, TR_ALL]),
    "FMTK": ({}, [KEEP_WORDS, MIN_EDIT, TR_ALL, CHK_ONLY]),
    "FMTKX": ({}, [KEEP_WORDS, MIN_EDIT, TR_ALL, CHK_ONLY, SENSE_FIX]),
    # request construction (app side): only relevant terms / rules; uncertain threshold
    "RT": {"req": _rel(True)},
    "RT1": {"req": _rel(False)},
    "RR": {"req": _rules_only},
    "U3": {"req": _unc_thresh(0.3)},
    "CN": {"post": _conf_note},
})
# ---------------------------------------------------------------------------------------------------------------
L = threading.Lock()


def spec(var):
    x = VARIANTS[var]
    if isinstance(x, dict):
        return x.get("prof", {}), x.get("reps", []), x.get("req"), x.get("post")
    return x[0], x[1], None, None


def build(var, req):
    prof, reps, _, post = spec(var)
    with L:
        saved = {k: base.PROFILES[k] for k in prof}
        for k, o in prof.items():
            base.PROFILES[k] = {**base.PROFILES[k], **o}
            if k == "zh":   # auto inherits zh's examples
                base.PROFILES["auto"] = {**base.PROFILES["auto"], **o}
        try:
            st, dy = base.build_system_prompt_parts(req)
        finally:
            for k, o in saved.items():
                base.PROFILES[k] = o
    for rep in reps:
        old, new = rep[0], rep[1]
        hit = old in st or old in dy
        if not hit and not (old == UNC_OLD and not req.get("uncertain")) and "opt" not in rep[2:]:
            raise SystemExit(f"variant {var}: {old!r} not found")
        st, dy = st.replace(old, new), dy.replace(old, new)
    if post:
        st, dy = post(st, dy, req)
    return st, dy


def call(var, text, req):
    rq = spec(var)[2]
    if rq:
        req = rq(dict(req), text)
    st, dy = build(var, req)
    r = c.converse(modelId=MODEL, system=[{"text": st}, {"cachePoint": {"type": "default"}}, {"text": dy}],
                   messages=[{"role": "user", "content": [{"text": base.wrap_transcript(text)}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    full = "".join(p.get("text", "") for p in r["output"]["message"]["content"])
    return base.extract_result(full), r["usage"]["outputTokens"], full, r["usage"]["inputTokens"] + \
        r["usage"].get("cacheReadInputTokens", 0) + r["usage"].get("cacheWriteInputTokens", 0)


if __name__ == "__main__":
    runs, ds_runs = int(sys.argv[1]), int(sys.argv[2])
    names = sys.argv[3].split(",")
    ds_spec = sys.argv[4] if len(sys.argv) > 4 else "ml2021:dev:300,talcs:dev:200"
    conds = os.environ.get("DSV", "T").split(",")
    from ds_common import sample_spec, classify
    SET_REQ = {"task": "clean", "terms": llm_terms, "replacements": v["replacements"], "script": "tw", "language": "zh"}
    from audit_cases import BASE as APP_REQ
    # the app's history (pastCorrections) changes while the app is used: freeze the request for comparable runs
    if os.path.exists(f"{CACHE}/app_req.json"):
        APP_REQ = json.load(open(f"{CACHE}/app_req.json"))
    EMPTY_REQ = {"task": "clean", "language": "zh", "terms": [], "replacements": [], "user_notes": "", "history_fixes": []}
    jobs = []
    set_files = os.environ.get("SETS", "eval/cleanup_cases.json,eval/cleanup_heldout.json,eval/cleanup_codeswitch.json")
    for fname in [f for f in set_files.split(",") if f] if runs else []:
        for cs in json.load(open(fname)):
            for r in range(runs):
                for nm in names:
                    jobs.append(("set", fname.split("_")[-1][:-5], nm, r, cs,
                                 {**SET_REQ, "uncertain": cs.get("uncertain", [])}, cs["raw"]))
    for sp in [x for x in ds_spec.split(",") if x] if ds_runs else []:
        sname, split, items = sample_spec(sp)
        seedtag = "@" + sp.split(":")[3] if sp.count(":") >= 3 else ""
        asr = jload(f"{CACHE}/asr_{sname}_{split}.json", {})
        for cond in conds:
            sub = f"{sname}_{split}" + ("" if cond == "T" else "_" + cond) + seedtag
            reqb = APP_REQ if cond == "T" else EMPTY_REQ
            for it in items:
                a = asr.get(f"{it['id']}|{cond}")
                if a is None:
                    continue
                it = {**it, "asr": a}
                for r in range(ds_runs):
                    for nm in names:
                        jobs.append(("ds", sub, nm, r, it, {**reqb, "script": "tw" if sname == "ml2021" else "cn",
                                                            "uncertain": a["uncertain"]}, a["text"]))
    tts_truth = []
    if os.environ.get("TTS"):   # TTS pipeline set (eval/tts, the user's domain sentences); ASR cached once
        tts_truth = [l.strip() for l in open("eval/tts_sentences.txt") if l.strip()]
        tpath = f"{CACHE}/asr_tts.json"
        tts_asr = jload(tpath, [])
        if len(tts_asr) != len(tts_truth):
            import server, soundfile as sf
            w = server.Worker()
            tts_asr = [w.transcribe(sf.read(f"eval/tts/{i+1:02d}.wav", dtype="float32")[0], S["asrModel"], "zh",
                                    asr_terms, "tw", confidence=True) for i in range(len(tts_truth))]
            jsave(tpath, tts_asr)
        for i, t in enumerate(tts_truth):
            for r in range(int(os.environ["TTS"])):
                for nm in names:
                    jobs.append(("tts", "tts", nm, r, {"i": i, "ref": t, "asr": tts_asr[i]},
                                 {**SET_REQ, "uncertain": tts_asr[i]["uncertain"]}, tts_asr[i]["text"]))
    # interleave: run r of every variant together, so drift over time hits all variants alike
    jobs.sort(key=lambda j: j[3])
    caches = {nm: jload(f"{CACHE}/llm_{nm}.json", {}) for nm in names}

    import time as _t
    done = [0]

    def jkey(j):   # every result is cached (datasets, case sets, TTS), so a crash / rerun only pays for new calls
        kind, sub, nm, r, obj, req, text = j
        return f"{sub}|{obj['id']}|{r}" if kind == "ds" else f"{kind}:{sub}|{text}|{r}"

    def do(j):
        kind, sub, nm, r, obj, req, text = j
        key = jkey(j)
        if key in caches[nm]:
            return j, caches[nm][key]
        if kind == "ds" and not text.strip():
            return j, ["", 0, "", 0]
        for attempt in range(6):
            try:
                out = list(call(nm, text, req)); break
            except SystemExit:
                raise
            except Exception as e:      # SSL EOF / throttling beyond botocore's retries
                if attempt == 5:
                    raise
                _t.sleep(5 * (attempt + 1))
        with L:
            caches[nm][key] = out
            done[0] += 1
            if done[0] % 400 == 0:
                for n2 in names:
                    jsave(f"{CACHE}/llm_{n2}.json", caches[n2])
                print(f"  {done[0]} calls", flush=True)
        return j, out

    todo = sum(1 for j in jobs if jkey(j) not in caches[j[2]])
    print(f"{len(jobs)} jobs, {todo} calls", flush=True)
    with cf.ThreadPoolExecutor(int(os.environ.get("PAR", 12))) as ex:
        res = list(ex.map(do, jobs))
    for nm in names:
        jsave(f"{CACHE}/llm_{nm}.json", caches[nm])

    rng = lambda xs: f"{statistics.mean(xs):.2%} [{min(xs):.2%}-{max(xs):.2%}]"
    summary = {}
    print(f"\nruns={runs} ds_runs={ds_runs}")
    for nm in names:
        line = []
        for sub in ("cases", "heldout", "codeswitch"):
            f = [0, 0]; k = [0, 0]
            for (kind, s, n2, r, cs, _, _), out in res:
                if kind != "set" or s != sub or n2 != nm: continue
                ok = passes(cs, out[0])
                if is_keep(cs): k[0] += ok; k[1] += 1
                else: f[0] += ok; f[1] += 1
            if f[1] + k[1]:
                line.append(f"{sub[:4]} fix {f[0]:3}/{f[1]} keep {k[0]:3}/{k[1]}")
                summary[f"{nm}|{sub}"] = {"fix": f, "keep": k}
        toks = [out[1] for (kind, s, n2, *_), out in res if n2 == nm and kind == "set"]
        print(f"{nm:6} " + " | ".join(line) + (f" | set med out {statistics.median(toks):.0f} tok" if toks else ""))
        for sub in sorted({j[1] for j, _ in res if j[0] == "ds"}):
            mine = [(r, it, out) for (kind, s, n2, r, it, _, _), out in res if kind == "ds" and s == sub and n2 == nm]
            if not mine:
                continue
            rs = sorted({r for r, _, _ in mine})
            per = lambda r: [(it, out) for rr, it, out in mine if rr == r]
            c0 = cmer((it["ref"], it["asr"]["text"]) for it, _ in per(rs[0]))
            m0 = mer((it["ref"], it["asr"]["text"]) for it, _ in per(rs[0]))
            c1 = [cmer((it["ref"], o[0]) for it, o in per(r)) for r in rs]
            m1 = [mer((it["ref"], o[0]) for it, o in per(r)) for r in rs]
            cls = collections.Counter()
            cb = cw = 0
            for _, it, o in mine:
                e1, e0 = cedits(it["ref"], o[0])[0], cedits(it["ref"], it["asr"]["text"])[0]
                if e1 > e0:
                    cw += 1; cls[classify(it["ref"], it["asr"]["text"], o[0], llm_terms)] += 1
                elif e1 < e0:
                    cb += 1
            tk = [o[1] for _, _, o in mine if o[1]]
            n_it = len(per(rs[0]))
            print(f"       {sub:22} n={n_it} cMER {c0:.2%} -> {rng(c1)} (better {cb/len(rs):.0f} worse {cw/len(rs):.0f}"
                  f" /run)  MER {m0:.2%} -> {rng(m1)}  med out {statistics.median(tk) if tk else 0:.0f} tok"
                  f"  worse: " + " ".join(f"{k} {v}" for k, v in cls.most_common()))
            summary[f"{nm}|{sub}"] = {"n": n_it, "runs": len(rs), "cmer_asr": c0, "cmer": c1, "mer_asr": m0, "mer": m1,
                                      "better": cb / len(rs), "worse": cw / len(rs), "classes": dict(cls),
                                      "med_out": statistics.median(tk) if tk else 0}
    if tts_truth:
        print("\nTTS pipeline (CER, compare_prompts.py norm):")
        from compare_prompts_cer import cer
        for nm in names:
            mine = [(it, out) for (kind, s, n2, r, it, _, _), out in res if kind == "tts" and n2 == nm]
            e = sum(cer(it["ref"], out[0])[0] for it, out in mine); n = sum(cer(it["ref"], out[0])[1] for it, out in mine)
            worse = sum(cer(it["ref"], out[0])[0] > cer(it["ref"], it["asr"]["text"])[0] for it, out in mine)
            better = sum(cer(it["ref"], out[0])[0] < cer(it["ref"], it["asr"]["text"])[0] for it, out in mine)
            e0 = sum(cer(it["ref"], it["asr"]["text"])[0] for it, out in mine)
            print(f"  {nm:6} ASR {e0/n:.1%} -> CER {e/n:.1%}  better {better} worse {worse}/{len(mine)}"
                  f"  med out {statistics.median(o[1] for _, o in mine):.0f} tok")
            summary[f"{nm}|tts"] = {"cer_asr": e0 / n, "cer": e / n, "better": better, "worse": worse, "n": len(mine)}
            bad = collections.Counter(out[0] for it, out in mine if cer(it["ref"], out[0])[0] > cer(it["ref"], it["asr"]["text"])[0])
            for o, k in bad.most_common(8):
                print(f"      worse x{k}: {o}")
    if runs:
        print("\ndev / codeswitch should-fix passes per case:")
        for sub in ("cases", "codeswitch"):
            per = collections.defaultdict(lambda: collections.Counter())
            for (kind, s, n2, r, cs, _, _), out in res:
                if kind == "set" and s == sub and not is_keep(cs):
                    per[cs["raw"][:14]][n2] += passes(cs, out[0])
            for raw, cnt in per.items():
                print(f"  {raw:16} " + "  ".join(f"{nm}:{cnt[nm]}/{runs}" for nm in names))
        print("\nheld-out / dev should-keep failures (variant: case xN):")
        for nm in names:
            fails = collections.Counter(cs["raw"][:16] for (kind, s, n2, r, cs, _, _), out in res
                                        if kind == "set" and n2 == nm and is_keep(cs) and not passes(cs, out[0]))
            print(f"  {nm}: " + ", ".join(f"{a} x{b}" for a, b in fails.most_common()))
    if os.environ.get("OUT"):
        jsave(os.environ["OUT"], summary)

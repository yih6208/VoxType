"""Run every case of a cleanup case file N times with the prompt exactly as the app builds it and record the
   full replies (<check> line + result), not only pass/fail.
   .venv/bin/python eval/audit_cases.py RUNS [cases.json] [out.json]
   Request like AppState/LLMService: task clean, language + script from settings.json, terms = Vocabulary.llmTerms
   (terms + replacement targets, case-insensitive dedupe), replacements (smart mode), user_notes = llmNotes,
   history_fixes = History.pastCorrections (pairs that already have a rule are skipped), system prompt sent as
   [static, cachePoint, dynamic]."""
import os
import json, sys, collections, concurrent.futures as cf
sys.path.insert(0, "."); sys.path.insert(0, "eval")
import server, boto3
from case_score import passes, is_keep

runs = int(sys.argv[1]) if len(sys.argv) > 1 else 5
fname = sys.argv[2] if len(sys.argv) > 2 else "eval/cleanup_cases.json"
outname = sys.argv[3] if len(sys.argv) > 3 else None
MODEL = "us.anthropic.claude-haiku-5-5"
APP = os.path.expanduser("~/Library/Application Support/VoxType/")
S = json.load(open(APP + "settings.json"))
v = json.load(open(APP + "vocabulary.json"))
H = json.load(open(APP + "history.json"))
key = lambda s: s.lower().replace(" ", "")


def llm_terms():
    seen, out = set(), []
    for t in [t.strip() for t in v["terms"]] + [r["to"].strip() for r in v["replacements"]]:
        if t and t.lower() not in seen:
            seen.add(t.lower()); out.append(t)
    return out


def past_corrections(limit=15):
    rules = {key(r["from"]) for r in v["replacements"]}
    count = {}
    for i, item in enumerate(H[:400]):
        for pair in (item.get("applied") or []) + (item.get("fixed") or []):
            parts = pair.split("=>")
            if len(parts) != 2: continue
            a, b = parts[0].strip(), parts[1].strip()
            if not a or not b or key(a) in rules: continue
            k = key(a) + "=>" + key(b); n, last, _ = count.get(k, (0, i, ""))
            count[k] = (n + 1, min(last, i), f"{a} => {b}")
    return [t for _, _, t in sorted(count.values(), key=lambda x: (-x[0], x[1]))[:limit]]


smart = S.get("replacementMode", "smart") == "smart"
BASE = {"task": "clean", "terms": llm_terms(), "replacements": v["replacements"] if smart else [],
        "script": S.get("script", "tw"), "language": S.get("language", "zh"), "user_notes": S.get("llmNotes") or "",
        "history_fixes": past_corrections()}
c = boto3.Session(profile_name=os.environ.get("AWS_PROFILE")).client("bedrock-runtime", region_name="us-west-2")


def call(case):
    req = {**BASE, "uncertain": case.get("uncertain", [])}
    static, dynamic = server.build_system_prompt_parts(req)
    r = c.converse(modelId=MODEL, system=[{"text": static}, {"cachePoint": {"type": "default"}}, {"text": dynamic}],
                   messages=[{"role": "user", "content": [{"text": server.wrap_transcript(case["raw"])}]}],
                   inferenceConfig={"maxTokens": 800}, additionalModelRequestFields={"thinking": {"type": "disabled"}})
    full = "".join(p.get("text", "") for p in r["output"]["message"]["content"])
    check = full.split("<check>", 1)[1].split("</check>", 1)[0].strip() if "<check>" in full else ""
    return case, check, server.extract_result(full)


if __name__ == "__main__":
    cases = json.load(open(fname))
    print(f"history_fixes={BASE['history_fixes']} user_notes={BASE['user_notes']!r} terms={len(BASE['terms'])}")
    with cf.ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(call, [cs for _ in range(runs) for cs in cases]))
    report = []
    for cs in cases:
        mine = [(ch, o) for cc, ch, o in outs if cc is cs]
        ok = sum(passes(cs, o) for _, o in mine)
        kind = "keep" if is_keep(cs) else "fix"
        print(f"\n[{kind} {ok}/{len(mine)}] {cs['raw']}")
        for (ch, o), n in collections.Counter(mine).most_common():
            print(f"   {n}x {'✓' if passes(cs, o) else '✗'} {o}   <check>{ch}</check>")
        report.append({"raw": cs["raw"], "kind": kind, "pass": ok, "runs": len(mine),
                       "outputs": [{"check": ch, "result": o, "pass": passes(cs, o)} for ch, o in mine]})
    tot = {k: [sum(r["pass"] for r in report if r["kind"] == k), sum(r["runs"] for r in report if r["kind"] == k)]
           for k in ("fix", "keep")}
    print(f"\n{fname}: should fix {tot['fix'][0]}/{tot['fix'][1]}  should keep {tot['keep'][0]}/{tot['keep'][1]}")
    if outname:
        json.dump({"model": MODEL, "runs": runs, "cases": fname, "totals": tot, "results": report},
                  open(outname, "w"), ensure_ascii=False, indent=1)

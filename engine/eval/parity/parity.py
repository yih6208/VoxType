"""Swift == Python prompt parity. `python parity.py cases OUT.json` writes the request cases;
`python parity.py check OUT.json SWIFT.json` compares (144 = 72 settings x "Write numbers as digits" on / off) the Swift prompts (system, static, dynamic) with
build_system_prompt / build_system_prompt_parts. Run through scripts/prompt_parity.sh."""
import itertools, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
import server

MINIMAL = dict(style="plain", target="", terms=[], replacements=[], uncertain=[], history_fixes=[], user_notes="", context=[])
FULL = dict(style="bullets", target="Traditional Chinese",
            terms=["GitHub", "Kubernetes", "PyTorch", "Docker", "Slack"],
            replacements=[{"from": "吉特哈伯", "to": "GitHub"}, {"from": "Bayrock", "to": "Bedrock"}],
            uncertain=[{"text": "slap", "p": 0.25, "candidates": ["Slack"]},
                       {"text": "Micheal", "p": 0.09, "candidates": ["Michael"]},
                       {"text": "pie torch", "p": 0.31, "candidates": None}],
            history_fixes=["get hub => GitHub", "pie torch => PyTorch", "no arrow here"],
            user_notes="  I am a software engineer working on web apps.  ",
            context=["我剛剛把 log 傳到 Slack 了。", "  ", " 那它可以中英文夾雜嗎？ "])


def cases():
    out = []
    for lang, script, task, (kind, extra), digits in itertools.product(
            ["zh", "en", "ja", "auto"], ["tw", "cn", "none"], ["clean", "clean_translate", "translate"],
            [("minimal", MINIMAL), ("full", FULL)], [True, False]):
        out.append(dict(name=f"{lang}/{script}/{task}/{kind}{'' if digits else '/nodigits'}", task=task, script=script,
                        language=lang, digits=digits, **extra))
    return out


if __name__ == "__main__":
    if sys.argv[1] == "cases":
        json.dump(cases(), open(sys.argv[2], "w"), ensure_ascii=False)
        sys.exit(0)
    cs = json.load(open(sys.argv[2])); sw = json.load(open(sys.argv[3]))
    assert len(cs) == len(sw) == 144, (len(cs), len(sw))
    bad = 0
    for c, s in zip(cs, sw):
        req = {k: v for k, v in c.items() if k != "name"}
        req["uncertain"] = [{k: v for k, v in u.items() if v is not None} for u in req["uncertain"]]
        static, dynamic = server.build_system_prompt_parts(req)
        py = {"system": server.build_system_prompt(req), "static": static, "dynamic": dynamic}
        diff = [k for k in ("system", "static", "dynamic") if py[k] != s[k]]
        if static + dynamic != py["system"]:
            diff.append("join")
        if diff:
            bad += 1
            print(f"MISMATCH {c['name']}: {', '.join(diff)}")
    print(f"{len(cs) - bad}/{len(cs)} prompts match (system, static, dynamic)")
    sys.exit(1 if bad else 0)

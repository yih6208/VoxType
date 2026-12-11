"""Swift PostProcess.termCandidates == server.term_candidates on every uncertain span we have (eval/cand_rules.sources:
   TTS, dataset samples, ASCEND, the app's history when present) plus edge cases, with the user's terms (or a built-in list).
   `python cand_parity.py cases OUT.json` / `python cand_parity.py check OUT.json SWIFT.json`; run through
   scripts/prompt_parity.sh."""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import server

EDGE = ["slap", "Docker的 Compost", "tx4090", "web-ap", "a2  head", "raspberry bi", "x", "", "中文", "cap ap",
        "AbC-def ghi", "Micheal", "beaten", "cap", "promptly", "rssi", "The", "time.", "Given it a little bit less full",
        "GITHUB", "git hub", "COmpost", "ＡＢＣ", "café", "naïve test", "e-mail", "o'clock", "3.5mm", "__init__"]
FALLBACK_TERMS = ["Slack", "Michael", "pcap", "MCP", "ARP", "beacon", "Bitbucket", "Compose", "Docker", "RTX4090", "RTX4080",
                  "API", "Tokyo", "prompt", "RSS", "TLS", "DNS", "NGINX", "GitHub", "e-mail", "MOS", "AB"]

if __name__ == "__main__":
    if sys.argv[1] == "cases":
        try:
            import cand_rules
            from ds_common import app_vocab
            terms = [t.strip() for t in app_vocab()[1]["terms"] if t.strip()] + FALLBACK_TERMS
            spans = [r[4] for r in cand_rules.sources()]
        except Exception:
            terms, spans = FALLBACK_TERMS, []
        json.dump({"terms": terms, "spans": EDGE + spans}, open(sys.argv[2], "w"), ensure_ascii=False)
        sys.exit(0)
    inp = json.load(open(sys.argv[2])); sw = json.load(open(sys.argv[3]))
    bad = 0
    for sp, s in zip(inp["spans"], sw):
        py = server.term_candidates(sp, inp["terms"])
        if py != s:
            bad += 1
            print(f"MISMATCH {sp!r}: python {py} swift {s}")
    with_c = sum(bool(s) for s in sw)
    print(f"{len(sw) - bad}/{len(sw)} term_candidates match ({with_c} spans with candidates)")
    sys.exit(1 if bad else 0)

"""OpenCC parity: Swift VoxOpenCC vs Python opencc 1.4.2 (server.Worker._convert) on many texts.
  .venv-tools/bin/python Experiments/eval/opencc_parity.py make TEXTS.json     # collect texts
  .build/release/vxcheck opencc TEXTS.json SWIFT.json
  .venv-tools/bin/python Experiments/eval/opencc_parity.py check TEXTS.json SWIFT.json
Texts: the phase-1 ASR outputs (raw, before conversion) of every backend run, the LLM outputs / inputs found in
engine/eval (results, audit, case sets), the TTS sentences, plus their t2s / s2twp forms (both directions)."""
import glob, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from common import WT, WORK, read_run, postprocess, convert, _cc  # noqa: E402


def strings(o, out):
    if isinstance(o, str):
        if any("\u4e00" <= c <= "\u9fff" for c in o) and len(o) < 4000:
            out.add(o)
    elif isinstance(o, dict):
        for v in o.values():
            strings(v, out)
    elif isinstance(o, list):
        for v in o:
            strings(v, out)


def make(path):
    asr, llm = set(), set()
    for run in glob.glob(f"{WORK}/run_*.jsonl"):
        try:
            _, recs = read_run(run)
        except Exception:
            continue
        for r in recs.values():
            if "segments" in r:
                try:
                    asr.add(postprocess(r, "none", [])["raw"])
                except Exception:
                    pass
    for f in glob.glob(f"{WT}/engine/eval/**/*.json", recursive=True) + glob.glob(f"{WT}/engine/eval/**/*.jsonl", recursive=True):
        try:
            if f.endswith(".jsonl"):
                for line in open(f):
                    if line.strip():
                        strings(json.loads(line), llm)
            else:
                strings(json.load(open(f)), llm)
        except Exception:
            pass
    for line in open(f"{WT}/engine/eval/tts_sentences.txt"):
        if line.strip():
            llm.add(line.strip())
    base = {t for t in asr | llm if t}
    texts = set(base)
    for t in base:                      # both scripts of every text
        texts.add(_cc("t2s").convert(t))
        texts.add(_cc("s2twp").convert(t))
    texts = sorted(texts)
    json.dump(texts, open(path, "w"), ensure_ascii=False)
    print(f"{len(texts)} texts ({len(asr)} ASR outputs, {len(llm)} eval / LLM strings, plus conversions), "
          f"{sum(len(t) for t in texts)} characters -> {path}")


def check(tpath, spath):
    texts = json.load(open(tpath))
    sw = json.load(open(spath))
    bad = {"s2twp": 0, "t2s": 0, "tw": 0, "cn": 0}
    shown = 0
    for t, s in zip(texts, sw):
        py = {"s2twp": _cc("s2twp").convert(t), "t2s": _cc("t2s").convert(t), "tw": convert(t, "tw"), "cn": convert(t, "cn")}
        for k in bad:
            if py[k] != s[k]:
                bad[k] += 1
                if shown < 20:
                    shown += 1
                    print(k, repr(t[:120]), "\n  python", repr(py[k][:120]), "\n  swift ", repr(s[k][:120]))
    print(f"{len(texts)} texts, mismatches: {bad}")
    return sum(bad.values())


if __name__ == "__main__":
    if sys.argv[1] == "make":
        make(sys.argv[2])
    else:
        sys.exit(1 if check(sys.argv[2], sys.argv[3]) else 0)

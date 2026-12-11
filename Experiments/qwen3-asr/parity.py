"""Runtime parity vs the official qwen-asr (PyTorch MPS fp32) on items_par.json (40 items: ML2021 15, TALCS 15, TTS 10).
   .venv-tools/bin/python Experiments/qwen3-asr/parity.py [MODEL=1.7B]
   Per runtime / variant: identical raw text (exact), identical after removing punctuation / spaces, MER vs official,
   MER vs the reference transcripts."""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402
import ds_common as D  # noqa: E402

size = sys.argv[1] if len(sys.argv) > 1 else "1.7B"
its = json.load(open(f"{Q.WORK}/items_par.json"))
R = lambda t: json.load(open(f"{Q.WORK}/runs/{t}.json")) if os.path.exists(f"{Q.WORK}/runs/{t}.json") else None
strip = lambda s: re.sub(r"[\s\W_]+", "", s.lower())
out = {}
for v in ("zh-E", "zh-T", "auto-E"):
    ref = R(f"official-mps-float32__Qwen3-ASR-{size}__{v}")
    if not ref: continue
    print(f"{v}: official MER vs truth {D.mer((it['ref'], ref[it['key']]['text']) for it in its):.2%}")
    for rt in ("mlxaudio", "moona", "gabri"):
        for q in ("bf16", "8bit"):
            run = R(f"{rt}__Qwen3-ASR-{size}-{q}__{v}")
            if not run or not all(it["key"] in run for it in its): continue
            ex = sum(run[it["key"]]["raw"] == ref[it["key"]]["raw"] for it in its)
            ns = sum(strip(run[it["key"]]["raw"]) == strip(ref[it["key"]]["raw"]) for it in its)
            mv = D.mer((ref[it["key"]]["text"], run[it["key"]]["text"]) for it in its)
            mt = D.mer((it["ref"], run[it["key"]]["text"]) for it in its)
            out[f"{rt}|{q}|{v}"] = {"exact": ex, "same_words": ns, "n": len(its), "mer_vs_official": mv, "mer_vs_truth": mt}
            print(f"  {rt:8} {q:4}  exact {ex}/{len(its)}  same words {ns}/{len(its)}  MER vs official {mv:.2%}  vs truth {mt:.2%}")
    # gabri cannot force the language: compare its auto run to official zh as well
json.dump(out, open(f"{Q.WORK}/parity_{size}.json", "w"), indent=1)

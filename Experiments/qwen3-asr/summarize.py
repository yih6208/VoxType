"""Collect the run summaries into Experiments/qwen3-asr/results/ and print the report tables (markdown).
   .venv-tools/bin/python Experiments/qwen3-asr/summarize.py"""
import json, os, shutil, statistics, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import qcommon as Q  # noqa: E402

W, OUT = Q.WORK, f"{HERE}/results"
os.makedirs(OUT, exist_ok=True)
for f in ("e2e_dev.json", "e2e_test.json", "e2e_ascend.json", "e2e_tts.json", "latmem.jsonl", "parity_1.7B.json",
          "parity_0.6B.json", "spans_dev.json", "spans_test.json", "spans_ascend.json", "contexts.json"):
    if os.path.exists(f"{W}/{f}"):
        shutil.copy(f"{W}/{f}", f"{OUT}/{f}")
for f in os.listdir(f"{W}/runs"):
    if f.endswith(".meta.jsonl"):
        shutil.copy(f"{W}/runs/{f}", f"{OUT}/load_{f}")

NAME = {"breeze__q8__zh-T": "Breeze q8 + vocabulary prompt (current)", "breeze__q8__zh-E": "Breeze q8, no prompt"}
for m in ("1.7B-8bit", "1.7B-bf16", "0.6B-8bit", "0.6B-bf16"):
    for v, d in (("zh-E", "zh, no context"), ("zh-T", "zh, context=56 terms"), ("zh-A", "zh, context=241 terms"),
                 ("auto-E", "auto, no context"), ("auto-T", "auto, context=56 terms")):
        NAME[f"moona__Qwen3-ASR-{m}__{v}"] = f"Qwen3 {m} {d}"
pc = lambda x: f"{x*100:.2f}"

# ---- ASR accuracy: MER / cMER per set
A = {s: json.load(open(f"{OUT}/asr_{s}.json")) for s in ("dev", "test", "ascend", "p1")}
print("### ASR (MER / cMER %, better/worse vs Breeze+prompt per item)\n")
print("| Model | ML2021 dev 300 | TALCS dev 200 | TTS 24 | ML2021 test 250 | TALCS test 150 | ASCEND 250 | better/worse (dev+test+ASCEND) |")
print("|---|---|---|---|---|---|---|---|")
for tag in A["dev"]:
    c = []
    for s, sub in (("dev", "ml2021"), ("dev", "talcs"), ("dev", "tts"), ("test", "ml2021"), ("test", "talcs"), ("ascend", "ascend")):
        x = A[s].get(tag, {}).get(sub)
        c.append(f"{pc(x['mer'])} / {pc(x['cmer'])}" if x else "—")
    b = sum(A[s][tag]["all"]["better"] for s in ("dev", "test", "ascend") if tag in A[s])
    w = sum(A[s][tag]["all"]["worse"] for s in ("dev", "test", "ascend") if tag in A[s])
    print(f"| {NAME.get(tag, tag)} | " + " | ".join(c) + f" | +{b} / −{w} |")
print("\n### p1 (274 phase-1 items) MER all / ML2021 / TALCS / TTS\n")
for tag, r in A["p1"].items():
    print(f"- {NAME.get(tag, tag)}: {pc(r['all']['mer'])} / {pc(r['ml2021']['mer'])} / {pc(r['talcs']['mer'])} / {pc(r['tts']['mer'])}")

print("\n### error classes (dev + test + ASCEND, counts)\n")
keys = ["en", "homo", "cjk", "del", "ins", "num", "halluc", "script"]
print("| Model | " + " | ".join(keys) + " | term hits |\n|---|" + "---|" * (len(keys) + 1))
for tag in ("breeze__q8__zh-T", "breeze__q8__zh-E", "moona__Qwen3-ASR-1.7B-8bit__zh-E", "moona__Qwen3-ASR-1.7B-8bit__zh-T",
            "moona__Qwen3-ASR-1.7B-8bit__zh-A", "moona__Qwen3-ASR-0.6B-8bit__zh-T"):
    tot = {k: sum(A[s][tag]["all"]["classes"].get(k, 0) for s in ("dev", "test", "ascend")) for k in keys}
    th = [sum(A[s][tag]["all"]["terms"][i] for s in ("dev", "test", "ascend")) for i in (0, 1)]
    print(f"| {NAME[tag]} | " + " | ".join(str(tot[k]) for k in keys) + f" | {th[0]}/{th[1]} |")

# ---- end-to-end
print("\n### cMER % after the LLM (mean [min–max] of runs; ASR column = before the LLM)\n")
E = {s: json.load(open(f"{OUT}/e2e_{s}.json")) for s in ("dev", "test", "ascend", "tts")}
cols = (("dev", "ml2021"), ("dev", "talcs"), ("test", "ml2021"), ("test", "talcs"), ("ascend", "ascend"), ("tts", "tts"))
print("| ASR → LLM | " + " | ".join(f"{s}:{sub}" for s, sub in cols) + " |\n|---|" + "---|" * len(cols))
for tag in E["dev"]:
    c = []
    for s, sub in cols:
        x = E[s].get(tag, {}).get(sub)
        c.append(f"{pc(x['cmer_asr'])} → **{pc(statistics.mean(x['cmer']))}** [{pc(min(x['cmer']))}–{pc(max(x['cmer']))}] (+{x['better']:.1f}/−{x['worse']:.1f})" if x else "—")
    print(f"| {tag} | " + " | ".join(c) + " |")

# ---- latency / memory
print("\n### latency / memory (median of per-round medians; ms; MB)\n")
rows = [json.loads(l) for l in open(f"{OUT}/latmem.jsonl")]
by = {}
for r in rows:
    by.setdefault(r["engine"], []).append(r)
print("| engine | rounds | 3 s median (rounds) | 3 s p90 | 10 s median (rounds) | 10 s p90 | load ms (1st / later) | warm-up 1st | peak footprint | after load |")
print("|---|---|---|---|---|---|---|---|---|---|")
for e, rs in by.items():
    m3 = [r["3s"]["median"] for r in rs]; m10 = [r["10s"]["median"] for r in rs]
    p3 = statistics.median(r["3s"]["p90"] for r in rs); p10 = statistics.median(r["10s"]["p90"] for r in rs)
    load = [r.get("load_ms") or r.get("load_warmup_ms") for r in rs]
    peak = max(r.get("peak_time_l") or 0 for r in rs)
    after = rs[-1].get("fp_after_load") or rs[-1].get("fp_after_load_warmup") or rs[-1].get("footprint_after_load", {}).get("mb")
    print(f"| {e} | {len(rs)} | {statistics.median(m3):.0f} ({', '.join(f'{x:.0f}' for x in m3)}) | {p3:.0f} | "
          f"{statistics.median(m10):.0f} ({', '.join(f'{x:.0f}' for x in m10)}) | {p10:.0f} | {load[0]} / {statistics.median(load[1:]) if len(load) > 1 else '-'} | "
          f"{rs[0].get('warmup_ms', '-')} | {peak} | {after} |")

"""Item sets for the Qwen3-ASR vs Breeze-ASR-25 comparison (same audio for every model).
   .venv-tools/bin/python Experiments/qwen3-asr/items.py      -> $QW_WORK/items_{p1,dev,test,lat}.json (default /tmp/voxtype_qwen)
   p1   = the 274 phase-1 items (ML2021 dev 150 + TALCS dev 100, ds_common.sample seed 20261208, + 24 TTS)
   dev  = round-2 dev sample: ML2021 dev 300 + TALCS dev 200 (seed 20261208) + the 24 TTS
   test = round-2 test sample: ML2021 test 250 + TALCS test 150 (seed 20261209, round-1 test items excluded)
   ascend = ASCEND test (CAiRE/ASCEND, CC BY-SA 4.0, Hong Kong Mandarin-English conversation; in neither model's
          known training data: Breeze lists NTUML2021 as training data, Qwen3-ASR does not name its data):
          200 'mixed' + 50 'zh' utterances >= 1.5 s, random (seed 20261208); script cn (Simplified references)
   lat  = the phase-1 latency clips (20 x 3 s and 10 s, ML2021 dev, /tmp/voxtype_phase1/items_lat.json)
   An item: {set, split, id, wav, ref, script (tw | cn), key}. key = "<set>_<split>|<id>" is unique across sets.
   The TTS wavs (not in git) are copied once to $QW_WORK/tts from engine/eval/tts (made by engine/eval/make_tts.sh)."""
import json, os, shutil, sys
HERE = os.path.dirname(os.path.abspath(__file__))
WT = os.path.abspath(os.path.join(HERE, "../.."))
sys.path.insert(0, os.path.join(WT, "engine/eval"))
import ds_common as D  # noqa: E402

WORK = os.environ.get("QW_WORK", "/tmp/voxtype_qwen")
os.makedirs(f"{WORK}/tts", exist_ok=True)


def tts_items():
    src = os.path.join(WT, "engine/eval/tts")
    truth = [l.strip() for l in open(os.path.join(WT, "engine/eval/tts_sentences.txt"), encoding="utf-8") if l.strip()]
    out = []
    for i, t in enumerate(truth):
        dst = f"{WORK}/tts/{i+1:02d}.wav"
        if not os.path.exists(dst):
            shutil.copy(f"{src}/{i+1:02d}.wav", dst)
        out.append({"set": "tts", "split": "tts", "id": f"tts{i+1:02d}", "wav": dst, "ref": t, "script": "tw"})
    return out


def ds(spec):
    name, split, items = D.sample_spec(spec)
    return [{"set": name, "split": split, "id": it["id"], "wav": it["wav"], "ref": it["ref"],
             "script": "tw" if name == "ml2021" else "cn"} for it in items]


def with_key(its):
    return [{**it, "key": f"{it['set']}_{it['split']}|{it['id']}"} for it in its]


def ascend():
    import random
    d = os.path.expanduser("~/datasets/code-switch-asr/ascend")
    rows = [l.split("\t") for l in open(f"{d}/test/transcripts.tsv", encoding="utf-8").read().splitlines()[1:]]
    rows = [r for r in rows if float(r[4]) >= 1.5]
    out = []
    for lang, n in (("mixed", 200), ("zh", 50)):
        pool = sorted([r for r in rows if r[3] == lang])
        out += random.Random(20261208).sample(pool, n)
    return [{"set": "ascend", "split": "test", "id": r[0], "wav": f"{d}/{r[1]}", "ref": r[2], "script": "cn", "lang": r[3]}
            for r in out]


SETS = {
    "p1": lambda: ds("ml2021:dev:150") + ds("talcs:dev:100") + tts_items(),
    "dev": lambda: ds("ml2021:dev:300") + ds("talcs:dev:200") + tts_items(),
    "test": lambda: ds("ml2021:test:250:20261209:250") + ds("talcs:test:150:20261209:150"),
    "ascend": ascend,
}


def load(name):
    return json.load(open(f"{WORK}/items_{name}.json"))


if __name__ == "__main__":
    allk = {}
    for name, f in SETS.items():
        its = with_key(f())
        json.dump(its, open(f"{WORK}/items_{name}.json", "w"), ensure_ascii=False)
        allk.update({it["key"]: it for it in its})
        print(name, len(its), {s: sum(it["set"] == s for it in its) for s in ("ml2021", "talcs", "tts", "ascend")})
    lat = json.load(open("/tmp/voxtype_phase1/items_lat.json"))
    lat = [{"set": "lat", "split": "lat", "id": it["id"], "key": "lat|" + it["id"], "wav": it["wav"], "ref": "",
            "script": "tw"} for it in lat]
    json.dump(lat, open(f"{WORK}/items_lat.json", "w"), ensure_ascii=False)
    # every distinct audio once (union), for the ASR runs
    json.dump(list(allk.values()), open(f"{WORK}/items_all.json", "w"), ensure_ascii=False)
    print("union", len(allk), "lat", len(lat))

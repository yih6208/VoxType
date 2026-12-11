"""Latency set: 20 random ML2021 dev start utterances (seed 7); consecutive utterances of the same lecture are
concatenated until >= 10 s, then cropped to the first 3.0 s and 10.0 s.
Writes /tmp/voxtype_phase1/lat/*.wav and items_lat.json (each clip twice: pass 1 = warm-up, pass 2 = measured)."""
import json, os, random
import soundfile as sf
from common import WORK, fit_prompt, asr_terms, enc
import ds_common as D
rows = [r for r in D.load_set("ml2021", "dev")]
random.Random(7).shuffle(rows)
os.makedirs(f"{WORK}/lat", exist_ok=True)
prompt = fit_prompt(asr_terms()); pt = enc().encode(" " + prompt)
import numpy as np
order = D.load_set("ml2021", "dev")
pos = {r[0]: k for k, r in enumerate(order)}
picked = []
for uid, wav, ref in rows:
    k, buf = pos[uid], []
    lec = D.session("ml2021", uid)[0]
    while k < len(order) and D.session("ml2021", order[k][0])[0] == lec and sum(map(len, buf)) < 10 * 16000:
        buf.append(sf.read(order[k][1], dtype="float32")[0]); k += 1
    if sum(map(len, buf)) >= 10 * 16000:
        picked.append((uid, np.concatenate(buf)))
    if len(picked) == 20:
        break
items = []
for rep in (1, 2):
    for sec in (3, 10):
        for uid, a in picked:
            sr = 16000
            p = f"{WORK}/lat/{uid}_{sec}s.wav"
            if not os.path.exists(p):
                sf.write(p, a[: sec * sr], sr)
            items.append({"id": f"{uid}|{sec}s|{rep}", "wav": p, "language": "zh", "prompt": prompt, "prompt_tokens": pt})
json.dump(items, open(f"{WORK}/items_lat.json", "w"), ensure_ascii=False)
print(len(items))

"""Compare tensor_parity.py (Python) and `vxcheck tensors` (Swift) dumps.
  .venv-tools/bin/python Experiments/eval/tensor_compare.py OUTDIR ID...
Per tensor: max |diff|, mean |diff|, relative error; first-step logits: top-5 of both and the margin of the
first token where the decoded sequences part."""
import json, sys
import numpy as np
import mlx.core as mx

d = sys.argv[1]
TOKENS = None
try:
    import tiktoken  # noqa: F401
except Exception:
    pass

for id_ in sys.argv[2:]:
    py = {k: np.array(v.astype(mx.float32)) for k, v in mx.load(f"{d}/{id_}.py.safetensors").items()}
    sw = {k: np.array(v.astype(mx.float32)) for k, v in mx.load(f"{d}/{id_}.swift.safetensors").items()}
    pj, sj = json.load(open(f"{d}/{id_}.py.json")), json.load(open(f"{d}/{id_}.swift.json"))
    print(f"== {id_}  initial tokens equal: {pj['initial'] == sj['initial']} ({len(pj['initial'])})")
    for k in ["audio", "mel", "conv1", "conv2", "pos", "ln0", "q0", "attn0", "block0", "feats", "first_logits"]:
        if k not in py or k not in sw:
            continue
        a, b = py[k], sw[k]
        if a.shape != b.shape:
            print(f"  {k:12s} shape {a.shape} vs {b.shape}")
            continue
        diff = np.abs(a - b)
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-12)
        print(f"  {k:12s} {str(a.shape):14s} max|d| {diff.max():.3g}  mean|d| {diff.mean():.3g}  rel {rel:.3g}  "
              f"exact {np.mean(a == b) * 100:.1f}%")
    a, b = py["first_logits"], sw["first_logits"]
    print(f"  first-step top5 py {list(np.argsort(-a)[:5])} sw {list(np.argsort(-b)[:5])}")
    pt, st = [s[0] for s in pj["steps"]], [s[0] for s in sj["steps"]]
    n = next((i for i in range(min(len(pt), len(st))) if pt[i] != st[i]), None)
    if n is None and len(pt) == len(st):
        lp = max(abs(x[1] - y[1]) for x, y in zip(pj["steps"], sj["steps"]))
        print(f"  tokens identical ({len(pt)} steps), max |d logprob| {lp:.3g}")
    else:
        n = n if n is not None else min(len(pt), len(st))
        print(f"  tokens part at step {n} of {len(pt)}/{len(st)}: py {pt[n] if n < len(pt) else None} "
              f"(lp {pj['steps'][n][1] if n < len(pt) else None:.4}) vs sw {st[n] if n < len(st) else None} "
              f"(lp {sj['steps'][n][1] if n < len(st) else None:.4})")
        prev = [abs(x[1] - y[1]) for x, y in zip(pj["steps"][:n], sj["steps"][:n])]
        print(f"  before that: max |d logprob| {max(prev) if prev else 0:.3g}")
    print(f"  text py: {pj['text']}\n  text sw: {sj['text']}")

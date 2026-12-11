"""Tensor-level parity, Python side (step-2 wrap-up, item 3). Run with the main engine venv (read-only):
  engine/.venv/bin/python Experiments/eval/tensor_parity.py OUTDIR ID...
Per item (items + prompt tokens from /tmp/voxtype_phase1/items.json): the audio, the log-mel of the first 30 s window
(fp16, as decoding sees it), the encoder output, the decoder logits for the initial sequence (float32, before the logit
filters) and the final tokens + per-step log-probs of mlx_whisper.transcribe exactly as server.py calls it.
Writes OUTDIR/<id>.py.safetensors and OUTDIR/<id>.py.json. Swift side: `vxcheck tensors`; compare: tensor_compare.py."""
import json, os, sys
import numpy as np, soundfile as sf
import mlx.core as mx
import mlx.nn as nn
import mlx_whisper
from mlx_whisper import decoding
from mlx_whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
from mlx_whisper.tokenizer import get_tokenizer
from mlx_whisper.transcribe import ModelHolder

MODEL = "david20571015/Breeze-ASR-25-mlx-q8"
out_dir, ids = sys.argv[1], sys.argv[2:]
os.makedirs(out_dir, exist_ok=True)
items = {i["id"]: i for i in json.load(open("/tmp/voxtype_phase1/items.json"))}

STEPS = []
orig = decoding.GreedyDecoder.update


def update(self, tokens, logits, sum_logprobs):
    new_tokens, completed, new_sum = orig(self, tokens, logits, sum_logprobs)
    nxt = new_tokens[0, -1]
    STEPS.append((nxt, logits[0, nxt] - mx.logsumexp(logits[0], axis=-1)))
    return new_tokens, completed, new_sum


decoding.GreedyDecoder.update = update
model = ModelHolder.get_model(MODEL, mx.float16)
tok = get_tokenizer(True, num_languages=model.num_languages, language="zh", task="transcribe")
print("mlx", mx.__version__, "mlx_whisper", getattr(mlx_whisper, "__version__", "?"))

for id_ in ids:
    it = items[id_]
    audio = sf.read(it["wav"], dtype="float32")[0]
    mel_full = log_mel_spectrogram(audio, n_mels=model.dims.n_mels, padding=N_SAMPLES)
    content = mel_full.shape[0] - N_FRAMES
    seg = pad_or_trim(mel_full[: min(N_FRAMES, content)], N_FRAMES, axis=-2).astype(mx.float16)
    feats = model.encoder(seg[None])
    lang = it["language"]
    sot_seq = [tok.sot, tok.to_language_token(lang), tok.transcribe]
    prompt = it["prompt_tokens"]
    initial = ([tok.sot_prev] + prompt[-(model.dims.n_text_ctx // 2 - 1):] + sot_seq) if prompt else sot_seq
    logits, _, _ = model.decoder(mx.array([initial]), feats)
    first = logits[0, -1].astype(mx.float32)
    enc = model.encoder
    c1 = nn.gelu(enc.conv1(seg[None])); c2 = nn.gelu(enc.conv2(c1))
    x1 = c2 + enc._positional_embedding
    ln0 = enc.blocks[0].attn_ln(x1)
    q0 = enc.blocks[0].attn.query(ln0)
    a0 = enc.blocks[0].attn(ln0)[0]
    b0 = enc.blocks[0](x1)[0]
    mx.eval(seg, feats, first, c1, c2, b0, ln0, a0, q0)
    STEPS.clear()
    r = mlx_whisper.transcribe(audio, path_or_hf_repo=MODEL, language=lang, task="transcribe", temperature=0.0,
                               condition_on_previous_text=False,
                               initial_prompt=tok.decode(prompt).strip() or None if prompt else None, fp16=True, verbose=None)
    mx.save_safetensors(f"{out_dir}/{id_}.py.safetensors",
                        {"audio": mx.array(audio), "mel": seg, "feats": feats[0], "first_logits": first,
                         "conv1": c1[0], "conv2": c2[0], "pos": enc._positional_embedding, "ln0": ln0[0],
                         "q0": q0[0], "attn0": a0[0], "block0": b0[0]})
    json.dump({"id": id_, "initial": initial, "text": r["text"],
               "steps": [[int(s.item()), float(l.item())] for s, l in STEPS]},
              open(f"{out_dir}/{id_}.py.json", "w"), ensure_ascii=False)
    print(id_, r["text"])

# Qwen3-ASR vs Breeze-ASR-25 (evaluation only, branch `qwen-asr`)

Question: would Qwen3-ASR (Alibaba, Apache-2.0, 0.6B / 1.7B) be better than Breeze-ASR-25 (the app's in-process
VoxASR, `david20571015/Breeze-ASR-25-mlx-q8`) for Taiwanese Mandarin–English dictation? Same audio for every model,
fixed random samples, the app's own post-processing and LLM request.

| File | What |
|---|---|
| `items.py` | item sets in `$QW_WORK` (default `/tmp/voxtype_qwen`): `p1` (274 phase-1 items), `dev` (ML2021 dev 300 + TALCS dev 200 + 24 TTS, round-2 seed), `test` (ML2021 test 250 + TALCS test 150, seed 20261209), `ascend` (ASCEND test 200 mixed + 50 zh, a set in neither model's known training data), `lat` (phase-1 3 s / 10 s clips) |
| `qcommon.py` | contexts (E none, T = the Breeze prompt = 56 terms, A = all terms, P / S / S56 phrasings), uncertain spans from per-token log-probs (server.uncertain_spans rules), term candidates, the app's OpenCC (`server._convert`), `context_echo` guard |
| `qwen_run.py` | Qwen3-ASR runner: `moona` = mlx-qwen3-asr (used for all results; `_sample` wrapped to record log-probs), `mlxaudio` = mlx-audio, `gabri` = qwen3-asr-mlx (parity only) |
| `ref_official.py` | official `qwen-asr` (PyTorch, MPS fp32) for the correctness spot check (separate venv `.venv-qwenref`, transformers 4.57.6) |
| `parity.py` | MLX runtimes vs official on 40 items (`items_par.json`) |
| `breeze_run.py` | Breeze baseline through `Tools/vxcheck asr` (the app's ASREngine, prompt = all terms, engine fits 220 tokens) |
| `score.py` | MER / cMER / lenient MER, better / worse vs Breeze per item, error classes, term hits |
| `spans.py`, `rethresh.py` | uncertain-span precision / recall; spans at another threshold from stored per-char probabilities (`-s` variants) |
| `e2e_llm.py` | the app's cleanup (Bedrock Haiku 5.5, engine/server.py prompt = Prompt.swift, frozen round-2 app request) on each ASR run, interleaved, cached in `$QW_WORK/llm/` |
| `latmem.py` | latency (3 s / 10 s clips, pass 2) + phys_footprint, one fresh process per engine and round, interleaved |
| `qwen-swift-bench/` | Swift CLI on mlx-audio-swift `MLXAudioSTT.Qwen3ASRModel` (vendor clone `Experiments/vendor/mlx-audio-swift`, not in git) |
| `summarize.py` | copies summaries to `results/` and prints the report tables |
| `results/` | written by `summarize.py`: `asr_{p1,dev,test,ascend}.json`, `e2e_*.json`, `latmem.jsonl`, `parity_*.json`, `spans_*.json`, `load_*.meta.jsonl`, `contexts.json` (not included in this repository) |

Not in git: `.venv-tools/` (+ mlx-audio 0.6.10, mlx-qwen3-asr 0.4.4, qwen3-asr-mlx 0.3.0, pypinyin, pyarrow, boto3),
`.venv-qwenref/` (qwen-asr 0.0.6, torch 2.15), `/tmp/voxtype_qwen/` (runs, LLM cache, copies of the TTS wavs),
models in the HF cache (`mlx-community/Qwen3-ASR-{1.7B,0.6B}-{8bit,bf16}`, `Qwen/Qwen3-ASR-{1.7B,0.6B}`; mlx-audio-swift
writes a `tokenizer.json` into the mlx-community snapshots), ASCEND test in `~/datasets/code-switch-asr/ascend`
(CAiRE/ASCEND, CC BY-SA 4.0).

```bash
P=.venv-tools/bin/python; Q=Experiments/qwen3-asr
$P $Q/items.py
$P $Q/breeze_run.py all T E                     # needs .build/release/vxcheck (swift build -c release --product vxcheck)
$P $Q/qwen_run.py moona mlx-community/Qwen3-ASR-1.7B-8bit all zh-E,zh-T,zh-A,auto-E,auto-T,zh-T-s
$P $Q/score.py dev breeze__q8__zh-T moona__Qwen3-ASR-1.7B-8bit__zh-T --examples 10
$P $Q/e2e_llm.py dev 2 breeze__q8__zh-T moona__Qwen3-ASR-1.7B-8bit__zh-T moona__Qwen3-ASR-1.7B-8bit__zh-T:nounc
(cd $Q/qwen-swift-bench && swift build -c release); $P $Q/latmem.py 3
$P $Q/summarize.py
```

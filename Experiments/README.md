# Experiments: step 2 phase 1 — native ASR backend comparison

Prototypes that transcribe a wav with the user's term prompt and return text + per-token log-probabilities,
all evaluated on the same items with the same post-processing as `engine/server.py`.

| Dir | What |
|---|---|
| `eval/common.py` | item sample (ML2021 dev 150 + TALCS dev 100, `ds_common.sample` seed 20261208, + 24 TTS from `engine/eval/make_tts.sh`), prompt (`fit_prompt`, 220 tokens), server.py post-processing (segment filters, join, hallucinations, `uncertain_spans`, `term_candidates`, OpenCC) |
| `eval/py_backend.py` | reference: mlx-whisper exactly as server.py calls it (main engine venv, read-only) |
| `eval/check_harness.py` | proves `common.postprocess(py_backend)` == `server.Worker.transcribe` (30/30) |
| `eval/compare.py`, `eval/lat.py`, `eval/make_latency_items.py` | accuracy vs truth / vs Python, latency on fixed 3 s / 10 s clips |
| `mlx-whisper-swift/` | **MLX Swift port** of mlx_whisper (model, log-mel, tiktoken BPE, greedy decode + seek loop); loads the same `weights.safetensors` |
| `whispercpp-cli/` | whisper.cpp (Metal, static libs from `vendor/whisper.cpp/build`) |
| `whisperkit-cli/` | WhisperKit (Core ML, ANE / GPU) |
| `whispercpp/convert.sh` | build whisper.cpp, HF safetensors -> ggml f16 -> q8_0 / q5_0 |
| `results/` | summary JSON of the runs (not included in this repository; written by your own runs) |

Not in git: `vendor/` (clones: whisper.cpp, WhisperKit, openai/whisper, mlx-audio-swift), `.venv-tools/`,
run outputs in `/tmp/voxtype_phase1/`, models:

- `~/models/Breeze-ASR-25-hf/` (MediaTek-Research/Breeze-ASR-25, Apache-2.0)
- `~/models/ggml/ggml-breeze-asr-25-{f16,q8_0,q5_0}.bin` (own conversion, `whispercpp/convert.sh`)
- `~/models/whisperkit/breeze-asr-25-4bit-fredchu` (fredchu/breeze-asr-25-whisperkit-coreml),
  `breeze-asr-25-int8-weiren119`, `breeze-asr-25-fp16-aoiandroid` (all Apache-2.0 model cards)
- MLX weights: the HF cache the app already uses (`david20571015/Breeze-ASR-25-mlx-q8`, `eoleedi/Breeze-ASR-25-mlx`)

```bash
.venv-tools/bin/python Experiments/eval/common.py            # writes /tmp/voxtype_phase1/items.json
engine/.venv/bin/python Experiments/eval/py_backend.py /tmp/voxtype_phase1/items.json /tmp/voxtype_phase1/run_python_q8.jsonl
(cd Experiments/mlx-whisper-swift && swift build -c release)   # needs the Metal Toolchain (xcodebuild -downloadComponent MetalToolchain)
Experiments/mlx-whisper-swift/.build/release/mwbench <snapshot dir> /tmp/voxtype_phase1/items.json /tmp/voxtype_phase1/run_mlxswift_q8.jsonl
(cd Experiments/eval && ../../.venv-tools/bin/python compare.py /tmp/voxtype_phase1/run_python_q8.jsonl /tmp/voxtype_phase1/run_*.jsonl)
```

## Phase 2 (native engine in the app)

| Path | What |
|---|---|
| `fixtures/asr_python_q8.json` | **not included** — make your own: the items of `eval/common.py` with the Python engine's final text + uncertain spans (server.Worker.transcribe via `common.postprocess`, e.g. from a `py_backend.py` run); format `{"items": [{"id", "set", "wav", "language", "script", "text", "uncertain": [{"text", "p", "candidates"}]}]}` |
| `fixtures/guard_cases.json` | small **synthetic** sample of cleanup replies for `scripts/prompt_parity.sh` (no real data); replace with replies logged from your own runs |
| `eval/worker_ref.py` | Python reference: `server.Worker.transcribe` on wav files (main venv, read-only) |
| `eval/opencc_parity.py` | VoxOpenCC vs Python opencc 1.4.2 |
| `eval/e2e_ab.py` | dev build ("VoxType Dev.app") pipeline hook on 54 wavs vs the running Python engine |
| `../Tools/vxcheck` | `asr` (fixture), `long` (> 30 s), `opencc`, `mem`, `partial` |
| `eval/bench_asr.py` | in-app ASR latency: dev build pipeline hook (`llm=0`) vs `vxcheck serve` on the same clips, interleaved |
| `eval/tensor_parity.py`, `eval/tensor_compare.py` | Python side (mlx-whisper) of `vxcheck tensors`: audio, mel, conv1/2, block 0 stages, encoder output, first-step logits, tokens + log-probs |

Step-2 wrap-up findings: the in-app slowdown was the task role LaunchServices assigns (TASK_DEFAULT_APPLICATION;
fixed with TASK_FOREGROUND_APPLICATION while transcribing); the Python / Swift differences were mlx-swift's
default.metallib built with fast math (fixed by `scripts/build_metallib.sh`: bit-identical, 274/274) and, for the
TTS wavs, a truncated AVAudioFile read in vxcheck.

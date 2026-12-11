# VoxType

A macOS menu-bar dictation app: hold a shortcut and talk. Speech is recognised on-device (Breeze-ASR-25, Whisper or
Qwen3-ASR on MLX, Apple Silicon), optionally cleaned up or translated by an LLM of your choice, and pasted at the
cursor. Tuned for Taiwanese Mandarin–English code-switching; English and Japanese work too.

**Requirements:** macOS 14 or later, Apple Silicon (M1 or later). Running the app does **not** need Python: speech
recognition runs inside the app on mlx-swift. Building needs Xcode (Swift 6 toolchain) and the Metal Toolchain
(once: `xcodebuild -downloadComponent MetalToolchain`).

## Privacy

- Audio is processed on this Mac only and **never leaves it**.
- LLM cleanup is off by default (Settings → General → LLM post-processing = Off; Translate mode always uses the LLM).
  When cleanup or translation is on, only the **recognised text** (plus your vocabulary, replacement rules, the
  "About you" note and recent corrections) is sent to the LLM provider you chose; with Ollama / LM Studio everything
  stays local.
- Settings, vocabulary and history are stored locally in `~/Library/Application Support/VoxType/`; API keys are
  stored in the macOS Keychain.
- No telemetry. The app only connects to huggingface.co (model downloads) and the LLM endpoint you configure.

## Architecture

```
VoxType.app (Swift / SwiftUI, menu-bar agent app)
 ├─ Shortcuts (key combos or a single modifier; hold to talk, tap to toggle) → recording (AVAudioEngine,
 │  16 kHz mono, selectable microphone, pre-roll and tail)
 ├─ HUD: status, level meter, live preview; position / size / opacity adjustable
 ├─ Vocabulary: terms + replacement rules (applied by the LLM in context, or exact match), JSON / CSV import and
 │  export, rule suggestions
 ├─ LLM cleanup / translation (Sources/VoxType/LLM)
 │    ├─ Providers called directly by the app (Sources/VoxLLM): Amazon Bedrock (SigV4, ~/.aws, background credential
 │    │   refresh), OpenAI (Responses / Chat Completions), Anthropic (Messages), Google Gemini, OpenRouter,
 │    │   Ollama / LM Studio (local), custom OpenAI- / Anthropic-compatible endpoints (LiteLLM etc.); API keys in the
 │    │   Keychain; the warm-up pre-writes the prompt cache
 │    ├─ Hints: low-confidence words + similar vocabulary candidates, earlier corrections, replacement rules
 │    ├─ <check> guard: undoes unlisted rewrites; numbers written as digits
 │    └─ Falls back to the raw transcript on failure (cloud timeout 12 s, local 30 s)
 ├─ History, permission onboarding, app.log diagnostics
 └─ Speech engine (same process, Sources/VoxASR)
        ├─ ASREngine: one serial actor owns MLX. Whisper (Swift port of mlx_whisper, mlx-swift 0.33.1)
        │    with Breeze-ASR-25 (FP16 / Q8) or Whisper turbo: per-token confidence, vocabulary candidates;
        │    or Qwen3-ASR 1.7B 8-bit (experimental, Sources/VoxASR/Qwen3): the vocabulary as context with a reused
        │    KV cache, silence / context-echo guards
        ├─ Models: Hugging Face cache (shared with Python tools); downloaded with URLSession in the same layout if missing
        ├─ OpenCC Traditional / Simplified conversion (Sources/VoxOpenCC, OpenCC 1.4.2 dictionaries; text that is
        │    already Traditional is left alone)
        └─ Frees MLX scratch memory and unloads models when idle
```

| Path | Contents |
|---|---|
| `Sources/VoxType/AppState.swift` | Main flow: shortcut → recording → recognition → LLM → paste → history / suggestions |
| `Sources/VoxType/LLM/Prompt.swift` | Cleanup prompt and reply parsing (kept identical to `engine/server.py`) |
| `Sources/VoxLLM/` | Provider adapters (`Bedrock`, `OpenAI` (Responses / Chat), `AnthropicGemini`), `Presets`, `Capabilities` (request settings per model), `Quirks` (learned from 400 errors), `KeyStore` (Keychain), `AWS` (SigV4) |
| `docs/llm-providers.md` | Request / response shapes per provider, source documents (read 2026-12-08), reasoning-off values, caching |
| `Sources/VoxType/LLM/LLMService.swift` | Provider selection, warm-up, Test, script conversion |
| `Sources/VoxType/EngineManager.swift` | Engine status in the app (EngineStatus), memory readout, API |
| `Sources/VoxASR/` | Whisper on MLX (`Model` / `Decode` / `Audio` / `Tokenizer`), `PostProcess` (= server.py's post-processing), `ASREngine`, `ASRBackend` (Whisper / Qwen3 backends, guards, output normalisation), `ModelStore` |
| `Sources/VoxASR/Qwen3/` | Qwen3-ASR: model (adapted from mlx-audio-swift, MIT), Qwen2 BPE tokenizer, decoding (log-probs, 30 s chunks, repetition detection) |
| `Sources/VoxOpenCC/` | s2twp / t2s (OpenCC 1.4.2 algorithm and dictionaries) |
| `Tools/vxcheck/` | Check tool: ASR fixtures vs Python, long audio, OpenCC, memory, `vxcheck llm` (one request to any provider) |
| `Tools/llm-mock/`, `Tests/VoxLLMTests/` | Local mock server (validates request shapes against the docs, returns documented responses and errors) and adapter tests |
| `Sources/VoxType/Windows.swift`, `Suggestions.swift`, `StatusBar.swift`, `Views.swift` | HUD, suggestion popup, menu, Settings |
| `engine/server.py` | The former Python engine. **Not started or shipped by the app**; kept as the reference implementation for the evaluation / parity scripts |
| `engine/eval/` | Evaluation of the cleanup prompt and the full pipeline (needs `boto3`) |

## Install (DMG)

1. Download `VoxType-<version>.dmg` (GitHub Releases), open it and drag VoxType into Applications.
2. First launch: if macOS says it cannot verify the developer, **right-click VoxType in Applications → Open → Open**
   (only once), or run `xattr -dr com.apple.quarantine /Applications/VoxType.app`. (Builds signed with a Developer ID
   and notarized do not show this warning.)
3. Allow the microphone and Accessibility (used to paste the text). The speech model (about 1.6 GB) is downloaded on
   first launch.

Build a DMG yourself: `scripts/make_dmg.sh` → `dist/VoxType-<version>.dmg`. With `VOXTYPE_DEVELOPER_ID` (and optionally
`VOXTYPE_NOTARY_PROFILE`) set, the app is signed with your Developer ID and the hardened runtime, notarized by Apple and
stapled; see the top of the script.

## Build and run

```bash
git clone <this repo> VoxType && cd VoxType
xcodebuild -downloadComponent MetalToolchain        # once: MLX's Metal kernels need it
export VOXTYPE_BUNDLE_ID=io.github.<you>.voxtype    # optional: your own bundle id for a fork (default io.github.yih6208.voxtype)
scripts/make_signing_cert.sh     # once: a local self-signed signing identity, so permissions survive rebuilds
scripts/build_app.sh --install   # build, install into ~/Applications and launch (without --install: dist/ only)
scripts/build_app.sh --dev       # "dist/VoxType Dev.app": separate bundle id / data folder, no global shortcuts,
                                 # can run next to the regular app
```

`build_app.sh` rebuilds mlx-swift's `default.metallib` with MLX's own Metal flags (`-fno-fast-math`) through
`scripts/build_metallib.sh`: SwiftPM compiles it with fast math, which makes kernels such as LayerNorm differ from
Python mlx in the last bit, so near-ties can produce different words. After the rebuild the engine is bit-exact with
mlx-whisper (identical text and confidences on a 274-utterance fixture). When using vxcheck on its own, run
`scripts/build_metallib.sh .build/out/Products/Release/mlx-swift_Cmlx.bundle` first.

The bundle id comes from `VOXTYPE_BUNDLE_ID` (read by `scripts/build_app.sh`, `hud_test.sh`, `settings_shots.sh`;
default `io.github.yih6208.voxtype`; the dev build uses `<bundle id>.dev`). With a different bundle id macOS treats it
as another app, so microphone / Accessibility permissions have to be granted again.

First launch: allow the microphone and Accessibility; the app downloads the default speech model (Breeze-ASR-25 Q8,
about 1.6 GB). Settings → Models offers Breeze-ASR-25 FP16 (3.1 GB), Whisper large-v3-turbo (1.6 GB) and Qwen3-ASR 1.7B
8-bit (2.3 GB, experimental).

- Data: `~/Library/Application Support/VoxType/` (settings / vocabulary / history / rejected_suggestions / llm_quirks
  .json); API keys in the Keychain (service `<bundle id>.llm-api-keys`)
- Logs: `~/Library/Logs/VoxType/app.log` (app), `engine.log` (speech engine)
- Model cache: `~/.cache/huggingface/hub` (`$HF_HUB_CACHE` / `$HF_HOME` are honoured). Supported: MLX Whisper repos with
  `config.json` + `weights.safetensors`, and Qwen3-ASR in the mlx-community layout (`config.json`, `vocab.json`,
  `merges.txt`, `tokenizer_config.json`, `*.safetensors`). An interrupted download (quitting, Reload Model, network
  error) keeps `blobs/<etag>.incomplete` and resumes with an HTTP Range request; finished files are checked against the
  size and sha256, a corrupt file is deleted and downloaded once more
- The first launch of a new build compiles Metal shaders during warm-up (about 5 s); later launches take about 0.3 s

Default shortcuts: `⌥Space` dictate (current mode), `⌥⇧Space` translate, `Esc` cancels a recording.

## Evaluation

The evaluation and parity scripts still use Python (`engine/setup.sh` creates the environment); the app does not.

This repository contains **no real usage data**: `engine/eval/cleanup_cases.json`, `cleanup_hard.json`,
`tts_sentences.txt` and `Experiments/fixtures/guard_cases.json` are hand-written generic examples; the other cleanup case
sets (`cleanup_heldout / codeswitch / en_ja / numbers.json`) are synthetic sentences too. Evaluation results
(`results/`), the ASR fixture (`Experiments/fixtures/asr_python_q8.json`) and the TTS audio have to be generated:
`engine/eval/make_tts.sh` uses macOS `say -v Meijia` to turn `tts_sentences.txt` into `engine/eval/tts/NN.wav`; the
dataset evaluations (ML2021 / TALCS / ASCEND) read `~/datasets/code-switch-asr/`, which you download yourself (see
`engine/eval/ds_common.py`). Most scripts read the app's `vocabulary.json` / `settings.json`, so use the app first;
Bedrock scripts use `AWS_PROFILE` (the default profile when unset).

```bash
swift build -c release --product vxcheck && B=.build/out/Products/Release
$B/vxcheck asr FIXTURE.json --prompt-file PROMPT.txt                           # per utterance vs the Python engine (fixture format: Experiments/README.md)
$B/vxcheck long /tmp/long.wav WAV...                                             # > 30 s (seek loop)
$B/vxcheck mem WAV...                                                            # memory: load / 20 utterances / unload
$B/vxcheck partial WAV                                                           # live preview: skipped while busy, aborted for the final pass
$B/vxcheck tensors OUTDIR ID...                                                  # mel / encoder / logits, with Experiments/eval/tensor_parity.py
HF_HUB_CACHE=/tmp/hf $B/vxcheck download REPO                                    # download (resume, sha256)
$B/vxcheck qwen ITEMS.json --context-file CTX.txt --ref RUN.json --out OUT.jsonl  # Qwen3-ASR vs the Python reference (Experiments/qwen3-asr)
$B/vxcheck qwennorm                                                              # fixed cases for Qwen output normalisation and guards
$B/vxcheck qwentensors WAV OUT.safetensors --context-file CTX.txt                # mel / encoder / logits (vs mlx_qwen3_asr)
Experiments/eval/opencc_parity.py, worker_ref.py, e2e_ab.py                      # OpenCC, Python reference, dev-build A/B
Experiments/eval/bench_asr.py OUT.json --rounds 3                                # ASR latency, dev build vs vxcheck, interleaved
```

```bash
cd engine && uv pip install -p .venv/bin/python boto3
.venv/bin/python eval/eval_cleanup.py us.anthropic.claude-haiku-5-5 2                          # eval/cleanup_cases.json (use your own sentences)
.venv/bin/python eval/eval_cleanup.py us.anthropic.claude-haiku-5-5 2 eval/cleanup_heldout.json  # held-out set
eval/make_tts.sh && .venv/bin/python eval/eval_pipeline.py 3                                   # TTS audio, full-pipeline CER
```

```bash
scripts/prompt_parity.sh              # Swift == Python: prompt (144 combinations), <check> guard, term_candidates (PY=<python with numpy>)
scripts/bedrock_cache_check.sh [profile] [region]   # real Bedrock calls: cache write / read; unsupported models are recorded as no_cache_point
cd engine && .venv/bin/python eval/cache_latency.py 8   # latency and tokens with / without a cache point
cd engine && .venv/bin/python eval/acc3ab.py run FWc75 && .venv/bin/python eval/acc3ab.py score v1,FWc75 all --guards none,g3
                                      # end-to-end on datasets / TTS / case sets (Haiku 5.5, frozen request): candidate rules and guard
```

`<check>` guard (Settings → Vocabulary, "Undo unlisted LLM edits", on by default): the LLM's result is compared with
"transcript + the fixes listed in `<check>` + applied replacement rules", ignoring punctuation, case, spaces, fillers,
repetitions and restarts. If more than 3 words differ, the unlisted changes are undone while the LLM's punctuation and
filler removal are kept. Cleanup only (not translation). When it fires, app.log has an `llm guard:` line and History
shows the LLM's original output.

Numbers (Settings → Vocabulary, "Write numbers as digits", on by default): cleanup writes quantities, units, times,
dates, versions, model numbers, percentages and prices as Arabic digits (十分鐘 → 10 分鐘, 零點二 → 0.2, 百分之五 → 5%,
三點半 → 3 點半) and keeps idioms, words containing numerals, approximate numbers and small counts / ordinals in ordinary
prose (一石二鳥, 一下, 一起, 一個人, 第一次, 一兩天). The guard compares numbers by value (`LLMGuard.numMerge` =
`server._num_merge`), so a conversion does not count as an edit.

Qwen3-ASR vocabulary context: the whole vocabulary (e.g. 2,600 terms ≈ 9.4k tokens) is identical for every dictation,
so the KV cache of the system prompt is computed once (about 1.5 s, 1.2 GB); each dictation then only processes the
audio and the suffix. It is recomputed when the vocabulary changes, released on idle unload, and prepared after loading
and 2 s after a vocabulary change. `VOXTYPE_QWEN_PREFIX_CACHE=0` turns it off (recomputed every time, about 2.5 s).
Settings → Vocabulary sets how many terms (from the top of the list) go to the speech model and to the LLM.

## LLM providers

Settings → Models → LLM: Amazon Bedrock (default), OpenAI, Anthropic, Google Gemini, OpenRouter, Ollama (local),
LM Studio (local), Custom (an OpenAI- / Anthropic-compatible base URL, e.g. a self-hosted LiteLLM gateway
`https://llm-gateway.example.com/v1`). Pick a suggested model, type any model id or press Fetch models. Paste an API key
and press Save to store it in the Keychain (shows saved / Delete); for development the key can also come from the
environment variable `VOXTYPE_<PROVIDER>_API_KEY` (e.g. `VOXTYPE_OPENAI_API_KEY`). The table below shows what is sent
for the chosen model (reasoning, temperature, output-limit field, caching, warm-up, what was learned from errors);
**Test** sends two cleanup requests and shows latency, input / cached / output tokens, the result and warnings. Formats
and sources: `docs/llm-providers.md`.

Amazon Bedrock credentials: in Settings → Models pick a profile from `~/.aws/config` / `~/.aws/credentials` (default
`default`) and a region. Static access keys (`aws_access_key_id` / `aws_secret_access_key` / `aws_session_token`) and
`credential_process` are supported; with IAM Identity Center (SSO) set
`credential_process = aws configure export-credentials --profile <sso-profile> --format process` (after `aws sso login`).
The account needs Bedrock model access (`bedrock:InvokeModel` / Converse).

```bash
swift test --filter VoxLLMTests                       # 30 adapter tests (starts Tools/llm-mock/mock_server.py)
python3 Tools/llm-mock/mock_server.py --port 18877    # start the mock by hand
B=.build/out/Products/Release; swift build -c release --product vxcheck
VOXTYPE_OPENAI_API_KEY=... $B/vxcheck llm --provider openai --model gpt-6-luna --repeat 2 --warm
$B/vxcheck llm --provider custom --base-url https://llm-gateway.example.com/v1 --format anthropic --auth bearer \
    --model claude-haiku-5-5 --key-env MY_GATEWAY_KEY --repeat 2
```

Bedrock prompt caching: the system prompt is split into a static part (instructions, vocabulary, replacement rules,
About you) and a per-request part (low-confidence words, earlier corrections, output format) with a `cachePoint` in
between (5 min TTL, refreshed on every hit). To turn it off for a model add `"no_cache_point": ["<model id>"]` to
`llm_quirks.json`.

## Debug hooks (off by default)

```bash
defaults write io.github.yih6208.voxtype VoxTypeDebugHooks -bool true   # takes effect after restarting VoxType (use your bundle id)
scripts/hud_test.sh 3            # flash the HUD after 3 s
scripts/hud_test.sh 0 pipeline /path/to/audio.wav   # run the full pipeline on an audio file (no paste)
scripts/hud_test.sh 0 llm        # run one LLM request
defaults delete io.github.yih6208.voxtype VoxTypeDebugHooks
# dev build: defaults write io.github.yih6208.voxtype.dev VoxTypeDebugHooks -bool true, then scripts/hud_test.sh --dev 0 pipeline /path/to/audio.wav
# pipeline hook userInfo: llm=0 runs ASR only (no LLM call), hud=0 hides the HUD
scripts/settings_shots.sh /tmp/shots   # dev build: a PNG of every Settings tab (drawn by the app, no screen-recording permission)
scripts/settings_shots.sh /tmp/shots 1500 providers   # plus one Models tab per LLM provider
```

## Vocabulary CSV

```csv
type,from,to
term,Kubernetes,
replace,吉特哈伯,GitHub
```
JSON may also use categories: `{"products": [...], "speech_fixes": {"heard": "intended"}}`. Terms at the top of the list
are given to the speech recogniser first (Whisper reads about 55 terms; Qwen3-ASR as many as configured).

## License

[MIT](LICENSE), Copyright (c) 2026 yih6208. Third-party components keep their own licenses: OpenCC dictionaries
(Apache-2.0, `Sources/VoxOpenCC/NOTICE.md`), the Qwen3-ASR model code adapted from mlx-audio-swift (MIT,
`Sources/VoxASR/Qwen3/NOTICE.md`), Whisper's tiktoken vocabulary and mel filters (OpenAI Whisper, MIT). Model weights
are not in the repository; the license of each model card applies when it is downloaded (Breeze-ASR-25 / Whisper /
Qwen3-ASR: Apache-2.0 or MIT).

# Changelog

## v0.5.5 (2026-12-11)
- Fix: the app no longer freezes (blank Settings window, no shortcuts, no model load) while macOS shows a Keychain
  permission dialog. API keys are read on a background queue once per launch and cached; requests, warm-up, Test and
  Fetch models wait for the key asynchronously, and the Settings key row updates when it arrives. The dialog itself
  still appears after an update changed the app's signature (answer "Always Allow"; Developer ID builds keep access
  across updates)

## v0.5.4 (2026-12-11)
- Custom / OpenAI- / Anthropic-format endpoints: a base URL given as just a host ("https://gateway.example.com/") gets
  "/v1" (requests went to /messages instead of /v1/messages → HTTP 404). URLs with a path are used as typed; Gemini
  and Bedrock unchanged
- HTTP 404 errors name the requested URL ("POST https://…/messages was not found") and suggest /v1 when the path has
  none; query parameters are never shown
- Settings → Models: "Requests go to …" under the base URL shows the full request URL
- Tests: base URL normalisation and the 404 hint (32 VoxLLM tests)

## v0.5.3 (2026-12-11)
- Default speech model for new installs is Breeze-ASR-25 Q8 (1.6 GB download, ~0.8 GB less memory than FP16,
  accuracy close to FP16); listed first in Settings → Models. Existing settings keep the model they use.

## v0.5.2 (2026-12-11)
- Settings → Vocabulary: how many terms (from the top of the list) go to the speech model (Qwen3-ASR context;
  Top 300 / 600 / 1000 / 1500 / All, default All) and to the LLM cleanup prompt (Top 100 / 300 / 600 / 1000 / All,
  default 300), with token / memory / prepare-time estimates. Changing the speech-model limit re-prepares the cached
  context in the background. Measured: 600 terms = 1,983 tokens, KV cache 352 MB, app 3.5 GB; all 2,618 (a test vocabulary) = 9,389 tokens,
  1.2 GB, 4.4 GB

## v0.5.1 (2026-12-11)
- **Qwen3-ASR: the whole vocabulary as context** (the earlier 1000-token cap is gone; a 16k-token safety net
  stays). The chat prefix up to the audio (system = term list) is the same for every dictation, so its KV cache is
  computed once per context and reused: each 30 s chunk rewinds the cache to the prefix and runs only audio +
  suffix (`QwenEngine.PrefixCache`, VOXTYPE_QWEN_PREFIX_CACHE=0 turns it off). 2,618 terms = 9,389 tokens: one-time
  prefill ~1.5 s, 1.2 GB KV cache; per dictation ~0.2 s instead of ~2.5 s without the cache. The cache is replaced
  when the term list changes, dropped on idle unload / model switch, prefilled right after loading and 2 s after a
  vocabulary edit (`ASREngine.prepare`), and shown in Settings → Models ("term list cache"). Qwen gets the term list
  in its own order (the Whisper priority reordering would invalidate the cache whenever the history ranking moves).
  Transcripts with the cache = without it (274/274 vs the Python reference with a 241-term context)
- The context-echo guard caches the normalised terms per context (checked every 8 tokens)
- **Write numbers as digits** (Settings → Vocabulary, default on): the cleanup prompt (zh / zh-CN / auto / ja / en
  profiles, generic examples) writes quantities, measurements, durations, clock times, dates, versions, model
  numbers, percentages and prices as Arabic digits (十分鐘 -> 10 分鐘, 零點二 -> 0.2, 百分之五 -> 5%, 三點半 ->
  3 點半) and keeps idioms, words with a numeral, approximate numbers and small counts / ordinals (一石二鳥, 一下,
  一起, 一個人, 第一次, 一兩天). Off = the previous prompt byte for byte. Cleanup only (translation unchanged)
- `<check>` guard: numbers compare by value (`LLMGuard.numMerge` = `server._num_merge`: Chinese numerals incl. 萬 /
  億 and spoken short forms like 一百二, decimals with 點, 百分之 / % / パーセント, ASCII digits with "." / ",",
  English number words), so a conversion is never an unlisted edit; a reverted number the LLM wrote in digits is
  restored in digits. Spaced latin tokens may also join a number (RTX 四千零九十 = RTX4090)
- `scripts/prompt_parity.sh`: 144 prompts (x digits on / off), 897 guard cases (+ number edge cases, the number
  tokens of both texts compared too). `eval/acc3ab.py`: CAND+"d" = digits on, subsets `numbers`
  (`eval/cleanup_numbers.json`, 56 sentences) and `tts_qwen`, `--numnorm`. `vxcheck qwen --fit N`, prefill info
- The LLM gets at most 300 terms (front of the list) plus all replacement targets

## v0.5.0 (2026-12-11)
- **Qwen3-ASR 1.7B (8-bit), experimental speech model** (Settings → Models → Speech recognition model, ~2.3 GB
  download; Breeze-ASR-25 stays the default). In-process on the app's mlx-swift 0.33.1 (same `-fno-fast-math`
  metallib): `Sources/VoxASR/Qwen3/` adapts mlx-audio-swift's Qwen3ASR (MIT, NOTICE.md) with mlx_qwen3_asr's
  numerics (float16, chunked conv stem, 8 s attention windows, rotate-half RoPE), an own Qwen2 BPE tokenizer (no
  swift-transformers), greedy decoding with per-token log-probs (uncertain spans with the same rule as Breeze),
  30 s chunking, repetition stop / fix. Bit-identical first-step logits and identical transcripts to the Python
  reference used in the evaluation (`Experiments/qwen3-asr`)
- `ASRBackend` (Whisper | Qwen3) behind `ASREngine`: loading, warm-up, idle cache clear / unload, memory readout,
  live preview (skip when busy, stop for the final pass) work the same for both; the backend is picked from the
  model's config.json. `ModelStore` downloads / validates Qwen3-ASR repos too (config, tokenizer files, every
  `*.safetensors`, resumable, sha256)
- Qwen3-ASR request: the whole vocabulary as context (no 220-token limit), language forced to the Spoken language
  setting (auto = detect). Guards: speech gate before the model (< 0.3 s, loudest 20 ms frame < -50 dBFS, or a flat
  level < 6 dB range = steady noise), context-echo guard after it (3 consecutive vocabulary terms in order = the
  model repeating its context on silence / noise) and filler-only output (“嗯。”) -> "No speech detected"
- Qwen3-ASR output normalised to Breeze's style before the rest of the pipeline: OpenCC (Chinese script setting),
  spelled letters joined ("A P I" -> "API"), a space between CJK and Latin / digits; numbers written in Chinese
  characters and punctuation are kept
- `vxcheck qwen` (items through ASREngine vs the Python reference, guard false positives, latency, memory),
  `vxcheck qwennorm`, `vxcheck qwentok`, `vxcheck qwentensors`

## v0.4.0 (2026-12-08)
- More LLM providers for cleanup / translation, next to Amazon Bedrock: **OpenAI** (Responses API, or Chat
  Completions), **Anthropic** (Messages API), **Google Gemini** (generateContent), **OpenRouter**, **Ollama** and
  **LM Studio** (local), and **Custom** OpenAI- / Anthropic-compatible endpoints (LiteLLM and other gateways: base
  URL, format, auth style). Every request format follows the providers' current documentation (read 2026-12-08,
  `docs/llm-providers.md`): static system part first with the provider's cache marker (OpenAI GPT-5.6+ explicit
  breakpoint + prewarm, Anthropic `cache_control` + `max_tokens: 0` pre-warm, OpenRouter / LiteLLM `cache_control`,
  Gemini implicit), reasoning / thinking turned off or to its minimum per model (`reasoning.effort none / low`,
  `thinking disabled / between_tools`, `thinkingLevel MINIMAL / LOW`, `thinkingBudget 0`), `temperature` only where
  the model accepts it, `anthropic-version: 2026-10-21`, `store: false` on OpenAI Responses. Same prompt, `<check>`
  guard and fallback to the transcript for every provider; 12 s timeout (30 s for local servers)
- Settings → Models: provider picker; per provider the model (suggestions from the providers' model lists, any id,
  **Fetch models**), base URL / format / auth where relevant, the API key (stored in the macOS **Keychain**, never in
  settings.json or logs; `VOXTYPE_<PROVIDER>_API_KEY` for development), a table of what is sent for the model
  (reasoning, temperature, output-limit field, caching, warm-up, what was learned from errors, Reset) and **Test**:
  two cleanup requests with your vocabulary showing latency, input / cached / output tokens, the cleaned text and
  warnings (reasoning not off, slow, cache not used and why, reply cut off). Existing settings keep Bedrock exactly
  as before
- Learned request quirks now cover every provider (keyed by provider + model): rejected reasoning values, thinking
  types and levels, temperature, `max_tokens` vs `max_completion_tokens`, the developer role, cache markers,
  prewarm, unknown fields; Bedrock entries in llm_quirks.json are unchanged
- Code: LLM adapters moved to the `VoxLLM` library target (Bedrock unchanged); `Tools/llm-mock/mock_server.py`
  (documented request shapes validated, documented responses and errors), `Tests/VoxLLMTests` (30 tests:
  `swift test --filter VoxLLMTests`), `vxcheck llm` (one request with any provider, key from an environment
  variable); settingstest hook `action=provider`

## v0.3.2 (2026-12-08)
- Cleanup guard: when the LLM changes more than 3 words that its `<check>` line does not list (and no replacement
  rule explains), those edits are undone - changed words go back, added ones are dropped, dropped ones return -
  while its punctuation and filler / stutter / restart removal stay. Cleanup only; Settings → Vocabulary
  "Undo unlisted LLM edits" (on). The History item shows what the LLM wrote; app.log `llm guard: …`.
  Real speech (Haiku 5.5, 3 runs): TALCS dev cMER 14.41% → 14.07%, fresh TALCS test 15.62% → 14.75%, ASCEND
  15.11% → 14.98%, ML2021 unchanged; fires on 0-3% of dictations, never on the TTS or case sets
- Stricter vocabulary candidates for low-confidence words: same first letter and close spelling (or a shared
  3-letter start, or the heard word inside the term), compared per word; no more ordinary words
  (beaten, the) pulled towards unrelated terms. Suggestions on the eval spans: 74 spans (5 right / 101 wrong terms) → 16 (6 right / 10 wrong); TTS
  keeps all right ones and its CER (3.9%), wrong terms pulled into real-speech output drop from ~250 to ~45 per 12 runs
- Eval: `engine/eval/acc3ab.py` (request-hash cache, guard applied offline), `cand_rules.py`, ASCEND in ds_common;
  `scripts/prompt_parity.sh` also checks the guard (789 cases) and term_candidates (809 spans)

## v0.3.1 (2026-12-08)
- ASR in the app as fast as outside it: LaunchServices starts VoxType with task role TASK_DEFAULT_APPLICATION, in
  which the engine ran ~5% slower (paired median +21 ms vs vxcheck on the same 54 clips); transcriptions now run as
  TASK_FOREGROUND_APPLICATION (+8.5 ms, within noise). The HUD, App Nap and the queue QoS were not the cause
- Same transcripts as Python mlx-whisper, bit for bit: mlx-swift's prebuilt Metal kernels are rebuilt with MLX's
  flags (-fno-fast-math, `scripts/build_metallib.sh`, run by build_app.sh); 274/274 fixture transcripts and
  uncertain spans identical (was 272/274). mlx-swift 0.33.1 (mlx 0.32.5), same latency
- The Whisper prompt no longer changes from one dictation to the next: terms with equal correction counts were
  ordered by Dictionary order, which decided which terms fit into the 220-token prompt
- Live preview never delays the final transcript: a running preview pass stops at its next decoding step
- Model downloads resume after an interruption (quit, Reload Model, network error: HTTP Range on
  `blobs/<etag>.incomplete`, compatible with huggingface_hub), are checked against size + sha256 / git blob id
  (a corrupt file is deleted and downloaded again), and Reload Model during a download no longer starts a second
  one. After an error, Settings → Models shows Retry; pressing the dictation shortcut retries too
- Audio files are read completely (one AVAudioFile read stopped at a multiple of 4096 frames; vxcheck, debug hook)
- Dev tools: pipeline hook `llm=0` / `hud=0`, `settingstest` hook and `scripts/settings_shots.sh` (Settings
  screenshots drawn by the app), `Experiments/eval/bench_asr.py`, `tensor_parity.py` / `tensor_compare.py`,
  `vxcheck serve / tensors / download`

## v0.3.0 (2026-12-08)
- Native speech engine: Whisper runs inside the app (Swift port of mlx_whisper on mlx-swift 0.33.0, library
  `Sources/VoxASR`); the Python engine (engine/server.py, port 47823) is no longer started or shipped. Same
  prompt fitting, decoding rules, segment / hallucination filters, uncertain spans and term candidates as
  server.py: 272/274 identical transcripts on the phase-1 sample, same speed (median 317 ms per item)
- Quantized layers are built directly from the weights file (load footprint 1.7 GB for Q8), MLX cache limit 512 MB,
  1 s warm-up after loading, idle cache clear / unload as before; memory figures now show the app itself
- Models are read from the Hugging Face cache shared with Python, or downloaded into it (progress in the status)
- OpenCC in Swift (`Sources/VoxOpenCC`, OpenCC 1.4.2 dictionaries and algorithm): identical to Python opencc on
  40,791 texts
- Removed: the local LLM provider (Qwen3 on mlx-lm; Bedrock stays) and the Python / server.py / port settings.
  Old settings load: `llmProvider: "local"` becomes Bedrock, unknown keys are ignored
- `scripts/build_app.sh --dev` builds "VoxType Dev.app" (own bundle id, data and log folders, no global shortcuts);
  debug-hook notification names follow the bundle id; `scripts/hud_test.sh --dev`
- Requirements: macOS 14+, Apple Silicon; building needs the Metal Toolchain

## v0.2.4 (2026-12-08)
- Cleanup prompt, round 1 (generic): ordinary examples only (no product names, nothing from the test sets),
  en / ja / zh-CN / auto profiles the same way; rule against turning ordinary words into vocabulary terms
- Cleanup prompt, round 2 (minimal edit): keep every non-filler word, smallest possible edit, whole English
  sentences stay English, result = transcript + <check> fixes only, confidence-aware wording.
  Real speech samples (cMER after LLM): ML2021 dev 7.69% -> 7.14%, TALCS dev 15.41% -> 14.39%, test samples the
  same direction; TTS 4.3% -> 4.0%
- Recording: microphone kept ready 30 s after a dictation (not for Bluetooth) with 0.5 s pre-roll, 0.25 s tail
  after key release, start sound only once a freshly opened microphone delivers audio, Bluetooth microphone hint
- Context from the previous 1-2 dictations in the same app (LLM and Whisper), off by default (no stable gain)
- Prompt cache also warmed at launch and after LLM setting changes
- Eval: dataset tools for ML2021 / TALCS random samples (MER, cMER, error classes, gates, guards)

## v0.2.3 (2026-12-07)
- Faster cleanup: one-line `<check>` (heard -> intended, 1-3 word reason only when not obvious), nothing after
  `<result>`; corrections parsed from `<check>` (typical sentence ~1.6 s -> ~1.07 s)
- Generic cleanup prompt: per-language wording (zh-TW, zh-CN, en, ja, auto) from Settings → Spoken language,
  Chinese script rule from settings instead of fixed Taiwan Traditional, no personal examples;
  optional "About you" notes (Settings → Models → LLM)
- Cleanup never translates correctly heard words (English terms inside Chinese / Japanese stay English);
  code-switch eval set `engine/eval/cleanup_codeswitch.json`; A/B tool `engine/eval/compare_prompts.py`
- Bedrock prompt caching: the cleanup prompt is split into a static part (instructions, terms, rules, notes)
  and a dynamic part (uncertain spans, earlier-dictation mistakes, output instructions); a `cachePoint`
  follows the static part (~2,290 tokens cached, 5 min TTL). Joined prompt text is unchanged.
  Models that reject it are learned as `no_cache_point` in llm_quirks.json and retried without it.
  Input cost on a cache hit is ~1/4; latency is about the same (+40-80 ms measured).
  The warm-up at recording start now writes the static prompt to the cache, so the dictation reads it
  even after more than 5 minutes of idle.
- Tools: `scripts/prompt_parity.sh` (Swift == Python, 72 prompts incl. static / dynamic parts),
  `scripts/bedrock_cache_check.sh`, `engine/eval/cache_latency.py`

## v0.2.2 (2026-12-06)
- Cloud LLM moved into the app: Bedrock in Swift (SigV4, ~/.aws credential_process with 20 s timeout,
  background credential refresh, warm-up, learned model quirks incl. Sonnet 5.5 `thinking: between_tools`);
  Python Bedrock code removed, engine `/llm` is local-only
- Accuracy: cleanup prompt targets homophones / idioms / misheard English with a `<check>` pass;
  Breeze per-token confidence → uncertain spans + similar vocabulary candidates; past corrections from
  History sent to the LLM; misheard terms first in the ASR prompt; ASR prompt fills Whisper's ~220-token limit
- Reliability: transcript is pasted when the LLM fails (12 s cloud timeout); debug hooks off by default
- Rule suggestions popup (default No, fades out); OpenCC no longer re-converts Traditional text (干擾)
- Eval: history / held-out cleanup sets, TTS end-to-end CER (`engine/eval/`)

## v0.2.0 (2026-12-06)
- Bedrock latency: no `temperature` for Claude 5 models, learned model quirks persisted,
  client/credentials warmed at engine start and when recording starts, background credential refresh
- Idle memory: free MLX scratch memory after N s, unload models after N s (from 10 s), live memory readout
- HUD: position presets, drag-to-place, size / width / preview lines / opacity, waveform on the title row,
  stays visible over full-screen apps (app stays an agent), self-heal, app.log diagnostics
- Vocabulary: generic glossary JSON import, multi-select delete and filter, import/export as sheets
- Smart replacements: the LLM applies vocabulary rules in context (same request) and reports them
- LLM prompt hardening: transcript treated as data, `<result>` extraction, Claude thinking disabled
- Amazon Bedrock (Claude Haiku 4.5 / 5.5) as LLM provider next to local MLX
- English UI; native menu bar menu; hybrid hold-to-talk; single-modifier trigger; stable code signing
- OpenCC s2twp fix (許可權 → 權限)

## v0.1.0
- MVP: menu bar dictation / translation, Breeze-ASR-25 on MLX, local Qwen LLM, hotkeys,
  vocabulary, history, permissions onboarding, HUD, microphone selection

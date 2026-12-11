# LLM providers: request / response formats

Everything VoxType sends to an LLM provider, and why. All shapes come from the providers' **official documentation
and SDK sources read on 2026-12-08** (links below); nothing is from memory. Code: `Sources/VoxLLM/`
(`OpenAI.swift`, `AnthropicGemini.swift`, `Bedrock.swift`, `Capabilities.swift`, `Quirks.swift`). The mock in
`Tools/llm-mock/mock_server.py` checks these same shapes (unknown fields, JSON types, enum values, headers) and
`Tests/VoxLLMTests` runs every adapter against it.

Streaming is not used anywhere (one short reply per dictation).

## Sources (read 2026-12-08)

| Provider | Pages |
|---|---|
| OpenAI | Responses create reference <https://developers.openai.com/api/reference/resources/responses/methods/create> · Chat Completions create <https://developers.openai.com/api/reference/resources/chat/subresources/completions/methods/create> · Prompt caching <https://developers.openai.com/api/docs/guides/prompt-caching.md> · Reasoning <https://developers.openai.com/api/docs/guides/reasoning.md> · Using GPT-6 (migration) <https://developers.openai.com/api/docs/guides/latest-model/gpt-6-astra.md> · Models <https://developers.openai.com/api/docs/models.md>, GPT-6 Luna / GPT-6.2 Sol model pages · Error codes <https://developers.openai.com/api/docs/guides/error-codes.md> · SDK `openai-python` 3.66.0 `types/responses/response_create_params.py` |
| Anthropic | Messages <https://platform.claude.com/docs/en/api/messages> · API versions <https://platform.claude.com/docs/en/api/versioning> · Migrating to 2026-10-21 <https://platform.claude.com/docs/en/api/migration-2026-10-21> · Thinking <https://platform.claude.com/docs/en/build-with-claude/thinking> · Prompt caching (incl. pre-warming) <https://platform.claude.com/docs/en/build-with-claude/prompt-caching> · Errors <https://platform.claude.com/docs/en/api/errors> · Models overview <https://platform.claude.com/docs/en/about-claude/models/overview> · SDK `anthropic-sdk-python` 2.18.0 `_constants.py` |
| Google | generateContent reference <https://aistudio.google.com/api-reference/generate-content/generate-content>, <https://ai.google.dev/api/generate-content> · Thinking (generateContent) <https://ai.google.dev/gemini-api/docs/thinking?generate-content=true> · Context caching <https://ai.google.dev/gemini-api/docs/caching> · Models <https://ai.google.dev/gemini-api/docs/models> · Troubleshooting (parameters, retries) <https://ai.google.dev/gemini-api/docs/troubleshooting> · SDK `python-genai` 3.8.0 `types.py` |
| OpenRouter | API reference <https://openrouter.ai/docs/api/reference/overview> · Reasoning tokens <https://openrouter.ai/docs/guides/best-practices/reasoning-tokens> · Prompt caching <https://openrouter.ai/docs/guides/best-practices/prompt-caching> · `GET https://openrouter.ai/api/v1/models` (`supported_parameters` per model) |
| Ollama | OpenAI compatibility <https://docs.ollama.com/api/openai-compatibility> · Thinking <https://docs.ollama.com/capabilities/thinking> · library <https://ollama.com/library> |
| LM Studio | OpenAI compatibility <https://lmstudio.ai/docs/developer/openai-compat> · Chat Completions <https://lmstudio.ai/docs/developer/openai-compat/chat-completions> |
| AWS | Bedrock Converse (unchanged from v0.3.2) |

Where the docs and the SDK differ, it is said below. Summary: the Anthropic and OpenAI SDKs agree with the docs
(SDK `ANTHROPIC_API_VERSION = "2026-10-21"`; `openai-python` `PromptCacheOptions` has `mode`, `ttl`, `prewarm`,
`comparison_response_id`). Gemini: the REST examples in the thinking guide write `"thinkingLevel": "low"`, while the
API reference lists the enum as `MINIMAL` / `LOW` / … and `python-genai` sends `'LOW'`; VoxType sends the
**uppercase** enum names (API reference + SDK; the enum is case-insensitive in the SDK).

## The prompt, the same for every provider

`LLMPrompt.systemParts` (Prompt.swift) gives a **static** part (instructions, vocabulary, rules, About you: the
same for every dictation until settings change) and a **dynamic** part (uncertain words, earlier mistakes, output
instructions). `static + dynamic` is exactly the joined prompt (`scripts/prompt_parity.sh`, 72/72). The user
message is `<transcript>…</transcript>`. Every adapter puts the static part **first**, so provider-side prefix
caching works, and marks its end where the provider has an explicit cache marker. The `<check>` guard,
the script conversion and the fallback to the raw transcript run after the adapter, for every provider.

## Common behaviour

* **Timeout**: 12 s per dictation for cloud providers (`LLMTimeout.cloud`), 30 s for Ollama / LM Studio (the first
  request may load the model). Retries stay within that deadline. On failure the transcript is pasted.
* **Retries**: 400 / 422 → ask `LLMQuirks` whether the message names a rejected optional field; if something was
  learned, resend at once (up to 4 times). 500 / 502 / 503 / 504 / 529 → one retry after 300 ms if > 3 s remain.
  429 is **not** retried (rate limit or spend cap; Anthropic and OpenAI both say a spend-cap 429 keeps failing).
  401 / 403 are reported as is.
* **Error parsing** (`HTTP.errorMessage`): OpenAI / OpenRouter `{"error": {"message", "type", "param", "code"}}`
  (OpenRouter adds `error.metadata.raw`), Anthropic `{"type": "error", "error": {"type", "message"}, "request_id"}`,
  Gemini `{"error": {"code", "message", "status"}}`, Bedrock `{"message"}`, Ollama / LiteLLM `{"error": "…"}`.
  Key-like strings (`sk-…`, `AIza…`, the key itself) are masked before anything is logged.
* **Token usage** for app.log, `llm tokens in=… cacheRead=… cacheWrite=… out=…[ reasoning=…]`: `in` is input that
  was neither read from nor written to the cache (Bedrock / Anthropic report it that way; for OpenAI and Gemini the
  cached / written counts are subtracted from their total), `out` includes reasoning tokens.
* **Learned quirks** (`llm_quirks.json`): Bedrock keeps its v0.3.2 keys (model id → `no_temperature`,
  `thinking_type`, `no_cache_point`); every other provider uses `provider:model` keys and adds `reasoning`,
  `max_tokens_field`, `system_role`, `no_prewarm`, `anthropic_version`, `drop_fields`. Settings → Models shows what
  was learned for the current model and can reset it.
* **Keys**: macOS Keychain, generic password, service `<bundle id>.llm-api-keys` (dev build:
  `<bundle id>.dev.llm-api-keys`), account = provider id, `kSecAttrAccessibleAfterFirstUnlockThisDeviceOnly`.
  For development the app also reads `VOXTYPE_<PROVIDER>_API_KEY` (e.g. `VOXTYPE_OPENAI_API_KEY`,
  `VOXTYPE_CUSTOM_API_KEY`) when the Keychain has no key. `vxcheck llm` reads keys from environment variables only.

## 1. OpenAI Responses API — `POST {base}/responses`

Base `https://api.openai.com/v1`, header `Authorization: Bearer <key>`, `content-type: application/json`.

```json
{
  "model": "gpt-6-luna",
  "input": [
    {"role": "developer", "content": [{"type": "input_text", "text": "<static>",
                                        "prompt_cache_breakpoint": {"mode": "explicit"}}]},
    {"role": "developer", "content": "<dynamic>"},
    {"role": "user", "content": "<transcript>…</transcript>"}
  ],
  "max_output_tokens": 768,
  "reasoning": {"effort": "none"},
  "temperature": 0,
  "store": false,
  "prompt_cache_options": {"mode": "explicit"}
}
```

* **Static part in a developer message, not `instructions`**: the caching guide says top-level `instructions`
  cannot carry a breakpoint and, from GPT-6.2 on, is appended *after* `input` and always billed uncached; reusable
  instructions go into the first developer message.
* **Caching**: GPT-5.6 and later (incl. all GPT-6): explicit breakpoint at the end of the static block with
  `prompt_cache_options.mode: "explicit"` (only the static prefix is written; the dynamic part and the transcript
  are not, so there is no cache-write charge for them). Minimum 1,024 visible tokens, default TTL `30m`. Earlier
  models: implicit caching only, no `prompt_cache_options` / breakpoints (not supported there); VoxType sends a
  stable `"prompt_cache_key": "voxtype-cleanup"`, which the guide recommends for routing on those models.
* **Warm-up (pre-write)**: GPT-5.6+: the same developer static block with
  `"prompt_cache_options": {"mode": "explicit", "prewarm": true}`, no user message, no `max_output_tokens`,
  same `reasoning` (effort is part of the cached prefix). Other models: `GET {base}/models/{model}` (connection +
  key check only).
* **`max_output_tokens`**: documented minimum 16 (includes reasoning tokens).
* **Reasoning off** (`reasoning.effort`; "Not all reasoning models support every value"):
  `none` on GPT-6 Luna, GPT-6 Sol, GPT-6.1 Terra, GPT-5.1 … GPT-5.6; `low` on GPT-6.2 Astra / Sol (reject `none`),
  GPT-6 Astra and GPT-6.1 Sol (support neither `none` nor `minimal`) and `-pro` models; `minimal` on the original
  GPT-5 family; `low` on o-series and gpt-oss; omitted for non-reasoning models (GPT-4.x, `*-chat-latest`).
  A rejected value moves to the next one (`none → minimal → low`, or the lowest value the error lists).
* **Temperature**: the GPT-6 guide: "When reasoning effort is not `none`, remove `temperature`, `top_p` and
  `top_logprobs`". So `temperature: 0` only with effort `none` or on non-reasoning models.
* **`store: false`**: Responses stores responses by default (`store` default `true`); transcripts should not be kept.
* **Response**: `output[]` items of `type: "message"` → `content[]` of `type: "output_text"` → `text`
  (`reasoning` items are skipped; a `refusal` part becomes an error). `status` / `incomplete_details.reason`.
* **Usage**: `usage.input_tokens` (total), `input_tokens_details.cached_tokens` (reads),
  `input_tokens_details.cache_write_tokens` (writes), `output_tokens`, `output_tokens_details.reasoning_tokens`.

## 2. Chat Completions — `POST {base}/chat/completions`

Used for OpenAI (selectable), OpenRouter, Ollama, LM Studio and custom gateways. The optional fields depend on the
server ("dialect"):

| | OpenAI | OpenRouter | Ollama | LM Studio | Custom / LiteLLM |
|---|---|---|---|---|---|
| base URL | `https://api.openai.com/v1` | `https://openrouter.ai/api/v1` | `http://localhost:11434/v1` | `http://localhost:1234/v1` | user's, up to `/v1` |
| auth | Bearer | Bearer | none | Bearer if server auth is on | Bearer / x-api-key / none |
| system role | `developer` | `system` | `system` | `system` | `system` |
| system content | parts: static with `prompt_cache_breakpoint` (GPT-5.6+), dynamic | parts: static with `cache_control` (Claude), else one string | one string | one string | Claude models: parts with `cache_control`; else one string |
| output limit | `max_completion_tokens` | `max_tokens` | `max_tokens` | `max_tokens` | `max_completion_tokens` for OpenAI models, else `max_tokens` |
| reasoning off | `reasoning_effort` (values as §1) | `"reasoning": {"effort": "none"}` | `reasoning_effort: "none"` | not sent (not documented) | `reasoning_effort` only for OpenAI reasoning models |
| temperature 0 | only with effort none | per model family | yes | yes | per model family |
| caching | `prompt_cache_options: {"mode": "explicit"}` (5.6+), else `prompt_cache_key` | provider caches; `cache_control` for Anthropic | local KV prefix reuse | local KV prefix reuse | gateway-dependent |
| warm-up | `GET /models/{id}` | `GET /models/{id}` (404 is fine) | 1-token request with the static prompt (loads the model, fills the KV prefix) | same as Ollama | `GET /models/{id}` |

Notes from the docs:
* OpenAI: `developer` messages replace `system` "with o1 models and newer"; `max_tokens` is deprecated and "not
  compatible with o-series"; Chat `prompt_cache_options.ttl` only supports `30m` and there is no `prewarm`.
* OpenRouter: `reasoning.effort: "none"` "disables reasoning entirely"; Anthropic `thinking: disabled` maps to
  `reasoning.enabled: false`; caching for Anthropic models needs `cache_control` breakpoints, other providers
  cache implicitly; usage `prompt_tokens_details.cached_tokens` / `cache_write_tokens`. The models list shows
  `supported_parameters`: e.g. `anthropic/claude-haiku-5.5` and `openai/gpt-6-luna` have no `temperature`.
* Ollama: supports `max_tokens`, `temperature`, `reasoning_effort` and `reasoning.effort`; `"none"` requests
  thinking off; GPT-OSS cannot disable thinking (`"none"` → `"low"`); no `max_completion_tokens`.
* LM Studio documents `model, top_p, top_k, messages, temperature, max_tokens, stream, stop, …`, nothing for
  reasoning.
* A leading `<think>…</think>` in the content (local reasoning models) is removed before parsing.
* **Response**: `choices[0].message.content` (string, or text parts), `finish_reason`; `message.refusal` becomes an
  error. **Usage**: `prompt_tokens`, `prompt_tokens_details.cached_tokens` / `cache_write_tokens`,
  `completion_tokens`, `completion_tokens_details.reasoning_tokens`.

## 3. Anthropic Messages API — `POST {base}/messages`

Base `https://api.anthropic.com/v1`; headers `x-api-key: <key>` (custom gateways: `Authorization: Bearer`),
**`anthropic-version: 2026-10-21`**, `content-type: application/json`.

```json
{
  "model": "claude-haiku-5-5",
  "max_tokens": 768,
  "system": [
    {"type": "text", "text": "<static>", "cache_control": {"type": "ephemeral"}},
    {"type": "text", "text": "<dynamic>"}
  ],
  "messages": [{"role": "user", "content": "<transcript>…</transcript>"}],
  "thinking": {"type": "disabled"}
}
```

* **Version 2026-10-21** (current; SDK 2.18.0 sends it): `temperature`, `top_p`, `top_k` are removed and return
  400 on every model, so VoxType never sends them (Claude 4.7+ accept only the defaults anyway). On Bedrock
  2026-10-21 exists only for Claude 4.7+; that does not matter here because Bedrock uses Converse. If a gateway
  rejects the header, `2023-06-01` is learned for that model.
* **Caching**: explicit breakpoint on the static block (automatic top-level `cache_control` would put it on the last
  block, which changes every dictation — the docs' "common mistake"). 5-minute TTL, refreshed on every hit.
  Minimum cacheable length: 512 tokens (Haiku 5.5, Sonnet 5.5, Opus 5 / 5.5, Fable, Mythos), 1,024 (Sonnet 5,
  Opus 4.8, Sonnet 4.6), 2,048 (Opus 4.7), 4,096 (Opus 4.6 / 4.5, **Haiku 4.5**). Shorter prompts are processed
  uncached without an error.
* **Warm-up = pre-warming**: same model, same `system[0]` with `cache_control`, same `thinking`, user `"warmup"`,
  **`max_tokens: 0`**: the API writes the cache and bills no output (documented replacement for the `max_tokens: 1`
  trick). If rejected, `no_prewarm` is learned and `max_tokens: 1` is used.
* **Thinking off** (thinking page table): Haiku 5.5, Opus 5, Sonnet 5 → `{"type": "disabled"}` (at effort ≤ high,
  the default); **Sonnet 5.5 rejects `disabled`** → `{"type": "between_tools"}`; Opus 5.5, Fable, Mythos → cannot be
  turned off (field omitted, Settings warns); Claude 4.x → omitted (thinking is off when absent). An error that says
  `send "thinking": {"type": "X"}` is followed; otherwise the field is dropped.
* **Response**: `content[]` blocks of `type: "text"` (thinking blocks skipped), `stop_reason`.
  **Usage**: `input_tokens` (after the last breakpoint), `cache_read_input_tokens`, `cache_creation_input_tokens`,
  `output_tokens`.
* **Errors**: 400 invalid_request_error, 401 authentication_error, 403 permission_error, 429 rate_limit_error
  (spend cap: `error.details.error_code: enforced_spend_limit_reached`), 500 api_error, 529 overloaded_error.

## 4. Google Gemini API — `POST {base}/models/{model}:generateContent`

Base `https://generativelanguage.googleapis.com/v1beta`; header **`x-goog-api-key: <key>`** (the docs' REST
examples; `?key=` also works but would put the key in URLs).

```json
{
  "systemInstruction": {"parts": [{"text": "<static>"}, {"text": "<dynamic>"}]},
  "contents": [{"role": "user", "parts": [{"text": "<transcript>…</transcript>"}]}],
  "generationConfig": {"maxOutputTokens": 768, "thinkingConfig": {"thinkingLevel": "MINIMAL"}}
}
```

* **Thinking** (`generationConfig.thinkingConfig`): Gemini 3 / 4 use `thinkingLevel`, "use with earlier models
  results in an error"; Gemini 2.5 uses `thinkingBudget` (0 = off; 2.5 Flash-Lite does not think by default);
  sending both is a 400. Lowest level per model (thinking guide table): `MINIMAL` on gemini-3.6-flash,
  3.5-flash-lite, 3.1-flash-lite, 3-flash ("near-off"); `LOW` on gemini-4-* and gemini-3.8-flash, 3.x Pro (cannot
  be turned off). A rejected `MINIMAL` moves to `LOW`, a rejected `LOW` / budget drops `thinkingConfig`.
* **Temperature**: "ignored on Gemini 3.6+ and 4 … will return 400 errors in a future release"; earlier Gemini 3:
  keep the default. So `temperature: 0` only for Gemini 2.x.
* **Caching**: implicit caching only, on by default from Gemini 2.5, minimum **4,096** input tokens on Gemini 4 /
  3.8 / 3.6 / 3.1 Pro; no write surcharge. The cleanup prompt (~2,300 tokens) is below that, so it is not cached;
  the static part still goes first. Explicit `cachedContents` is not used: Gemini 4 does not support it, it needs a
  separate create / TTL lifecycle and storage fees.
* **Warm-up**: `GET {base}/models/{model}` (connection + key check; implicit caching cannot be pre-written).
* **Response**: `candidates[0].content.parts[].text` (parts with `thought: true` skipped), `finishReason`; no
  candidates + `promptFeedback.blockReason` → error. **Usage** (`usageMetadata`): `promptTokenCount` (includes
  cached), `cachedContentTokenCount`, `candidatesTokenCount`, `thoughtsTokenCount`.
* **Errors**: `{"error": {"code": 400, "message", "status": "INVALID_ARGUMENT"}}`; 429 `RESOURCE_EXHAUSTED`,
  503 `UNAVAILABLE` are transient.
* Google now also offers an Interactions API (`POST /v1beta/interactions`); VoxType uses the native
  generateContent API, which remains fully documented.

## 5. Amazon Bedrock — unchanged

Converse (`POST https://bedrock-runtime.{region}.amazonaws.com/model/{model}/converse`, SigV4, credentials from
~/.aws), `system: [{text: static}, {cachePoint: {type: default}}, {text: dynamic}]`, `inferenceConfig.maxTokens`,
`temperature: 0` except Claude 5, `additionalModelRequestFields.thinking` for Anthropic models, warm-up = 1-token
request with the cache point. Moved from `Sources/VoxType/LLM/Providers.swift` to `Sources/VoxLLM/Bedrock.swift`
without behaviour changes (same quirks file keys).

## Capability table (defaults; learned quirks override them)

| Provider / model | Reasoning off | Temperature | Output limit | Caching (static ≈ 2,300 tokens) |
|---|---|---|---|---|
| OpenAI gpt-6-luna, gpt-6.1-terra, gpt-5.4-mini | `reasoning.effort: none` | 0 | `max_output_tokens` | explicit breakpoint + prewarm (5.6+); 5.4: implicit + `prompt_cache_key` |
| OpenAI gpt-6.2-sol / astra, gpt-6-astra, gpt-6.1-sol | `low` (minimum) | not sent | `max_output_tokens` | explicit breakpoint + prewarm |
| Anthropic claude-haiku-5-5 | `thinking: disabled` | not sent | `max_tokens` | `cache_control`, min 512, pre-warm `max_tokens: 0` |
| Anthropic claude-sonnet-5-5 | `thinking: between_tools` | not sent | `max_tokens` | `cache_control`, min 512 |
| Anthropic claude-opus-5-5 / fable / mythos | cannot be turned off | not sent | `max_tokens` | `cache_control`, min 512 |
| Anthropic claude-haiku-4-5-20251001 | omitted (off) | not sent | `max_tokens` | min 4,096 → prompt not cached |
| Gemini 3.5 / 3.1 Flash-Lite, 3.6 Flash | `thinkingLevel: MINIMAL` | not sent | `maxOutputTokens` | implicit, min 4,096 → not cached |
| Gemini 4 *, 3.8 Flash | `thinkingLevel: LOW` (minimum) | not sent | `maxOutputTokens` | implicit, min 4,096 → not cached |
| Gemini 2.5 * | `thinkingBudget: 0` | 0 | `maxOutputTokens` | implicit |
| OpenRouter anthropic/* | `reasoning.effort: none` | not sent (Claude 5) | `max_tokens` | `cache_control` |
| OpenRouter others | `reasoning.effort: none` | per family | `max_tokens` | implicit |
| Ollama | `reasoning_effort: none` | 0 | `max_tokens` | local prefix, warm-up loads the model |
| LM Studio | not sent | 0 | `max_tokens` | local prefix, warm-up loads the model |
| Custom (LiteLLM etc.) | by model family | by model family | by family | `cache_control` for Claude models |
| Bedrock | `thinking: disabled` (Anthropic) | 0 except Claude 5 | `maxTokens` | `cachePoint` |

Suggested models in Settings are taken from the providers' model pages (2026-12-08) and are only suggestions: any
id can be typed, and **Fetch models** calls the list endpoint (`GET /models` → `data[].id`; Anthropic
`GET /v1/models`; Gemini `GET /v1beta/models` filtered to `generateContent`).

## Fields that are new or in beta (risk)

* OpenAI `prompt_cache_options` / `prompt_cache_breakpoint` / `prewarm` (GPT-5.6+ only, 2026). If a model rejects
  them, `no_cache_point` is learned and implicit caching is used.
* Anthropic `anthropic-version: 2026-10-21` (Oct 2026) and `thinking.type: "between_tools"` (Sonnet 5.5 only);
  `max_tokens: 0` pre-warming.
* Gemini `thinkingLevel` values differ per model and are case-normalised by the SDK; `temperature` will start to be
  rejected on Gemini 3.6+ (not sent).
* OpenRouter / LiteLLM pass fields through to the upstream provider: some upstream errors only appear in
  `error.metadata.raw`, which is included in the logged message.

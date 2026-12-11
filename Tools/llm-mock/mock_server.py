#!/usr/bin/env python3
"""Local mock of the LLM provider APIs VoxType talks to, for adapter tests without API keys.

Validates each request against the documented shape (docs/llm-providers.md: required headers, known fields,
JSON types, enum values) and answers with documented-shape responses, including the documented error bodies.

  POST /v1/responses                          OpenAI Responses API
  POST /v1/chat/completions                   OpenAI Chat Completions (+ OpenRouter / Ollama / LM Studio extras)
  POST /v1/messages                           Anthropic Messages API
  POST /v1beta/models/{model}:generateContent Google Gemini API
  GET  /v1/models[/{id}], /v1beta/models[/{id}]
  GET  /__requests  recorded requests (keys redacted) with schema errors     POST /__reset

Behaviour switches go into the model id, separated by "+", e.g. "gpt-6-luna+status=429":
  status=N        answer with HTTP N (documented error body), status=Nonce: only the first request
  reject=FIELD    400 when FIELD (top level) is present, in the provider's wording
  effortmin=V     Responses / Chat: reasoning effort below V rejected, message lists the supported values
  nodeveloper     Chat: the developer role is rejected
  maxtokens=F     Chat: only output-limit field F is accepted (max_tokens / max_completion_tokens)
  nocache         cache markers rejected (cache_control, prompt_cache_breakpoint / options)
  noprewarm       prompt_cache_options.prewarm / Anthropic max_tokens 0 rejected
  think=N         reply reports N reasoning tokens       slow=S   sleep S seconds first
  nominimal       Gemini: thinkingLevel MINIMAL rejected
  rewrite         reply with an unrelated sentence (the app's <check> guard should undo it)
  local           no API key required
Anthropic and Gemini thinking rules follow the model name (claude-sonnet-5-5 rejects "disabled" and suggests
"between_tools"; claude-opus-5-5 rejects both; gemini-4* / gemini-3.8* reject MINIMAL; gemini-2.5* rejects thinkingLevel).

Schema violations answer 418 (never 400) so an adapter cannot "learn" its way around a malformed request.
Usage: mock_server.py [--port N]   (port 0 = any free port; prints "PORT <n>" when ready)
"""
import hashlib
import json
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

LOCK = threading.Lock()
REQUESTS = []
CACHE = set()          # prefix hashes written to the "cache"
ONCE = set()           # status=Nonce already served

EFFORTS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"]
RESPONSES_FIELDS = {"model", "input", "instructions", "max_output_tokens", "reasoning", "temperature", "top_p", "store",
                    "stream", "prompt_cache_key", "prompt_cache_options", "prompt_cache_retention", "text", "tools",
                    "tool_choice", "metadata", "service_tier", "truncation", "include", "previous_response_id", "user",
                    "background", "parallel_tool_calls", "safety_identifier", "conversation", "context_management",
                    "think"}
CHAT_FIELDS = {"model", "messages", "max_tokens", "max_completion_tokens", "temperature", "top_p", "reasoning_effort",
               "reasoning", "stream", "stream_options", "stop", "store", "prompt_cache_key", "prompt_cache_options",
               "prompt_cache_retention", "response_format", "seed", "n", "user", "metadata", "tools", "tool_choice",
               "frequency_penalty", "presence_penalty", "logprobs", "top_logprobs", "parallel_tool_calls",
               "service_tier", "verbosity", "modalities", "top_k", "provider", "include_reasoning"}
ANTHROPIC_FIELDS = {"model", "max_tokens", "messages", "system", "thinking", "temperature", "top_p", "top_k",
                    "stop_sequences", "stream", "metadata", "tools", "tool_choice", "cache_control", "output_config",
                    "service_tier", "container", "mcp_servers"}
GEMINI_FIELDS = {"contents", "systemInstruction", "generationConfig", "safetySettings", "tools", "toolConfig",
                 "cachedContent", "store", "labels", "serviceTier", "model", "continuationToken"}
GEN_FIELDS = {"maxOutputTokens", "temperature", "topP", "topK", "thinkingConfig", "stopSequences", "candidateCount",
              "responseMimeType", "responseJsonSchema", "seed", "presencePenalty", "frequencyPenalty"}


def tokens(text):
    return max(1, len(text) // 3)


def opts(model):
    parts = model.split("+")
    o = {"base": parts[0]}
    for p in parts[1:]:
        k, _, v = p.partition("=")
        o[k] = v if v else True
    return o


class Err(Exception):
    def __init__(self, status, msg, kind="invalid_request_error", param=None):
        super().__init__(msg)
        self.status, self.msg, self.kind, self.param = status, msg, kind, param


def error_body(fmt, e):
    if fmt == "anthropic":
        kinds = {401: "authentication_error", 403: "permission_error", 404: "not_found_error", 429: "rate_limit_error",
                 500: "api_error", 529: "overloaded_error"}
        return {"type": "error", "error": {"type": kinds.get(e.status, e.kind), "message": e.msg}, "request_id": "req_mock"}
    if fmt == "gemini":
        statuses = {400: "INVALID_ARGUMENT", 401: "UNAUTHENTICATED", 403: "PERMISSION_DENIED", 404: "NOT_FOUND",
                    429: "RESOURCE_EXHAUSTED", 500: "INTERNAL", 503: "UNAVAILABLE"}
        return {"error": {"code": e.status, "message": e.msg, "status": statuses.get(e.status, "UNKNOWN")}}
    kinds = {401: "invalid_request_error", 429: "rate_limit_error", 500: "server_error", 503: "service_unavailable_error"}
    return {"error": {"message": e.msg, "type": kinds.get(e.status, e.kind), "param": e.param, "code": None}}


def status_switch(o, fmt):
    s = o.get("status")
    if not s:
        return
    once = s.endswith("once")
    code = int(s.replace("once", ""))
    if once:
        with LOCK:
            key = o["base"] + s + fmt
            if key in ONCE:
                return
            ONCE.add(key)
    msgs = {401: {"openai": "Incorrect API key provided: sk-mo**********1234.", "anthropic": "invalid x-api-key",
                  "gemini": "API key not valid. Please pass a valid API key."},
            429: {"openai": "Rate limit reached for requests", "anthropic": "Number of request tokens has exceeded your rate limit",
                  "gemini": "Resource has been exhausted (e.g. check quota)."},
            500: {"openai": "The server had an error while processing your request.", "anthropic": "Internal server error",
                  "gemini": "An internal error has occurred."},
            529: {"anthropic": "Overloaded"}, 503: {"openai": "Model temporarily overloaded", "gemini": "The model is overloaded."}}
    raise Err(code, msgs.get(code, {}).get(fmt, f"mock status {code}"))


def check(errors, cond, msg):
    if not cond:
        errors.append(msg)


def cache_usage(prefix, marked, implicit_min=0, full=None):
    """(read, write) tokens. Marked: the exact prefix up to the marker is written on first use and read later.
    Implicit (no marker): like OpenAI / Gemini prefix caching, prefixes of `full` at 384-character (~128-token)
    boundaries are remembered; the longest one seen before (and >= implicit_min tokens) is read, nothing is billed
    as a write."""
    if marked:
        if not prefix:
            return 0, 0
        h = "m" + hashlib.sha256(prefix.encode()).hexdigest()
        with LOCK:
            if h in CACHE:
                return tokens(prefix), 0
            CACHE.add(h)
        return 0, tokens(prefix)
    text = full if full is not None else prefix
    best = 0
    with LOCK:
        for n in range(384, len(text) + 1, 384):
            h = "i" + hashlib.sha256(text[:n].encode()).hexdigest()
            if h in CACHE:
                best = n
            CACHE.add(h)
    read = best // 3
    return (read if read >= implicit_min and read > 0 else 0), 0


def reply_text(user, o=None):
    if o and o.get("rewrite"):
        return "<check>none</check>\n<result>這是一段完全改寫過的句子，和原本說的內容沒有任何關係。</result>"
    m = re.search(r"<transcript>\n?([\s\S]*?)\n?</transcript>", user or "")
    text = m.group(1).strip() if m else (user or "OK").strip()
    return f"<check>none</check>\n<result>{text}</result>"


# ---------------------------------------------------------------- OpenAI Responses

def responses(body, headers, errors, o):
    check(errors, isinstance(body.get("model"), str), "model must be a string")
    for k in body:
        if k not in RESPONSES_FIELDS:
            raise Err(400, f"Unrecognized request argument supplied: {k}", param=k)
    inp = body.get("input")
    check(errors, isinstance(inp, (str, list)), "input must be a string or an array")
    static, user, marked, full = "", "", False, ""
    if isinstance(inp, list):
        for item in inp:
            check(errors, item.get("role") in ("user", "assistant", "system", "developer"), f"bad role {item.get('role')}")
            c = item.get("content")
            if isinstance(c, list):
                for part in c:
                    check(errors, part.get("type") == "input_text", "content part type must be input_text")
                    check(errors, isinstance(part.get("text"), str), "input_text.text must be a string")
                    full += part.get("text", "")
                    bp = part.get("prompt_cache_breakpoint")
                    if bp is not None:
                        check(errors, bp.get("mode") == "explicit", "prompt_cache_breakpoint.mode must be explicit")
                        check(errors, bp.get("ttl") in (None, "30m", "12h"), "bad breakpoint ttl")
                        if o.get("nocache"):
                            raise Err(400, "prompt_cache_breakpoint is not supported for this model", param="input")
                        marked = True
                        static = static + part["text"]
                    elif not marked and item.get("role") != "user":
                        static += part.get("text", "")
            else:
                check(errors, isinstance(c, str), "content must be a string or an array")
                full += c if isinstance(c, str) else ""
                if item.get("role") == "user":
                    user = c
                elif not marked:
                    static += c
    if "max_output_tokens" in body:
        check(errors, isinstance(body["max_output_tokens"], int) and body["max_output_tokens"] >= 16,
              "max_output_tokens must be an integer >= 16")
    effort = None
    if "reasoning" in body:
        r = body["reasoning"]
        check(errors, isinstance(r, dict), "reasoning must be an object")
        effort = r.get("effort")
        check(errors, effort in EFFORTS, f"bad reasoning.effort {effort}")
        _effort_rules(o, effort, "reasoning.effort")
    if "temperature" in body:
        check(errors, isinstance(body["temperature"], (int, float)), "temperature must be a number")
        if effort not in (None, "none") and o["base"].startswith("gpt-"):
            raise Err(400, "Unsupported parameter: 'temperature' is not supported with this model.", param="temperature")
    if "store" in body:
        check(errors, isinstance(body["store"], bool), "store must be a boolean")
    pco = body.get("prompt_cache_options")
    prewarm = False
    if pco is not None:
        check(errors, pco.get("mode") in (None, "implicit", "explicit"), "bad prompt_cache_options.mode")
        check(errors, pco.get("ttl") in (None, "30m", "12h"), "bad prompt_cache_options.ttl")
        if o.get("nocache"):
            raise Err(400, "prompt_cache_options is not supported for this model", param="prompt_cache_options")
        prewarm = bool(pco.get("prewarm"))
        if prewarm and o.get("noprewarm"):
            raise Err(400, "prompt_cache_options.prewarm is not supported for this model", param="prompt_cache_options")
    _reject(o, body, "openai")
    read, write = cache_usage(static, marked, implicit_min=1024, full=full)
    total = tokens(full) + 4
    think = int(o.get("think", 0) or 0)
    out_text = "" if prewarm else reply_text(user, o)
    out = tokens(out_text) if out_text else 0
    usage = {"input_tokens": total, "input_tokens_details": {"cached_tokens": read, "cache_write_tokens": write},
             "output_tokens": out + think, "output_tokens_details": {"reasoning_tokens": think},
             "total_tokens": total + out + think}
    output = []
    if think:
        output.append({"id": "rs_mock", "type": "reasoning", "summary": []})
    if out_text:
        output.append({"id": "msg_mock", "type": "message", "status": "completed", "role": "assistant",
                       "content": [{"type": "output_text", "text": out_text, "annotations": [], "logprobs": []}]})
    return {"id": "resp_mock", "object": "response", "created_at": int(time.time()), "status": "completed",
            "model": o["base"], "output": output, "usage": usage, "store": body.get("store", True),
            "reasoning": {"effort": effort, "summary": None}, "error": None, "incomplete_details": None}


def _effort_rules(o, effort, field):
    if o.get("effortmin") and effort is not None:
        lo = EFFORTS.index(o["effortmin"])
        if EFFORTS.index(effort) < lo:
            allowed = ", ".join(f"'{e}'" for e in EFFORTS[lo:])
            raise Err(400, f"Unsupported value: '{field}' does not support '{effort}' with this model. "
                           f"Supported values are: {allowed}.", param=field)


def _reject(o, body, fmt):
    f = o.get("reject")
    if f and f in body:
        if fmt == "anthropic":
            raise Err(400, f"{f}: Extra inputs are not permitted")
        if fmt == "gemini":
            raise Err(400, f'Invalid JSON payload received. Unknown name "{f}": Cannot find field.')
        if f == "temperature":
            raise Err(400, "Unsupported parameter: 'temperature' is not supported with this model.", param=f)
        raise Err(400, f"Unrecognized request argument supplied: {f}", param=f)


# ---------------------------------------------------------------- Chat Completions

def chat(body, headers, errors, o):
    check(errors, isinstance(body.get("model"), str), "model must be a string")
    for k in body:
        if k not in CHAT_FIELDS:
            raise Err(400, f"Unrecognized request argument supplied: {k}", param=k)
    msgs = body.get("messages")
    check(errors, isinstance(msgs, list) and len(msgs) >= 1, "messages must be a non-empty array")
    static, user, marked, full = "", "", False, ""
    for m in msgs or []:
        role = m.get("role")
        check(errors, role in ("developer", "system", "user", "assistant", "tool"), f"bad role {role}")
        if role == "developer" and o.get("nodeveloper"):
            raise Err(400, "Invalid value: 'developer'. Supported values are: 'system', 'assistant', 'user', 'tool'.",
                      param="messages[0].role")
        c = m.get("content")
        if isinstance(c, list):
            for part in c:
                check(errors, part.get("type") == "text", "content part type must be text")
                check(errors, isinstance(part.get("text"), str), "text part needs a string")
                full += part.get("text", "")
                cc, bp = part.get("cache_control"), part.get("prompt_cache_breakpoint")
                if cc is not None:
                    check(errors, cc.get("type") == "ephemeral", "cache_control.type must be ephemeral")
                if bp is not None:
                    check(errors, bp.get("mode") == "explicit", "prompt_cache_breakpoint.mode must be explicit")
                if (cc is not None or bp is not None):
                    if o.get("nocache"):
                        raise Err(400, "cache_control is not supported for this model", param="messages")
                    marked = True
                    static += part["text"]
                elif not marked and role != "user":
                    static += part["text"]
        else:
            check(errors, isinstance(c, str), "content must be a string or an array of parts")
            full += c if isinstance(c, str) else ""
            if role == "user":
                user = c
            elif role in ("system", "developer"):
                static += c
    limit_fields = [f for f in ("max_tokens", "max_completion_tokens") if f in body]
    check(errors, len(limit_fields) <= 1, "send only one of max_tokens / max_completion_tokens")
    for f in limit_fields:
        check(errors, isinstance(body[f], int) and body[f] >= 1, f"{f} must be a positive integer")
        if o.get("maxtokens") and o["maxtokens"] != f:
            raise Err(400, f"Unsupported parameter: '{f}' is not supported with this model. Use '{o['maxtokens']}' instead.",
                      param=f)
    check(errors, not ("reasoning" in body and "reasoning_effort" in body), "send reasoning or reasoning_effort, not both")
    effort = body.get("reasoning_effort")
    if "reasoning_effort" in body:
        check(errors, effort in EFFORTS, f"bad reasoning_effort {effort}")
        _effort_rules(o, effort, "reasoning_effort")
    if "reasoning" in body:
        r = body["reasoning"]
        check(errors, isinstance(r, dict), "reasoning must be an object")
        effort = r.get("effort")
        check(errors, effort in EFFORTS or "enabled" in r or "max_tokens" in r, "bad reasoning object")
    if "temperature" in body:
        check(errors, isinstance(body["temperature"], (int, float)), "temperature must be a number")
        if effort not in (None, "none") and o["base"].startswith("gpt-"):
            raise Err(400, "Unsupported parameter: 'temperature' is not supported with this model.", param="temperature")
    pco = body.get("prompt_cache_options")
    if pco is not None:
        check(errors, pco.get("mode") in (None, "implicit", "explicit"), "bad prompt_cache_options.mode")
        check(errors, pco.get("ttl") in (None, "30m"), "Chat Completions prompt_cache_options.ttl only supports 30m")
        check(errors, "prewarm" not in pco, "prewarm is a Responses API option")
        if o.get("nocache"):
            raise Err(400, "prompt_cache_options is not supported for this model", param="prompt_cache_options")
    _reject(o, body, "openai")
    read, write = cache_usage(static, marked, implicit_min=0, full=full)
    think = int(o.get("think", 0) or 0)
    text = reply_text(user, o)
    out = tokens(text)
    prompt = tokens(full) + 4
    usage = {"prompt_tokens": prompt, "completion_tokens": out + think, "total_tokens": prompt + out + think,
             "prompt_tokens_details": {"cached_tokens": read, "cache_write_tokens": write, "audio_tokens": 0},
             "completion_tokens_details": {"reasoning_tokens": think, "audio_tokens": 0}}
    return {"id": "chatcmpl-mock", "object": "chat.completion", "created": int(time.time()), "model": o["base"],
            "choices": [{"index": 0, "message": {"role": "assistant", "content": text, "refusal": None, "annotations": []},
                         "logprobs": None, "finish_reason": "stop"}], "usage": usage}


# ---------------------------------------------------------------- Anthropic Messages

def anthropic(body, headers, errors, o):
    version = headers.get("anthropic-version")
    check(errors, version in ("2026-10-21", "2023-06-01"), f"anthropic-version header missing or unknown: {version}")
    for k in body:
        if k not in ANTHROPIC_FIELDS:
            raise Err(400, f"{k}: Extra inputs are not permitted")
    if version == "2026-10-21":
        for k in ("temperature", "top_p", "top_k"):
            if k in body:
                raise Err(400, f"{k}: This parameter was removed in API version 2026-10-21. Remove it from your request.")
    check(errors, isinstance(body.get("model"), str), "model must be a string")
    mt = body.get("max_tokens")
    check(errors, isinstance(mt, int) and mt >= 0, "max_tokens must be an integer >= 0")
    msgs = body.get("messages")
    check(errors, isinstance(msgs, list) and len(msgs) >= 1, "messages must be a non-empty array")
    user = ""
    for m in msgs or []:
        check(errors, m.get("role") in ("user", "assistant"), f"bad role {m.get('role')}")
        if m.get("role") == "user":
            c = m.get("content")
            check(errors, isinstance(c, (str, list)), "content must be a string or blocks")
            if isinstance(c, str):
                check(errors, c.strip() != "", "user content must not be empty")
                user = c
    static, marked = "", False
    sysv = body.get("system")
    if sysv is not None:
        check(errors, isinstance(sysv, (str, list)), "system must be a string or text blocks")
        if isinstance(sysv, list):
            for b in sysv:
                check(errors, b.get("type") == "text" and isinstance(b.get("text"), str), "system blocks must be text blocks")
                cc = b.get("cache_control")
                if not marked:
                    static += b.get("text", "")
                if cc is not None:
                    check(errors, cc.get("type") == "ephemeral", "cache_control.type must be ephemeral")
                    check(errors, cc.get("ttl") in (None, "5m", "1h"), "bad cache_control.ttl")
                    if o.get("nocache"):
                        raise Err(400, "system.0.cache_control: prompt caching is not supported for this model")
                    marked = True
    t = (body.get("thinking") or {}).get("type")
    if "thinking" in body:
        check(errors, t in ("adaptive", "enabled", "disabled", "between_tools"), f"bad thinking.type {t}")
        base = o["base"]
        if t == "disabled" and ("sonnet-5-5" in base):
            raise Err(400, 'thinking.type "disabled" is not supported on this model. To turn thinking off on this model, '
                           'send "thinking": {"type": "between_tools"} instead.')
        if t in ("disabled", "between_tools") and ("opus-5-5" in base or "fable" in base or "mythos" in base):
            raise Err(400, f'thinking.type "{t}" is not supported on this model; thinking cannot be turned off.')
        if t == "between_tools" and "sonnet-5-5" not in base:
            raise Err(400, 'thinking.type "between_tools" is only supported on Claude Sonnet 5.5.')
    if mt == 0:
        if o.get("noprewarm"):
            raise Err(400, "max_tokens: must be greater than or equal to 1")
        check(errors, t != "enabled", "max_tokens 0 cannot be combined with thinking.type enabled")
    _reject(o, body, "anthropic")
    read, write = cache_usage(static if marked else "", marked)
    rest = (tokens(static) if not marked else 0) + tokens(user) + 4
    if mt == 0:
        return {"id": "msg_mock", "type": "message", "role": "assistant", "content": [], "model": o["base"],
                "stop_reason": "max_tokens", "stop_sequence": None,
                "usage": {"input_tokens": rest, "cache_creation_input_tokens": write, "cache_read_input_tokens": read,
                          "output_tokens": 0}}
    text = reply_text(user, o)
    return {"id": "msg_mock", "type": "message", "role": "assistant", "model": o["base"],
            "content": [{"type": "text", "text": text}], "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": rest, "cache_creation_input_tokens": write, "cache_read_input_tokens": read,
                      "cache_creation": {"ephemeral_5m_input_tokens": write, "ephemeral_1h_input_tokens": 0},
                      "output_tokens": tokens(text), "service_tier": "standard"}}


# ---------------------------------------------------------------- Gemini

def gemini(model, body, headers, errors, o):
    for k in body:
        if k not in GEMINI_FIELDS:
            raise Err(400, f'Invalid JSON payload received. Unknown name "{k}": Cannot find field.')
    contents = body.get("contents")
    check(errors, isinstance(contents, list) and len(contents) >= 1, "contents is required")
    user = ""
    for c in contents or []:
        check(errors, c.get("role") in (None, "user", "model"), "bad content role")
        for p in c.get("parts", []):
            check(errors, isinstance(p.get("text"), str), "parts need text")
            user += p.get("text", "")
    static = ""
    si = body.get("systemInstruction")
    if si is not None:
        check(errors, isinstance(si.get("parts"), list), "systemInstruction.parts must be an array")
        for p in si.get("parts", []):
            check(errors, isinstance(p.get("text"), str), "systemInstruction parts need text")
            static += p.get("text", "")
    gen = body.get("generationConfig") or {}
    for k in gen:
        if k not in GEN_FIELDS:
            raise Err(400, f'Invalid JSON payload received. Unknown name "{k}" at \'generation_config\': Cannot find field.')
    if "maxOutputTokens" in gen:
        check(errors, isinstance(gen["maxOutputTokens"], int) and gen["maxOutputTokens"] >= 1, "maxOutputTokens must be >= 1")
    tc = gen.get("thinkingConfig")
    if tc is not None:
        lvl, bud = tc.get("thinkingLevel"), tc.get("thinkingBudget")
        if lvl is not None and bud is not None:
            raise Err(400, "thinkingBudget and thinkingLevel cannot be set together.")
        if lvl is not None:
            check(errors, str(lvl).upper() in ("MINIMAL", "LOW", "MEDIUM", "HIGH", "XHIGH"), f"bad thinkingLevel {lvl}")
            if model.startswith("gemini-2"):
                raise Err(400, "Thinking level is not supported for this model. Use thinkingBudget instead.")
            if str(lvl).upper() == "MINIMAL" and (model.startswith("gemini-4") or model.startswith("gemini-3.8") or o.get("nominimal")):
                raise Err(400, "Thinking level MINIMAL is not supported for this model.")
        if bud is not None:
            check(errors, isinstance(bud, int), "thinkingBudget must be an integer")
            if not model.startswith("gemini-2"):
                raise Err(400, "thinkingBudget is deprecated for this model; use thinkingLevel.")
    if "temperature" in gen and not model.startswith("gemini-2"):
        errors.append("temperature is ignored (and will be rejected) on Gemini 3.6+ / 4: do not send it")
    _reject(o, body, "gemini")
    read, _ = cache_usage(static, False, implicit_min=4096, full=static + user)
    think = int(o.get("think", 0) or 0)
    text = reply_text(user, o)
    prompt = tokens(static) + tokens(user)
    usage = {"promptTokenCount": prompt, "candidatesTokenCount": tokens(text), "totalTokenCount": prompt + tokens(text) + think}
    if read:
        usage["cachedContentTokenCount"] = read
    if think:
        usage["thoughtsTokenCount"] = think
    return {"candidates": [{"content": {"role": "model", "parts": [{"text": text}]}, "finishReason": "STOP", "index": 0}],
            "usageMetadata": usage, "modelVersion": model, "responseId": "mock"}


# ---------------------------------------------------------------- server

class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):
        pass

    def _send(self, code, obj, extra=None):
        data = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(data)

    def _headers(self):
        return {k.lower(): v for k, v in self.headers.items()}

    def _auth(self, fmt, o, headers):
        if o.get("local"):
            return
        q = self.path.partition("?")[2]
        if fmt == "gemini":
            ok = bool(headers.get("x-goog-api-key")) or "key=" in q
        elif fmt == "anthropic":
            ok = bool(headers.get("x-api-key")) or headers.get("authorization", "").startswith("Bearer ")
        else:
            ok = headers.get("authorization", "").startswith("Bearer ") and len(headers["authorization"]) > 7
        if not ok:
            raise Err(401, {"gemini": "Method doesn't allow unregistered callers. Please use API Key.",
                            "anthropic": "x-api-key header is required"}.get(fmt, "You didn't provide an API key."))

    def do_GET(self):
        path = self.path.partition("?")[0]
        if path == "/__requests":
            with LOCK:
                return self._send(200, REQUESTS)
        headers = self._headers()
        if path in ("/v1/models", "/v1beta/models"):
            if path == "/v1beta/models":
                return self._send(200, {"models": [{"name": "models/gemini-3.5-flash-lite", "supportedGenerationMethods": ["generateContent", "countTokens"]},
                                                   {"name": "models/gemini-embedding-2", "supportedGenerationMethods": ["embedContent"]}]})
            return self._send(200, {"object": "list", "data": [{"id": "mock-a", "object": "model"}, {"id": "mock-b", "object": "model"}],
                                    "has_more": False})
        m = re.match(r"^/(v1|v1beta)/models/(.+)$", path)
        if m:
            with LOCK:
                REQUESTS.append({"method": "GET", "path": path, "headers": _redact(headers), "body": None, "errors": []})
            model = m.group(2).replace("models/", "")
            if "status=401" in model:
                return self._send(401, error_body("openai", Err(401, "Incorrect API key provided")))
            return self._send(200, {"id": model, "name": "models/" + model, "object": "model"})
        self._send(404, {"error": {"message": "not found", "type": "invalid_request_error"}})

    def do_POST(self):
        path = self.path.partition("?")[0]
        length = int(self.headers.get("Content-Length", 0))
        raw = self.rfile.read(length) if length else b""
        if path == "/__reset":
            with LOCK:
                REQUESTS.clear(); CACHE.clear(); ONCE.clear()
            return self._send(200, {"ok": True})
        headers = self._headers()
        gm = re.match(r"^/v1beta/models/([^/:]+):generateContent$", path)
        fmt = {"/v1/responses": "responses", "/v1/chat/completions": "chat", "/v1/messages": "anthropic"}.get(path)
        if gm:
            fmt = "gemini"
        if fmt is None:
            return self._send(404, {"error": {"message": f"no route {path}", "type": "invalid_request_error"}})
        errors = []
        rec = {"method": "POST", "path": path, "headers": _redact(headers), "body": None, "errors": errors}
        with LOCK:
            REQUESTS.append(rec)
        err_fmt = {"responses": "openai", "chat": "openai"}.get(fmt, fmt)
        try:
            if "application/json" not in headers.get("content-type", ""):
                errors.append("content-type must be application/json")
            try:
                body = json.loads(raw)
            except Exception:
                raise Err(400, "We could not parse the JSON body of your request.")
            rec["body"] = body
            model = gm.group(1) if gm else str(body.get("model", ""))
            o = opts(model)
            self._auth(err_fmt, o, headers)
            if o.get("slow"):
                time.sleep(float(o["slow"]))
            status_switch(o, err_fmt)
            if fmt == "responses":
                out = responses(body, headers, errors, o)
            elif fmt == "chat":
                out = chat(body, headers, errors, o)
            elif fmt == "anthropic":
                out = anthropic(body, headers, errors, o)
            else:
                out = gemini(o["base"], body, headers, errors, o)
            if errors:
                return self._send(418, {"error": {"message": "MOCK SCHEMA: " + "; ".join(errors), "type": "mock_schema"}})
            return self._send(200, out)
        except Err as e:
            rec["status"] = e.status
            extra = {"retry-after": "1"} if e.status == 429 else None
            return self._send(e.status, error_body(err_fmt, e), extra)


def _redact(h):
    out = dict(h)
    for k in ("authorization", "x-api-key", "x-goog-api-key"):
        if k in out:
            out[k] = out[k][:7] + "…" if k == "authorization" else "…"
    return out


def main():
    port = 0
    if "--port" in sys.argv:
        port = int(sys.argv[sys.argv.index("--port") + 1])
    srv = ThreadingHTTPServer(("127.0.0.1", port), Handler)
    print(f"PORT {srv.server_address[1]}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()

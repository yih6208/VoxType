#!/bin/bash
# Swift == Python checks for the LLM step and the uncertain-span candidates:
# 1. the cleanup prompt (LLMPrompt.system / systemParts vs build_system_prompt / build_system_prompt_parts), byte for
#    byte, 144 combinations: language (zh, en, ja, auto) x script (tw, cn, none) x task (clean, clean_translate,
#    translate) x {minimal, full} x "Write numbers as digits" on / off;
# 2. the <check> guard (LLMGuard.apply vs server.guard_result): text, distance and listed fixes on the sample replies in
#    Experiments/fixtures/guard_cases.json (synthetic; replace with your own logged replies) under several settings + edge cases (incl. numbers: the numeral -> digit
#    tokens of both texts too);
# 3. term_candidates (PostProcess.termCandidates vs server.term_candidates) on every uncertain span the eval caches
#    have (when present) + edge cases.
set -euo pipefail
cd "$(dirname "$0")/.."
P=engine/eval/parity
PY=${PY:-engine/.venv/bin/python}; [ -x "$PY" ] || PY=python3
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
swiftc -O Sources/VoxType/LLM/Prompt.swift Sources/VoxType/Vocabulary.swift Sources/VoxType/Settings.swift \
    "$P/Stub.swift" "$P/main.swift" -o "$TMP/pt"
swiftc -O Sources/VoxType/LLM/Prompt.swift Sources/VoxType/Vocabulary.swift Sources/VoxType/Settings.swift \
    "$P/guard/Stub.swift" "$P/guard/main.swift" -o "$TMP/gt"
swiftc -O Sources/VoxASR/PostProcess.swift "$P/cand/Stub.swift" "$P/cand/main.swift" -o "$TMP/ct"
"$PY" "$P/parity.py" cases "$TMP/cases.json"
"$TMP/pt" "$TMP/cases.json" > "$TMP/swift.json"
"$PY" "$P/parity.py" check "$TMP/cases.json" "$TMP/swift.json"
"$PY" "$P/guard_parity.py" cases "$TMP/guard.json"
"$TMP/gt" "$TMP/guard.json" > "$TMP/guard_swift.json"
"$PY" "$P/guard_parity.py" check "$TMP/guard.json" "$TMP/guard_swift.json"
"$PY" "$P/cand_parity.py" cases "$TMP/cand.json"
"$TMP/ct" "$TMP/cand.json" > "$TMP/cand_swift.json"
"$PY" "$P/cand_parity.py" check "$TMP/cand.json" "$TMP/cand_swift.json"

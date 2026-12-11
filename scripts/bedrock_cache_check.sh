#!/bin/bash
# Real Bedrock calls through the app's BedrockLLM (Sources/VoxLLM/Bedrock.swift): the 1st call should write the prompt cache, the 2nd read it;
# a model without prompt caching should be learned as a quirk (no_cache_point) and retried without the cache point.
# Quirks go to a temp dir, not to ~/Library/Application Support/VoxType.
# Usage: scripts/bedrock_cache_check.sh [profile] [region] [models...]
set -euo pipefail
cd "$(dirname "$0")/.."
PROFILE=${1:-default}; REGION=${2:-us-west-2}; shift $(( $# > 2 ? 2 : $# ))
MODELS=("$@"); [ ${#MODELS[@]} -gt 0 ] || MODELS=(us.anthropic.claude-haiku-5-5 us.meta.llama3-3-70b-instruct-v1:0)
TMP=$(mktemp -d); trap 'rm -rf "$TMP"' EXIT
C=engine/eval/cachecheck
swiftc -O Sources/VoxLLM/*.swift "$C/main.swift" -o "$TMP/cc"
VOXTYPE_LLM_DATA_DIR="$TMP" "$TMP/cc" "$PROFILE" "$REGION" "${MODELS[@]}"
echo "quirks file: $(cat "$TMP/llm_quirks.json" 2>/dev/null || echo '(none)')"

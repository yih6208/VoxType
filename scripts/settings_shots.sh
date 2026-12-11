#!/bin/bash
# PNGs of every Settings tab of the dev build, drawn by the app itself (debug hook settingstest, no screen recording
# permission needed). Needs "VoxType Dev.app" running with debug hooks on (see README). Usage:
#   scripts/settings_shots.sh OUTDIR [height] [providers]
#     height: window content height, default 1500 = whole forms
#     providers: also one Models tab per LLM provider (settings_models_<provider>.png); the dev build's provider
#                is switched with the settingstest hook and set back to Bedrock at the end
#     test:      like providers, but presses Test first for each (needs keys / a reachable endpoint)
set -euo pipefail
OUT=${1:?outdir}; H=${2:-1500}; mkdir -p "$OUT"
N=${VOXTYPE_BUNDLE_ID:-io.github.yih6208.voxtype}.dev.settingstest
post() { swift -e "import Foundation; DistributedNotificationCenter.default().postNotificationName(.init(\"$N\"), object: nil, userInfo: $1, deliverImmediately: true)"; }
for tab in general models vocabulary hotkeys history; do
  post "[\"tab\": \"$tab\"]"; sleep 1.5
  post "[\"action\": \"snapshot\", \"path\": \"$OUT/settings_$tab.png\", \"height\": \"$H\"]"; sleep 2
done
if [ "${3:-}" = providers ] || [ "${3:-}" = test ]; then
  post '["tab": "models"]'; sleep 1.5
  for p in openai anthropic gemini openrouter ollama lmstudio custom bedrock; do
    if [ $p = custom ]; then
      post '["action": "provider", "value": "custom", "baseURL": "https://llm-gateway.example.com/v1", "format": "anthropic", "auth": "bearer", "model": "claude-haiku-5-5"]'
    else
      post "[\"action\": \"provider\", \"value\": \"$p\"]"
    fi
    sleep 1.5
    if [ "${3:-}" = test ]; then post '["action": "runtest"]'; sleep ${TEST_WAIT:-6}; fi
    post "[\"action\": \"snapshot\", \"path\": \"$OUT/settings_models_$p.png\", \"height\": \"$H\"]"; sleep 2
  done
fi
ls -la "$OUT"

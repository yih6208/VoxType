#!/bin/bash
# Flash the VoxType HUD and print its log line.
#   scripts/hud_test.sh [delay] [rec]
#   delay: seconds to wait first (switch to the app you want to test)
#   rec:     start a real 2.5 s recording instead (cancelled, nothing is pasted)
#   suggest: show a sample "add to vocabulary?" popup (answers are ignored)
#   llm [model]: run one LLM request on a sample sentence (optionally with another Bedrock model)
#   pipeline FILE [model]: transcribe a file + LLM, as a dictation but without pasting
#   --dev (first argument): talk to "VoxType Dev.app" (scripts/build_app.sh --dev) instead of the installed app
# Requires: defaults write <bundle id> VoxTypeDebugHooks -bool true  (restart VoxType)
# Bundle id: $VOXTYPE_BUNDLE_ID (default io.github.yih6208.voxtype), the same value scripts/build_app.sh used.
BASE_ID=${VOXTYPE_BUNDLE_ID:-io.github.yih6208.voxtype}
ID=$BASE_ID; LOG=~/Library/Logs/VoxType/app.log
if [ "${1:-}" = --dev ]; then shift; ID=$BASE_ID.dev; LOG=~/Library/Logs/"VoxType Dev"/app.log; fi
if [ "$(defaults read $ID VoxTypeDebugHooks 2>/dev/null)" != 1 ]; then
  echo "Debug hooks are off. Enable them, then restart the app:"
  echo "  defaults write $ID VoxTypeDebugHooks -bool true"
  exit 1
fi
sleep "${1:-0}"
name=$ID.hudtest; [ "${2:-}" = rec ] && name=$ID.hudtestrec
[ "${2:-}" = suggest ] && name=$ID.suggesttest
[ "${2:-}" = llm ] && name=$ID.llmtest
[ "${2:-}" = pipeline ] && name=$ID.pipelinetest
# optional 3rd argument (llm mode): Bedrock model id to test
info=nil; [ -n "${3:-}" ] && info="[\"model\": \"$3\"]"
# pipeline mode: 3rd arg = audio file, 4th = optional Bedrock model
[ "${2:-}" = pipeline ] && info="[\"path\": \"${3:?audio file}\", \"model\": \"${4:-}\"]"
swift -e "import Foundation; DistributedNotificationCenter.default().postNotificationName(.init(\"$name\"), object: nil, userInfo: $info, deliverImmediately: true)"
if [ "${2:-}" = llm ]; then sleep 4; grep -E "llm" "$LOG" | tail -2; exit; fi
if [ "${2:-}" = pipeline ]; then sleep 15; grep -E "pipeline test|llm" "$LOG" | tail -3; exit; fi
sleep 0.6; grep "hud show" "$LOG" | tail -1

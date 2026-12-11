#!/bin/bash
# Convert MediaTek-Research/Breeze-ASR-25 (HF transformers safetensors) -> whisper.cpp ggml f16, then quantize q8_0 / q5_0.
# Inputs: ${MODELS:-$HOME/models}/Breeze-ASR-25-hf (hf download), Experiments/vendor/{whisper.cpp,openai-whisper}. Output: ${MODELS:-$HOME/models}/ggml/
set -euo pipefail
cd "$(dirname "$0")/.."
PY=../.venv-tools/bin/python
OUT=${MODELS:-$HOME/models}/ggml; mkdir -p $OUT
WC=vendor/whisper.cpp
# build (Metal, static libs + tools)
if [ ! -x $WC/build/bin/whisper-quantize ]; then
  PATH=$(dirname $(realpath $PY)):$PATH ../.venv-tools/bin/cmake -S $WC -B $WC/build -DCMAKE_BUILD_TYPE=Release -DGGML_METAL=ON -DGGML_METAL_EMBED_LIBRARY=ON -DBUILD_SHARED_LIBS=OFF -DWHISPER_BUILD_TESTS=OFF
  ../.venv-tools/bin/cmake --build $WC/build -j 12 --config Release
fi
if [ ! -f $OUT/ggml-breeze-asr-25-f16.bin ]; then
  $PY $WC/models/convert-h5-to-ggml.py ${MODELS:-$HOME/models}/Breeze-ASR-25-hf vendor/openai-whisper $OUT
  mv $OUT/ggml-model.bin $OUT/ggml-breeze-asr-25-f16.bin
fi
for q in q8_0 q5_0; do
  [ -f $OUT/ggml-breeze-asr-25-$q.bin ] || $WC/build/bin/whisper-quantize $OUT/ggml-breeze-asr-25-f16.bin $OUT/ggml-breeze-asr-25-$q.bin $q
done
ls -la $OUT

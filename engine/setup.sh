#!/bin/bash
# Python env (3.12 + MLX) for the evaluation / parity tools (engine/eval, Experiments/eval, scripts/prompt_parity.sh).
# The app itself does not use Python since v0.3.0; server.py is kept only as the reference implementation.
set -euo pipefail
cd "$(dirname "$0")"
command -v uv >/dev/null || { echo "install uv first: brew install uv"; exit 1; }
uv venv -p 3.12 .venv
uv pip install -p .venv/bin/python mlx-whisper mlx-lm opencc numpy soundfile
.venv/bin/python -c "import mlx_whisper, mlx_lm, opencc; print('eval env OK')"
# Only for the evaluation scripts in eval/ (they call Bedrock directly):
#   uv pip install -p .venv/bin/python boto3

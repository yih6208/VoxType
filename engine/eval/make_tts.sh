#!/bin/bash
# Regenerate eval/tts/NN.wav from tts_sentences.txt with the macOS Taiwanese Mandarin voice (16 kHz mono).
cd "$(dirname "$0")" && mkdir -p tts
i=0
while IFS= read -r line; do
  [ -z "$line" ] && continue
  i=$((i+1)); f=$(printf "tts/%02d" $i)
  say -v Meijia -o "$f.aiff" "$line" && afconvert -f WAVE -d LEF32@16000 -c 1 "$f.aiff" "$f.wav" && rm "$f.aiff"
done < tts_sentences.txt
echo "wrote $i files to eval/tts/"

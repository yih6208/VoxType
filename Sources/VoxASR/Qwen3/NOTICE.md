# Third-party notices (Qwen3-ASR backend)

`Qwen3ASRModel.swift` adapts the module structure, weight names and layer code of
mlx-audio-swift's `Sources/MLXAudioSTT/Models/Qwen3ASR` (https://github.com/Blaizzy/mlx-audio-swift):

```
MIT License

Copyright (c) 2025 Prince Canuma

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

The encoder chunking / windowing, log-mel front end, chunk splitting, stop rules, repetition fixes and prompt layout
follow mlx-qwen3-asr (https://github.com/moona3k/mlx-qwen3-asr, Apache-2.0). The tokenizer is an independent
implementation of the Qwen2 byte-level BPE (same algorithm as transformers' Qwen2Tokenizer, Apache-2.0).
Model weights: Qwen3-ASR (Qwen, Apache-2.0), MLX conversion mlx-community/Qwen3-ASR-1.7B-8bit (Apache-2.0).

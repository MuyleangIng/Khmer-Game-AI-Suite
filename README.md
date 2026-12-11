# Khmer-Game-AI-Suite

![Figure 1. Khmer-Game-AI-Suite: Four <1ms ONNX models for offline Khmer indie games](assets/khmer-game-ai-suite.png)

- **Live 5-Model Interactive Space (Hugging Face):** https://huggingface.co/spaces/muyleanging/Khmer-Game-AI-Suite
- **NPC Brain (`Citta-NPC-Khmer`):** https://github.com/MuyleangIng/Citta-NPC-Khmer

4 ultra-lightweight, on-device **ONNX** models (**1.18 MB total**, **< 0.05 ms each** on CPU) built for indie Khmer games — plugging directly alongside [`muyleanging/Citta-NPC-Khmer`](https://huggingface.co/muyleanging/Citta-NPC-Khmer), [`muyleanging/Sota-ASR-Khmer-26M-ONNX`](https://huggingface.co/muyleanging/Sota-ASR-Khmer-26M-ONNX), and [`muyleanging/Katha-Lite-TTS-Khmer`](https://huggingface.co/muyleanging/Katha-Lite-TTS-Khmer).

## Models & Verified ONNX Runtime Benchmarks

| Model | Khmer | Purpose | Size | CPU Latency | Held-Out Score | Hugging Face |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| **`Agna-Command-Khmer`** | អាជ្ញា | 16 real-time combat & gameplay commands | **217 KB** | **0.03 ms** | **100.0%** Acc | [`muyleanging/Agna-Command-Khmer`](https://huggingface.co/muyleanging/Agna-Command-Khmer) |
| **`Mukha-LipSync-Khmer`** | មុខ | 15 Khmer visemes + 5 ARKit mouth blendshapes | **221 KB** | **0.03 ms** | **100.0%** Acc (0.028 MAE) | [`muyleanging/Mukha-LipSync-Khmer`](https://huggingface.co/muyleanging/Mukha-LipSync-Khmer) |
| **`Smriti-Memory-Khmer`** | ស្មារតី | 128-d Khmer NPC memory & lore embeddings | **569 KB** | **0.05 ms** | **100.0%** R@1 (MRR 1.000) | [`muyleanging/Smriti-Memory-Khmer`](https://huggingface.co/muyleanging/Smriti-Memory-Khmer) |
| **`Yantra-Rune-Khmer`** | យ័ន្ត | 12 Khmer magic-calligraphy runes + quality score | **179 KB** | **0.02 ms** | **100.0%** Acc | [`muyleanging/Yantra-Rune-Khmer`](https://huggingface.co/muyleanging/Yantra-Rune-Khmer) |

## Quickstart

```bash
uv sync --python 3.12

# Train & export all 4 ONNX models
uv run python -m khmer_game_suite.agna_command
uv run python -m khmer_game_suite.mukha_lipsync
uv run python -m khmer_game_suite.smriti_memory
uv run python -m khmer_game_suite.yantra_rune

# Launch the 4-in-1 Interactive ONNX Showcase (http://127.0.0.1:8766)
uv run python -m khmer_game_suite.demo
```

## License

Copyright 2026 **Ing Muyleang**. Licensed under **Apache License 2.0** ([`LICENSE`](./LICENSE)).

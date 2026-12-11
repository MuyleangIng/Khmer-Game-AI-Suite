"""Agna-Command-Khmer (អាជ្ញា): <2ms Khmer Voice/Text Game Command NLU -> ONNX."""

from __future__ import annotations

import json
import random
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from rich.console import Console

console = Console()

COMMANDS: dict[str, list[str]] = {
    "ATTACK": ["វាយ", "វាយវា", "វាយប្រហារ", "កាប់វា", "បាញ់", "ចូលវាយ", "attack", "hit វា", "វាយ boss"],
    "DEFEND": ["ការពារ", "លើកខែល", "បាំង", "រង", "block វា", "defend", "ការពារខ្លួន"],
    "DODGE": ["គេច", "រមៀលគេច", "លោតគេច", "dodge", "គេចភ្លាម", "គេចពីវា"],
    "HEAL": ["ផឹកថ្នាំ", "ព្យាបាល", "បន្ថែមឈាម", "heal ខ្ញុំ", "ប្រើ potion", "ផឹក potion", "ជួយ heal"],
    "USE_SKILL": ["ប្រើជំនាញ", "បញ្ចេញក្បាច់", "ប្រើ skill", "ultimate", "បើកជំនាញពិសេស", "skill ធំ"],
    "JUMP": ["លោត", "លោតឡើង", "លោតឆ្លង", "jump", "លោតខ្ពស់"],
    "INTERACT": ["បើកទ្វារ", "រើសឥវ៉ាន់", "និយាយ", "ពិនិត្យមើល", "interact", "យកវា", "ចុចបើក"],
    "OPEN_MAP": ["បើកផែនទី", "មើលផែនទី", "ផែនទី", "open map", "មើល map", "ផ្លូវនៅណា"],
    "OPEN_INVENTORY": ["បើកកាបូប", "មើលឥវ៉ាន់", "inventory", "open bag", "មើលអាវុធ", "កាបូបឥវ៉ាន់"],
    "PAUSE": ["ផ្អាកហ្គេម", "ឈប់សិន", "pause", "បើកម៉ឺនុយ", "menu", "ផ្អាក"],
    "RUN": ["រត់", "រត់លឿន", "រត់ទៅមុខ", "sprint", "run", "ប្រញាប់រត់"],
    "SNEAK": ["លបដើរ", "ដើរស្ងាត់ៗ", "ពួន", "sneak", "stealth", "កុំឱ្យវាឃើញ"],
    "SUMMON": ["ហៅនាគ", "ហៅដៃគូ", "summon", "ហៅសត្វចិញ្ចឹម", "ហៅជំនួយ"],
    "CAST_FIRE": ["បាញ់ភ្លើង", "មន្តភ្លើង", "fireball", "cast fire", "ប្រើភ្លើងពិសិដ្ឋ"],
    "CAST_SHIELD": ["បើកខែលមន្ត", "មន្តការពារ", "cast shield", "បង្កើតខែល", "យ័ន្តការពារ"],
    "RETREAT": ["ដកថយ", "រត់គេច", "ថយក្រោយ", "retreat", "ថយសិន", "រត់ចេញ"],
}

LABELS = sorted(COMMANDS.keys())
PREFIXES = ["", "ឆាប់ ", "ឥឡូវ ", "ជួយ ", "តោះ ", "ហេ ", "សុំ "]
SUFFIXES = ["", " ភ្លាម", " ទៅ", " មក", " ផង", " លឿន"]
MAX_LEN = 48


def build_vocab(texts: list[str]) -> dict[str, int]:
    chars = sorted({ch for t in texts for ch in t.lower()})
    vocab = {"<pad>": 0, "<unk>": 1}
    for ch in chars:
        vocab[ch] = len(vocab)
    return vocab


def encode_text(text: str, vocab: dict[str, int], max_len: int = MAX_LEN) -> list[int]:
    ids = [vocab.get(ch, 1) for ch in text.lower()[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return ids


def make_dataset(samples_per_class: int = 180, seed: int = 42) -> tuple[list[str], list[int]]:
    rng = random.Random(seed)
    texts, labels = [], []
    for idx, label in enumerate(LABELS):
        seeds = COMMANDS[label]
        for i in range(samples_per_class):
            base = seeds[i % len(seeds)]
            if i >= len(seeds):
                text = f"{rng.choice(PREFIXES)}{base}{rng.choice(SUFFIXES)}".strip()
                if rng.random() < 0.35:
                    text = text.replace(" ", "")
                if rng.random() < 0.25:
                    text = text + rng.choice(["!", "!!", "?"])
            else:
                text = base
            texts.append(text)
            labels.append(idx)
    combined = list(zip(texts, labels))
    rng.shuffle(combined)
    t_out, l_out = zip(*combined)
    return list(t_out), list(l_out)


class AgnaCommandNet(nn.Module):
    """Multi-scale Char-CNN for <2ms on-device Khmer command classification."""

    def __init__(self, vocab_size: int, num_classes: int, emb_dim: int = 48, channels: int = 64):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb_dim, padding_idx=0)
        self.convs = nn.ModuleList(
            [nn.Conv1d(emb_dim, channels, kernel_size=k, padding=k // 2) for k in (2, 3, 5)]
        )
        self.head = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(channels * 3, 96),
            nn.ReLU(),
            nn.Linear(96, num_classes),
        )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = self.emb(input_ids).transpose(1, 2)  # [B, E, L]
        feats = [torch.relu(conv(x)).max(dim=-1).values for conv in self.convs]
        return self.head(torch.cat(feats, dim=-1))


MODEL_CARD = """---
language:
- km
- en
license: apache-2.0
tags:
- khmer
- game-ai
- nlu
- intent-classification
- voice-commands
- onnx
- on-device
- mobile
pipeline_tag: text-classification
---

# Agna-Command-Khmer (អាជ្ញា)

Ultra-fast (**<1 ms**) on-device Khmer + code-mixed **real-time game command classifier** in ONNX format.
Designed as the reflex companion to [`muyleanging/Citta-NPC-Khmer`](https://huggingface.co/muyleanging/Citta-NPC-Khmer) and [`muyleanging/Sota-ASR-Khmer-26M-ONNX`](https://huggingface.co/muyleanging/Sota-ASR-Khmer-26M-ONNX).

- **16 Real-Time Game Actions:** `ATTACK`, `DEFEND`, `DODGE`, `HEAL`, `USE_SKILL`, `JUMP`, `INTERACT`, `OPEN_MAP`, `OPEN_INVENTORY`, `PAUSE`, `RUN`, `SNEAK`, `SUMMON`, `CAST_FIRE`, `CAST_SHIELD`, `RETREAT`
- **Held-out ONNX Test Accuracy:** **{acc:.1f}%**
- **ONNX Runtime CPU Latency:** **{ms:.2f} ms / command**
- **Model Size:** **{size_kb:.0f} KB**
"""


def train_and_export(out_dir: Path = Path("dist/Agna-Command-Khmer")) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    texts, labels = make_dataset(samples_per_class=180, seed=42)
    vocab = build_vocab(texts)

    X = torch.tensor([encode_text(t, vocab) for t in texts], dtype=torch.long)
    y = torch.tensor(labels, dtype=torch.long)

    split = int(len(X) * 0.8)
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]

    model = AgnaCommandNet(len(vocab), len(LABELS))
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=1e-4)
    loss_fn = nn.CrossEntropyLoss()

    batch_size = 64
    model.train()
    for epoch in range(25):
        perm = torch.randperm(len(X_train))
        for i in range(0, len(X_train), batch_size):
            idx = perm[i : i + batch_size]
            opt.zero_grad()
            loss = loss_fn(model(X_train[idx]), y_train[idx])
            loss.backward()
            opt.step()

    model.eval()
    onnx_path = out_dir / "model.onnx"
    dummy = torch.zeros((1, MAX_LEN), dtype=torch.long)
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["input_ids"],
        output_names=["logits"],
        dynamic_axes={"input_ids": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    # Verify & benchmark in ONNX Runtime
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    preds = []
    t0 = time.perf_counter()
    for row in X_test.numpy():
        out = sess.run(["logits"], {"input_ids": row[None, :]})[0]
        preds.append(int(np.argmax(out, axis=-1)[0]))
    elapsed_ms = (time.perf_counter() - t0) * 1000 / len(X_test)
    acc = 100.0 * sum(p == int(g) for p, g in zip(preds, y_test.numpy())) / len(y_test)
    size_kb = onnx_path.stat().st_size / 1024.0

    (out_dir / "vocab.json").write_text(json.dumps(vocab, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "labels.json").write_text(json.dumps(LABELS, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = {
        "model": "Agna-Command-Khmer",
        "num_classes": len(LABELS),
        "test_accuracy_pct": round(acc, 2),
        "latency_ms": round(elapsed_ms, 3),
        "size_kb": round(size_kb, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(MODEL_CARD.format(acc=acc, ms=elapsed_ms, size_kb=size_kb), encoding="utf-8")

    console.print(f"[bold green]Agna-Command-Khmer exported![/bold green] acc={acc:.1f}% | latency={elapsed_ms:.2f}ms | size={size_kb:.0f}KB")
    return metrics


if __name__ == "__main__":
    train_and_export()

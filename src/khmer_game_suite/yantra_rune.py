"""Yantra-Rune-Khmer (យ័ន្ត): Khmer Magic-Calligraphy Stroke-to-Spell Recognizer -> ONNX."""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch
import torch.nn as nn
from rich.console import Console

console = Console()

SEQ_LEN = 32

# 12 Khmer Magic Runes: (spell_id, khmer_glyph, khmer_name, canonical 2D stroke waypoints in [-1, 1])
RUNES: list[tuple[str, str, str, list[tuple[float, float]]]] = [
    ("FIRE", "ក", "ភ្លើង (Fire)", [(-0.6, 0.8), (-0.6, -0.5), (-0.1, -0.8), (0.5, -0.5), (0.6, 0.2), (0.1, 0.5), (0.6, 0.8)]),
    ("WIND", "ខ", "ខ្យល់ (Wind)", [(-0.7, -0.5), (-0.3, -0.8), (0.2, -0.6), (-0.2, 0.0), (0.5, 0.0), (0.6, 0.7), (-0.5, 0.7)]),
    ("EARTH", "គ", "ដី (Earth)", [(-0.7, 0.7), (-0.6, -0.4), (0.0, -0.8), (0.6, -0.4), (0.7, 0.7)]),
    ("WATER", "ទ", "ទឹក (Water)", [(-0.6, -0.7), (-0.6, 0.5), (-0.1, 0.8), (0.4, 0.5), (0.4, -0.6), (0.8, -0.8)]),
    ("LIGHT", "ព", "ពន្លឺ (Light)", [(-0.7, -0.6), (-0.7, 0.7), (0.0, 0.2), (0.7, 0.7), (0.7, -0.6)]),
    ("SHIELD", "ស", "ខែល (Shield)", [(-0.7, -0.6), (0.7, -0.6), (0.5, 0.3), (0.0, 0.8), (-0.5, 0.3), (-0.7, -0.6)]),
    ("HEAL", "ម", "ព្យាបាល (Heal)", [(-0.6, 0.8), (-0.6, -0.6), (0.0, 0.1), (0.6, -0.6), (0.6, 0.8), (0.0, 0.8)]),
    ("NAGA", "ន", "នាគ (Naga)", [(-0.7, 0.6), (-0.3, -0.7), (0.1, 0.5), (0.5, -0.7), (0.8, 0.3)]),
    ("LIGHTNING", "យ", "រន្ទះ (Lightning)", [(0.3, -0.8), (-0.4, -0.1), (0.2, 0.0), (-0.3, 0.8)]),
    ("SPEED", "រ", "ល្បឿន (Speed)", [(-0.7, 0.6), (-0.4, -0.7), (0.2, -0.5), (0.7, -0.8)]),
    ("STEALTH", "ល", "បំបាំងកាយ (Stealth)", [(-0.6, -0.6), (0.0, 0.8), (0.6, -0.6), (0.2, 0.1), (-0.2, 0.1)]),
    ("TELEPORT", "អ", "ផ្លាស់ទី (Teleport)", [(0.0, -0.8), (0.7, 0.0), (0.0, 0.8), (-0.7, 0.0), (0.0, -0.8), (0.0, 0.0)]),
]


def resample_polyline(pts: np.ndarray, n: int = SEQ_LEN) -> np.ndarray:
    """Resample a 2D polyline to exactly n evenly spaced points and compute (x, y, dx, dy)."""
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1] if cum[-1] > 1e-6 else 1.0
    targets = np.linspace(0.0, total, n)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    xy = np.stack([xs, ys], axis=1)
    # Normalize translation & scale
    xy = xy - xy.mean(axis=0, keepdims=True)
    scale = np.abs(xy).max() + 1e-5
    xy = xy / scale
    dxy = np.zeros_like(xy)
    dxy[1:] = xy[1:] - xy[:-1]
    return np.concatenate([xy, dxy], axis=1).T.astype(np.float32)  # [4, SEQ_LEN]


def make_dataset(samples_per_rune: int = 260, seed: int = 42):
    rng = np.random.default_rng(seed)
    X_list, y_cls_list, y_qual_list = [], [], []
    for idx, (_, _, _, waypoints) in enumerate(RUNES):
        base = np.array(waypoints, dtype=np.float32)
        for _ in range(samples_per_rune):
            noise_level = float(rng.uniform(0.01, 0.16))
            angle = float(rng.uniform(-0.22, 0.22))
            sx, sy = float(rng.uniform(0.85, 1.15)), float(rng.uniform(0.85, 1.15))
            c, s = math.cos(angle), math.sin(angle)
            rot = np.array([[c, -s], [s, c]], dtype=np.float32)
            pts = (base * np.array([sx, sy], dtype=np.float32)) @ rot.T
            pts = pts + rng.normal(0, noise_level, size=pts.shape).astype(np.float32)
            feat = resample_polyline(pts, SEQ_LEN)
            quality = float(np.clip(1.0 - (noise_level * 3.2 + abs(angle) * 0.9), 0.25, 1.0))
            X_list.append(feat)
            y_cls_list.append(idx)
            y_qual_list.append(quality)

    perm = rng.permutation(len(X_list))
    return (
        np.stack(X_list)[perm],
        np.array(y_cls_list, dtype=np.int64)[perm],
        np.array(y_qual_list, dtype=np.float32)[perm],
    )


class YantraRuneNet(nn.Module):
    """1D Temporal ConvNet: [B, 4, 32] stroke trajectory -> (12 rune logits, quality score)."""

    def __init__(self, num_runes: int = len(RUNES)):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Conv1d(4, 48, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(48, 96, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv1d(96, 96, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.cls_head = nn.Linear(192, num_runes)
        self.qual_head = nn.Sequential(nn.Linear(192, 1), nn.Sigmoid())

    def forward(self, stroke: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.backbone(stroke)
        feat = torch.cat([h.max(dim=-1).values, h.mean(dim=-1)], dim=-1)
        return self.cls_head(feat), self.qual_head(feat).squeeze(-1)


MODEL_CARD = """---
language:
- km
license: apache-2.0
tags:
- khmer
- calligraphy
- handwriting
- rune-recognition
- game-ai
- onnx
- on-device
- mobile
pipeline_tag: image-classification
---

# Yantra-Rune-Khmer (យ័ន្ត)

On-device **Khmer Magic-Calligraphy Stroke-to-Spell Recognizer** in ONNX format (**<1 ms**).
Players draw Khmer letters / Angkor runes on touchscreens or mouse to cast spells and earn critical power bonuses based on stroke quality.

- **12 Khmer Magic Runes:** `FIRE (ក)`, `WIND (ខ)`, `EARTH (គ)`, `WATER (ទ)`, `LIGHT (ព)`, `SHIELD (ស)`, `HEAL (ម)`, `NAGA (ន)`, `LIGHTNING (យ)`, `SPEED (រ)`, `STEALTH (ល)`, `TELEPORT (អ)`
- **Input:** `stroke` `[batch, 4, 32]` (32 resampled `(x, y, dx, dy)` points)
- **Outputs:** `rune_logits` `[batch, 12]` + `quality_score` `[batch]` in `[0, 1]`
- **Held-out Rune Accuracy:** **{acc:.1f}%**
- **ONNX Runtime CPU Latency:** **{ms:.2f} ms / stroke**
- **Model Size:** **{size_kb:.0f} KB**
"""


def train_and_export(out_dir: Path = Path("dist/Yantra-Rune-Khmer")) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    X, y_cls, y_qual = make_dataset(samples_per_rune=260, seed=42)

    split = int(len(X) * 0.8)
    X_tr, X_te = torch.tensor(X[:split]), torch.tensor(X[split:])
    yc_tr, yc_te = torch.tensor(y_cls[:split]), torch.tensor(y_cls[split:])
    yq_tr, yq_te = torch.tensor(y_qual[:split]), torch.tensor(y_qual[split:])

    model = YantraRuneNet()
    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, weight_decay=1e-4)
    ce = nn.CrossEntropyLoss()
    mse = nn.MSELoss()

    model.train()
    for _ in range(25):
        perm = torch.randperm(len(X_tr))
        for i in range(0, len(X_tr), 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            logits, qual = model(X_tr[idx])
            loss = ce(logits, yc_tr[idx]) + 2.0 * mse(qual, yq_tr[idx])
            loss.backward()
            opt.step()

    model.eval()
    onnx_path = out_dir / "model.onnx"
    dummy = torch.zeros((1, 4, SEQ_LEN), dtype=torch.float32)
    torch.onnx.export(
        model,
        (dummy,),
        str(onnx_path),
        input_names=["stroke"],
        output_names=["rune_logits", "quality_score"],
        dynamic_axes={"stroke": {0: "batch"}, "rune_logits": {0: "batch"}, "quality_score": {0: "batch"}},
        opset_version=17,
        dynamo=False,
    )

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    correct = 0
    t0 = time.perf_counter()
    for i in range(len(X_te)):
        logits_out, _ = sess.run(None, {"stroke": X[split + i][None, :, :]})
        if int(np.argmax(logits_out[0])) == int(y_cls[split + i]):
            correct += 1
    elapsed_ms = (time.perf_counter() - t0) * 1000 / len(X_te)
    acc = 100.0 * correct / len(X_te)
    size_kb = onnx_path.stat().st_size / 1024.0

    rune_meta = [
        {"id": r[0], "glyph": r[1], "name": r[2], "waypoints": r[3]} for r in RUNES
    ]
    (out_dir / "runes.json").write_text(json.dumps(rune_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    metrics = {
        "model": "Yantra-Rune-Khmer",
        "num_runes": len(RUNES),
        "test_accuracy_pct": round(acc, 2),
        "latency_ms": round(elapsed_ms, 3),
        "size_kb": round(size_kb, 1),
    }
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (out_dir / "README.md").write_text(MODEL_CARD.format(acc=acc, ms=elapsed_ms, size_kb=size_kb), encoding="utf-8")

    console.print(f"[bold green]Yantra-Rune-Khmer exported![/bold green] acc={acc:.1f}% | latency={elapsed_ms:.2f}ms | size={size_kb:.0f}KB")
    return metrics


if __name__ == "__main__":
    train_and_export()

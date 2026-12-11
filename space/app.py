"""Khmer-Game-AI-Suite — Unified 5-Model Interactive Web App (HF Space & Local).

Combines all 5 open-source Apache-2.0 models from huggingface.co/muyleanging:
  1. muyleanging/Citta-NPC-Khmer-GGUF   (NPC Brain: Khmer dialogue + strict JSON actions)
  2. muyleanging/Agna-Command-Khmer     (Reflex: 16 real-time game commands ONNX)
  3. muyleanging/Smriti-Memory-Khmer    (Memory: 128-d Khmer NPC lore search ONNX)
  4. muyleanging/Yantra-Rune-Khmer      (Magic: 12 hand-drawn Khmer runes ONNX)
  5. muyleanging/Mukha-LipSync-Khmer    (Face: 15 Khmer visemes + ARKit blendshapes ONNX)
"""

from __future__ import annotations

import json
import math
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download, snapshot_download

PORT = int(os.environ.get("PORT", "7860"))
HOST = os.environ.get("HOST", "0.0.0.0")

NPCS: dict[str, dict[str, Any]] = {
    "elder": {
        "icon": "👴",
        "name": "តា សុខ",
        "role": "តាចាស់ភូមិ",
        "register": "polite",
        "location": "ភូមិព្រៃវែង",
        "personality": "ចិត្តល្អ ឆ្លាតវៃ និងចងចាំរឿងព្រេងបុរាណ",
        "quest_id": "ancient_sword_01",
        "quest_status": "available",
        "player_hp": 100,
        "items": "village_map",
        "clue_id": "temple_north_gate",
        "prompts": [
            "សួស្តីតាសុខ មានបេសកកម្មអីឱ្យខ្ញុំធ្វើអត់?",
            "តា ខ្ញុំមិនស្គាល់ផ្លូវទេ មានផែនទីអត់?",
            "តា ខ្ញុំរកដាវបុរាណឃើញហើយ!",
        ],
    },
    "merchant": {
        "icon": "🛍️",
        "name": "នាង ម៉ាលី",
        "role": "អ្នកលក់នៅផ្សារ",
        "register": "casual",
        "location": "ផ្សារអង្គរ",
        "personality": "រួសរាយ រហ័សរហួន និងចូលចិត្តលក់ដូរ",
        "quest_id": "stolen_silk_02",
        "quest_status": "available",
        "player_hp": 100,
        "items": "healing_herb,rice_cake,bronze_dagger",
        "clue_id": "bandit_camp_east",
        "prompts": [
            "សុំទិញ potion មួយបងស្រី",
            "បងមានរឿងអីឱ្យខ្ញុំជួយអត់?",
            "ដាក់លុយមក ខ្ញុំមកប្លន់!",
        ],
    },
    "healer": {
        "icon": "🌿",
        "name": "គ្រូពេទ្យ បូរ៉ា",
        "role": "គ្រូថ្នាំបុរាណ",
        "register": "polite",
        "location": "ខ្ទមឱសថ",
        "personality": "ស្លូតបូត យកចិត្តទុកដាក់ និងជំនាញឱសថព្រៃ",
        "quest_id": "gather_ginger_07",
        "quest_status": "available",
        "player_hp": 25,
        "items": "healing_herb,antidote_tea",
        "clue_id": "mountain_herb_spot",
        "prompts": [
            "ជួយ heal ខ្ញុំផងគ្រូពេទ្យ ខ្ញុំរបួសធ្ងន់ហើយ",
            "គ្រូពេទ្យ មានឱសថអីត្រូវការខ្ញុំជួយរកទេ?",
        ],
    },
    "yeak": {
        "icon": "👹",
        "name": "យក្ស ក្រហម",
        "role": "យក្សការពារព្រៃជ្រៅ",
        "register": "casual",
        "location": "ព្រៃខ្មៅ",
        "personality": "កាចសាហាវ អួតអាង ប៉ុន្តែខ្លាចពន្លឺពិសិដ្ឋ",
        "quest_id": "none",
        "quest_status": "none",
        "player_hp": 80,
        "items": "none",
        "clue_id": "none",
        "prompts": [
            "ត្រៀមខ្លួនប្រយុទ្ធទៅ!",
            "មើលនេះ! ភ្លើងពិសិដ្ឋពីប្រាសាទបាយ័ន!",
        ],
    },
    "monk": {
        "icon": "🪷",
        "name": "ព្រះគ្រូ ធម្មោ",
        "role": "អ្នកថែរក្សាប្រាសាទ",
        "register": "polite",
        "location": "ប្រាសាទបាយ័ន",
        "personality": "ស្ងប់ស្ងាត់ មានធម៌មេត្តា និងដឹងអាថ៌កំបាំងបុរាណ",
        "quest_id": "sacred_lotus_03",
        "quest_status": "available",
        "player_hp": 85,
        "items": "blessed_amulet",
        "clue_id": "hidden_stone_door",
        "prompts": [
            "ថ្វាយបង្គំព្រះគ្រូ តើទ្វារសម្ងាត់នៅត្រង់ណា?",
            "សុំខ្សែគាថាការពារខ្លួនមួយ",
        ],
    },
}

VISEME_CENTERS: list[list[float]] = [
    [2.0, 5.0],
    [9.0, 16.0, 26.0],
    [8.0, 21.0, 29.0],
    [6.0, 24.0, 31.0],
    [4.0, 27.0, 34.0],
    [6.0, 12.0, 24.0],
    [4.0, 10.0, 22.0],
    [3.0, 11.0],
    [5.0, 23.0, 35.0],
    [7.0, 19.0, 28.0],
    [29.0, 35.0, 38.0],
    [20.0, 28.0, 34.0],
    [11.0, 18.0, 25.0],
    [7.0, 15.0, 20.0],
    [5.0, 14.0, 26.0],
]


def encode_chars(text: str, vocab: dict[str, int], max_len: int) -> np.ndarray:
    ids = [vocab.get(ch, 1) for ch in text.lower()[:max_len]]
    if len(ids) < max_len:
        ids.extend([0] * (max_len - len(ids)))
    return np.array([ids], dtype=np.int64)


def resample_polyline(pts: np.ndarray, n: int = 32) -> np.ndarray:
    diffs = np.diff(pts, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1] if cum[-1] > 1e-6 else 1.0
    targets = np.linspace(0.0, total, n)
    xs = np.interp(targets, cum, pts[:, 0])
    ys = np.interp(targets, cum, pts[:, 1])
    xy = np.stack([xs, ys], axis=1)
    xy = xy - xy.mean(axis=0, keepdims=True)
    scale = np.abs(xy).max() + 1e-5
    xy = xy / scale
    dxy = np.zeros_like(xy)
    dxy[1:] = xy[1:] - xy[:-1]
    return np.concatenate([xy, dxy], axis=1).T.astype(np.float32)


def synth_mel_window(viseme_idx: int, rng: np.random.Generator) -> np.ndarray:
    bins = np.arange(40, dtype=np.float32)
    spec = np.zeros((40, 11), dtype=np.float32)
    base_energy = -3.8 if viseme_idx == 0 else float(rng.uniform(-0.8, 0.3))
    spec += base_energy + rng.normal(0, 0.16, size=(40, 11)).astype(np.float32)
    if viseme_idx != 0:
        for rank, c in enumerate(VISEME_CENTERS[viseme_idx]):
            amp = float(rng.uniform(1.7, 2.4)) * (0.85**rank)
            width = float(rng.uniform(1.6, 2.4))
            for t in range(11):
                drift = math.sin((t - 5.5) * 0.25) * 0.35
                spec[:, t] += amp * np.exp(-0.5 * ((bins - (c + drift)) / width) ** 2)
    return ((spec - spec.mean()) / (spec.std() + 1e-5)).astype(np.float32)


def build_npc_system_prompt(npc: dict[str, Any], hp: int, quest_status: str) -> str:
    return (
        "អ្នកគឺជាតួអង្គ NPC ក្នុងហ្គេម RPG ខ្មែរ។ ឆ្លើយជា JSON តែប៉ុណ្ណោះ ដោយមាន reply ជាភាសាខ្មែរខ្លីៗ (១-២ ប្រយោគ សម្រាប់និយាយសំឡេង)។\n"
        f"តួអង្គ: {npc['name']} ({npc['role']})\n"
        f"កម្រិតភាសា: {npc['register']}\n"
        f"ទីតាំង: {npc['location']}\n"
        f"ចរិតលក្ខណៈ: {npc['personality']}\n"
        f"ស្ថានភាពហ្គេម: HP={hp}, quest={npc['quest_id']}:{quest_status}, items={npc['items']}, clue={npc['clue_id']}\n"
        "សកម្មភាពអាចប្រើ: none, offer_quest, complete_quest, open_shop, give_item, give_clue, heal_player, attack, flee, follow_player, end_dialogue\n"
        "អារម្មណ៍អាចប្រើ: neutral, happy, curious, angry, sad, fearful, proud, mysterious\n"
        'ទម្រង់ JSON: {"reply":"...","emotion":"...","action":"...","target":null}'
    )


def parse_json_obj(raw: str) -> dict[str, Any] | None:
    s, e = raw.find("{"), raw.rfind("}")
    if s == -1 or e == -1 or e < s:
        return None
    try:
        return json.loads(raw[s : e + 1])
    except Exception:
        return None


class FiveModelSuite:
    def __init__(self) -> None:
        self.rng = np.random.default_rng(42)
        self.citta_lock = threading.Lock()
        self.citta_llm = None
        self.citta_status = "loading"

        print("[1/5] Loading Agna-Command-Khmer ONNX...")
        agna_dir = Path(snapshot_download("muyleanging/Agna-Command-Khmer"))
        self.agna_sess = ort.InferenceSession(str(agna_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.agna_vocab = json.loads((agna_dir / "vocab.json").read_text(encoding="utf-8"))
        self.agna_labels = json.loads((agna_dir / "labels.json").read_text(encoding="utf-8"))

        print("[2/5] Loading Mukha-LipSync-Khmer ONNX...")
        mukha_dir = Path(snapshot_download("muyleanging/Mukha-LipSync-Khmer"))
        self.mukha_sess = ort.InferenceSession(str(mukha_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.mukha_visemes = json.loads((mukha_dir / "visemes.json").read_text(encoding="utf-8"))

        print("[3/5] Loading Smriti-Memory-Khmer ONNX...")
        smriti_dir = Path(snapshot_download("muyleanging/Smriti-Memory-Khmer"))
        self.smriti_sess = ort.InferenceSession(str(smriti_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.smriti_vocab = json.loads((smriti_dir / "vocab.json").read_text(encoding="utf-8"))
        self.memories = json.loads((smriti_dir / "sample_memories.json").read_text(encoding="utf-8"))
        self.memory_embs = np.stack([self._embed(m) for m in self.memories])

        print("[4/5] Loading Yantra-Rune-Khmer ONNX...")
        yantra_dir = Path(snapshot_download("muyleanging/Yantra-Rune-Khmer"))
        self.yantra_sess = ort.InferenceSession(str(yantra_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.runes = json.loads((yantra_dir / "runes.json").read_text(encoding="utf-8"))

        print("[5/5] Starting background load for Citta-NPC-Khmer-GGUF (Q4_K_M)...")
        threading.Thread(target=self._load_citta, daemon=True).start()

    def _load_citta(self) -> None:
        try:
            from llama_cpp import Llama

            gguf_path = hf_hub_download(
                repo_id="muyleanging/Citta-NPC-Khmer-GGUF",
                filename="citta-npc-khmer-q4_k_m.gguf",
            )
            threads = max(2, min(4, os.cpu_count() or 2))
            self.citta_llm = Llama(model_path=gguf_path, n_ctx=1024, n_threads=threads, verbose=False)
            self.citta_status = "ready"
            print("[5/5] Citta-NPC-Khmer-GGUF ready!")
        except Exception as exc:
            self.citta_status = f"error: {exc}"
            print(f"[5/5] Citta load error: {exc}")

    def _embed(self, text: str) -> np.ndarray:
        ids = encode_chars(text, self.smriti_vocab, 64)
        return self.smriti_sess.run(["embedding"], {"input_ids": ids})[0][0]

    def run_agna(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        logits = self.agna_sess.run(["logits"], {"input_ids": encode_chars(text, self.agna_vocab, 48)})[0][0]
        probs = np.exp(logits - logits.max())
        probs /= probs.sum()
        ms = (time.perf_counter() - t0) * 1000
        top3 = np.argsort(-probs)[:3]
        return {
            "latency_ms": round(ms, 3),
            "top": [{"label": self.agna_labels[int(i)], "prob": round(float(probs[int(i)]), 4)} for i in top3],
        }

    def run_smriti(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        scores = self.memory_embs @ self._embed(query)
        ms = (time.perf_counter() - t0) * 1000
        top4 = np.argsort(-scores)[:4]
        return {
            "latency_ms": round(ms, 3),
            "results": [{"memory": self.memories[int(i)], "score": round(float(scores[int(i)]), 4)} for i in top4],
        }

    def run_yantra(self, points: list[list[float]]) -> dict[str, Any]:
        t0 = time.perf_counter()
        if len(points) < 3:
            return {"error": "Draw a longer stroke"}
        feat = resample_polyline(np.array(points, dtype=np.float32), 32)[None, :, :]
        logits, qual = self.yantra_sess.run(None, {"stroke": feat})
        probs = np.exp(logits[0] - logits[0].max())
        probs /= probs.sum()
        ms = (time.perf_counter() - t0) * 1000
        best = int(np.argmax(probs))
        return {
            "latency_ms": round(ms, 3),
            "rune": self.runes[best],
            "confidence": round(float(probs[best]), 4),
            "quality": round(float(qual[0]), 3),
        }

    def run_mukha(self, viseme_idx: int) -> dict[str, Any]:
        t0 = time.perf_counter()
        mel = synth_mel_window(viseme_idx, self.rng)[None, :, :]
        v_logits, bs = self.mukha_sess.run(None, {"mel_window": mel})
        ms = (time.perf_counter() - t0) * 1000
        pred = int(np.argmax(v_logits[0]))
        return {
            "latency_ms": round(ms, 3),
            "viseme": self.mukha_visemes[pred],
            "blendshapes": [round(float(x), 3) for x in bs[0]],
        }

    def run_citta(self, npc_key: str, text: str, hp: int, quest_status: str) -> dict[str, Any]:
        if self.citta_llm is None:
            return {"status": self.citta_status, "error": "Citta-NPC-Khmer is still warming up (~15s)..."}
        npc = NPCS.get(npc_key, NPCS["elder"])
        # Also pull top-1 memory from Smriti in <0.1ms!
        mem = self.run_smriti(text)["results"][0]
        sys_prompt = build_npc_system_prompt(npc, hp, quest_status)
        with self.citta_lock:
            t0 = time.perf_counter()
            out = self.citta_llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": text},
                ],
                max_tokens=160,
                temperature=0.0,
                repeat_penalty=1.05,
            )
            ms = int((time.perf_counter() - t0) * 1000)
        raw = out["choices"][0]["message"]["content"].strip()
        return {
            "raw": raw,
            "parsed": parse_json_obj(raw),
            "latency_ms": ms,
            "recalled_memory": mem,
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="km">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Khmer-Game-AI-Suite — All 5 Models Live</title>
<style>
  :root { --bg:#0f1117; --panel:#171a23; --panel2:#1f2430; --border:#2a3040; --text:#eef1f7; --muted:#9aa4b8; --gold:#eab308; --accent:#38bdf8; --green:#22c55e; --purple:#a855f7; }
  * { box-sizing:border-box; }
  body { margin:0; font-family:-apple-system,"Noto Sans Khmer",sans-serif; background:var(--bg); color:var(--text); padding:18px; }
  .wrap { max-width:1320px; margin:auto; }
  .hero { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:10px; margin-bottom:16px; border-bottom:1px solid var(--border); padding-bottom:12px; }
  h1 { margin:0; color:var(--gold); font-size:22px; }
  .sub { color:var(--muted); font-size:12.5px; }
  .pill { padding:4px 10px; border-radius:999px; font-size:11.5px; font-weight:700; border:1px solid var(--border); background:var(--panel2); color:var(--accent); }
  .pill.ok { color:var(--green); border-color:#166534; }
  .citta-card { background:var(--panel); border:1.5px solid #5c4b15; border-radius:14px; padding:16px; margin-bottom:16px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:14px; }
  @media (max-width: 900px) { .grid { grid-template-columns:1fr; } }
  .card { background:var(--panel); border:1px solid var(--border); border-radius:14px; padding:15px; display:flex; flex-direction:column; gap:10px; }
  .card h2, .citta-card h2 { margin:0; font-size:15.5px; color:var(--accent); }
  .citta-card h2 { color:var(--gold); }
  input, select { background:var(--bg); color:#fff; border:1px solid var(--border); border-radius:8px; padding:8px 11px; font-size:13.5px; }
  button { background:var(--gold); color:#111; border:none; border-radius:8px; padding:8px 14px; font-weight:700; cursor:pointer; }
  button:disabled { opacity:0.5; }
  button.sec { background:var(--panel2); color:var(--text); border:1px solid var(--border); font-weight:600; font-size:12px; padding:5px 10px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; align-items:center; }
  .out { background:var(--bg); border:1px solid var(--border); border-radius:8px; padding:10px; font-size:13px; min-height:64px; line-height:1.5; }
  canvas { background:#0b0d12; border:1.5px solid var(--accent); border-radius:10px; cursor:crosshair; touch-action:none; }
  a { color:var(--accent); text-decoration:none; }
</style>
</head>
<body>
<div class="wrap">
  <div class="hero">
    <div>
      <h1>🏛️ Khmer-Game-AI-Suite — 5 Offline Khmer Game AI Models</h1>
      <div class="sub">Apache-2.0 Open-Source Stack by <strong>Ing Muyleang</strong> · <a href="https://github.com/MuyleangIng/Khmer-Game-AI-Suite" target="_blank">GitHub</a> · <a href="https://huggingface.co/muyleanging" target="_blank">Hugging Face</a></div>
    </div>
    <div id="cittaBadge" class="pill">⏳ Warming up Citta-NPC-Khmer GGUF...</div>
  </div>

  <!-- MODEL 1: CITTA-NPC-KHMER -->
  <div class="citta-card">
    <div class="row" style="justify-content:space-between;margin-bottom:10px;">
      <h2>🧠 1. Citta-NPC-Khmer (GGUF Q4_K_M — RPG NPC Brain + Auto-Quest JSON)</h2>
      <div class="row">
        <select id="npcSel" onchange="onNpcChange()"></select>
        <label class="sub">HP:<strong id="hpLbl">100</strong></label>
        <input id="hpRange" type="range" min="10" max="100" value="100" style="width:90px;" oninput="document.getElementById('hpLbl').textContent=this.value" />
        <select id="questSel">
          <option value="available">quest: available</option>
          <option value="in_progress">quest: in_progress</option>
          <option value="ready_to_complete">quest: ready_to_complete</option>
          <option value="none">quest: none</option>
        </select>
      </div>
    </div>
    <div id="npcChips" class="row" style="margin-bottom:8px;"></div>
    <div class="row" style="margin-bottom:10px;">
      <input id="cittaIn" style="flex:1;" placeholder="និយាយជាមួយ NPC ជាភាសាខ្មែរ..." value="សួស្តីតាសុខ មានបេសកកម្មអីឱ្យខ្ញុំធ្វើអត់?" />
      <button id="cittaBtn" onclick="testCitta()">Talk to NPC</button>
    </div>
    <div id="cittaOut" class="out">Click a quick Khmer prompt or type above to see live JSON dialogue, emotion, game action, and Smriti memory recall!</div>
  </div>

  <div class="grid">
    <!-- MODEL 2: AGNA -->
    <div class="card">
      <h2>⚡ 2. Agna-Command-Khmer (217 KB ONNX — 16 Real-Time Commands)</h2>
      <div class="row">
        <button class="sec" onclick="testAgna('វាយ boss ភ្លាម!')">វាយ boss ភ្លាម!</button>
        <button class="sec" onclick="testAgna('ជួយ heal ខ្ញុំផង')">ជួយ heal ខ្ញុំផង</button>
        <button class="sec" onclick="testAgna('បាញ់ភ្លើងពិសិដ្ឋ')">បាញ់ភ្លើងពិសិដ្ឋ</button>
        <button class="sec" onclick="testAgna('បើកផែនទី')">បើកផែនទី</button>
      </div>
      <div class="row">
        <input id="agnaIn" style="flex:1;" value="បាញ់ភ្លើងពិសិដ្ឋ" />
        <button onclick="testAgna(document.getElementById('agnaIn').value)">Classify</button>
      </div>
      <div id="agnaOut" class="out">Instant &lt;1ms ONNX command classification...</div>
    </div>

    <!-- MODEL 3: SMRITI -->
    <div class="card">
      <h2>📚 3. Smriti-Memory-Khmer (569 KB ONNX — NPC Memory &amp; Lore RAG)</h2>
      <div class="row">
        <button class="sec" onclick="testSmriti('យក្សក្រហមខ្លាចអ្វី?')">យក្សក្រហមខ្លាចអ្វី?</button>
        <button class="sec" onclick="testSmriti('ទ្វារសម្ងាត់នៅឯណា?')">ទ្វារសម្ងាត់នៅឯណា?</button>
        <button class="sec" onclick="testSmriti('ដាវបុរាណនៅកន្លែងណា?')">ដាវបុរាណនៅកន្លែងណា?</button>
      </div>
      <div class="row">
        <input id="smritiIn" style="flex:1;" value="យក្សក្រហមខ្លាចអ្វី?" />
        <button onclick="testSmriti(document.getElementById('smritiIn').value)">Search</button>
      </div>
      <div id="smritiOut" class="out">128-d L2 semantic retrieval results...</div>
    </div>

    <!-- MODEL 4: YANTRA -->
    <div class="card">
      <h2>✨ 4. Yantra-Rune-Khmer (179 KB ONNX — Draw Khmer Magic Runes)</h2>
      <div style="display:flex;gap:12px;align-items:center;">
        <canvas id="runeCanvas" width="190" height="190"></canvas>
        <div style="flex:1;display:flex;flex-direction:column;gap:8px;">
          <div class="sub">Draw any Khmer rune stroke on the pad to cast a spell!</div>
          <div class="row"><button class="sec" onclick="clearRune()">Clear Pad</button></div>
          <div id="yantraOut" class="out">Waiting for stroke...</div>
        </div>
      </div>
    </div>

    <!-- MODEL 5: MUKHA -->
    <div class="card">
      <h2>🗣️ 5. Mukha-LipSync-Khmer (221 KB ONNX — Khmer Visemes &amp; Mouth)</h2>
      <div style="display:flex;gap:12px;align-items:center;">
        <canvas id="faceCanvas" width="170" height="170"></canvas>
        <div style="flex:1;display:flex;flex-direction:column;gap:8px;">
          <div class="row">
            <button class="sec" onclick="testMukha(1)">អា (AA)</button>
            <button class="sec" onclick="testMukha(4)">អី (I)</button>
            <button class="sec" onclick="testMukha(5)">អូ (O)</button>
            <button class="sec" onclick="testMukha(7)">ប/ម</button>
            <button class="sec" onclick="testMukha(10)">ស (S)</button>
            <button onclick="animateSpeech()">▶ Speak</button>
          </div>
          <div id="mukhaOut" class="out">Click a Khmer viseme to animate ARKit mouth blendshapes...</div>
        </div>
      </div>
    </div>
  </div>
</div>

<script>
let NPCS = {};
async function init() {
  NPCS = await (await fetch("/api/npcs")).json();
  const sel = document.getElementById("npcSel");
  for (const [k, v] of Object.entries(NPCS)) {
    const opt = document.createElement("option");
    opt.value = k; opt.textContent = `${v.icon} ${v.name} (${v.role})`;
    sel.appendChild(opt);
  }
  onNpcChange();
  pollStatus();
}
function onNpcChange() {
  const npc = NPCS[document.getElementById("npcSel").value];
  document.getElementById("hpRange").value = npc.player_hp;
  document.getElementById("hpLbl").textContent = npc.player_hp;
  document.getElementById("questSel").value = npc.quest_status;
  const chips = document.getElementById("npcChips");
  chips.innerHTML = "";
  for (const p of npc.prompts) {
    const b = document.createElement("button");
    b.className = "sec"; b.textContent = p;
    b.onclick = () => { document.getElementById("cittaIn").value = p; testCitta(); };
    chips.appendChild(b);
  }
}
async function pollStatus() {
  const s = await (await fetch("/api/status")).json();
  const badge = document.getElementById("cittaBadge");
  if (s.citta === "ready") {
    badge.textContent = "✅ All 5 Models Live (4 ONNX + Citta GGUF)";
    badge.className = "pill ok";
  } else {
    badge.textContent = "⏳ Loading Citta-NPC-Khmer GGUF (4 ONNX already ready!)";
    setTimeout(pollStatus, 2500);
  }
}
async function testCitta() {
  const btn = document.getElementById("cittaBtn");
  const out = document.getElementById("cittaOut");
  btn.disabled = true; out.textContent = "Thinking in Khmer...";
  try {
    const r = await (await fetch("/api/citta", {
      method:"POST",
      body: JSON.stringify({
        npc: document.getElementById("npcSel").value,
        text: document.getElementById("cittaIn").value,
        hp: Number(document.getElementById("hpRange").value),
        quest_status: document.getElementById("questSel").value,
      })
    })).json();
    if (r.error) { out.textContent = r.error; return; }
    const p = r.parsed;
    out.innerHTML = p
      ? `<div style="margin-bottom:6px;"><span class="pill ok">action: ${p.action}${p.target ? " → " + p.target : ""}</span> <span class="pill">emotion: ${p.emotion}</span> <span class="sub">${r.latency_ms} ms</span></div>` +
        `<div style="font-size:15px;font-weight:700;margin-bottom:6px;">«${p.reply}»</div>` +
        `<div class="sub">Smriti recalled: [${r.recalled_memory.score.toFixed(2)}] ${r.recalled_memory.memory}</div>`
      : r.raw;
    animateSpeech();
  } finally { btn.disabled = false; }
}
async function testAgna(text) {
  document.getElementById("agnaIn").value = text;
  const r = await (await fetch("/api/agna", {method:"POST", body:JSON.stringify({text})})).json();
  document.getElementById("agnaOut").innerHTML = `<strong>${r.latency_ms} ms</strong><br/>` +
    r.top.map(x => `<code>${x.label}</code> — <strong>${(x.prob*100).toFixed(1)}%</strong>`).join("<br/>");
}
async function testSmriti(query) {
  document.getElementById("smritiIn").value = query;
  const r = await (await fetch("/api/smriti", {method:"POST", body:JSON.stringify({query})})).json();
  document.getElementById("smritiOut").innerHTML = `<strong>${r.latency_ms} ms</strong><br/>` +
    r.results.map(x => `<strong>[${x.score.toFixed(2)}]</strong> ${x.memory}`).join("<br/>");
}
const rc = document.getElementById("runeCanvas"), rctx = rc.getContext("2d");
let drawing = false, pts = [];
function clearRune() { rctx.clearRect(0,0,rc.width,rc.height); pts = []; }
rc.addEventListener("pointerdown", e => {
  clearRune(); drawing = true;
  const rect = rc.getBoundingClientRect();
  pts.push([e.clientX - rect.left, e.clientY - rect.top]);
});
rc.addEventListener("pointermove", e => {
  if (!drawing) return;
  const rect = rc.getBoundingClientRect(), x = e.clientX - rect.left, y = e.clientY - rect.top;
  const prev = pts[pts.length - 1];
  rctx.strokeStyle = "#eab308"; rctx.lineWidth = 5; rctx.lineCap = "round";
  rctx.beginPath(); rctx.moveTo(prev[0], prev[1]); rctx.lineTo(x, y); rctx.stroke();
  pts.push([x, y]);
});
rc.addEventListener("pointerup", async () => {
  drawing = false;
  if (pts.length < 4) return;
  const r = await (await fetch("/api/yantra", {method:"POST", body:JSON.stringify({points:pts})})).json();
  document.getElementById("yantraOut").innerHTML = r.error ? r.error :
    `<strong>${r.rune.glyph} ${r.rune.name}</strong> (${r.latency_ms} ms)<br/>Conf: ${(r.confidence*100).toFixed(1)}% · Quality: ${(r.quality*100).toFixed(0)}%`;
});
const fc = document.getElementById("faceCanvas"), fctx = fc.getContext("2d");
function drawFace(bs) {
  const [jaw, funnel, smile, pucker, close] = bs;
  fctx.clearRect(0,0,fc.width,fc.height);
  fctx.fillStyle = "#f5cfa0"; fctx.beginPath(); fctx.arc(85, 85, 64, 0, Math.PI*2); fctx.fill();
  fctx.fillStyle = "#1e293b";
  fctx.beginPath(); fctx.arc(62, 68, 6, 0, Math.PI*2); fctx.arc(108, 68, 6, 0, Math.PI*2); fctx.fill();
  const w = 22 + smile * 18 - pucker * 14, h = Math.max(2, jaw * 26 * (1 - close * 0.8));
  fctx.fillStyle = "#7f1d1d"; fctx.strokeStyle = "#450a0a"; fctx.lineWidth = 2.5;
  fctx.beginPath(); fctx.ellipse(85, 114, w, h, 0, 0, Math.PI*2); fctx.fill(); fctx.stroke();
}
drawFace([0.05, 0, 0.2, 0, 0.8]);
async function testMukha(idx) {
  const r = await (await fetch("/api/mukha", {method:"POST", body:JSON.stringify({viseme_idx:idx})})).json();
  drawFace(r.blendshapes);
  document.getElementById("mukhaOut").innerHTML = `<strong>${r.viseme.id} (${r.viseme.khmer})</strong> · ${r.latency_ms} ms<br/>jaw=${r.blendshapes[0]} · funnel=${r.blendshapes[1]} · smile=${r.blendshapes[2]}`;
}
async function animateSpeech() {
  for (const idx of [10, 6, 1, 7, 5, 4, 1, 0]) { await testMukha(idx); await new Promise(r => setTimeout(r, 120)); }
}
init();
</script>
</body>
</html>
"""


def main() -> None:
    suite = FiveModelSuite()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *args: Any) -> None:
            pass

        def _json(self, obj: Any) -> None:
            b = json.dumps(obj, ensure_ascii=False).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self) -> None:
            if self.path == "/api/npcs":
                self._json(NPCS)
            elif self.path == "/api/status":
                self._json({"citta": suite.citta_status, "onnx": "ready"})
            else:
                b = HTML_PAGE.encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(b)))
                self.end_headers()
                self.wfile.write(b)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            if self.path == "/api/citta":
                self._json(suite.run_citta(body["npc"], body["text"], int(body["hp"]), body["quest_status"]))
            elif self.path == "/api/agna":
                self._json(suite.run_agna(body["text"]))
            elif self.path == "/api/smriti":
                self._json(suite.run_smriti(body["query"]))
            elif self.path == "/api/yantra":
                self._json(suite.run_yantra(body["points"]))
            elif self.path == "/api/mukha":
                self._json(suite.run_mukha(int(body["viseme_idx"])))

    server = ThreadingHTTPServer((HOST, PORT), Handler)
    print(f"Khmer-Game-AI-Suite (5 Models) listening on http://{HOST}:{PORT}")
    server.serve_forever()


if __name__ == "__main__":
    main()

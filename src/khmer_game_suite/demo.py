"""Interactive 4-in-1 ONNX Playtest Showcase for Khmer-Game-AI-Suite (zero extra deps)."""

from __future__ import annotations

import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
from rich.console import Console

from khmer_game_suite.agna_command import MAX_LEN as AGNA_LEN
from khmer_game_suite.agna_command import encode_text as agna_encode
from khmer_game_suite.mukha_lipsync import VISEME_SPEC, _synth_mel_window
from khmer_game_suite.smriti_memory import MAX_LEN as SMRITI_LEN
from khmer_game_suite.smriti_memory import encode_text as smriti_encode
from khmer_game_suite.yantra_rune import SEQ_LEN, resample_polyline

console = Console()


class SuiteRuntime:
    def __init__(self, dist_dir: Path = Path("dist")) -> None:
        # 1. Agna
        agna_dir = dist_dir / "Agna-Command-Khmer"
        self.agna_sess = ort.InferenceSession(str(agna_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.agna_vocab = json.loads((agna_dir / "vocab.json").read_text(encoding="utf-8"))
        self.agna_labels = json.loads((agna_dir / "labels.json").read_text(encoding="utf-8"))

        # 2. Mukha
        mukha_dir = dist_dir / "Mukha-LipSync-Khmer"
        self.mukha_sess = ort.InferenceSession(str(mukha_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.mukha_visemes = json.loads((mukha_dir / "visemes.json").read_text(encoding="utf-8"))
        self.rng = np.random.default_rng(7)

        # 3. Smriti
        smriti_dir = dist_dir / "Smriti-Memory-Khmer"
        self.smriti_sess = ort.InferenceSession(str(smriti_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.smriti_vocab = json.loads((smriti_dir / "vocab.json").read_text(encoding="utf-8"))
        self.memories = json.loads((smriti_dir / "sample_memories.json").read_text(encoding="utf-8"))
        self.memory_embs = np.stack([self._embed(m) for m in self.memories])

        # 4. Yantra
        yantra_dir = dist_dir / "Yantra-Rune-Khmer"
        self.yantra_sess = ort.InferenceSession(str(yantra_dir / "model.onnx"), providers=["CPUExecutionProvider"])
        self.runes = json.loads((yantra_dir / "runes.json").read_text(encoding="utf-8"))

    def _embed(self, text: str) -> np.ndarray:
        ids = np.array([smriti_encode(text, self.smriti_vocab, SMRITI_LEN)], dtype=np.int64)
        return self.smriti_sess.run(["embedding"], {"input_ids": ids})[0][0]

    def run_agna(self, text: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        ids = np.array([agna_encode(text, self.agna_vocab, AGNA_LEN)], dtype=np.int64)
        logits = self.agna_sess.run(["logits"], {"input_ids": ids})[0][0]
        probs = np.exp(logits - logits.max())
        probs = probs / probs.sum()
        ms = (time.perf_counter() - t0) * 1000
        top3 = np.argsort(-probs)[:3]
        return {
            "latency_ms": round(ms, 3),
            "top": [{"label": self.agna_labels[int(i)], "prob": round(float(probs[int(i)]), 4)} for i in top3],
        }

    def run_smriti(self, query: str) -> dict[str, Any]:
        t0 = time.perf_counter()
        q_emb = self._embed(query)
        scores = self.memory_embs @ q_emb
        ms = (time.perf_counter() - t0) * 1000
        top4 = np.argsort(-scores)[:4]
        return {
            "latency_ms": round(ms, 3),
            "results": [{"memory": self.memories[int(i)], "score": round(float(scores[int(i)]), 4)} for i in top4],
        }

    def run_yantra(self, points: list[list[float]]) -> dict[str, Any]:
        t0 = time.perf_counter()
        pts = np.array(points, dtype=np.float32)
        if len(pts) < 2:
            return {"error": "Draw a longer stroke"}
        feat = resample_polyline(pts, SEQ_LEN)[None, :, :]
        logits, qual = self.yantra_sess.run(None, {"stroke": feat})
        probs = np.exp(logits[0] - logits[0].max())
        probs = probs / probs.sum()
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
        mel = _synth_mel_window(viseme_idx, self.rng)[None, :, :]
        v_logits, bs = self.mukha_sess.run(None, {"mel_window": mel})
        ms = (time.perf_counter() - t0) * 1000
        pred = int(np.argmax(v_logits[0]))
        return {
            "latency_ms": round(ms, 3),
            "viseme": self.mukha_visemes[pred],
            "blendshapes": [round(float(x), 3) for x in bs[0]],
        }


HTML_PAGE = """<!DOCTYPE html>
<html lang="km">
<head>
<meta charset="UTF-8" />
<title>Khmer-Game-AI-Suite — Live ONNX Showcase</title>
<style>
  body { margin:0; font-family:-apple-system,"Noto Sans Khmer",sans-serif; background:#0f1117; color:#eef1f7; padding:20px; }
  h1 { margin:0 0 4px 0; color:#eab308; font-size:22px; }
  .sub { color:#9aa4b8; font-size:13px; margin-bottom:18px; }
  .grid { display:grid; grid-template-columns:1fr 1fr; gap:16px; max-width:1280px; margin:auto; }
  .card { background:#171a23; border:1px solid #2a3040; border-radius:14px; padding:16px; display:flex; flex-direction:column; gap:10px; }
  .card h2 { margin:0; font-size:16px; color:#38bdf8; }
  input { background:#0f1117; color:#fff; border:1px solid #2a3040; border-radius:8px; padding:9px 12px; font-size:14px; width:100%; box-sizing:border-box; }
  button { background:#eab308; color:#111; border:none; border-radius:8px; padding:8px 14px; font-weight:700; cursor:pointer; }
  button.sec { background:#1f2430; color:#eef1f7; border:1px solid #2a3040; font-weight:600; font-size:12px; padding:5px 10px; }
  .row { display:flex; gap:8px; flex-wrap:wrap; }
  .out { background:#0f1117; border:1px solid #2a3040; border-radius:8px; padding:10px; font-size:13px; min-height:70px; }
  canvas { background:#0b0d12; border:1.5px solid #38bdf8; border-radius:10px; cursor:crosshair; touch-action:none; }
</style>
</head>
<body>
<div style="max-width:1280px;margin:auto;">
  <h1>🇰🇭 Khmer-Game-AI-Suite — 4 Live On-Device ONNX Models</h1>
  <div class="sub">All 4 models running locally in ONNX Runtime CPU (&lt;1 ms each) · Apache-2.0 · Ing Muyleang</div>
</div>
<div class="grid">
  <!-- 1. AGNA -->
  <div class="card">
    <h2>⚡ 1. Agna-Command-Khmer (Real-Time Voice/Text Commands)</h2>
    <div class="row">
      <button class="sec" onclick="testAgna('វាយ boss ភ្លាម!')">វាយ boss ភ្លាម!</button>
      <button class="sec" onclick="testAgna('ជួយ heal ខ្ញុំផង')">ជួយ heal ខ្ញុំផង</button>
      <button class="sec" onclick="testAgna('បាញ់ភ្លើងពិសិដ្ឋ')">បាញ់ភ្លើងពិសិដ្ឋ</button>
      <button class="sec" onclick="testAgna('បើកផែនទីមើលតិច')">បើកផែនទីមើលតិច</button>
    </div>
    <div class="row">
      <input id="agnaIn" placeholder="Type Khmer command..." value="បាញ់ភ្លើងពិសិដ្ឋ" />
      <button onclick="testAgna(document.getElementById('agnaIn').value)">Run ONNX</button>
    </div>
    <div id="agnaOut" class="out">Click a command or type Khmer...</div>
  </div>

  <!-- 2. SMRITI -->
  <div class="card">
    <h2>🧠 2. Smriti-Memory-Khmer (NPC Memory &amp; Lore Search)</h2>
    <div class="row">
      <button class="sec" onclick="testSmriti('យក្សក្រហមខ្លាចអ្វី?')">យក្សក្រហមខ្លាចអ្វី?</button>
      <button class="sec" onclick="testSmriti('ទ្វារសម្ងាត់នៅឯណា?')">ទ្វារសម្ងាត់នៅឯណា?</button>
      <button class="sec" onclick="testSmriti('ដាវបុរាណនៅកន្លែងណា?')">ដាវបុរាណនៅកន្លែងណា?</button>
    </div>
    <div class="row">
      <input id="smritiIn" placeholder="Query Khmer NPC memory..." value="យក្សក្រហមខ្លាចអ្វី?" />
      <button onclick="testSmriti(document.getElementById('smritiIn').value)">Search ONNX</button>
    </div>
    <div id="smritiOut" class="out">Semantic retrieval scores appear here...</div>
  </div>

  <!-- 3. YANTRA -->
  <div class="card">
    <h2>✨ 3. Yantra-Rune-Khmer (Draw Khmer Magic Runes)</h2>
    <div style="display:flex;gap:12px;align-items:center;">
      <canvas id="runeCanvas" width="220" height="220"></canvas>
      <div style="flex:1;display:flex;flex-direction:column;gap:8px;">
        <div class="sub" style="margin:0;">Draw a stroke on the pad (or click a sample rune) to cast magic via ONNX!</div>
        <div class="row">
          <button class="sec" onclick="clearRune()">Clear</button>
        </div>
        <div id="yantraOut" class="out">Draw a Khmer rune stroke...</div>
      </div>
    </div>
  </div>

  <!-- 4. MUKHA -->
  <div class="card">
    <h2>🗣️ 4. Mukha-LipSync-Khmer (Audio-to-Viseme &amp; ARKit Mouth)</h2>
    <div style="display:flex;gap:14px;align-items:center;">
      <canvas id="faceCanvas" width="190" height="190"></canvas>
      <div style="flex:1;display:flex;flex-direction:column;gap:8px;">
        <div class="row">
          <button class="sec" onclick="testMukha(1)">អា (AA)</button>
          <button class="sec" onclick="testMukha(4)">អី (I)</button>
          <button class="sec" onclick="testMukha(5)">អូ (O)</button>
          <button class="sec" onclick="testMukha(6)">អ៊ូ (U)</button>
          <button class="sec" onclick="testMukha(7)">ប/ម (P_B_M)</button>
          <button class="sec" onclick="testMukha(10)">ស (S_Z)</button>
          <button onclick="animateSentence()">▶ Speak Khmer Loop</button>
        </div>
        <div id="mukhaOut" class="out">Click a Khmer viseme to see ONNX blendshapes...</div>
      </div>
    </div>
  </div>
</div>

<script>
async function testAgna(text) {
  document.getElementById("agnaIn").value = text;
  const r = await (await fetch("/api/agna", {method:"POST", body:JSON.stringify({text})})).json();
  document.getElementById("agnaOut").innerHTML =
    `<strong>Latency: ${r.latency_ms} ms</strong><br/>` +
    r.top.map(x => `<code>${x.label}</code> — <strong>${(x.prob*100).toFixed(1)}%</strong>`).join("<br/>");
}

async function testSmriti(query) {
  document.getElementById("smritiIn").value = query;
  const r = await (await fetch("/api/smriti", {method:"POST", body:JSON.stringify({query})})).json();
  document.getElementById("smritiOut").innerHTML =
    `<strong>Latency: ${r.latency_ms} ms</strong><br/>` +
    r.results.map(x => `<strong>[${x.score.toFixed(2)}]</strong> ${x.memory}`).join("<br/>");
}

// Yantra canvas drawing
const rc = document.getElementById("runeCanvas");
const rctx = rc.getContext("2d");
let drawing = false, pts = [];
function clearRune() { rctx.clearRect(0,0,rc.width,rc.height); pts = []; }
rc.addEventListener("pointerdown", e => {
  clearRune(); drawing = true;
  const rect = rc.getBoundingClientRect();
  pts.push([e.clientX - rect.left, e.clientY - rect.top]);
});
rc.addEventListener("pointermove", e => {
  if (!drawing) return;
  const rect = rc.getBoundingClientRect();
  const x = e.clientX - rect.left, y = e.clientY - rect.top;
  const prev = pts[pts.length-1];
  rctx.strokeStyle = "#eab308"; rctx.lineWidth = 5; rctx.lineCap = "round";
  rctx.beginPath(); rctx.moveTo(prev[0], prev[1]); rctx.lineTo(x, y); rctx.stroke();
  pts.push([x, y]);
});
rc.addEventListener("pointerup", async () => {
  drawing = false;
  if (pts.length < 4) return;
  const r = await (await fetch("/api/yantra", {method:"POST", body:JSON.stringify({points:pts})})).json();
  if (r.error) { document.getElementById("yantraOut").textContent = r.error; return; }
  document.getElementById("yantraOut").innerHTML =
    `<strong>Spell: ${r.rune.glyph} ${r.rune.name}</strong><br/>` +
    `Confidence: ${(r.confidence*100).toFixed(1)}% · Quality: ${(r.quality*100).toFixed(0)}%<br/>` +
    `ONNX Latency: <strong>${r.latency_ms} ms</strong>`;
});

// Mukha 2D talking face
const fc = document.getElementById("faceCanvas");
const fctx = fc.getContext("2d");
function drawFace(bs) {
  const [jaw, funnel, smile, pucker, close] = bs;
  fctx.clearRect(0,0,fc.width,fc.height);
  // Head
  fctx.fillStyle = "#f5cfa0"; fctx.beginPath(); fctx.arc(95, 95, 72, 0, Math.PI*2); fctx.fill();
  // Eyes
  fctx.fillStyle = "#1e293b";
  fctx.beginPath(); fctx.arc(68, 76, 7, 0, Math.PI*2); fctx.arc(122, 76, 7, 0, Math.PI*2); fctx.fill();
  // Mouth driven by ONNX ARKit blendshapes
  const w = 26 + smile * 22 - pucker * 16;
  const h = Math.max(2, jaw * 30 * (1 - close * 0.8));
  fctx.fillStyle = "#7f1d1d"; fctx.strokeStyle = "#450a0a"; fctx.lineWidth = 3;
  fctx.beginPath(); fctx.ellipse(95, 128, w, h, 0, 0, Math.PI*2); fctx.fill(); fctx.stroke();
}
drawFace([0.05, 0, 0.2, 0, 0.8]);

async function testMukha(idx) {
  const r = await (await fetch("/api/mukha", {method:"POST", body:JSON.stringify({viseme_idx:idx})})).json();
  drawFace(r.blendshapes);
  document.getElementById("mukhaOut").innerHTML =
    `<strong>Viseme: ${r.viseme.id} (${r.viseme.khmer})</strong> · <strong>${r.latency_ms} ms</strong><br/>` +
    `jawOpen=${r.blendshapes[0]} · funnel=${r.blendshapes[1]} · smile=${r.blendshapes[2]} · pucker=${r.blendshapes[3]}`;
}
async function animateSentence() {
  const seq = [10, 6, 10, 9, 4, 1, 7, 5, 1, 0];
  for (const idx of seq) { await testMukha(idx); await new Promise(r => setTimeout(r, 140)); }
}
</script>
</body>
</html>
"""


def main(host: str = "127.0.0.1", port: int = 8766) -> None:
    rt = SuiteRuntime(Path("dist"))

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
            b = HTML_PAGE.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", "0"))).decode("utf-8"))
            if self.path == "/api/agna":
                self._json(rt.run_agna(body["text"]))
            elif self.path == "/api/smriti":
                self._json(rt.run_smriti(body["query"]))
            elif self.path == "/api/yantra":
                self._json(rt.run_yantra(body["points"]))
            elif self.path == "/api/mukha":
                self._json(rt.run_mukha(int(body["viseme_idx"])))

    server = ThreadingHTTPServer((host, port), Handler)
    console.print(f"[bold green]Khmer-Game-AI-Suite Showcase live at http://{host}:{port}[/bold green]")
    server.serve_forever()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
Interactive Browser Studio & Showcase Asset Generator for AstroHybrid FIRST Classifier
Author: Umman Azan

Features:
- Zero extra third-party GUI dependencies (uses Python stdlib http.server + repo packages)
- Inspect bundled real FIRST FITS cutouts (COMPACT, EXTENDED, FAINT, FRII), upload any local .fits file,
  or fetch live cutouts by RA/Dec from STScI FIRST
- Displays raw FIRST radio cutout, 2D Gaussian contour fit (sigma_x, sigma_y, theta), and AstroHybrid softmax probabilities
- Generates static high-resolution README showcase visuals via `--generate-assets`

Usage:
  python dashboard.py --port 8765
  python dashboard.py --generate-assets
"""

import argparse
import base64
import io
import json
import os
import tempfile
import webbrowser
from http.server import BaseHTTPRequestHandler, HTTPServer
from urllib.parse import parse_qs, urlparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Ellipse
import numpy as np
from astropy.io import fits
from astropy.modeling import models, fitting

from streamlined_model import (
    DEFAULT_CMAP,
    DEFAULT_CUTOUT_SIZE,
    DEFAULT_GAUSS_INIT,
    FITSDownloader,
    LABELS,
    extract_ra_dec_from_fits,
    gaussian_params,
    load_trained_model,
    normalize_cutout,
    plot_probs_with_cutout,
    predict_single,
    standardize_cutout_shape,
)

REPO_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_PATH = os.path.join(REPO_DIR, "GaussianOn_MinimumLoss_400epochs.pt")
SAMPLE_DIR = os.path.join(REPO_DIR, "sample_fits")
ASSETS_DIR = os.path.join(REPO_DIR, "assets")

CLASS_COLORS = {
    "COMPACT": "#38bdf8",
    "EXTENDED": "#a855f7",
    "FAINT": "#94a3b8",
    "FRII": "#f97316",
}


def fit_gaussian_2d_model(arr):
    arr_clean = np.nan_to_num(arr).astype(np.float32)
    arr_norm = arr_clean / (arr_clean.max() + 1e-6)
    h, w = arr_norm.shape[:2]
    y, x = np.mgrid[:h, :w]
    g_init = models.Gaussian2D(
        amplitude=1,
        x_mean=DEFAULT_GAUSS_INIT["x_mean"] if w == DEFAULT_CUTOUT_SIZE else (w // 2),
        y_mean=DEFAULT_GAUSS_INIT["y_mean"] if h == DEFAULT_CUTOUT_SIZE else (h // 2),
        x_stddev=DEFAULT_GAUSS_INIT["x_stddev"],
        y_stddev=DEFAULT_GAUSS_INIT["y_stddev"],
        theta=DEFAULT_GAUSS_INIT["theta"],
        fixed={"amplitude": True},
    )
    fitter = fitting.LevMarLSQFitter()
    g_fit = fitter(g_init, x, y, arr_norm)
    return g_fit, arr_norm, g_fit(x, y)


def render_diagnostic_card_base64(fits_path, pred_label, probs, ra, dec, cmap="hot"):
    with fits.open(fits_path) as hdul:
        raw = np.nan_to_num(hdul[0].data).astype(np.float32)
    arr = standardize_cutout_shape(raw, cutout_size=DEFAULT_CUTOUT_SIZE)
    g_fit, arr_norm, model_grid = fit_gaussian_2d_model(arr)
    sx = float(g_fit.x_stddev.value)
    sy = float(g_fit.y_stddev.value)
    theta = float(g_fit.theta.value)
    xm = float(g_fit.x_mean.value)
    ym = float(g_fit.y_mean.value)

    fig = plt.figure(figsize=(11.5, 4.0), dpi=160, facecolor="#0b1020")
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.35], wspace=0.28)

    # Panel 1: Raw FIRST Cutout
    ax0 = fig.add_subplot(gs[0])
    ax0.set_facecolor("#0b1020")
    im0 = ax0.imshow(arr, cmap=cmap, origin="lower")
    ax0.set_title(f"FIRST 1.4 GHz Cutout (33x33)\nRA={ra}, Dec={dec}", color="#e2e8f0", fontsize=10, fontweight="bold", pad=8)
    ax0.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax0.spines.values():
        spine.set_edgecolor("#334155")

    # Panel 2: 2D Gaussian Contour Overlay
    ax1 = fig.add_subplot(gs[1])
    ax1.set_facecolor("#0b1020")
    ax1.imshow(arr_norm, cmap="magma", origin="lower", alpha=0.88)
    y_grid, x_grid = np.mgrid[:arr_norm.shape[0], :arr_norm.shape[1]]
    try:
        ax1.contour(x_grid, y_grid, model_grid, levels=[0.2, 0.5, 0.8], colors=["#38bdf8", "#22d3ee", "#facc15"], linewidths=1.2)
    except Exception:
        pass
    ell = Ellipse(
        (xm, ym),
        width=max(1.0, 2.0 * sx),
        height=max(1.0, 2.0 * sy),
        angle=np.degrees(theta),
        edgecolor="#38bdf8",
        facecolor="none",
        linestyle="--",
        linewidth=1.5,
    )
    ax1.add_patch(ell)
    ax1.plot(xm, ym, marker="+", color="#facc15", markersize=8, markeredgewidth=1.5)
    ax1.set_title(
        f"2D Gaussian Fit (MLP Input)\nsigma_x={sx:.2f}, sigma_y={sy:.2f}, theta={theta:.2f} rad",
        color="#e2e8f0",
        fontsize=10,
        fontweight="bold",
        pad=8,
    )
    ax1.tick_params(colors="#94a3b8", labelsize=8)
    for spine in ax1.spines.values():
        spine.set_edgecolor("#334155")

    # Panel 3: Softmax Class Probabilities
    ax2 = fig.add_subplot(gs[2])
    ax2.set_facecolor("#0f172a")
    bar_colors = [CLASS_COLORS.get(lbl, "#38bdf8") if lbl == pred_label else "#334155" for lbl in LABELS]
    bars = ax2.barh(LABELS[::-1], probs[::-1], color=bar_colors[::-1], edgecolor="#475569", height=0.56)
    ax2.set_xlim(0, 1.12)
    ax2.set_xlabel("Softmax Probability", color="#cbd5e1", fontsize=9, fontweight="bold")
    ax2.set_title(f"AstroHybrid Classification -> {pred_label}", color="#38bdf8", fontsize=10.5, fontweight="bold", pad=8)
    ax2.tick_params(colors="#e2e8f0", labelsize=9)
    ax2.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.8)
    for spine in ax2.spines.values():
        spine.set_edgecolor("#334155")
    for bar, p in zip(bars, probs[::-1]):
        ax2.text(
            min(1.09, p + 0.02),
            bar.get_y() + bar.get_height() / 2.0,
            f"{p * 100:.1f}%",
            va="center",
            ha="left",
            color="#f8fafc",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.subplots_adjust(left=0.05, right=0.97, top=0.84, bottom=0.14)
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, facecolor=fig.get_facecolor())
    plt.close(fig)
    return base64.b64encode(buf.getvalue()).decode("ascii"), {
        "sigma_x": round(sx, 4),
        "sigma_y": round(sy, 4),
        "theta": round(theta, 4),
        "peak_flux_mJy": round(float(arr.max()), 4),
        "min_flux_mJy": round(float(arr.min()), 4),
    }


def generate_readme_assets():
    os.makedirs(ASSETS_DIR, exist_ok=True)
    model = load_trained_model(DEFAULT_MODEL_PATH, device="cpu")

    sample_Order = [
        ("COMPACT", os.path.join(SAMPLE_DIR, "sample_compact.fits")),
        ("EXTENDED", os.path.join(SAMPLE_DIR, "sample_extended.fits")),
        ("FAINT", os.path.join(SAMPLE_DIR, "sample_faint.fits")),
        ("FRII", os.path.join(SAMPLE_DIR, "sample_frii.fits")),
    ]

    # 1. Generate 4-class Morphology Showcase Banner (assets/morphology_showcase_grid.png)
    fig = plt.figure(figsize=(14, 7.8), dpi=200, facecolor="#0b1020")
    fig.suptitle(
        "AstroHybrid (CNN + 2D Gaussian MLP) - Real FIRST 1.4 GHz Quasar Morphology Classifications",
        color="#f8fafc",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )
    gs = fig.add_gridspec(2, 4, height_ratios=[1.15, 0.85], hspace=0.36, wspace=0.26)

    for col_idx, (expected_cls, fpath) in enumerate(sample_Order):
        pred, probs = predict_single(DEFAULT_MODEL_PATH, fpath, model=model)
        ra, dec = extract_ra_dec_from_fits(fpath)
        with fits.open(fpath) as hdul:
            arr = standardize_cutout_shape(hdul[0].data)
        g_fit, arr_norm, model_grid = fit_gaussian_2d_model(arr)
        sx, sy, theta = float(g_fit.x_stddev.value), float(g_fit.y_stddev.value), float(g_fit.theta.value)

        # Top row: Cutout + Gaussian contour
        ax_top = fig.add_subplot(gs[0, col_idx])
        ax_top.set_facecolor("#0b1020")
        ax_top.imshow(arr_norm, cmap="hot", origin="lower")
        y_g, x_g = np.mgrid[:arr_norm.shape[0], :arr_norm.shape[1]]
        try:
            ax_top.contour(x_g, y_g, model_grid, levels=[0.25, 0.55, 0.85], colors=["#38bdf8", "#22d3ee", "#facc15"], linewidths=1.1)
        except Exception:
            pass
        try:
            ra_str = f"{float(ra):.3f}"
            dec_str = f"{float(dec):.3f}"
        except Exception:
            ra_str, dec_str = str(ra), str(dec)

        ax_top.set_title(
            f"{pred} ({probs.max()*100:.1f}%)\nRA={ra_str}, Dec={dec_str}\nsx={sx:.1f}, sy={sy:.1f}, th={theta:.2f}",
            color=CLASS_COLORS.get(pred, "#38bdf8"),
            fontsize=9.5,
            fontweight="bold",
            pad=6,
        )
        ax_top.tick_params(colors="#64748b", labelsize=7)
        for spine in ax_top.spines.values():
            spine.set_edgecolor(CLASS_COLORS.get(pred, "#334155"))
            spine.set_linewidth(1.4)

        # Bottom row: Probability distribution
        ax_bot = fig.add_subplot(gs[1, col_idx])
        ax_bot.set_facecolor("#0f172a")
        colors = [CLASS_COLORS.get(lbl, "#38bdf8") if i == int(probs.argmax()) else "#334155" for i, lbl in enumerate(LABELS)]
        bars = ax_bot.bar(LABELS, probs, color=colors, width=0.58)
        ax_bot.set_ylim(0, 1.15)
        ax_bot.tick_params(axis="x", colors="#cbd5e1", labelsize=7.5, rotation=20)
        ax_bot.tick_params(axis="y", colors="#64748b", labelsize=7.5)
        ax_bot.grid(axis="y", color="#1e293b", linestyle="--", linewidth=0.7)
        for spine in ax_bot.spines.values():
            spine.set_edgecolor("#334155")
        for b, p in zip(bars, probs):
            ax_bot.text(
                b.get_x() + b.get_width() / 2.0,
                p + 0.03,
                f"{p:.2f}",
                ha="center",
                va="bottom",
                color="#e2e8f0",
                fontsize=7.5,
                fontweight="bold",
            )

    fig.subplots_adjust(left=0.05, right=0.97, top=0.86, bottom=0.09)
    grid_path = os.path.join(ASSETS_DIR, "morphology_showcase_grid.png")
    fig.savefig(grid_path, dpi=200, facecolor=fig.get_facecolor())
    plt.close(fig)

    # 2. Generate Classic Single-Target Inset Plot (assets/example_frii_prediction.png)
    frii_fits = os.path.join(SAMPLE_DIR, "sample_frii.fits")
    pred_frii, probs_frii = predict_single(DEFAULT_MODEL_PATH, frii_fits, model=model)
    ra_frii, dec_frii = extract_ra_dec_from_fits(frii_fits)
    inset_path = os.path.join(ASSETS_DIR, "example_frii_prediction.png")
    plot_probs_with_cutout(probs_frii, pred_frii, ra_frii, dec_frii, frii_fits, inset_path)

    # 3. Generate Pipeline Diagnostic Banner (assets/pipeline_diagnostic_frii.png)
    b64_png, _ = render_diagnostic_card_base64(frii_fits, pred_frii, probs_frii, f"{float(ra_frii):.3f}", f"{float(dec_frii):.3f}")
    diag_path = os.path.join(ASSETS_DIR, "pipeline_diagnostic_frii.png")
    with open(diag_path, "wb") as f:
        f.write(base64.b64decode(b64_png))

    print(f"[INFO] Generated {grid_path}")
    print(f"[INFO] Generated {inset_path}")
    print(f"[INFO] Generated {diag_path}")
    return [grid_path, inset_path, diag_path]


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>AstroHybrid | FIRST Quasar Radio Morphology Studio</title>
<style>
  :root {
    --bg: #070b14;
    --panel: #0f172a;
    --panel-border: #1e293b;
    --accent: #38bdf8;
    --accent-2: #a855f7;
    --text: #f8fafc;
    --muted: #94a3b8;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
    background: radial-gradient(circle at 15% 15%, #111c38 0%, var(--bg) 60%);
    color: var(--text);
    min-height: 100vh;
  }
  header {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding: 16px 28px;
    border-bottom: 1px solid var(--panel-border);
    background: rgba(15, 23, 42, 0.85);
    backdrop-filter: blur(10px);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 14px;
  }
  .badge {
    background: linear-gradient(135deg, #0284c7, #7c3aed);
    padding: 6px 12px;
    border-radius: 999px;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
  }
  h1 {
    font-size: 19px;
    margin: 0;
    font-weight: 700;
  }
  .sub {
    color: var(--muted);
    font-size: 13px;
  }
  main {
    max-width: 1360px;
    margin: 24px auto;
    padding: 0 24px;
    display: grid;
    grid-template-columns: 360px 1fr;
    gap: 22px;
  }
  .card {
    background: rgba(15, 23, 42, 0.9);
    border: 1px solid var(--panel-border);
    border-radius: 14px;
    padding: 20px;
    box-shadow: 0 12px 32px rgba(0, 0, 0, 0.35);
  }
  .card h2 {
    margin: 0 0 12px 0;
    font-size: 15px;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: var(--accent);
  }
  .preset-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-bottom: 18px;
  }
  button.preset {
    background: #1e293b;
    color: var(--text);
    border: 1px solid #334155;
    border-radius: 10px;
    padding: 11px 12px;
    cursor: pointer;
    font-weight: 600;
    font-size: 13px;
    text-align: left;
    transition: all 0.15s ease;
  }
  button.preset:hover, button.preset.active {
    border-color: var(--accent);
    background: rgba(56, 189, 248, 0.14);
  }
  button.preset span {
    display: block;
    font-size: 11px;
    color: var(--muted);
    font-weight: 400;
    margin-top: 3px;
  }
  label {
    display: block;
    font-size: 12px;
    color: var(--muted);
    margin-bottom: 5px;
    font-weight: 600;
  }
  input[type="number"], input[type="file"], select {
    width: 100%;
    padding: 9px 11px;
    background: #0b1120;
    border: 1px solid #334155;
    border-radius: 8px;
    color: var(--text);
    font-size: 13px;
    margin-bottom: 12px;
  }
  .btn-primary {
    width: 100%;
    padding: 11px;
    background: linear-gradient(135deg, #0284c7, #2563eb);
    color: white;
    border: none;
    border-radius: 9px;
    font-weight: 700;
    font-size: 13px;
    cursor: pointer;
    margin-top: 4px;
  }
  .btn-primary:hover { opacity: 0.94; }
  .metrics-row {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 12px;
    margin-bottom: 16px;
  }
  .metric-box {
    background: #0b1120;
    border: 1px solid #1e293b;
    border-radius: 10px;
    padding: 12px 14px;
  }
  .metric-box .k {
    font-size: 11px;
    color: var(--muted);
    text-transform: uppercase;
    letter-spacing: 0.04em;
  }
  .metric-box .v {
    font-size: 18px;
    font-weight: 700;
    margin-top: 4px;
    color: var(--text);
  }
  .metric-box .v.highlight {
    color: var(--accent);
  }
  .canvas-frame {
    background: #0b1020;
    border: 1px solid #1e293b;
    border-radius: 12px;
    padding: 12px;
    text-align: center;
    min-height: 320px;
    display: flex;
    align-items: center;
    justify-content: center;
  }
  .canvas-frame img {
    max-width: 100%;
    border-radius: 8px;
  }
  .prob-bars {
    margin-top: 16px;
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 10px;
  }
  .prob-pill {
    background: #0b1120;
    border: 1px solid #1e293b;
    border-radius: 8px;
    padding: 10px 12px;
  }
  .prob-pill .top {
    display: flex;
    justify-content: space-between;
    font-size: 12px;
    font-weight: 700;
    margin-bottom: 6px;
  }
  .bar-track {
    height: 6px;
    background: #1e293b;
    border-radius: 999px;
    overflow: hidden;
  }
  .bar-fill {
    height: 100%;
    background: var(--accent);
  }
  hr.sep {
    border: none;
    border-top: 1px solid #1e293b;
    margin: 16px 0;
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span class="badge">AstroHybrid v1.0</span>
    <div>
      <h1>FIRST Radio Quasar Morphology Classifier Studio</h1>
      <div class="sub">Fused 3-Layer CNN (1024-d) + 2D Gaussian Shape MLP (sigma_x, sigma_y, theta) | Checkpoint: GaussianOn_MinimumLoss_400epochs.pt</div>
    </div>
  </div>
  <div class="sub">Author: Umman Azan (Columbia University)</div>
</header>

<main>
  <section class="card">
    <h2>1. Real FIRST Survey Presets</h2>
    <div class="preset-grid">
      <button class="preset active" onclick="runSample('frii', this)">
        FRII Jet Double
        <span>RA 132.265, Dec +5.985</span>
      </button>
      <button class="preset" onclick="runSample('compact', this)">
        COMPACT Core
        <span>RA 147.239, Dec +8.918</span>
      </button>
      <button class="preset" onclick="runSample('extended', this)">
        EXTENDED Lobe
        <span>RA 220.853, Dec +9.463</span>
      </button>
      <button class="preset" onclick="runSample('faint', this)">
        FAINT Source
        <span>RA 185.035, Dec +15.275</span>
      </button>
    </div>

    <hr class="sep" />
    <h2>2. Inspect Local FITS Cutout</h2>
    <label for="fitsFile">Upload any FIRST/VLASS .fits cutout:</label>
    <input type="file" id="fitsFile" accept=".fits,.fit" />
    <label for="normSelect">CNN Input Normalization:</label>
    <select id="normSelect">
      <option value="none" selected>none (Pretrained Checkpoint Default)</option>
      <option value="asinh">asinh (High Dynamic Range Scaling)</option>
      <option value="minmax">minmax ([0, 1] Scaling)</option>
      <option value="zscore">zscore (Zero-Mean Unit-Std)</option>
    </select>
    <button class="btn-primary" onclick="runUpload()">Classify Uploaded FITS</button>

    <hr class="sep" />
    <h2>3. Live STScI FIRST Query (RA/Dec)</h2>
    <label for="raInput">Right Ascension (J2000 Degrees):</label>
    <input type="number" id="raInput" step="0.0001" value="132.2650" />
    <label for="decInput">Declination (J2000 Degrees):</label>
    <input type="number" id="decInput" step="0.0001" value="5.9850" />
    <button class="btn-primary" onclick="runRaDec()">Download & Classify from STScI</button>
  </section>

  <section class="card">
    <h2>Live Telemetry & Morphology Diagnostics</h2>
    <div class="metrics-row">
      <div class="metric-box">
        <div class="k">Predicted Class</div>
        <div class="v highlight" id="mPred">FRII</div>
      </div>
      <div class="metric-box">
        <div class="k">Confidence</div>
        <div class="v" id="mConf">100.0%</div>
      </div>
      <div class="metric-box">
        <div class="k">Gaussian (sigma_x, sigma_y)</div>
        <div class="v" id="mSigma">--</div>
      </div>
      <div class="metric-box">
        <div class="k">Position Angle (theta)</div>
        <div class="v" id="mTheta">--</div>
      </div>
    </div>

    <div class="canvas-frame" id="canvasBox">
      <div class="sub">Loading diagnostic visualization...</div>
    </div>

    <div class="prob-bars" id="probGrid"></div>
  </section>
</main>

<script>
async function updateUI(res) {
  document.getElementById('mPred').textContent = res.predicted;
  document.getElementById('mConf').textContent = (res.confidence * 100).toFixed(2) + '%';
  document.getElementById('mSigma').textContent = res.gaussian.sigma_x.toFixed(2) + ' px, ' + res.gaussian.sigma_y.toFixed(2) + ' px';
  document.getElementById('mTheta').textContent = res.gaussian.theta.toFixed(3) + ' rad';
  document.getElementById('canvasBox').innerHTML = '<img src="data:image/png;base64,' + res.diagnostic_png + '" alt="Diagnostic Plot" />';

  const grid = document.getElementById('probGrid');
  grid.innerHTML = '';
  for (const [cls, p] of Object.entries(res.probabilities)) {
    const pct = (p * 100).toFixed(2);
    const pill = document.createElement('div');
    pill.className = 'prob-pill';
    pill.innerHTML = `
      <div class="top"><span>${cls}</span><span>${pct}%</span></div>
      <div class="bar-track"><div class="bar-fill" style="width:${Math.max(1, p*100)}%"></div></div>
    `;
    grid.appendChild(pill);
  }
}

async function runSample(name, btn) {
  document.querySelectorAll('button.preset').forEach(b => b.classList.remove('active'));
  if (btn) btn.classList.add('active');
  const norm = document.getElementById('normSelect').value;
  const r = await fetch(`/api/predict_sample?sample=${encodeURIComponent(name)}&normalize=${encodeURIComponent(norm)}`);
  const data = await r.json();
  if (data.error) { alert(data.error); return; }
  updateUI(data);
}

async function runUpload() {
  const input = document.getElementById('fitsFile');
  if (!input.files.length) { alert('Select a .fits file first.'); return; }
  const file = input.files[0];
  const buf = await file.arrayBuffer();
  const norm = document.getElementById('normSelect').value;
  const r = await fetch(`/api/predict_upload?normalize=${encodeURIComponent(norm)}`, {
    method: 'POST',
    body: buf
  });
  const data = await r.json();
  if (data.error) { alert(data.error); return; }
  updateUI(data);
}

async function runRaDec() {
  const ra = document.getElementById('raInput').value;
  const dec = document.getElementById('decInput').value;
  const norm = document.getElementById('normSelect').value;
  document.getElementById('canvasBox').innerHTML = '<div class="sub">Querying STScI FIRST cutout server...</div>';
  const r = await fetch(`/api/predict_radec?ra=${encodeURIComponent(ra)}&dec=${encodeURIComponent(dec)}&normalize=${encodeURIComponent(norm)}`);
  const data = await r.json();
  if (data.error) {
    document.getElementById('canvasBox').innerHTML = '<div class="sub">' + data.error + '</div>';
    return;
  }
  updateUI(data);
}

window.addEventListener('DOMContentLoaded', () => runSample('frii', document.querySelector('button.preset')));
</script>
</body>
</html>
"""


class DashboardHandler(BaseHTTPRequestHandler):
    model = None
    downloader = FITSDownloader()

    def _send_json(self, payload, status=200):
        raw = json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _evaluate_fits(self, fits_path, normalize_mode="none", fallback_ra=None, fallback_dec=None):
        if DashboardHandler.model is None:
            DashboardHandler.model = load_trained_model(DEFAULT_MODEL_PATH, device="cpu")
        ra, dec = extract_ra_dec_from_fits(fits_path, fallback_ra=fallback_ra, fallback_dec=fallback_dec)
        pred, probs = predict_single(
            DEFAULT_MODEL_PATH,
            fits_path,
            normalize_mode=normalize_mode,
            model=DashboardHandler.model,
        )
        try:
            ra_fmt = f"{float(ra):.3f}"
            dec_fmt = f"{float(dec):.3f}"
        except Exception:
            ra_fmt, dec_fmt = str(ra), str(dec)
        b64_png, gauss_info = render_diagnostic_card_base64(fits_path, pred, probs, ra_fmt, dec_fmt)
        return {
            "predicted": pred,
            "confidence": float(probs.max()),
            "probabilities": {lbl: float(p) for lbl, p in zip(LABELS, probs)},
            "ra": ra_fmt,
            "dec": dec_fmt,
            "gaussian": gauss_info,
            "diagnostic_png": b64_png,
        }

    def do_GET(self):
        parsed = urlparse(self.path)
        if parsed.path == "/" or parsed.path == "/index.html":
            raw = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/predict_sample":
            qs = parse_qs(parsed.query)
            sample = qs.get("sample", ["frii"])[0].lower()
            norm = qs.get("normalize", ["none"])[0]
            fits_path = os.path.join(SAMPLE_DIR, f"sample_{sample}.fits")
            if not os.path.exists(fits_path):
                self._send_json({"error": f"Sample not found: {sample}"}, status=404)
                return
            self._send_json(self._evaluate_fits(fits_path, normalize_mode=norm))
            return

        if parsed.path == "/api/predict_radec":
            qs = parse_qs(parsed.query)
            try:
                ra = float(qs.get("ra", ["132.265"])[0])
                dec = float(qs.get("dec", ["5.985"])[0])
                norm = qs.get("normalize", ["none"])[0]
                out_dir = os.path.join(REPO_DIR, "outputs")
                fits_path, _ = DashboardHandler.downloader.download_single(ra, dec, out_dir)
                self._send_json(self._evaluate_fits(fits_path, normalize_mode=norm, fallback_ra=ra, fallback_dec=dec))
            except Exception as e:
                self._send_json({"error": f"Live FIRST query failed: {e}"}, status=500)
            return

        self.send_error(404)

    def do_POST(self):
        parsed = urlparse(self.path)
        if parsed.path == "/api/predict_upload":
            qs = parse_qs(parsed.query)
            norm = qs.get("normalize", ["none"])[0]
            length = int(self.headers.get("Content-Length", "0"))
            body = self.rfile.read(length)
            with tempfile.NamedTemporaryFile(suffix=".fits", delete=False) as tmp:
                tmp.write(body)
                tmp_path = tmp.name
            try:
                res = self._evaluate_fits(tmp_path, normalize_mode=norm)
                self._send_json(res)
            except Exception as e:
                self._send_json({"error": f"Failed to parse FITS file: {e}"}, status=400)
            finally:
                if os.path.exists(tmp_path):
                    os.remove(tmp_path)
            return
        self.send_error(404)

    def log_message(self, format, *args):
        return


def main():
    parser = argparse.ArgumentParser(description="AstroHybrid Browser Studio & Asset Generator")
    parser.add_argument("--port", type=int, default=8765, help="Local port for browser studio (default: 8765)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser tab")
    parser.add_argument("--generate-assets", action="store_true", help="Generate static PNG showcase assets into assets/ and exit")
    args = parser.parse_args()

    if args.generate_assets:
        generate_readme_assets()
        return

    DashboardHandler.model = load_trained_model(DEFAULT_MODEL_PATH, device="cpu")
    server = HTTPServer(("127.0.0.1", args.port), DashboardHandler)
    url = f"http://127.0.0.1:{args.port}"
    print(f"[INFO] AstroHybrid Studio running at {url}")
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[INFO] Shutting down studio.")
        server.server_close()


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Render 1080x1920 30fps Tactical Animated Map Battle YouTube Shorts.

Uses:
  - Procedural hillshaded green/mountain relief terrain map (NumPy + Pillow)
  - High-DPI HTML5 / SVG / Canvas rendering via headless Chromium (Playwright)
  - Deterministic frame-by-frame animation locked to `output/timings.json`
  - NumPy/SciPy audio mixer combining `voiceover.wav`, timed war SFX, and
    low (-24dB) suspense orchestral drone bed
  - FFmpeg H.264 + AAC muxing into `output/final_map_short.mp4`
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import math
import os
import shutil
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parent
STORYBOARD_PATH = ROOT / "storyboard.json"
OUT_DIR = ROOT / "output"
SFX_DIR = ROOT / "assets" / "sfx"
MAPS_DIR = ROOT / "assets" / "maps"

AUDIO_SR = 44100


# ---------------------------------------------------------------------------
# 1. Procedural Relief Terrain Map Generator (Kings & Generals aesthetic)
# ---------------------------------------------------------------------------

def _upsample_noise(rng: np.random.Generator, gh: int, gw: int, h: int, w: int) -> np.ndarray:
    grid = rng.uniform(0.0, 1.0, (gh, gw)).astype(np.float32)
    img = Image.fromarray((grid * 255.0).astype(np.uint8), mode="L")
    img = img.resize((w, h), resample=Image.Resampling.BICUBIC)
    return np.asarray(img, dtype=np.float32) / 255.0


def generate_relief_terrain(
    out_path: Path,
    width: int = 1080,
    height: int = 1920,
    seed: int = 1526,
    river_points: list[list[float]] | None = None,
) -> Path:
    """Create a rich textured green/mountain relief map background PNG/JPG."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    # Multi-octave smooth fBM heightfield
    fbm = np.zeros((height, width), dtype=np.float32)
    octaves = [
        (4, 7, 0.42),
        (9, 15, 0.28),
        (20, 34, 0.16),
        (44, 76, 0.09),
        (96, 168, 0.05),
    ]
    for gw, gh, amp in octaves:
        fbm += amp * _upsample_noise(rng, gh, gw, height, width)

    yy, xx = np.mgrid[0:height, 0:width].astype(np.float32)
    nx = xx / width
    ny = yy / height

    # Shivalik / Himalayan foothills rising in the upper-right / far north
    ne_ridge = np.clip((nx * 0.72 + (1.0 - ny) * 1.15 - 0.88) * 1.9, 0.0, 1.0) ** 1.55
    north_belt = np.clip((0.30 - ny) * 3.1, 0.0, 1.0) ** 1.35 * 0.55

    # Subtle Aravalli ridge spurs near SW of Delhi
    aravalli_dist = ((nx - 0.22) * 1.25) ** 2 + ((ny - 0.68) * 1.05) ** 2
    aravalli = np.exp(-aravalli_dist * 10.5) * 0.36

    # Slight dusty western edge toward Rajputana / Thar fringe
    west_dry = np.clip((0.34 - nx) * 2.5, 0.0, 1.0) ** 1.4

    elevation = np.clip(fbm * 0.42 + ne_ridge * 0.78 + north_belt + aravalli, 0.0, 1.25)

    # Carve subtle river valley depression along Yamuna coordinates
    river_mask = np.zeros((height, width), dtype=np.float32)
    if river_points and len(river_points) >= 2:
        rm_img = Image.new("L", (width, height), 0)
        draw = ImageDraw.Draw(rm_img)
        pts = [(float(p[0]), float(p[1])) for p in river_points]
        draw.line(pts, fill=255, width=78, joint="curve")
        rm_img = rm_img.filter(ImageFilter.GaussianBlur(radius=28))
        river_mask = np.asarray(rm_img, dtype=np.float32) / 255.0
        elevation = np.clip(elevation - river_mask * 0.22, 0.0, 1.25)

    # Compute directional hillshade (warm northwest sunlight)
    gy, gx = np.gradient(elevation * 14.0)
    # Normal vector
    nz = np.ones_like(gx)
    norm = np.sqrt(gx * gx + gy * gy + nz * nz) + 1e-6
    lx, ly, lz = -0.58, -0.52, 0.63
    shade = np.clip((-gx * lx - gy * ly + nz * lz) / norm, 0.22, 1.18)

    # Rich documentary color ramp (Kings & Generals warm olive-moss -> ochre hills -> dusty stone)
    # Low plain: lush olive/sage green
    r = 66.0 + 38.0 * np.clip(fbm * 1.1, 0.0, 1.0)
    g = 86.0 + 36.0 * np.clip(fbm * 1.05, 0.0, 1.0)
    b = 54.0 + 22.0 * np.clip(fbm * 0.9, 0.0, 1.0)

    # River floodplain slightly richer emerald green
    r = r * (1.0 - 0.16 * river_mask) + 52.0 * (0.16 * river_mask)
    g = g * (1.0 - 0.18 * river_mask) + 104.0 * (0.18 * river_mask)
    b = b * (1.0 - 0.15 * river_mask) + 64.0 * (0.15 * river_mask)

    # Western arid sandy warmth
    w_blend = west_dry * 0.48
    r = r * (1.0 - w_blend) + 132.0 * w_blend
    g = g * (1.0 - w_blend) + 114.0 * w_blend
    b = b * (1.0 - w_blend) + 78.0 * w_blend

    # Highlands: warm umber -> stone ochre
    h_blend = np.clip((elevation - 0.42) * 1.9, 0.0, 1.0)
    r = r * (1.0 - h_blend) + 124.0 * h_blend
    g = g * (1.0 - h_blend) + 104.0 * h_blend
    b = b * (1.0 - h_blend) + 74.0 * h_blend

    # High Himalayan peaks hint
    p_blend = np.clip((elevation - 0.80) * 2.5, 0.0, 0.65)
    r = r * (1.0 - p_blend) + 188.0 * p_blend
    g = g * (1.0 - p_blend) + 178.0 * p_blend
    b = b * (1.0 - p_blend) + 158.0 * p_blend

    # Subtle elevation contour bands
    contour = np.abs(np.sin(elevation * 48.0))
    contour_line = np.clip((0.06 - contour) / 0.06, 0.0, 1.0) * 0.12
    shade = shade * (1.0 - contour_line)

    # Fine parchment paper grain
    grain = rng.normal(0.0, 5.2, (height, width)).astype(np.float32)

    # Apply directional lighting & warm vintage tint
    r = r * (0.58 + 0.56 * shade) + grain
    g = g * (0.58 + 0.54 * shade) + grain * 0.9
    b = b * (0.56 + 0.48 * shade) + grain * 0.7

    # Atmospheric radial vignette (edges darkened for center drama)
    vx = (nx - 0.5) * 1.95
    vy = (ny - 0.48) * 1.75
    vig = np.clip(1.0 - 0.38 * (vx * vx + vy * vy) ** 1.25, 0.36, 1.0)
    r *= vig
    g *= vig
    b *= vig

    rgb = np.stack([np.clip(r, 0, 255), np.clip(g, 0, 255), np.clip(b, 0, 255)], axis=-1).astype(np.uint8)
    img = Image.fromarray(rgb, mode="RGB")

    # Faint antique cartographic graticule grid
    draw = ImageDraw.Draw(img, "RGBA")
    for x in range(90, width, 150):
        draw.line([(x, 0), (x, height)], fill=(232, 210, 165, 22), width=1)
    for y in range(120, height, 180):
        draw.line([(0, y), (width, y)], fill=(232, 210, 165, 22), width=1)

    img.save(out_path, quality=94)
    print(f"[MAP] Generated relief terrain {out_path} ({width}x{height})")
    return out_path


# ---------------------------------------------------------------------------
# 2. Image / Asset Data URI Helpers
# ---------------------------------------------------------------------------

def _to_data_uri(path: Path) -> str:
    if not path.exists():
        return ""
    ext = path.suffix.lower().lstrip(".")
    mime = "image/jpeg" if ext in ("jpg", "jpeg") else f"image/{ext}"
    b64 = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{b64}"


def _prepare_embedded_assets(storyboard: dict[str, Any], terrain_path: Path) -> dict[str, str]:
    assets: dict[str, str] = {"__terrain__": _to_data_uri(terrain_path)}
    parchment_path = ROOT / "assets" / "images" / "parchment_bg.jpg"
    if parchment_path.exists():
        assets["__parchment__"] = _to_data_uri(parchment_path)

    for cmd in storyboard.get("map_config", {}).get("commanders", {}).values():
        p = cmd.get("portrait")
        if p and p not in assets:
            assets[p] = _to_data_uri(ROOT / p)

    for scene in storyboard.get("scenes", []):
        img_rel = scene.get("image")
        if img_rel and img_rel not in assets:
            assets[img_rel] = _to_data_uri(ROOT / img_rel)
        bg_rel = scene.get("background_image")
        if bg_rel and bg_rel not in assets:
            assets[bg_rel] = _to_data_uri(ROOT / bg_rel)

    return assets


# ---------------------------------------------------------------------------
# 3. Audio Mixer (Voiceover + Timed War SFX + -24dB Ducked Ambient Drone)
# ---------------------------------------------------------------------------

def _load_wav_mono_44k(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as wf:
        n_ch = wf.getnchannels()
        sw = wf.getsampwidth()
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    if sw == 2:
        arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    elif sw == 1:
        arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:
        raise ValueError(f"Unsupported sample width {sw} in {path}")
    if n_ch > 1:
        arr = arr.reshape(-1, n_ch).mean(axis=1)
    if sr != AUDIO_SR:
        new_len = int(round(len(arr) * AUDIO_SR / sr))
        arr = np.interp(
            np.linspace(0.0, 1.0, new_len, endpoint=False),
            np.linspace(0.0, 1.0, len(arr), endpoint=False),
            arr,
        ).astype(np.float32)
    return arr


def _write_wav_mono_44k(path: Path, samples: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    pcm = (np.clip(samples, -0.99, 0.99) * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(AUDIO_SR)
        wf.writeframes(pcm.tobytes())


def mix_audio(storyboard: dict[str, Any], timings: dict[str, Any], out_wav: Path) -> Path:
    total_dur = float(timings["total_duration"])
    total_n = int(round(total_dur * AUDIO_SR))
    mix = np.zeros(total_n, dtype=np.float32)

    # Voiceover stem
    vo_path = ROOT / timings["voiceover_wav"]
    vo = _load_wav_mono_44k(vo_path)
    n_vo = min(len(vo), total_n)
    mix[:n_vo] += vo[:n_vo] * 1.0

    # Ambient drone bed (-24dB base with subtle ducking under active speech)
    drone_path = SFX_DIR / "ambient_drone.wav"
    if drone_path.exists():
        drone = _load_wav_mono_44k(drone_path)
        if len(drone) < total_n:
            reps = (total_n // len(drone)) + 1
            drone = np.tile(drone, reps)
        drone = drone[:total_n].copy()

        # Envelope follower for gentle speech ducking
        env_win = int(0.18 * AUDIO_SR)
        vo_abs = np.abs(np.pad(vo[:n_vo], (0, total_n - n_vo)))
        kernel = np.ones(env_win, dtype=np.float32) / env_win
        speech_env = np.convolve(vo_abs, kernel, mode="same")
        duck = np.where(speech_env > 0.015, 0.68, 1.05).astype(np.float32)
        duck = np.convolve(duck, np.ones(int(0.25 * AUDIO_SR), dtype=np.float32) / int(0.25 * AUDIO_SR), mode="same")

        # Gentle fade-in / fade-out
        fade = min(int(1.2 * AUDIO_SR), total_n // 4)
        drone[:fade] *= np.linspace(0.0, 1.0, fade)
        drone[-fade:] *= np.linspace(1.0, 0.0, fade)
        mix += drone * duck

    # Timed SFX cues locked to each scene's real start timestamp
    sfx_cache: dict[str, np.ndarray] = {}
    scenes_by_id = {s["id"]: s for s in storyboard["scenes"]}
    for st in timings["scenes"]:
        scene = scenes_by_id.get(st["id"], {})
        for cue in scene.get("sfx", []):
            name = cue["name"]
            if name not in sfx_cache:
                p = SFX_DIR / f"{name}.wav"
                if p.exists():
                    sfx_cache[name] = _load_wav_mono_44k(p)
                else:
                    print(f"[MIX] Warning: SFX not found: {p}")
                    continue
            clip = sfx_cache[name]
            gain = 10.0 ** (float(cue.get("gain_db", -5.0)) / 20.0)
            onset = int(round((float(st["start"]) + float(cue.get("at", 0.0))) * AUDIO_SR))
            if onset < 0 or onset >= total_n:
                continue
            end = min(total_n, onset + len(clip))
            mix[onset:end] += clip[: end - onset] * gain

    # Soft cinema limiter so transients never digitally clip
    peak = float(np.max(np.abs(mix)))
    if peak > 0.92:
        mix = np.tanh(mix * (0.98 / max(peak, 1e-5)) * 1.12) * 0.94

    _write_wav_mono_44k(out_wav, mix)
    print(f"[MIX] Saved {out_wav} ({total_dur:.2f}s)")
    return out_wav


# ---------------------------------------------------------------------------
# 4. HTML5 / SVG / Canvas Multi-Layout Stage Template
# ---------------------------------------------------------------------------

def build_html_stage(storyboard: dict[str, Any], timings: dict[str, Any], assets: dict[str, str]) -> str:
    data_payload = json.dumps(
        {
            "storyboard": storyboard,
            "timings": timings,
            "assets": assets,
        },
        ensure_ascii=False,
    )

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=1080, initial-scale=1.0" />
<title>Tactical Map Short Stage</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  html, body {{
    width: 1080px;
    height: 1920px;
    overflow: hidden;
    background: #0c0d10;
    font-family: "Liberation Sans", "DejaVu Sans", Arial, sans-serif;
    -webkit-font-smoothing: antialiased;
  }}
  #stage {{
    position: relative;
    width: 1080px;
    height: 1920px;
    overflow: hidden;
    background: #141712;
  }}
  .layer {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    opacity: 0;
    pointer-events: none;
  }}
  .serif {{
    font-family: "Liberation Serif", "DejaVu Serif", Georgia, "Times New Roman", serif;
  }}
  /* Top Studio Header (Safe Zone) */
  #hud-top {{
    position: absolute;
    top: 0; left: 0; right: 0;
    padding: 76px 52px 26px;
    z-index: 60;
    background: linear-gradient(180deg, rgba(8,9,11,0.78) 0%, rgba(8,9,11,0.35) 65%, rgba(8,9,11,0) 100%);
    pointer-events: none;
  }}
  #progress-track {{
    width: 100%;
    height: 5px;
    background: rgba(255,255,255,0.18);
    border-radius: 99px;
    overflow: hidden;
    margin-bottom: 20px;
  }}
  #progress-fill {{
    width: 0%;
    height: 100%;
    background: linear-gradient(90deg, #e03e36, #f5b041);
    box-shadow: 0 0 12px rgba(245,176,65,0.85);
  }}
  #top-row {{
    display: flex;
    align-items: center;
    justify-content: space-between;
  }}
  .episode-pill {{
    display: inline-flex;
    align-items: center;
    gap: 12px;
    padding: 10px 22px;
    background: rgba(14, 15, 19, 0.82);
    border: 1.5px solid rgba(245, 176, 65, 0.55);
    border-radius: 999px;
    color: #f7e4b6;
    font-size: 22px;
    font-weight: 700;
    letter-spacing: 2.5px;
    text-transform: uppercase;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }}
  .pulse-dot {{
    width: 11px;
    height: 11px;
    border-radius: 50%;
    background: #e74c3c;
    box-shadow: 0 0 12px #e74c3c;
  }}
  #scene-badge {{
    padding: 9px 20px;
    background: rgba(168, 36, 30, 0.9);
    border: 1px solid rgba(245,176,65,0.65);
    border-radius: 8px;
    color: #fff6df;
    font-size: 21px;
    font-weight: 800;
    letter-spacing: 2px;
    text-transform: uppercase;
    box-shadow: 0 6px 20px rgba(0,0,0,0.45);
  }}

  /* Lower-Third Documentary Captions (Safe above YouTube Shorts UI) */
  #caption-wrap {{
    position: absolute;
    left: 52px;
    right: 52px;
    bottom: 240px;
    z-index: 65;
    pointer-events: none;
  }}
  #caption-card {{
    position: relative;
    background: linear-gradient(135deg, rgba(11, 13, 17, 0.90), rgba(21, 19, 17, 0.86));
    border-left: 7px solid #f5b041;
    border-top: 1px solid rgba(245, 176, 65, 0.28);
    border-right: 1px solid rgba(255,255,255,0.08);
    border-bottom: 1px solid rgba(255,255,255,0.08);
    border-radius: 10px 18px 18px 10px;
    padding: 26px 32px;
    box-shadow: 0 18px 46px rgba(0,0,0,0.68);
  }}
  #caption-text {{
    color: #f8f4ea;
    font-size: 40px;
    line-height: 1.28;
    font-weight: 800;
    letter-spacing: 0.3px;
    text-shadow: 0 2px 8px rgba(0,0,0,0.65);
  }}
  #caption-text .hl {{
    color: #f7c24e;
    text-shadow: 0 0 18px rgba(247, 194, 78, 0.35);
  }}
  #caption-text .hl-red {{
    color: #ff6b57;
    text-shadow: 0 0 18px rgba(255, 107, 87, 0.40);
  }}
  #caption-sub {{
    margin-top: 10px;
    color: #c9b998;
    font-size: 20px;
    font-weight: 600;
    letter-spacing: 2px;
    text-transform: uppercase;
  }}

  /* Global subtle vignette + letterbox framing */
  #vignette {{
    position: absolute;
    inset: 0;
    z-index: 50;
    pointer-events: none;
    background: radial-gradient(ellipse at 50% 46%, rgba(0,0,0,0) 46%, rgba(5,6,8,0.42) 82%, rgba(4,4,6,0.78) 100%);
  }}
  #flash-overlay {{
    position: absolute;
    inset: 0;
    z-index: 55;
    background: #fff1cf;
    opacity: 0;
    pointer-events: none;
  }}

  /* MAP LAYOUT */
  #map-viewport {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    transform-origin: 0 0;
    will-change: transform;
  }}
  #map-bg-img {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    object-fit: cover;
  }}
  #map-svg {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    overflow: visible;
  }}
  #map-compass {{
    position: absolute;
    right: 48px;
    top: 210px;
    width: 118px;
    height: 118px;
    opacity: 0.86;
    z-index: 45;
  }}
  #map-scale {{
    position: absolute;
    left: 52px;
    top: 226px;
    z-index: 45;
    background: rgba(12, 14, 12, 0.72);
    border: 1px solid rgba(245, 176, 65, 0.42);
    border-radius: 6px;
    padding: 8px 16px;
    color: #ead8b0;
    font-size: 18px;
    font-weight: 700;
    letter-spacing: 2px;
  }}

  /* CLASH CARD LAYOUT */
  #layer-clash {{
    background: #0e1014;
  }}
  .clash-half {{
    position: absolute;
    left: 0; right: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    padding: 20px 60px;
  }}
  #clash-top {{
    top: 0;
    height: 830px;
    background: radial-gradient(circle at 50% 42%, rgba(168, 34, 28, 0.92), rgba(44, 10, 12, 0.98) 72%);
    clip-path: polygon(0 0, 100% 0, 100% 87%, 0 100%);
    padding-top: 165px;
    padding-bottom: 92px;
  }}
  #clash-bottom {{
    bottom: 0;
    height: 1190px;
    background: radial-gradient(circle at 50% 45%, rgba(19, 98, 92, 0.92), rgba(9, 28, 34, 0.99) 72%);
    clip-path: polygon(0 9%, 100% 0, 100% 100%, 0 100%);
    padding-top: 112px;
    padding-bottom: 478px;
  }}
  .clash-portrait-ring {{
    width: 206px;
    height: 206px;
    border-radius: 50%;
    padding: 8px;
    background: linear-gradient(135deg, #f9d478, #c98a22);
    box-shadow: 0 16px 42px rgba(0,0,0,0.65), 0 0 38px rgba(245,176,65,0.4);
    margin-bottom: 16px;
  }}
  .clash-portrait-ring.teal {{
    background: linear-gradient(135deg, #6df0d2, #178577);
    box-shadow: 0 16px 42px rgba(0,0,0,0.65), 0 0 38px rgba(82,229,197,0.4);
  }}
  .clash-portrait-ring img {{
    width: 100%;
    height: 100%;
    object-fit: cover;
    border-radius: 50%;
    border: 4px solid #120f0d;
  }}
  .clash-name {{
    font-size: 46px;
    font-weight: 800;
    letter-spacing: 3px;
    color: #fff6e0;
    text-transform: uppercase;
    text-shadow: 0 4px 16px rgba(0,0,0,0.7);
  }}
  .clash-role {{
    font-size: 20px;
    letter-spacing: 3px;
    color: #f3c86f;
    text-transform: uppercase;
    margin-top: 5px;
    margin-bottom: 12px;
    font-weight: 700;
  }}
  .clash-role.teal {{ color: #74edd2; }}
  .clash-stat-num {{
    font-size: 72px;
    font-weight: 900;
    color: #ffffff;
    line-height: 1.0;
    text-shadow: 0 6px 24px rgba(0,0,0,0.75);
  }}
  .clash-stat-sub {{
    font-size: 22px;
    color: rgba(255,244,220,0.90);
    margin-top: 8px;
    font-weight: 600;
    letter-spacing: 0.6px;
    text-align: center;
  }}
  .clash-bar-bg {{
    width: 660px;
    height: 15px;
    background: rgba(0,0,0,0.45);
    border-radius: 99px;
    overflow: hidden;
    margin-top: 14px;
    border: 1px solid rgba(255,255,255,0.16);
  }}
  .clash-bar-fill {{
    height: 100%;
    border-radius: 99px;
  }}
  #clash-slash {{
    position: absolute;
    left: -80px; right: -80px;
    top: 774px;
    height: 11px;
    background: linear-gradient(90deg, transparent, #f5b041, #fff6d1, #f5b041, transparent);
    transform: rotate(-5.7deg);
    box-shadow: 0 0 32px rgba(245,176,65,0.9);
    z-index: 12;
  }}
  #clash-vs {{
    position: absolute;
    left: 50%;
    top: 780px;
    width: 112px;
    height: 112px;
    margin-left: -56px;
    margin-top: -56px;
    border-radius: 50%;
    background: radial-gradient(circle, #2b1d12 0%, #120d0a 100%);
    border: 5px solid #f5b041;
    box-shadow: 0 0 40px rgba(245,176,65,0.75), 0 12px 30px rgba(0,0,0,0.8);
    display: flex;
    align-items: center;
    justify-content: center;
    color: #ffe399;
    font-size: 42px;
    font-weight: 900;
    letter-spacing: 2px;
    z-index: 15;
  }}

  /* PARCHMENT CHRONICLE LAYOUT */
  #layer-parchment {{
    background: #17120c;
  }}
  #parchment-peek {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    object-fit: cover;
    opacity: 0.25;
    filter: sepia(0.6) contrast(1.1);
  }}
  #parchment-sheet {{
    position: absolute;
    left: 56px;
    right: 56px;
    top: 195px;
    bottom: 430px;
    border-radius: 16px;
    overflow: hidden;
    box-shadow: 0 32px 84px rgba(0,0,0,0.88), inset 0 0 0 3px rgba(109, 71, 31, 0.55);
    border: 4px solid #7d5324;
  }}
  #parchment-tex {{
    position: absolute;
    inset: 0;
    width: 100%;
    height: 100%;
    object-fit: cover;
  }}
  #parchment-inner {{
    position: relative;
    z-index: 2;
    padding: 58px 54px;
    height: 100%;
    display: flex;
    flex-direction: column;
    align-items: center;
    text-align: center;
  }}
  .wax-seal {{
    width: 118px;
    height: 118px;
    border-radius: 50%;
    background: radial-gradient(circle at 35% 32%, #d13f32, #7a1410 74%, #490907 100%);
    border: 3px solid #f0be67;
    box-shadow: 0 10px 26px rgba(50,12,8,0.55), inset 0 2px 8px rgba(255,190,150,0.3);
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    color: #ffe8b5;
    margin-bottom: 24px;
  }}
  .wax-seal-year {{
    font-size: 32px;
    font-weight: 900;
    line-height: 1;
    letter-spacing: 1px;
  }}
  .wax-seal-sub {{
    font-size: 13px;
    font-weight: 700;
    letter-spacing: 2px;
    margin-top: 4px;
    opacity: 0.9;
  }}
  #parchment-kicker {{
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 4px;
    color: #7c2419;
    text-transform: uppercase;
    margin-bottom: 14px;
  }}
  #parchment-heading {{
    font-size: 56px;
    line-height: 1.12;
    font-weight: 900;
    color: #26160a;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 22px;
  }}
  .parchment-rule {{
    width: 72%;
    height: 3px;
    background: linear-gradient(90deg, transparent, #7c2419, #b5832c, #7c2419, transparent);
    margin-bottom: 34px;
  }}
  #parchment-points {{
    width: 100%;
    display: flex;
    flex-direction: column;
    gap: 24px;
    text-align: left;
    margin-top: 8px;
  }}
  .p-point {{
    display: flex;
    align-items: flex-start;
    gap: 22px;
    background: rgba(65, 38, 16, 0.08);
    border-left: 5px solid #8a2419;
    padding: 22px 26px;
    border-radius: 0 12px 12px 0;
  }}
  .p-num {{
    min-width: 52px;
    height: 52px;
    border-radius: 50%;
    background: #2b1a0c;
    color: #f4c668;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 24px;
    font-weight: 900;
    border: 2px solid #b5832c;
  }}
  .p-title {{
    font-size: 31px;
    font-weight: 900;
    color: #2a170a;
    line-height: 1.18;
  }}
  .p-desc {{
    font-size: 24px;
    font-weight: 600;
    color: #4f3119;
    margin-top: 6px;
    line-height: 1.32;
  }}
  #parchment-footer {{
    margin-top: auto;
    padding-top: 22px;
    font-size: 22px;
    font-weight: 800;
    letter-spacing: 3px;
    color: #70411a;
    text-transform: uppercase;
  }}

  /* ARCHIVAL ZOOM LAYOUT */
  #layer-archival {{
    background: #0a0908;
    overflow: hidden;
  }}
  #archival-img {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    object-fit: cover;
    transform-origin: 50% 48%;
    filter: contrast(1.08) saturate(1.12);
    will-change: transform;
  }}
  #archival-shade {{
    position: absolute;
    inset: 0;
    background: linear-gradient(
      180deg,
      rgba(8,8,10,0.62) 0%,
      rgba(8,8,10,0.08) 28%,
      rgba(8,8,10,0.10) 60%,
      rgba(8,8,10,0.84) 100%
    );
  }}
  #archival-callout {{
    position: absolute;
    left: 60px;
    top: 215px;
    padding: 16px 28px;
    border-left: 5px solid #f5b041;
    background: rgba(12, 10, 8, 0.72);
    backdrop-filter: blur(4px);
    border-radius: 0 10px 10px 0;
    color: #fff3d4;
    z-index: 6;
  }}
  #archival-callout-tag {{
    font-size: 19px;
    letter-spacing: 3px;
    color: #f5b041;
    font-weight: 800;
    text-transform: uppercase;
  }}
  #archival-callout-title {{
    font-size: 40px;
    font-weight: 900;
    margin-top: 4px;
    text-shadow: 0 2px 12px rgba(0,0,0,0.8);
  }}
  #embers-canvas {{
    position: absolute;
    inset: 0;
    width: 1080px;
    height: 1920px;
    pointer-events: none;
    z-index: 5;
  }}
</style>
</head>
<body>
<div id="stage">
  <!-- 1. TACTICAL MAP LAYER -->
  <div id="layer-map" class="layer">
    <div id="map-viewport">
      <img id="map-bg-img" alt="relief terrain" />
      <svg id="map-svg" viewBox="0 0 1080 1920" width="1080" height="1920">
        <defs>
          <filter id="glow-red" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="7" result="blur" />
            <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
          <filter id="glow-gold" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="6" result="blur" />
            <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
          <filter id="glow-teal" x="-40%" y="-40%" width="180%" height="180%">
            <feGaussianBlur stdDeviation="6" result="blur" />
            <feMerge><feMergeNode in="blur" /><feMergeNode in="SourceGraphic" /></feMerge>
          </filter>
          <filter id="shadow-text" x="-20%" y="-20%" width="140%" height="140%">
            <feDropShadow dx="0" dy="2" stdDeviation="3" flood-color="#000000" flood-opacity="0.92" />
          </filter>
          <radialGradient id="fire-grad" cx="50%" cy="50%" r="50%">
            <stop offset="0%" stop-color="#fff4a3" stop-opacity="1" />
            <stop offset="40%" stop-color="#ff8c1a" stop-opacity="0.95" />
            <stop offset="78%" stop-color="#cc2914" stop-opacity="0.6" />
            <stop offset="100%" stop-color="#400a06" stop-opacity="0" />
          </radialGradient>
          <clipPath id="clip-babur"><circle cx="0" cy="0" r="46" /></clipPath>
          <clipPath id="clip-lodi"><circle cx="0" cy="0" r="46" /></clipPath>
        </defs>
        <g id="g-regions"></g>
        <g id="g-river"></g>
        <g id="g-roads"></g>
        <g id="g-frontline"></g>
        <g id="g-barricade"></g>
        <g id="g-arrows"></g>
        <g id="g-cities"></g>
        <g id="g-zones"></g>
        <g id="g-cannons"></g>
        <g id="g-flags"></g>
        <g id="g-commanders"></g>
        <g id="g-map-labels"></g>
      </svg>
    </div>
    <div id="map-scale">NORTHERN INDIA • 1526</div>
    <svg id="map-compass" viewBox="0 0 120 120">
      <circle cx="60" cy="60" r="50" fill="rgba(12,14,12,0.72)" stroke="#e6c373" stroke-width="2" />
      <circle cx="60" cy="60" r="42" fill="none" stroke="rgba(230,195,115,0.35)" stroke-width="1" stroke-dasharray="4 4" />
      <polygon points="60,12 68,60 60,52 52,60" fill="#e03e36" stroke="#f5d07a" stroke-width="1" />
      <polygon points="60,108 68,60 60,68 52,60" fill="#cbb687" />
      <polygon points="108,60 60,52 68,60 60,68" fill="#cbb687" />
      <polygon points="12,60 60,52 52,60 60,68" fill="#cbb687" />
      <text x="60" y="34" text-anchor="middle" fill="#fff0c9" font-size="14" font-weight="800" class="serif">N</text>
    </svg>
  </div>

  <!-- 2. CLASH CARD LAYER -->
  <div id="layer-clash" class="layer">
    <div id="clash-top" class="clash-half">
      <div class="clash-portrait-ring"><img id="clash-p1" alt="commander 1" /></div>
      <div id="clash-n1" class="clash-name serif"></div>
      <div id="clash-r1" class="clash-role"></div>
      <div id="clash-s1" class="clash-stat-num"></div>
      <div id="clash-d1" class="clash-stat-sub"></div>
      <div class="clash-bar-bg"><div id="clash-b1" class="clash-bar-fill" style="background:linear-gradient(90deg,#e03e36,#f5b041);"></div></div>
    </div>
    <div id="clash-slash"></div>
    <div id="clash-vs" class="serif">VS</div>
    <div id="clash-bottom" class="clash-half">
      <div class="clash-portrait-ring teal"><img id="clash-p2" alt="commander 2" /></div>
      <div id="clash-n2" class="clash-name serif"></div>
      <div id="clash-r2" class="clash-role teal"></div>
      <div id="clash-s2" class="clash-stat-num"></div>
      <div id="clash-d2" class="clash-stat-sub"></div>
      <div class="clash-bar-bg"><div id="clash-b2" class="clash-bar-fill" style="background:linear-gradient(90deg,#16a085,#6df0d2);"></div></div>
    </div>
  </div>

  <!-- 3. PARCHMENT CHRONICLE LAYER -->
  <div id="layer-parchment" class="layer">
    <img id="parchment-peek" alt="map background" />
    <div id="parchment-sheet">
      <img id="parchment-tex" alt="aged parchment" />
      <div id="parchment-inner">
        <div class="wax-seal">
          <div id="p-year" class="wax-seal-year serif"></div>
          <div id="p-seal-sub" class="wax-seal-sub"></div>
        </div>
        <div id="parchment-kicker"></div>
        <div id="parchment-heading" class="serif"></div>
        <div class="parchment-rule"></div>
        <div id="parchment-points"></div>
        <div id="parchment-footer" class="serif"></div>
      </div>
    </div>
  </div>

  <!-- 4. ARCHIVAL ZOOM LAYER -->
  <div id="layer-archival" class="layer">
    <img id="archival-img" alt="historical painting" />
    <div id="archival-shade"></div>
    <canvas id="embers-canvas" width="1080" height="1920"></canvas>
    <div id="archival-callout">
      <div id="archival-callout-tag"></div>
      <div id="archival-callout-title" class="serif"></div>
    </div>
  </div>

  <!-- GLOBAL OVERLAYS -->
  <div id="vignette"></div>
  <div id="flash-overlay"></div>

  <!-- TOP HUD -->
  <div id="hud-top">
    <div id="progress-track"><div id="progress-fill"></div></div>
    <div id="top-row">
      <div class="episode-pill"><span class="pulse-dot"></span><span id="ep-tag"></span></div>
      <div id="scene-badge"></div>
    </div>
  </div>

  <!-- LOWER-THIRD CAPTIONS -->
  <div id="caption-wrap">
    <div id="caption-card">
      <div id="caption-text"></div>
      <div id="caption-sub"></div>
    </div>
  </div>
</div>

<script>
const DATA = {data_payload};
const SB = DATA.storyboard;
const TM = DATA.timings;
const ASSETS = DATA.assets;
const MAP = SB.map_config || {{}};
const CMD = MAP.commanders || {{}};
const SVG_NS = "http://www.w3.org/2000/svg";

// Deterministic pseudo-random helper
function hashRand(i) {{
  const s = Math.sin(i * 127.1 + 311.7) * 43758.5453123;
  return s - Math.floor(s);
}}
function clamp(v, a, b) {{ return Math.max(a, Math.min(b, v)); }}
function lerp(a, b, t) {{ return a + (b - a) * t; }}
function easeInOutCubic(t) {{
  t = clamp(t, 0, 1);
  return t < 0.5 ? 4*t*t*t : 1 - Math.pow(-2*t + 2, 3)/2;
}}
function easeOutCubic(t) {{
  t = clamp(t, 0, 1);
  return 1 - Math.pow(1 - t, 3);
}}
function svgEl(tag, attrs={{}}) {{
  const el = document.createElementNS(SVG_NS, tag);
  for (const [k, v] of Object.entries(attrs)) el.setAttribute(k, String(v));
  return el;
}}

// Initialize static assets & DOM
document.getElementById("map-bg-img").src = ASSETS["__terrain__"] || "";
document.getElementById("parchment-peek").src = ASSETS["__terrain__"] || "";
document.getElementById("parchment-tex").src = ASSETS["__parchment__"] || "";
document.getElementById("ep-tag").textContent = SB.episode_tag || "TACTICAL DOSSIER";
document.getElementById("map-scale").textContent = MAP.title || "TACTICAL MAP";

// Build static SVG map features once
function buildStaticMap() {{
  // Region labels
  const gReg = document.getElementById("g-regions");
  for (const rl of (MAP.region_labels || [])) {{
    const txt = svgEl("text", {{
      x: rl.x, y: rl.y,
      fill: rl.color || "rgba(244, 229, 193, 0.38)",
      "font-size": rl.size || 28,
      "font-weight": 800,
      "letter-spacing": rl.spacing || 7,
      "text-anchor": "middle",
      "class": "serif",
      transform: rl.rotate ? `rotate(${{rl.rotate}} ${{rl.x}} ${{rl.y}})` : ""
    }});
    txt.textContent = rl.text;
    gReg.appendChild(txt);
  }}

  // River (Yamuna)
  const pts = MAP.river_points || [];
  if (pts.length >= 2) {{
    let d = `M ${{pts[0][0]}} ${{pts[0][1]}}`;
    for (let i = 1; i < pts.length; i++) {{
      const prev = pts[i-1], cur = pts[i];
      const cx = (prev[0] + cur[0]) / 2, cy = (prev[1] + cur[1]) / 2;
      d += ` Q ${{prev[0]}} ${{prev[1]}}, ${{cx}} ${{cy}}`;
    }}
    const last = pts[pts.length - 1];
    d += ` L ${{last[0]}} ${{last[1]}}`;

    const gR = document.getElementById("g-river");
    // Muddy bank shadow
    gR.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "#283924", "stroke-width": 44,
      "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.55
    }}));
    // Deep river water
    gR.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "#265f82", "stroke-width": 26,
      "stroke-linecap": "round", "stroke-linejoin": "round"
    }}));
    // Inner turquoise current
    const rMain = svgEl("path", {{
      d, fill: "none", stroke: "#4aa3c9", "stroke-width": 12,
      "stroke-linecap": "round", "stroke-linejoin": "round", opacity: 0.85
    }});
    gR.appendChild(rMain);
    // Animated flow shimmer
    const rFlow = svgEl("path", {{
      id: "river-flow", d, fill: "none", stroke: "#bfe9fa",
      "stroke-width": 4, "stroke-dasharray": "18 32",
      "stroke-linecap": "round", opacity: 0.65
    }});
    gR.appendChild(rFlow);

    // River name label
    const rl = MAP.river_label;
    if (rl) {{
      const rt = svgEl("text", {{
        x: rl.x, y: rl.y,
        fill: "#a8dff5", "font-size": 21, "font-weight": 800,
        "letter-spacing": 5, "text-anchor": "middle", "class": "serif",
        filter: "url(#shadow-text)",
        transform: `rotate(${{rl.rotate || 76}} ${{rl.x}} ${{rl.y}})`
      }});
      rt.textContent = rl.text;
      gR.appendChild(rt);
    }}
  }}

  // Ancient trade / Grand Trunk road
  const gRoad = document.getElementById("g-roads");
  for (const road of (MAP.roads || [])) {{
    const d = road.map((p, i) => `${{i === 0 ? "M" : "L"}} ${{p[0]}} ${{p[1]}}`).join(" ");
    gRoad.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "rgba(218, 190, 130, 0.36)",
      "stroke-width": 5, "stroke-dasharray": "10 12", "stroke-linecap": "round"
    }}));
  }}

  // Cities & Forts
  const gC = document.getElementById("g-cities");
  for (const c of (MAP.cities || [])) {{
    const cg = svgEl("g", {{ transform: `translate(${{c.x}}, ${{c.y}})` }});
    if (c.icon === "capital") {{
      // Royal domed capital icon
      cg.appendChild(svgEl("circle", {{ cx: 0, cy: 0, r: 24, fill: "rgba(18,14,10,0.82)", stroke: "#f5b041", "stroke-width": 3 }}));
      cg.appendChild(svgEl("path", {{
        d: "M -13 9 L -13 -1 L -7 -1 L -7 -6 Q 0 -16 7 -6 L 7 -1 L 13 -1 L 13 9 Z",
        fill: "#f5b041", stroke: "#2b1608", "stroke-width": 1.2
      }}));
    }} else if (c.icon === "fort") {{
      // Battlemented battleground fort
      cg.appendChild(svgEl("circle", {{ cx: 0, cy: 0, r: 23, fill: "rgba(28,14,12,0.85)", stroke: "#e03e36", "stroke-width": 3 }}));
      cg.appendChild(svgEl("path", {{
        d: "M -11 9 L -11 -7 L -6 -7 L -6 -3 L -2 -3 L -2 -7 L 2 -7 L 2 -3 L 6 -3 L 6 -7 L 11 -7 L 11 9 Z",
        fill: "#f2e1be", stroke: "#2b1608", "stroke-width": 1.2
      }}));
    }} else {{
      // Waypoint city dot
      cg.appendChild(svgEl("circle", {{ cx: 0, cy: 0, r: 9, fill: "#1a1610", stroke: "#e8d2a0", "stroke-width": 2.5 }}));
      cg.appendChild(svgEl("circle", {{ cx: 0, cy: 0, r: 3.5, fill: "#f5b041" }}));
    }}

    const labelSide = c.label_side || "left";
    const lx = labelSide === "right" ? 30 : (labelSide === "center" ? 0 : -30);
    const ly = labelSide === "bottom" ? 42 : (labelSide === "top" ? -32 : 7);
    const anchor = labelSide === "right" ? "start" : (labelSide === "center" || labelSide === "bottom" || labelSide === "top" ? "middle" : "end");

    const txt = svgEl("text", {{
      x: lx, y: ly,
      fill: c.major ? "#fff4d6" : "#eadcb9",
      "font-size": c.major ? 26 : 19,
      "font-weight": c.major ? 900 : 700,
      "letter-spacing": c.major ? 3.5 : 2.2,
      "text-anchor": anchor,
      "class": "serif",
      filter: "url(#shadow-text)"
    }});
    txt.textContent = c.name;
    cg.appendChild(txt);
    gC.appendChild(cg);
  }}
}}
buildStaticMap();

// Highlight *amber* and !!crimson!! tokens inside captions
function formatCaption(raw) {{
  if (!raw) return "";
  return raw
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/!!([^!]+)!!/g, '<span class="hl-red">$1</span>')
    .replace(/\\*([^*]+)\\*/g, '<span class="hl">$1</span>');
}}

// Evaluate cubic Bezier point
function cubicPt(p0, p1, p2, p3, u) {{
  const m = 1 - u;
  return [
    m*m*m*p0[0] + 3*m*m*u*p1[0] + 3*m*u*u*p2[0] + u*u*u*p3[0],
    m*m*m*p0[1] + 3*m*m*u*p1[1] + 3*m*u*u*p2[1] + u*u*u*p3[1],
  ];
}}

function quadPt(p0, p1, p2, u) {{
  const m = 1 - u;
  return [
    m*m*p0[0] + 2*m*u*p1[0] + u*u*p2[0],
    m*m*p0[1] + 2*m*u*p1[1] + u*u*p2[1],
  ];
}}

// Pre-seeded embers for archival Ken Burns scenes
const embersCanvas = document.getElementById("embers-canvas");
const eCtx = embersCanvas.getContext("2d");
const EMBERS = Array.from({{ length: 48 }}, (_, i) => ({{
  x: hashRand(i * 3 + 1) * 1080,
  y: hashRand(i * 3 + 2) * 1920,
  r: 1.5 + hashRand(i * 3 + 3) * 3.8,
  speed: 35 + hashRand(i * 3 + 4) * 95,
  drift: (hashRand(i * 3 + 5) - 0.5) * 44,
  phase: hashRand(i * 3 + 6) * Math.PI * 2,
}}));

function drawEmbers(t, intensity=1.0) {{
  eCtx.clearRect(0, 0, 1080, 1920);
  for (const p of EMBERS) {{
    const y = (p.y - t * p.speed) % 1920;
    const fy = y < 0 ? y + 1920 : y;
    const x = p.x + Math.sin(t * 1.4 + p.phase) * p.drift;
    const alpha = (0.35 + 0.55 * Math.sin(t * 3.2 + p.phase)) * intensity;
    const g = eCtx.createRadialGradient(x, fy, 0, x, fy, p.r * 3.2);
    g.addColorStop(0, `rgba(255, 224, 130, ${{alpha}})`);
    g.addColorStop(0.5, `rgba(255, 118, 36, ${{alpha * 0.55}})`);
    g.addColorStop(1, "rgba(255, 60, 10, 0)");
    eCtx.fillStyle = g;
    eCtx.beginPath();
    eCtx.arc(x, fy, p.r * 3.2, 0, Math.PI * 2);
    eCtx.fill();
  }}
}}

// Render tactical map dynamic elements for a scene at local progress p in [0,1]
function renderMapScene(scene, p, globalT) {{
  const cam = scene.camera || {{ from: {{x:540,y:960,zoom:1}}, to: {{x:540,y:960,zoom:1}} }};
  const ce = easeInOutCubic(p);
  const cx = lerp(cam.from.x, cam.to.x, ce);
  const cy = lerp(cam.from.y, cam.to.y, ce);
  const zoom = lerp(cam.from.zoom, cam.to.zoom, ce);
  const tx = 540 - cx * zoom;
  const ty = 900 - cy * zoom;
  document.getElementById("map-viewport").style.transform =
    `translate(${{tx.toFixed(2)}}px, ${{ty.toFixed(2)}}px) scale(${{zoom.toFixed(4)}})`;

  // River flow shimmer
  const rf = document.getElementById("river-flow");
  if (rf) rf.setAttribute("stroke-dashoffset", String(-globalT * 28));

  const ms = scene.map_state || {{}};

  // Frontline
  const gF = document.getElementById("g-frontline");
  gF.innerHTML = "";
  if (ms.frontline) {{
    const fl = ms.frontline;
    const d = fl.points.map((pt, i) => `${{i === 0 ? "M" : "L"}} ${{pt[0]}} ${{pt[1]}}`).join(" ");
    gF.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "rgba(245, 176, 65, 0.35)", "stroke-width": 16,
      "stroke-linecap": "round", opacity: easeOutCubic(clamp(p * 2.2, 0, 1))
    }}));
    gF.appendChild(svgEl("path", {{
      d, fill: "none", stroke: fl.color || "#f5b041", "stroke-width": 5,
      "stroke-dasharray": "16 12", "stroke-dashoffset": String(-globalT * 20),
      "stroke-linecap": "round", opacity: 0.95
    }}));
  }}

  // Chained cart barricade (Araba)
  const gB = document.getElementById("g-barricade");
  gB.innerHTML = "";
  if (ms.barricade && ms.barricade.points) {{
    const bp = ms.barricade.points;
    const d = bp.map((pt, i) => `${{i === 0 ? "M" : "L"}} ${{pt[0]}} ${{pt[1]}}`).join(" ");
    gB.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "#f7c24e", "stroke-width": 11,
      "stroke-linecap": "round", opacity: 0.35
    }}));
    gB.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "#693e18", "stroke-width": 8,
      "stroke-linecap": "round"
    }}));
    gB.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "#f2c15f", "stroke-width": 4,
      "stroke-dasharray": "14 7", "stroke-linecap": "round"
    }}));
  }}

  // Highlighted tactical zones
  const gZ = document.getElementById("g-zones");
  gZ.innerHTML = "";
  for (const z of (ms.zones || [])) {{
    const op = easeOutCubic(clamp((p - (z.delay || 0)) * 3.0, 0, 1));
    const pulse = 1 + 0.06 * Math.sin(globalT * 5.0);
    gZ.appendChild(svgEl("circle", {{
      cx: z.x, cy: z.y, r: (z.r || 60) * pulse,
      fill: z.fill || "rgba(224,62,54,0.18)",
      stroke: z.stroke || "#e03e36",
      "stroke-width": 3,
      "stroke-dasharray": "10 8",
      opacity: op
    }}));
  }}

  // Animated curved attack arrows (cubic or quadratic Bezier)
  const gA = document.getElementById("g-arrows");
  gA.innerHTML = "";
  for (const arr of (ms.arrows || [])) {{
    const delay = arr.delay || 0;
    const span = arr.span || 0.72;
    const ap = easeInOutCubic(clamp((p - delay) / span, 0, 1));
    if (ap <= 0.02) continue;

    const pts = arr.points;
    const steps = 40;
    const samplePts = [];
    for (let i = 0; i <= steps; i++) {{
      const u = (i / steps) * ap;
      let xy;
      if (pts.length === 4) xy = cubicPt(pts[0], pts[1], pts[2], pts[3], u);
      else if (pts.length === 3) xy = quadPt(pts[0], pts[1], pts[2], u);
      else xy = [lerp(pts[0][0], pts[1][0], u), lerp(pts[0][1], pts[1][1], u)];
      samplePts.push(xy);
    }}
    const d = samplePts.map((pt, i) => `${{i === 0 ? "M" : "L"}} ${{pt[0].toFixed(1)}} ${{pt[1].toFixed(1)}}`).join(" ");
    const col = arr.color || "#e03e36";
    const glowFilter = col.includes("1abc") || col.includes("52e5") ? "url(#glow-teal)" : "url(#glow-red)";
    const sw = arr.width || 11;

    // Outer glow
    gA.appendChild(svgEl("path", {{
      d, fill: "none", stroke: col, "stroke-width": sw + 7,
      "stroke-linecap": "round", opacity: 0.34, filter: glowFilter
    }}));
    // Solid body
    gA.appendChild(svgEl("path", {{
      d, fill: "none", stroke: col, "stroke-width": sw,
      "stroke-linecap": "round", opacity: 0.96
    }}));
    // Animated marching highlight dash
    gA.appendChild(svgEl("path", {{
      d, fill: "none", stroke: "#ffe6a3", "stroke-width": Math.max(2.5, sw * 0.32),
      "stroke-dasharray": "12 16", "stroke-dashoffset": String(-globalT * 52),
      "stroke-linecap": "round", opacity: 0.85
    }}));

    // Arrowhead tangent at tip
    const last = samplePts[samplePts.length - 1];
    const prev = samplePts[Math.max(0, samplePts.length - 3)];
    const ang = Math.atan2(last[1] - prev[1], last[0] - prev[0]) * 180 / Math.PI;
    const head = svgEl("g", {{ transform: `translate(${{last[0].toFixed(1)}}, ${{last[1].toFixed(1)}}) rotate(${{ang.toFixed(1)}})` }});
    const hs = sw * 1.55;
    head.appendChild(svgEl("polygon", {{
      points: `${{hs * 0.9}},0 ${{-hs * 0.75}},${{-hs * 0.68}} ${{-hs * 0.45}},0 ${{-hs * 0.75}},${{hs * 0.68}}`,
      fill: col, stroke: "#ffe9ae", "stroke-width": 2, filter: glowFilter
    }}));
    gA.appendChild(head);
  }}

  // Cannon blasts & smoke plumes
  const gCan = document.getElementById("g-cannons");
  gCan.innerHTML = "";
  for (let i = 0; i < (ms.cannons || []).length; i++) {{
    const cn = ms.cannons[i];
    const delay = cn.delay || 0;
    if (p < delay) continue;
    const cycle = ((globalT * 1.45 + i * 0.37) % 1.0);
    const blastR = 14 + cycle * 44;
    const blastOp = Math.max(0, 1 - cycle * 1.25);

    const cg = svgEl("g", {{ transform: `translate(${{cn.x}}, ${{cn.y}})` }});
    // Expanding shock ring
    cg.appendChild(svgEl("circle", {{
      cx: 0, cy: 0, r: blastR,
      fill: "none", stroke: "#ffae38", "stroke-width": 3, opacity: blastOp * 0.85
    }}));
    // Smoke puff drifting up
    cg.appendChild(svgEl("circle", {{
      cx: Math.sin(globalT * 2 + i) * 6, cy: -cycle * 30,
      r: 14 + cycle * 22, fill: "rgba(38, 34, 30, 0.55)", opacity: blastOp * 0.8
    }}));
    // Fiery muzzle core
    cg.appendChild(svgEl("circle", {{
      cx: 0, cy: 0, r: 24 * (0.75 + 0.35 * Math.sin(globalT * 16 + i)),
      fill: "url(#fire-grad)"
    }}));
    gCan.appendChild(cg);
  }}

  // Conquered city flags & fire
  const gFl = document.getElementById("g-flags");
  gFl.innerHTML = "";
  for (let i = 0; i < (ms.flags || []).length; i++) {{
    const fl = ms.flags[i];
    const pop = easeOutCubic(clamp((p - (fl.delay || 0)) * 3.2, 0, 1));
    if (pop <= 0.01) continue;
    const fg = svgEl("g", {{ transform: `translate(${{fl.x}}, ${{fl.y}}) scale(${{pop.toFixed(3)}})` }});
    // Ambient fire glow under captured fort
    const fPulse = 0.85 + 0.25 * Math.sin(globalT * 9 + i);
    fg.appendChild(svgEl("circle", {{ cx: 0, cy: 2, r: 28 * fPulse, fill: "url(#fire-grad)", opacity: 0.72 }}));
    // Pole
    fg.appendChild(svgEl("line", {{ x1: 0, y1: 6, x2: 0, y2: -54, stroke: "#f5d07a", "stroke-width": 4, "stroke-linecap": "round" }}));
    // Waving banner
    const wave = Math.sin(globalT * 6.5 + i) * 5;
    fg.appendChild(svgEl("path", {{
      d: `M 2 -52 Q 20 ${{-58 + wave}}, 42 ${{-48 - wave}} L 35 -36 L 42 ${{-24 - wave}} Q 20 ${{-30 + wave}}, 2 -24 Z`,
      fill: fl.color || "#e03e36", stroke: "#f5b041", "stroke-width": 2
    }}));
    gFl.appendChild(fg);
  }}

  // Circular Commander Portraits with smooth Cubic Bezier movement
  const gCmd = document.getElementById("g-commanders");
  gCmd.innerHTML = "";
  const positions = ms.positions || {{}};
  const defeated = new Set(ms.defeated || []);
  const moves = {{}};
  for (const m of (ms.moves || [])) moves[m.id] = m;

  for (const [id, info] of Object.entries(CMD)) {{
    let pos = positions[id];
    const mv = moves[id];
    if (mv) {{
      const mp = easeInOutCubic(clamp((p - (mv.delay || 0)) / (mv.span || 0.8), 0, 1));
      const pts = mv.points;
      if (pts.length === 4) pos = cubicPt(pts[0], pts[1], pts[2], pts[3], mp);
      else if (pts.length === 3) pos = quadPt(pts[0], pts[1], pts[2], mp);
      else pos = [lerp(pts[0][0], pts[1][0], mp), lerp(pts[0][1], pts[1][1], mp)];
    }}
    if (!pos) continue;

    if (defeated.has(id)) {{
      const dg = svgEl("g", {{ transform: `translate(${{pos[0].toFixed(1)}}, ${{pos[1].toFixed(1)}})`, opacity: 0.92 }});
      dg.appendChild(svgEl("circle", {{ cx: 0, cy: 0, r: 22, fill: "rgba(18,12,12,0.85)", stroke: "#e03e36", "stroke-width": 2.6 }}));
      dg.appendChild(svgEl("line", {{ x1: -11, y1: -11, x2: 11, y2: 11, stroke: "#ff6b57", "stroke-width": 4.2, "stroke-linecap": "round" }}));
      dg.appendChild(svgEl("line", {{ x1: 11, y1: -11, x2: -11, y2: 11, stroke: "#ff6b57", "stroke-width": 4.2, "stroke-linecap": "round" }}));
      gCmd.appendChild(dg);
      continue;
    }}

    const bob = Math.sin(globalT * 2.6 + (id === "babur" ? 0 : 1.8)) * 3.0;
    const cg = svgEl("g", {{ transform: `translate(${{pos[0].toFixed(1)}}, ${{(pos[1] + bob).toFixed(1)}})` }});
    const pulseR = 45 + 3.5 * Math.sin(globalT * 4.2 + (id === "babur" ? 0 : 2.1));

    // Soft outer faction aura
    cg.appendChild(svgEl("circle", {{
      cx: 0, cy: 0, r: pulseR + 7, fill: "none",
      stroke: info.color || "#e03e36", "stroke-width": 2.8, opacity: 0.48
    }}));
    // Drop shadow plate
    cg.appendChild(svgEl("circle", {{ cx: 0, cy: 4, r: 43, fill: "rgba(0,0,0,0.58)" }}));
    // Glowing metallic ring
    cg.appendChild(svgEl("circle", {{
      cx: 0, cy: 0, r: 42, fill: "#12100d",
      stroke: info.ring || "#f5b041", "stroke-width": 5
    }}));
    // Clipped portrait image
    const clipId = `clip-dyn-${{id}}`;
    const cp = svgEl("clipPath", {{ id: clipId }});
    cp.appendChild(svgEl("circle", {{ cx: 0, cy: 0, r: 38 }}));
    cg.appendChild(cp);
    const img = svgEl("image", {{
      href: ASSETS[info.portrait] || "",
      x: -38, y: -38, width: 76, height: 76,
      preserveAspectRatio: "xMidYMid slice",
      "clip-path": `url(#${{clipId}})`
    }});
    cg.appendChild(img);

    // Nameplate pill
    const pillW = id === "lodi" ? 152 : 122;
    cg.appendChild(svgEl("rect", {{
      x: -pillW / 2, y: 38, width: pillW, height: 28, rx: 14,
      fill: "rgba(12,13,16,0.94)", stroke: info.color || "#e03e36", "stroke-width": 2.2
    }}));
    const nm = svgEl("text", {{
      x: 0, y: 57, fill: "#fff5dd", "font-size": 14, "font-weight": 900,
      "letter-spacing": 1.1, "text-anchor": "middle"
    }});
    nm.textContent = `${{info.name.toUpperCase()}}`;
    cg.appendChild(nm);

    // Troop count badge above
    if (info.troops) {{
      cg.appendChild(svgEl("rect", {{
        x: -48, y: -62, width: 96, height: 23, rx: 11,
        fill: info.color || "#e03e36", stroke: "#ffe6ad", "stroke-width": 1.5
      }}));
      const tr = svgEl("text", {{
        x: 0, y: -46, fill: "#ffffff", "font-size": 14, "font-weight": 900,
        "text-anchor": "middle", "letter-spacing": 0.6
      }});
      tr.textContent = info.troops;
      cg.appendChild(tr);
    }}

    gCmd.appendChild(cg);
  }}

  // Tactical map callout labels
  const gML = document.getElementById("g-map-labels");
  gML.innerHTML = "";
  for (const lb of (ms.labels || [])) {{
    const op = easeOutCubic(clamp((p - (lb.delay || 0)) * 3.5, 0, 1));
    if (op <= 0.01) continue;
    const lg = svgEl("g", {{ transform: `translate(${{lb.x}}, ${{lb.y}})`, opacity: op }});
    const text = lb.text || "";
    const w = Math.max(108, text.length * 11.4 + 26);
    lg.appendChild(svgEl("rect", {{
      x: -w / 2, y: -17, width: w, height: 34, rx: 7,
      fill: "rgba(15, 13, 10, 0.90)", stroke: lb.color || "#f5b041", "stroke-width": 2.2
    }}));
    const lt = svgEl("text", {{
      x: 0, y: 5, fill: lb.text_color || "#ffe39d", "font-size": 16,
      "font-weight": 900, "letter-spacing": 1.2, "text-anchor": "middle"
    }});
    lt.textContent = text;
    lg.appendChild(lt);
    gML.appendChild(lg);
  }}
}}

// Render Clash Card layout
function renderClashScene(scene, p) {{
  const c1 = scene.left || {{}};
  const c2 = scene.right || {{}};
  const ep = easeOutCubic(clamp(p * 1.6, 0, 1));
  const barE = easeOutCubic(clamp((p - 0.12) * 1.3, 0, 1));

  document.getElementById("clash-p1").src = ASSETS[c1.portrait] || "";
  document.getElementById("clash-n1").textContent = c1.name || "";
  document.getElementById("clash-r1").textContent = c1.role || "";
  document.getElementById("clash-s1").textContent = c1.stat || "";
  document.getElementById("clash-d1").textContent = c1.detail || "";
  document.getElementById("clash-b1").style.width = `${{((c1.bar || 18) * barE).toFixed(1)}}%`;

  document.getElementById("clash-p2").src = ASSETS[c2.portrait] || "";
  document.getElementById("clash-n2").textContent = c2.name || "";
  document.getElementById("clash-r2").textContent = c2.role || "";
  document.getElementById("clash-s2").textContent = c2.stat || "";
  document.getElementById("clash-d2").textContent = c2.detail || "";
  document.getElementById("clash-b2").style.width = `${{((c2.bar || 95) * barE).toFixed(1)}}%`;

  document.getElementById("clash-top").style.transform = `translateY(${{lerp(-50, 0, ep).toFixed(1)}}px)`;
  document.getElementById("clash-bottom").style.transform = `translateY(${{lerp(50, 0, ep).toFixed(1)}}px)`;
  const vsScale = lerp(0.55, 1.0, easeOutCubic(clamp(p * 2.4, 0, 1)));
  document.getElementById("clash-vs").style.transform = `scale(${{vsScale.toFixed(3)}})`;
}}

// Render Parchment Chronicle layout
function renderParchmentScene(scene, p) {{
  const pc = scene.parchment || {{}};
  document.getElementById("p-year").textContent = pc.year || "1526";
  document.getElementById("p-seal-sub").textContent = pc.seal_sub || "CODEX";
  document.getElementById("parchment-kicker").textContent = pc.kicker || "";
  document.getElementById("parchment-heading").textContent = pc.heading || "";
  document.getElementById("parchment-footer").textContent = pc.footer || "";

  const sheetE = easeOutCubic(clamp(p * 2.8, 0, 1));
  document.getElementById("parchment-sheet").style.transform =
    `translateY(${{lerp(36, 0, sheetE).toFixed(1)}}px) scale(${{lerp(0.95, 1.0, sheetE).toFixed(4)}})`;

  const container = document.getElementById("parchment-points");
  container.innerHTML = "";
  const pts = pc.points || [];
  for (let i = 0; i < pts.length; i++) {{
    const pt = pts[i];
    const ap = easeOutCubic(clamp((p - (0.08 + i * 0.16)) * 3.0, 0, 1));
    const div = document.createElement("div");
    div.className = "p-point";
    div.style.opacity = ap.toFixed(3);
    div.style.transform = `translateX(${{lerp(-28, 0, ap).toFixed(1)}}px)`;
    div.innerHTML = `
      <div class="p-num serif">${{pt.num || (i + 1)}}</div>
      <div>
        <div class="p-title serif">${{pt.title || ""}}</div>
        <div class="p-desc">${{pt.desc || ""}}</div>
      </div>`;
    container.appendChild(div);
  }}
}}

// Render Archival Zoom (Ken Burns) layout
function renderArchivalScene(scene, p, globalT) {{
  const img = document.getElementById("archival-img");
  img.src = ASSETS[scene.image] || "";
  const kb = scene.ken_burns || {{ from_scale: 1.04, to_scale: 1.18, from_x: 0, to_x: -18, from_y: 0, to_y: -28 }};
  const e = easeInOutCubic(p);
  const sc = lerp(kb.from_scale, kb.to_scale, e);
  const ox = lerp(kb.from_x || 0, kb.to_x || 0, e);
  const oy = lerp(kb.from_y || 0, kb.to_y || 0, e);
  img.style.transform = `translate(${{ox.toFixed(1)}}px, ${{oy.toFixed(1)}}px) scale(${{sc.toFixed(4)}})`;

  const co = scene.callout || {{}};
  document.getElementById("archival-callout-tag").textContent = co.tag || "";
  document.getElementById("archival-callout-title").textContent = co.title || "";
  const cBox = document.getElementById("archival-callout");
  cBox.style.opacity = co.title ? easeOutCubic(clamp(p * 3.0, 0, 1)).toFixed(3) : "0";
  cBox.style.transform = `translateX(${{lerp(-26, 0, easeOutCubic(clamp(p * 3.0, 0, 1))).toFixed(1)}}px)`;

  drawEmbers(globalT, scene.embers !== undefined ? scene.embers : 1.0);
}}

// Main deterministic render entrypoint called from Playwright
window.renderAt = function(t) {{
  const totalDur = TM.total_duration || 60;
  t = clamp(t, 0, totalDur);

  // Locate active scene
  let idx = TM.scenes.length - 1;
  for (let i = 0; i < TM.scenes.length; i++) {{
    if (t >= TM.scenes[i].start && t < TM.scenes[i].end) {{ idx = i; break; }}
  }}
  const st = TM.scenes[idx];
  const scene = SB.scenes[idx];
  const p = clamp((t - st.start) / Math.max(0.01, st.duration), 0, 1);

  // Cross-fade opacity in/out slightly at cuts
  const fadeIn = clamp((t - st.start) / 0.22, 0, 1);
  const layoutMap = {{
    "tactical_map": "layer-map",
    "clash_card": "layer-clash",
    "parchment_chronicle": "layer-parchment",
    "archival_zoom": "layer-archival",
  }};
  for (const elId of Object.values(layoutMap)) {{
    document.getElementById(elId).style.opacity = "0";
  }}
  const activeId = layoutMap[scene.layout] || "layer-map";
  document.getElementById(activeId).style.opacity = (idx === 0 ? 1.0 : lerp(0.18, 1.0, easeOutCubic(fadeIn))).toFixed(3);

  // Dispatch active renderer
  if (scene.layout === "tactical_map") renderMapScene(scene, p, t);
  else if (scene.layout === "clash_card") renderClashScene(scene, p);
  else if (scene.layout === "parchment_chronicle") renderParchmentScene(scene, p);
  else if (scene.layout === "archival_zoom") renderArchivalScene(scene, p, t);

  // Subtle impact flash on scene cut or flash_at cues
  let flash = 0;
  if (idx > 0 && (t - st.start) < 0.14) flash = (1 - (t - st.start) / 0.14) * 0.22;
  for (const ft of (scene.flash_at || [])) {{
    const dt = (t - st.start) - ft;
    if (dt >= 0 && dt < 0.22) flash = Math.max(flash, (1 - dt / 0.22) * 0.45);
  }}
  document.getElementById("flash-overlay").style.opacity = flash.toFixed(3);

  // HUD top & progress
  document.getElementById("progress-fill").style.width = `${{((t / totalDur) * 100).toFixed(2)}}%`;
  document.getElementById("scene-badge").textContent = scene.badge || "";

  // Lower-third caption
  const capText = document.getElementById("caption-text");
  capText.innerHTML = formatCaption(scene.caption || "");
  document.getElementById("caption-sub").textContent = scene.caption_sub || SB.subtitle || "";
  const capIn = easeOutCubic(clamp((t - st.start) / 0.28, 0, 1));
  document.getElementById("caption-card").style.transform = `translateY(${{lerp(18, 0, capIn).toFixed(1)}}px)`;
  document.getElementById("caption-card").style.opacity = lerp(0.25, 1.0, capIn).toFixed(3);
}};

// Render initial frame synchronously
window.renderAt(0.0);
</script>
</body>
</html>
"""


# ---------------------------------------------------------------------------
# 5. Playwright Frame Capture -> FFmpeg Pipeline
# ---------------------------------------------------------------------------

def _find_chromium_executable() -> str | None:
    for candidate in ("/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser"):
        if Path(candidate).exists():
            return candidate
    return None


def render_video(
    storyboard_path: Path = STORYBOARD_PATH,
    out_dir: Path = OUT_DIR,
    fps: int = 30,
    preview_only: bool = False,
) -> Path:
    from playwright.sync_api import sync_playwright

    storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
    timings_path = out_dir / "timings.json"
    if not timings_path.exists():
        raise FileNotFoundError(f"Missing {timings_path}. Run tts_voiceover.py first.")
    timings = json.loads(timings_path.read_text(encoding="utf-8"))

    # 1. Generate cached relief terrain map background
    river_pts = storyboard.get("map_config", {}).get("river_points", [])
    terrain_path = MAPS_DIR / f"{storyboard.get('map_config', {}).get('region', 'region')}_terrain.jpg"
    if not terrain_path.exists():
        generate_relief_terrain(terrain_path, width=1080, height=1920, river_points=river_pts)

    # 2. Build self-contained HTML stage
    assets = _prepare_embedded_assets(storyboard, terrain_path)
    stage_html = out_dir / "stage.html"
    stage_html.write_text(build_html_stage(storyboard, timings, assets), encoding="utf-8")

    # 3. Mix audio (unless preview_only)
    mixed_wav = out_dir / "mixed_audio.wav"
    if not preview_only:
        mix_audio(storyboard, timings, mixed_wav)

    final_mp4 = out_dir / "final_map_short.mp4"
    total_dur = float(timings["total_duration"])
    total_frames = int(math.ceil(total_dur * fps))

    with sync_playwright() as p:
        launch_args = [
            "--no-sandbox",
            "--disable-setuid-sandbox",
            "--disable-dev-shm-usage",
            "--disable-gpu-sandbox",
        ]
        # Prefer Playwright bundled Chromium; fall back to system Chrome if not installed
        try:
            browser = p.chromium.launch(headless=True, args=launch_args)
        except Exception:
            exe = _find_chromium_executable()
            if not exe:
                raise
            print(f"[RENDER] Using system browser: {exe}")
            browser = p.chromium.launch(headless=True, executable_path=exe, args=launch_args)

        page = browser.new_page(viewport={"width": 1080, "height": 1920}, device_scale_factor=1)
        page.goto(stage_html.as_uri(), wait_until="load")
        page.wait_for_timeout(150)

        if preview_only:
            preview_dir = out_dir / "previews"
            preview_dir.mkdir(parents=True, exist_ok=True)
            for st in timings["scenes"]:
                t_mid = float(st["start"]) + float(st["duration"]) * 0.58
                page.evaluate(f"window.renderAt({t_mid:.4f})")
                shot_path = preview_dir / f"{st['index'] + 1:02d}_{st['id']}_{st['layout']}.jpg"
                page.screenshot(path=str(shot_path), type="jpeg", quality=92)
                print(f"[PREVIEW] Saved {shot_path.name} @ t={t_mid:.2f}s")
            browser.close()
            return preview_dir

        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            browser.close()
            raise RuntimeError("ffmpeg not found in PATH.")

        cmd = [
            ffmpeg_bin, "-y",
            "-f", "image2pipe", "-vcodec", "mjpeg", "-r", str(fps), "-i", "-",
            "-i", str(mixed_wav),
            "-map", "0:v:0", "-map", "1:a:0",
            "-c:v", "libx264", "-preset", "medium", "-crf", "20", "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "192k", "-ar", "44100",
            "-movflags", "+faststart",
            "-shortest",
            str(final_mp4),
        ]
        print(f"[RENDER] Rendering {total_frames} frames ({total_dur:.2f}s @ {fps}fps) -> {final_mp4}")
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdin is not None

        report_every = max(1, total_frames // 12)
        for fi in range(total_frames):
            t = fi / fps
            page.evaluate(f"window.renderAt({t:.5f})")
            jpg = page.screenshot(type="jpeg", quality=91)
            proc.stdin.write(jpg)
            if fi % report_every == 0 or fi == total_frames - 1:
                pct = (fi + 1) / total_frames * 100.0
                print(f"[RENDER] Frame {fi + 1:4d}/{total_frames} ({pct:5.1f}%) | t={t:5.2f}s")

        proc.stdin.close()
        stderr = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
        ret = proc.wait()
        browser.close()

        if ret != 0:
            raise RuntimeError(f"FFmpeg failed (code {ret}):\n{stderr[-1500:]}")

    size_mb = final_mp4.stat().st_size / (1024 * 1024)
    print(f"[RENDER] Complete: {final_mp4} ({size_mb:.2f} MB)")
    return final_mp4


def main() -> None:
    parser = argparse.ArgumentParser(description="Render 9:16 tactical animated map battle Short.")
    parser.add_argument("--storyboard", type=Path, default=STORYBOARD_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--preview-only", action="store_true", help="Export keyframe JPGs per scene instead of MP4.")
    args = parser.parse_args()
    render_video(args.storyboard, args.out_dir, fps=args.fps, preview_only=args.preview_only)


if __name__ == "__main__":
    main()

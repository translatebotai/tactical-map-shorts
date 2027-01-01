#!/usr/bin/env python3
"""Generate smooth, steady documentary voiceover locked to storyboard.json.

Architecture for consistent single-voice timbre, pitch & rhythm:
  1. Uses ONE top-level `narration_style` anchor across the entire episode
     (no per-scene theatrical overrides, no whispering, no shouting).
  2. Reads clean Devanagari `tts_text` per scene (falling back to `narration`)
     while sanitizing ellipses, repeated exclamation marks, and acting tags.
  3. Primary mode (when GEMINI_API_KEY is set):
     - Synthesizes the FULL episode narration in ONE single Gemini 3.8 Flash TTS
       (`Charon` voice, `temperature=0.3`) call with clean pause delimiters so
       voice timbre, pace, and pitch stay identical across the entire Short.
     - Splits the continuous master audio back into exact scene segments using
       Dynamic Programming energy-based pause alignment around expected text
       proportions (snapping cleanly to real between-scene silence valleys).
     - Falls back to per-scene calls ONLY if single-pass synthesis or pause
       alignment fails validation, enforcing `temperature=0.25` and the exact
       same steady `narration_style` anchor on every call.
  4. Broadcast Audio Leveling:
     - Passes the continuous voice track through FFmpeg:
       `acompressor=threshold=-18dB:ratio=3:attack=10:release=100,loudnorm=I=-15:TP=-1.5:LRA=5`
       so quiet and loud syllables sit smoothly and evenly above SFX & drone.

Outputs:
  - output/voiceover_raw.wav (unprocessed master voiceover)
  - output/voiceover.wav     (broadcast-leveled 24 kHz mono 16-bit PCM)
  - output/scenes/<scene_id>.wav
  - output/timings.json      (exact start/end/duration per scene)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import math
import os
import re
import shutil
import subprocess
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
STORYBOARD_PATH = ROOT / "storyboard.json"
OUT_DIR = ROOT / "output"

TARGET_SR = 24000
DEFAULT_MODEL = "gemini-3.8-flash-tts"
DEFAULT_VOICE = "Charon"
DEFAULT_SINGLE_TEMP = 0.3
DEFAULT_FALLBACK_TEMP = 0.25
DEFAULT_GAP_SEC = 0.24
END_TAIL_SEC = 0.65

DEFAULT_NARRATION_STYLE = (
    "Calm, steady, authoritative historical documentary narrator. "
    "Maintain a consistent medium pace, even pitch, and uniform conversational energy "
    "from start to finish. Strictly NO whispering, NO sudden shouting, "
    "NO theatrical drama, and NO exaggerated gasps."
)

BROADCAST_FILTER_CHAIN = (
    "acompressor=threshold=-18dB:ratio=3:attack=10:release=100,"
    "loudnorm=I=-15:TP=-1.5:LRA=5"
)

# Clean pause delimiter between scenes in single-pass generation
SCENE_DELIMITER = "\n\n<short pause>\n\n"


def _sanitize_tts_text(text: str) -> str:
    """Strip inline acting tags, excessive ellipses, and noisy punctuation."""
    s = re.sub(r"<[^>]+>", " ", text)
    # Replace ellipses with gentle single pause comma
    s = re.sub(r"\.{2,}|…+", ",", s)
    # Collapse repeated punctuation
    s = re.sub(r"!+", "।", s)
    s = re.sub(r"\?+", "?", s)
    s = re.sub(r",\s*,+", ",", s)
    s = re.sub(r"\s+([,।?!])", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _get_scene_tts_text(scene: dict[str, Any]) -> str:
    raw = scene.get("tts_text") or scene.get("narration") or ""
    return _sanitize_tts_text(raw)


def _scene_text_weight(text: str) -> float:
    """Estimate relative speaking duration weight from Devanagari/Latin text."""
    clean = re.sub(r"<[^>]+>", " ", text)
    # Count non-space phonetic units (works cleanly for both Devanagari & English)
    chars = len(re.sub(r"[\s,।?!.\-—]+", "", clean))
    punct_pauses = clean.count("।") * 4.5 + clean.count(",") * 2.2 + clean.count("?") * 4.0
    return max(8.0, float(chars) + punct_pauses)


def _estimate_duration(text: str, hint: float | None = None) -> float:
    words = len(re.sub(r"<[^>]+>", " ", text).split())
    est = max(3.2, words / 2.55 + 0.55)
    if hint:
        return round(max(est * 0.90, float(hint) * 0.92), 3)
    return round(est, 3)


def _decode_audio_to_pcm24k(raw_bytes: bytes) -> np.ndarray:
    """Decode WAV (RIFF) or headerless 24kHz s16le PCM bytes into float32 [-1, 1]."""
    if raw_bytes[:4] == b"RIFF":
        with wave.open(io.BytesIO(raw_bytes), "rb") as wf:
            n_ch = wf.getnchannels()
            sw = wf.getsampwidth()
            sr = wf.getframerate()
            frames = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(frames, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 1:
            arr = (np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw}")
        if n_ch > 1:
            arr = arr.reshape(-1, n_ch).mean(axis=1)
        if sr != TARGET_SR:
            new_len = int(round(len(arr) * TARGET_SR / sr))
            arr = np.interp(
                np.linspace(0.0, 1.0, new_len, endpoint=False),
                np.linspace(0.0, 1.0, len(arr), endpoint=False),
                arr,
            ).astype(np.float32)
        return arr

    if len(raw_bytes) % 2 == 1:
        raw_bytes = raw_bytes[:-1]
    return np.frombuffer(raw_bytes, dtype="<i2").astype(np.float32) / 32768.0


def _write_wav(path: Path, samples: np.ndarray, sr: int = TARGET_SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(samples, -0.99, 0.99)
    pcm = (clipped * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _trim_silence(samples: np.ndarray, thresh: float = 0.008, pad_ms: int = 90) -> np.ndarray:
    """Trim excessive leading/trailing silence while keeping natural breath pad."""
    above = np.where(np.abs(samples) > thresh)[0]
    if len(above) == 0:
        return samples
    pad = int(TARGET_SR * pad_ms / 1000.0)
    start = max(0, int(above[0]) - pad)
    end = min(len(samples), int(above[-1]) + pad)
    return samples[start:end]


def _apply_broadcast_leveling(raw_wav: Path, leveled_wav: Path) -> np.ndarray:
    """Apply FFmpeg gentle compressor + EBU R128 loudnorm (-15 LUFS, LRA=5)."""
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        print("[AUDIO] ffmpeg not found locally — falling back to RMS leveling for preview.")
        samples = _decode_audio_to_pcm24k(raw_wav.read_bytes())
        active = samples[np.abs(samples) > 0.01]
        if len(active) > 100:
            rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
            if rms > 1e-6:
                target_rms = 10.0 ** (-15.5 / 20.0)
                samples = np.tanh(samples * min(target_rms / rms, 5.0) * 1.05) * 0.88
        _write_wav(leveled_wav, samples, TARGET_SR)
        return samples

    cmd = [
        ffmpeg_bin, "-y",
        "-i", str(raw_wav),
        "-af", BROADCAST_FILTER_CHAIN,
        "-ar", str(TARGET_SR),
        "-ac", "1",
        "-c:a", "pcm_s16le",
        str(leveled_wav),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"FFmpeg broadcast leveling failed:\n{res.stderr[-1200:]}")
    print(f"[AUDIO] Applied broadcast leveling ({BROADCAST_FILTER_CHAIN}) -> {leveled_wav.name}")
    return _decode_audio_to_pcm24k(leveled_wav.read_bytes())


# ---------------------------------------------------------------------------
# Energy-Based Dynamic Programming Pause Alignment for Single-Pass Audio
# ---------------------------------------------------------------------------

def _find_pause_candidates(
    samples: np.ndarray,
    sr: int = TARGET_SR,
    frame_ms: float = 10.0,
    min_pause_ms: float = 120.0,
) -> list[tuple[int, float, float]]:
    """Return candidate pause midpoints as (sample_idx, duration_sec, quietness_score)."""
    hop = int(sr * frame_ms / 1000.0)
    n_frames = len(samples) // hop
    if n_frames < 20:
        return []

    frames = samples[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1))
    # Smooth lightly (3-frame moving average)
    kernel = np.ones(3, dtype=np.float64) / 3.0
    env = np.convolve(rms, kernel, mode="same")

    active_env = env[env > 0.005]
    if len(active_env) < 10:
        return []
    p75 = float(np.percentile(active_env, 75))
    # Adaptive silence threshold well below speaking vowels
    thresh = max(0.008, min(0.045, p75 * 0.14))

    low = env < thresh
    candidates: list[tuple[int, float, float]] = []
    min_frames = max(3, int(round(min_pause_ms / frame_ms)))

    i = 0
    while i < n_frames:
        if not low[i]:
            i += 1
            continue
        j = i
        while j < n_frames and low[j]:
            j += 1
        length = j - i
        # Ignore outer edges
        if length >= min_frames and i > 15 and j < n_frames - 15:
            mid_f = (i + j) // 2
            dur_s = length * frame_ms / 1000.0
            avg_e = float(np.mean(env[i:j]))
            quiet_ratio = max(0.0, 1.0 - avg_e / max(thresh, 1e-6))
            # Score rewards longer real pauses and deeper silence
            score = min(1.4, dur_s) * 2.2 + quiet_ratio * 0.6
            candidates.append((mid_f * hop, dur_s, score))
        i = j

    # If threshold was too strict, relax slightly to capture natural breath dips
    if len(candidates) < 6:
        thresh2 = max(0.015, p75 * 0.24)
        low2 = env < thresh2
        i = 0
        seen = {c[0] // (hop * 8) for c in candidates}
        while i < n_frames:
            if not low2[i]:
                i += 1
                continue
            j = i
            while j < n_frames and low2[j]:
                j += 1
            length = j - i
            if length >= 8 and i > 15 and j < n_frames - 15:
                mid_f = (i + j) // 2
                bucket = (mid_f * hop) // (hop * 8)
                if bucket not in seen:
                    dur_s = length * frame_ms / 1000.0
                    candidates.append((mid_f * hop, dur_s, dur_s * 1.4))
                    seen.add(bucket)
            i = j

    candidates.sort(key=lambda x: x[0])
    return candidates


def align_scene_boundaries(
    samples: np.ndarray,
    texts: list[str],
    sr: int = TARGET_SR,
) -> list[tuple[int, int]]:
    """Split continuous master narration into N exact (start_idx, end_idx) spans.

    Uses Dynamic Programming to pick the optimal N-1 silence pause midpoints
    matching proportional Devanagari phonetic weights while strongly preferring
    longer, deeper pauses between scenes.
    """
    n_scenes = len(texts)
    total_len = len(samples)
    if n_scenes <= 1:
        return [(0, total_len)]

    weights = np.array([_scene_text_weight(t) for t in texts], dtype=np.float64)
    total_w = float(np.sum(weights))
    cum_frac = np.cumsum(weights) / total_w  # length N; last == 1.0
    expected_b = [int(round(cum_frac[k] * total_len)) for k in range(n_scenes - 1)]

    cands = _find_pause_candidates(samples, sr=sr)
    n_cuts = n_scenes - 1
    min_seg = int(1.6 * sr)

    if len(cands) < n_cuts:
        # Fallback: proportional cuts snapped locally to quietest 40ms window within +/- 0.8s
        print(f"[ALIGN] Only {len(cands)} pause candidates for {n_cuts} cuts — using local minimum snap.")
        hop = int(0.02 * sr)
        cuts: list[int] = []
        prev = 0
        for target in expected_b:
            lo = max(prev + min_seg, target - int(0.9 * sr))
            hi = min(total_len - min_seg, target + int(0.9 * sr))
            if hi <= lo + hop:
                cut = max(prev + min_seg, min(total_len - min_seg, target))
            else:
                seg = samples[lo:hi]
                nf = len(seg) // hop
                rms = np.sqrt(np.mean(seg[: nf * hop].reshape(nf, hop) ** 2, axis=1))
                # Gentle pull toward expected target
                dists = np.abs((lo + (np.arange(nf) + 0.5) * hop) - target) / sr
                best_f = int(np.argmin(rms + dists * 0.015))
                cut = lo + best_f * hop + hop // 2
            cuts.append(cut)
            prev = cut
    else:
        # DP over (cut_index k in 0..n_cuts-1, candidate_index j in 0..M-1)
        m = len(cands)
        neg_inf = -1e18
        dp = np.full((n_cuts, m), neg_inf, dtype=np.float64)
        parent = np.full((n_cuts, m), -1, dtype=np.int32)

        def _boundary_reward(k: int, cand_idx: int) -> float:
            pos, dur_s, score = cands[cand_idx]
            err_s = (pos - expected_b[k]) / sr
            # Penalize drifting far from proportional boundary, reward long quiet pause
            return score * 1.45 - 0.55 * (err_s * err_s)

        def _segment_penalty(k_seg: int, start_pos: int, end_pos: int) -> float:
            if end_pos - start_pos < min_seg:
                return -1e9
            actual_frac = (end_pos - start_pos) / total_len
            target_frac = float(weights[k_seg] / total_w)
            ratio = actual_frac / max(target_frac, 1e-6)
            if ratio < 0.35 or ratio > 2.4:
                return -12.0 * abs(math.log(max(ratio, 0.05)))
            return -2.2 * (math.log(ratio) ** 2)

        # Base case: first cut (end of scene 0)
        for j in range(m):
            pos = cands[j][0]
            dp[0, j] = _boundary_reward(0, j) + _segment_penalty(0, 0, pos)

        # Transitions
        for k in range(1, n_cuts):
            for j in range(k, m):
                pos_j = cands[j][0]
                b_rew = _boundary_reward(k, j)
                best_val = neg_inf
                best_i = -1
                for i in range(k - 1, j):
                    pos_i = cands[i][0]
                    if pos_j - pos_i < min_seg:
                        continue
                    val = dp[k - 1, i] + b_rew + _segment_penalty(k, pos_i, pos_j)
                    if val > best_val:
                        best_val = val
                        best_i = i
                dp[k, j] = best_val
                parent[k, j] = best_i

        # Final segment penalty (scene n_scenes - 1)
        best_last = -1
        best_total = neg_inf
        for j in range(n_cuts - 1, m):
            val = dp[n_cuts - 1, j] + _segment_penalty(n_scenes - 1, cands[j][0], total_len)
            if val > best_total:
                best_total = val
                best_last = j

        if best_last == -1 or best_total < -1e7:
            raise RuntimeError("DP pause alignment could not find valid strictly increasing scene cuts.")

        idxs = [0] * n_cuts
        cur = best_last
        for k in range(n_cuts - 1, -1, -1):
            idxs[k] = cur
            cur = int(parent[k, cur])

        cuts = [cands[j][0] for j in idxs]
        print(
            "[ALIGN] Pause-locked cuts (s): "
            + ", ".join(f"{c / sr:.2f} (gap {cands[idxs[k]][1]:.2f}s)" for k, c in enumerate(cuts))
        )

    spans: list[tuple[int, int]] = []
    start = 0
    for c in cuts:
        spans.append((start, c))
        start = c
    spans.append((start, total_len))
    return spans


# ---------------------------------------------------------------------------
# Gemini 3.8 Flash TTS API Calls (Interactions SDK -> REST -> Legacy)
# ---------------------------------------------------------------------------

def _synth_gemini_sdk(
    text: str,
    style: str,
    model: str,
    voice: str,
    api_key: str,
    temperature: float | None = None,
) -> bytes:
    from google import genai

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    gen_cfg: dict[str, Any] = {
        "speech_config": [{"voice": voice}],
    }
    if temperature is not None:
        gen_cfg["temperature"] = temperature

    interaction = client.interactions.create(
        model=model,
        input=[
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": style,
                            }
                        ],
                    }
                ],
            }
        ],
        response_format={"type": "audio", "mime_type": "audio/wav"},
        generation_config=gen_cfg,
    )
    output_audio = getattr(interaction, "output_audio", None)
    if output_audio is not None and getattr(output_audio, "data", None):
        data = output_audio.data
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    raise RuntimeError("Gemini interactions response contained no output_audio.data")


def _synth_gemini_rest(
    text: str,
    style: str,
    model: str,
    voice: str,
    api_key: str,
    temperature: float | None = None,
) -> bytes:
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
    gen_cfg: dict[str, Any] = {
        "speech_config": [{"voice": voice}],
    }
    if temperature is not None:
        gen_cfg["temperature"] = temperature

    payload = {
        "model": model,
        "input": [
            {
                "type": "user_input",
                "content": [
                    {
                        "type": "text",
                        "text": text,
                        "annotations": [
                            {
                                "type": "speech_metadata",
                                "style": style,
                            }
                        ],
                    }
                ],
            }
        ],
        "response_format": {"type": "audio", "mime_type": "audio/wav"},
        "generation_config": gen_cfg,
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    audio_b64 = None
    for step in data.get("steps", []):
        if step.get("type") == "model_output":
            for block in step.get("content", []):
                if block.get("type") == "audio" and block.get("data"):
                    audio_b64 = block["data"]
    if not audio_b64 and isinstance(data.get("output_audio"), dict):
        audio_b64 = data["output_audio"].get("data")
    if not audio_b64:
        raise RuntimeError(f"Unexpected REST TTS response keys: {list(data.keys())}")
    return base64.b64decode(audio_b64)


def _synth_gemini_generate_content_fallback(
    text: str,
    style: str,
    model: str,
    voice: str,
    api_key: str,
    temperature: float | None = None,
) -> bytes:
    """Legacy generateContent path in case an older preview model ID is set."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    prompt = f"{style}\n\n{text}" if ("preview" in model or "2.5" in model) else text
    cfg_kwargs: dict[str, Any] = {
        "response_modalities": ["AUDIO"],
        "speech_config": types.SpeechConfig(
            voice_config=types.VoiceConfig(
                prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
            )
        ),
    }
    if temperature is not None:
        cfg_kwargs["temperature"] = temperature

    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(**cfg_kwargs),
    )
    for cand in getattr(resp, "candidates", []) or []:
        for part in getattr(getattr(cand, "content", None), "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                data = inline.data
                return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    raise RuntimeError("No audio inline_data returned from generate_content")


def synthesize_gemini(
    text: str,
    style: str,
    model: str,
    voice: str,
    api_key: str,
    temperature: float = DEFAULT_SINGLE_TEMP,
) -> np.ndarray:
    """Call Gemini TTS trying temperature first, then omitting if rejected."""
    models_to_try = [model]
    if model == "gemini-3.8-flash-tts":
        models_to_try.append("gemini-3.8-flash-lite-tts")

    last_err: Exception | None = None
    for candidate_model in models_to_try:
        for attempt in range(1, 3):
            temps_to_try: list[float | None] = [temperature, None]
            for temp in temps_to_try:
                try:
                    raw = _synth_gemini_sdk(text, style, candidate_model, voice, api_key, temp)
                    return _decode_audio_to_pcm24k(raw)
                except Exception as sdk_err:
                    last_err = sdk_err
                    print(f"[TTS] SDK attempt {attempt} ({candidate_model}, temp={temp}) failed: {sdk_err}")
                    try:
                        raw = _synth_gemini_rest(text, style, candidate_model, voice, api_key, temp)
                        return _decode_audio_to_pcm24k(raw)
                    except Exception as rest_err:
                        last_err = rest_err
                        print(f"[TTS] REST attempt {attempt} ({candidate_model}, temp={temp}) failed: {rest_err}")
                    # Only retry without temperature if error hints at unsupported field
                    if temp is not None and "temperature" not in str(last_err).lower():
                        break
            try:
                raw = _synth_gemini_generate_content_fallback(
                    text, style, candidate_model, voice, api_key, temperature
                )
                return _decode_audio_to_pcm24k(raw)
            except Exception as gc_err:
                last_err = gc_err
                print(f"[TTS] generate_content fallback ({candidate_model}) failed: {gc_err}")
            if attempt < 2:
                time.sleep(2.5)

    raise RuntimeError(f"All Gemini TTS attempts failed: {last_err}")


def _synth_edge_tts(text: str, out_wav: Path, voice: str = "hi-IN-MadhurNeural") -> np.ndarray | None:
    try:
        import edge_tts  # type: ignore
    except ImportError:
        return None

    clean = _sanitize_tts_text(text)
    mp3_path = out_wav.with_suffix(".mp3")

    async def _run() -> None:
        comm = edge_tts.Communicate(clean, voice=voice, rate="+0%", pitch="-2Hz")
        await comm.save(str(mp3_path))

    try:
        asyncio.run(_run())
        subprocess.run(
            [
                "ffmpeg", "-y", "-i", str(mp3_path),
                "-ar", str(TARGET_SR), "-ac", "1", "-c:a", "pcm_s16le",
                str(out_wav),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        raw = out_wav.read_bytes()
        mp3_path.unlink(missing_ok=True)
        return _decode_audio_to_pcm24k(raw)
    except Exception as exc:
        print(f"[TTS] edge-tts fallback unavailable/failed: {exc}")
        mp3_path.unlink(missing_ok=True)
        return None


def _synth_silent_placeholder(text: str, duration_hint: float | None) -> np.ndarray:
    dur = _estimate_duration(text, duration_hint)
    return np.zeros(int(TARGET_SR * dur), dtype=np.float32)


# ---------------------------------------------------------------------------
# Main Orchestration: Single-Pass Master -> Broadcast Leveling -> Scene Cuts
# ---------------------------------------------------------------------------

def generate_voiceover(
    storyboard_path: Path = STORYBOARD_PATH,
    out_dir: Path = OUT_DIR,
    force_fallback: bool = False,
) -> dict[str, Any]:
    storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
    tts_cfg = storyboard.get("tts", {})
    model = os.environ.get("GEMINI_TTS_MODEL") or tts_cfg.get("model") or DEFAULT_MODEL
    voice = os.environ.get("GEMINI_TTS_VOICE") or tts_cfg.get("voice") or DEFAULT_VOICE
    single_temp = float(tts_cfg.get("temperature", DEFAULT_SINGLE_TEMP))
    fallback_temp = float(tts_cfg.get("fallback_temperature", DEFAULT_FALLBACK_TEMP))

    # Single unified anchor style across the ENTIRE episode
    narration_style = (
        storyboard.get("narration_style")
        or tts_cfg.get("style")
        or DEFAULT_NARRATION_STYLE
    ).strip()

    api_key = "" if force_fallback else os.environ.get("GEMINI_API_KEY", "").strip()
    scenes = storyboard["scenes"]
    texts = [_get_scene_tts_text(s) for s in scenes]

    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)
    raw_master_wav = out_dir / "voiceover_raw.wav"
    final_master_wav = out_dir / "voiceover.wav"

    provider_tag = "gemini-single-pass" if api_key else "local-fallback"
    print(f"[TTS] Mode: {provider_tag} | model={model} | voice={voice} | temp={single_temp}")
    print(f"[TTS] Unified narration_style: {narration_style}")

    spans: list[tuple[int, int]] | None = None
    master_raw: np.ndarray | None = None

    # 1. Preferred path: ONE single-pass Gemini TTS synthesis for 100% timbre continuity
    if api_key:
        full_script = SCENE_DELIMITER.join(texts)
        est_total = sum(_estimate_duration(t, s.get("duration_hint")) for t, s in zip(texts, scenes))
        print(f"[TTS] Single-pass script: {len(full_script)} chars, {len(scenes)} scenes (est ~{est_total:.1f}s)")

        for pass_try in range(1, 3):
            try:
                candidate = synthesize_gemini(
                    full_script,
                    narration_style,
                    model,
                    voice,
                    api_key,
                    temperature=single_temp,
                )
                candidate = _trim_silence(candidate, thresh=0.006, pad_ms=110)
                dur = len(candidate) / TARGET_SR
                print(f"[TTS] Single-pass try {pass_try} returned {dur:.2f}s (est ~{est_total:.1f}s)")

                # Reject runaway hallucinated trailing speech or severely truncated output
                if dur < max(18.0, est_total * 0.55) or dur > max(120.0, est_total * 1.55):
                    print(f"[TTS] Duration {dur:.2f}s outside sanity range — retrying single pass.")
                    continue

                spans = align_scene_boundaries(candidate, texts, sr=TARGET_SR)
                # Verify no absurdly clipped scene segment
                seg_durs = [(b - a) / TARGET_SR for a, b in spans]
                if min(seg_durs) < 1.5 or max(seg_durs) > 22.0:
                    print(f"[TTS] Alignment produced invalid segment duration {seg_durs} — retrying.")
                    spans = None
                    continue

                master_raw = candidate
                # Pad gentle tail silence on final scene
                tail_n = int(round(END_TAIL_SEC * TARGET_SR))
                master_raw = np.concatenate([master_raw, np.zeros(tail_n, dtype=np.float32)])
                # Extend final scene span to include tail
                spans[-1] = (spans[-1][0], len(master_raw))
                provider_tag = f"gemini-single-pass:{model}:{voice}"
                break
            except Exception as exc:
                print(f"[TTS] Single-pass attempt {pass_try} failed: {exc}")

    # 2. Fallback path: per-scene calls with steady anchor style & temperature=0.25
    if master_raw is None or spans is None:
        if api_key:
            print(f"[TTS] Falling back to per-scene steady synthesis (temp={fallback_temp}).")
            provider_tag = f"gemini-per-scene:{model}:{voice}"
        else:
            print("[TTS] GEMINI_API_KEY not set — using local offline fallback.")
            provider_tag = "local-fallback"

        chunks: list[np.ndarray] = []
        spans = []
        cursor_n = 0
        for idx, (scene, text) in enumerate(zip(scenes, texts)):
            sid = scene["id"]
            scene_wav = scenes_dir / f"{sid}.wav"
            if api_key:
                seg = synthesize_gemini(
                    text,
                    narration_style,
                    model,
                    voice,
                    api_key,
                    temperature=fallback_temp,
                )
                seg = _trim_silence(seg, thresh=0.006, pad_ms=90)
            else:
                edge_seg = _synth_edge_tts(text, scene_wav)
                if edge_seg is not None:
                    seg = _trim_silence(edge_seg, thresh=0.006, pad_ms=90)
                    provider_tag = "edge-tts:hi-IN-MadhurNeural"
                else:
                    seg = _synth_silent_placeholder(text, scene.get("duration_hint"))
                    provider_tag = "local-timing-placeholder"

            pad_after = float(
                scene.get("pad_after", END_TAIL_SEC if idx == len(scenes) - 1 else DEFAULT_GAP_SEC)
            )
            min_dur = float(scene.get("min_duration", 0.0))
            pad_after = max(pad_after, max(0.0, min_dur - len(seg) / TARGET_SR))
            padded = np.concatenate([seg, np.zeros(int(round(pad_after * TARGET_SR)), dtype=np.float32)])
            chunks.append(padded)
            spans.append((cursor_n, cursor_n + len(padded)))
            cursor_n += len(padded)

        master_raw = np.concatenate(chunks) if chunks else np.zeros(TARGET_SR, dtype=np.float32)

    # 3. Broadcast Audio Leveling across the FULL continuous master track
    _write_wav(raw_master_wav, master_raw, TARGET_SR)
    if provider_tag == "local-timing-placeholder":
        _write_wav(final_master_wav, master_raw, TARGET_SR)
        master_leveled = master_raw
    else:
        master_leveled = _apply_broadcast_leveling(raw_master_wav, final_master_wav)

    # Match length strictly to leveled master in case FFmpeg adjusted tail by 1-2 samples
    total_len = len(master_leveled)
    if spans:
        spans[-1] = (spans[-1][0], total_len)

    # 4. Export per-scene WAV clips & exact timings.json locked to leveled master
    scene_timings: list[dict[str, Any]] = []
    for idx, (scene, (s_idx, e_idx)) in enumerate(zip(scenes, spans)):
        sid = scene["id"]
        s_idx = max(0, min(s_idx, total_len))
        e_idx = max(s_idx, min(e_idx, total_len))
        seg = master_leveled[s_idx:e_idx]
        scene_wav = scenes_dir / f"{sid}.wav"
        _write_wav(scene_wav, seg, TARGET_SR)

        start = s_idx / TARGET_SR
        end = e_idx / TARGET_SR
        dur = end - start
        entry = {
            "index": idx,
            "id": sid,
            "layout": scene.get("layout", "tactical_map"),
            "start": round(start, 4),
            "end": round(end, 4),
            "audio_duration": round(dur, 4),
            "pad_after": 0.0,
            "duration": round(dur, 4),
            "wav": str(scene_wav.relative_to(ROOT)),
            "provider": provider_tag,
        }
        scene_timings.append(entry)
        print(
            f"[TTS] {idx + 1:02d}/{len(scenes):02d} {sid:22s} | "
            f"dur={dur:5.2f}s | window=[{start:5.2f}s..{end:5.2f}s]"
        )

    total_dur = total_len / TARGET_SR
    timings_payload = {
        "title": storyboard.get("title", ""),
        "provider": provider_tag,
        "model": model,
        "voice": voice,
        "narration_style": narration_style,
        "audio_filter": BROADCAST_FILTER_CHAIN,
        "sample_rate": TARGET_SR,
        "total_duration": round(total_dur, 4),
        "voiceover_wav": str(final_master_wav.relative_to(ROOT)),
        "scenes": scene_timings,
    }
    timings_path = out_dir / "timings.json"
    timings_path.write_text(json.dumps(timings_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TTS] Saved {final_master_wav} ({total_dur:.2f}s) and {timings_path}")
    return timings_payload


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Generate steady single-voice Hinglish documentary TTS with broadcast leveling."
    )
    parser.add_argument("--storyboard", type=Path, default=STORYBOARD_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fallback", action="store_true", help="Force offline fallback mode.")
    args = parser.parse_args()
    generate_voiceover(args.storyboard, args.out_dir, force_fallback=args.fallback)


if __name__ == "__main__":
    main()

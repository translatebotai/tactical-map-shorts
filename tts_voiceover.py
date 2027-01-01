#!/usr/bin/env python3
"""Generate dramatic Hinglish documentary voiceover locked to storyboard.json.

Primary mode (when GEMINI_API_KEY is set):
  - Calls Gemini 3.8 Flash TTS (`gemini-3.8-flash-tts`) via `google-genai` SDK
    pinned to `v1beta` with the deep documentary `Charon` voice.
  - Passes per-scene acting guidance via `speech_metadata.style` so Gemini 3.8
    treats `narration` strictly as a verbatim Hinglish transcript.
  - Includes automatic retry + REST API fallback if the SDK shape differs.

Fallback mode (ONLY if GEMINI_API_KEY is missing during local offline tests):
  - Tries `edge-tts` (`hi-IN-MadhurNeural`) if installed and reachable.
  - Otherwise synthesizes a clean quiet timing track matching estimated speech
    duration so local video rendering and SFX sync can be verified end-to-end.

Outputs:
  - output/scenes/<scene_id>.wav
  - output/voiceover.wav   (24 kHz mono 16-bit PCM)
  - output/timings.json    (exact start/end/duration per scene)
"""

from __future__ import annotations

import argparse
import asyncio
import base64
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parent
STORYBOARD_PATH = ROOT / "storyboard.json"
OUT_DIR = ROOT / "output"
SCENES_DIR = OUT_DIR / "scenes"

TARGET_SR = 24000
DEFAULT_MODEL = "gemini-3.8-flash-tts"
DEFAULT_VOICE = "Charon"
DEFAULT_GAP_SEC = 0.24
END_TAIL_SEC = 0.65


def _strip_inline_tags(text: str) -> str:
    """Remove Gemini inline vocal tags like <short pause> for fallback TTS."""
    cleaned = re.sub(r"<[^>]+>", " ", text)
    return re.sub(r"\s+", " ", cleaned).strip()


def _estimate_duration(text: str, hint: float | None = None) -> float:
    words = len(_strip_inline_tags(text).split())
    pauses = text.count("...") * 0.35 + text.count("<short pause>") * 0.45
    est = max(2.8, words / 2.45 + pauses + 0.35)
    if hint:
        return round(max(est, float(hint) * 0.92), 3)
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

    # Headerless 24kHz 16-bit signed little-endian PCM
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


def _trim_silence(samples: np.ndarray, thresh: float = 0.008, pad_ms: int = 80) -> np.ndarray:
    """Trim excessive leading/trailing silence while keeping natural breath pad."""
    above = np.where(np.abs(samples) > thresh)[0]
    if len(above) == 0:
        return samples
    pad = int(TARGET_SR * pad_ms / 1000.0)
    start = max(0, int(above[0]) - pad)
    end = min(len(samples), int(above[-1]) + pad)
    return samples[start:end]


def _normalize_speech(samples: np.ndarray, target_rms_db: float = -16.5) -> np.ndarray:
    """Normalize speech loudness consistently across all scenes."""
    active = samples[np.abs(samples) > 0.01]
    if len(active) < 100:
        return samples
    rms = float(np.sqrt(np.mean(active.astype(np.float64) ** 2)))
    if rms < 1e-6:
        return samples
    gain = (10.0 ** (target_rms_db / 20.0)) / rms
    out = samples * min(gain, 6.0)
    peak = float(np.max(np.abs(out)))
    if peak > 0.94:
        out *= 0.94 / peak
    return out.astype(np.float32)


def _synth_gemini_sdk(text: str, style: str, model: str, voice: str, api_key: str) -> bytes:
    from google import genai

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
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
        generation_config={
            "speech_config": [
                {"voice": voice},
            ]
        },
    )
    output_audio = getattr(interaction, "output_audio", None)
    if output_audio is not None and getattr(output_audio, "data", None):
        data = output_audio.data
        return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    raise RuntimeError("Gemini interactions response contained no output_audio.data")


def _synth_gemini_rest(text: str, style: str, model: str, voice: str, api_key: str) -> bytes:
    url = "https://generativelanguage.googleapis.com/v1beta/interactions"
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
        "generation_config": {
            "speech_config": [
                {"voice": voice},
            ]
        },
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
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    # Find last audio content block across steps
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
    text: str, style: str, model: str, voice: str, api_key: str
) -> bytes:
    """Legacy generateContent TTS path in case an older model ID is configured."""
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key, http_options={"api_version": "v1beta"})
    prompt = f"{style}\n\n{text}" if ("preview" in model or "2.5" in model) else text
    resp = client.models.generate_content(
        model=model,
        contents=prompt,
        config=types.GenerateContentConfig(
            response_modalities=["AUDIO"],
            speech_config=types.SpeechConfig(
                voice_config=types.VoiceConfig(
                    prebuilt_voice_config=types.PrebuiltVoiceConfig(voice_name=voice)
                )
            ),
        ),
    )
    for cand in getattr(resp, "candidates", []) or []:
        for part in getattr(getattr(cand, "content", None), "parts", []) or []:
            inline = getattr(part, "inline_data", None)
            if inline and getattr(inline, "data", None):
                data = inline.data
                return base64.b64decode(data) if isinstance(data, str) else bytes(data)
    raise RuntimeError("No audio inline_data returned from generate_content")


def synthesize_gemini(text: str, style: str, model: str, voice: str, api_key: str) -> np.ndarray:
    """Try Gemini Interactions SDK -> REST -> fallback models with backoff."""
    models_to_try = [model]
    if model == "gemini-3.8-flash-tts":
        models_to_try.append("gemini-3.8-flash-lite-tts")

    last_err: Exception | None = None
    for candidate_model in models_to_try:
        for attempt in range(1, 4):
            try:
                raw = _synth_gemini_sdk(text, style, candidate_model, voice, api_key)
                return _decode_audio_to_pcm24k(raw)
            except Exception as sdk_err:
                last_err = sdk_err
                print(f"[TTS] SDK attempt {attempt} ({candidate_model}) failed: {sdk_err}")
                try:
                    raw = _synth_gemini_rest(text, style, candidate_model, voice, api_key)
                    return _decode_audio_to_pcm24k(raw)
                except Exception as rest_err:
                    last_err = rest_err
                    print(f"[TTS] REST attempt {attempt} ({candidate_model}) failed: {rest_err}")
                try:
                    raw = _synth_gemini_generate_content_fallback(
                        text, style, candidate_model, voice, api_key
                    )
                    return _decode_audio_to_pcm24k(raw)
                except Exception as gc_err:
                    last_err = gc_err
                    print(f"[TTS] generate_content fallback failed ({candidate_model}): {gc_err}")
            if attempt < 3:
                sleep_s = 2.0 * attempt
                time.sleep(sleep_s)

    raise RuntimeError(f"All Gemini TTS attempts failed: {last_err}")


def _synth_edge_tts(text: str, out_wav: Path, voice: str = "hi-IN-MadhurNeural") -> np.ndarray | None:
    """Optional offline/local fallback using edge-tts if installed."""
    try:
        import edge_tts  # type: ignore
    except ImportError:
        return None

    clean = _strip_inline_tags(text)
    mp3_path = out_wav.with_suffix(".mp3")

    async def _run() -> None:
        comm = edge_tts.Communicate(clean, voice=voice, rate="-2%", pitch="-4Hz")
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
    """Pure-local silent timing track when neither GEMINI_API_KEY nor edge-tts is available."""
    dur = _estimate_duration(text, duration_hint)
    return np.zeros(int(TARGET_SR * dur), dtype=np.float32)


def generate_voiceover(
    storyboard_path: Path = STORYBOARD_PATH,
    out_dir: Path = OUT_DIR,
    force_fallback: bool = False,
) -> dict[str, Any]:
    storyboard = json.loads(storyboard_path.read_text(encoding="utf-8"))
    tts_cfg = storyboard.get("tts", {})
    model = os.environ.get("GEMINI_TTS_MODEL") or tts_cfg.get("model") or DEFAULT_MODEL
    voice = os.environ.get("GEMINI_TTS_VOICE") or tts_cfg.get("voice") or DEFAULT_VOICE
    api_key = "" if force_fallback else os.environ.get("GEMINI_API_KEY", "").strip()

    scenes_dir = out_dir / "scenes"
    scenes_dir.mkdir(parents=True, exist_ok=True)

    provider = "gemini" if api_key else "local-fallback"
    print(f"[TTS] Mode: {provider} | model={model} | voice={voice}")
    if not api_key:
        print("[TTS] GEMINI_API_KEY not set — using local fallback (edge-tts or timed silence).")

    scene_timings: list[dict[str, Any]] = []
    chunks: list[np.ndarray] = []
    cursor = 0.0

    scenes = storyboard["scenes"]
    for idx, scene in enumerate(scenes):
        sid = scene["id"]
        narration = scene["narration"].strip()
        style = scene.get(
            "tts_style",
            "Deep, authoritative historical documentary narrator, gripping measured pace, crisp Hinglish diction",
        )
        hint = scene.get("duration_hint")
        scene_wav = scenes_dir / f"{sid}.wav"

        if api_key:
            samples = synthesize_gemini(narration, style, model, voice, api_key)
            samples = _trim_silence(samples)
            samples = _normalize_speech(samples)
            used_provider = f"gemini:{model}:{voice}"
        else:
            edge_samples = _synth_edge_tts(narration, scene_wav)
            if edge_samples is not None:
                samples = _normalize_speech(_trim_silence(edge_samples))
                used_provider = "edge-tts:hi-IN-MadhurNeural"
            else:
                samples = _synth_silent_placeholder(narration, hint)
                used_provider = "local-timing-placeholder"

        _write_wav(scene_wav, samples, TARGET_SR)
        audio_dur = len(samples) / TARGET_SR

        # Add dramatic breath gap between scenes (longer tail on final scene)
        pad_after = float(scene.get("pad_after", END_TAIL_SEC if idx == len(scenes) - 1 else DEFAULT_GAP_SEC))
        # Ensure hook scene never flashes too briefly
        min_dur = float(scene.get("min_duration", 0.0))
        effective_pad = max(pad_after, max(0.0, min_dur - audio_dur))

        scene_dur = audio_dur + effective_pad
        start = cursor
        end = start + scene_dur
        cursor = end

        chunks.append(samples)
        chunks.append(np.zeros(int(round(effective_pad * TARGET_SR)), dtype=np.float32))

        entry = {
            "index": idx,
            "id": sid,
            "layout": scene.get("layout", "tactical_map"),
            "start": round(start, 4),
            "end": round(end, 4),
            "audio_duration": round(audio_dur, 4),
            "pad_after": round(effective_pad, 4),
            "duration": round(scene_dur, 4),
            "wav": str(scene_wav.relative_to(ROOT)),
            "provider": used_provider,
        }
        scene_timings.append(entry)
        print(
            f"[TTS] {idx + 1:02d}/{len(scenes):02d} {sid:22s} | "
            f"audio={audio_dur:5.2f}s | pad={effective_pad:4.2f}s | "
            f"window=[{start:5.2f}s..{end:5.2f}s]"
        )

    full_audio = np.concatenate(chunks) if chunks else np.zeros(TARGET_SR, dtype=np.float32)
    voiceover_wav = out_dir / "voiceover.wav"
    _write_wav(voiceover_wav, full_audio, TARGET_SR)
    total_dur = len(full_audio) / TARGET_SR

    timings_payload = {
        "title": storyboard.get("title", ""),
        "provider": provider,
        "model": model,
        "voice": voice,
        "sample_rate": TARGET_SR,
        "total_duration": round(total_dur, 4),
        "voiceover_wav": str(voiceover_wav.relative_to(ROOT)),
        "scenes": scene_timings,
    }
    timings_path = out_dir / "timings.json"
    timings_path.write_text(json.dumps(timings_payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[TTS] Saved {voiceover_wav} ({total_dur:.2f}s) and {timings_path}")
    return timings_payload


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Hinglish TTS voiceover for tactical map shorts.")
    parser.add_argument("--storyboard", type=Path, default=STORYBOARD_PATH)
    parser.add_argument("--out-dir", type=Path, default=OUT_DIR)
    parser.add_argument("--fallback", action="store_true", help="Force offline fallback mode (for local testing).")
    args = parser.parse_args()
    generate_voiceover(args.storyboard, args.out_dir, force_fallback=args.fallback)


if __name__ == "__main__":
    main()

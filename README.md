# Tactical Map Battle Shorts Studio (9:16)

Automated **"Kings and Generals / History With Sohail"** style YouTube Shorts pipeline powered by **Gemini 3.8 Flash TTS (`Charon` voice)**, procedural war SFX, **Playwright + HTML5/SVG**, and **FFmpeg**.

## Architecture

| Component | Purpose |
| :--- | :--- |
| [`.agents/skills/tactical-map-director/SKILL.md`](.agents/skills/tactical-map-director/SKILL.md) | Hinglish documentary storyteller persona, 4-layout anti-inauthentic pacing rules, 4–6s hook rule, and `storyboard.json` contract. |
| [`tts_voiceover.py`](tts_voiceover.py) | Generates dramatic Hinglish narration per scene via Gemini TTS (`gemini-3.8-flash-tts`, `Charon` voice, `v1beta`) and exports exact scene durations to `output/timings.json`. Includes local fallback mode when `GEMINI_API_KEY` is unset. |
| [`generate_war_sfx.py`](generate_war_sfx.py) | Synthesizes cinema-grade war SFX in `assets/sfx/` (`drum_hit.wav`, `map_whoosh.wav`, `clash.wav`, `capture.wav`, and `-24dB` `ambient_drone.wav`). |
| [`render_map_short.py`](render_map_short.py) | Renders `1080x1920` @ `30fps` vertical video across 4 dynamic layouts (`tactical_map`, `clash_card`, `parchment_chronicle`, `archival_zoom`), mixes audio + timed SFX + ducked drone bed, and encodes `output/final_map_short.mp4`. |
| [`storyboard.json`](storyboard.json) | Active episode spec — **1526 First Battle of Panipat: Babur vs Ibrahim Lodi**. |
| [`.github/workflows/render_map.yml`](.github/workflows/render_map.yml) | Runs automatically on push to `main` (and `workflow_dispatch`), renders with `secrets.GEMINI_API_KEY`, and publishes `output/final_map_short.mp4` to the **`latest-map-short`** GitHub Release. |

## Local Quickstart

```bash
pip install -r requirements.txt
playwright install chromium

python generate_war_sfx.py
GEMINI_API_KEY="your-key" python tts_voiceover.py   # omit key for offline timing fallback
python render_map_short.py --fps 30
```

To inspect keyframe layouts quickly without encoding video:

```bash
python render_map_short.py --preview-only
```

## Download Latest Render

Push to `main` or manually trigger **Render Tactical Map Short** in GitHub Actions, then download `final_map_short.mp4` from the **`latest-map-short`** Release for instant phone playback.
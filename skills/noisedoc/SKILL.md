---
name: noisedoc
description: Diagnose a strange car or home appliance noise from an audio or video recording. Use when the user shares a recording of a hum, squeal, click, thump, rattle or grinding and asks what it is, or says things like what is this noise, my car makes a sound, רעש באוטו, מה הרעש הזה.
---

# NoiseDoc

Turn a noise recording into a spectrogram, ranked likely causes and a sentence for the mechanic.

## Steps

1. Find the recording path. Phone formats are fine (m4a, mp3, mp4, webm). ffmpeg is needed for non WAV files.
2. Ask only what is missing and matters:
   - Car or home appliance?
   - For a car: speed during the recording. A steady speed like `30`, or a ramp like `20:60` if they accelerated. A ramp gives the strongest result.
   - Optional: tire size (like 205/55R16) and engine RPM.
3. Run:
   ```bash
   uvx noisedoc analyze "<file>" --speed 20:60 --lang both --json
   ```
   Use `--context home` for appliances. If the noisedoc MCP server is connected, call `analyze_noise` instead.
4. Show the spectrogram PNG (path is in `spectrogram_png`).
5. Answer in the user's language:
   - The top 2 or 3 causes with their confidence and the evidence lines
   - The mechanic sentence, ready to copy
   - The follow up questions that would sharpen the result
6. Always keep the disclaimer: this ranks possibilities, it is not a diagnosis. If they describe grinding, burning smell, or the car pulling to one side, tell them to stop driving and get it checked.

## Rules

- Never present the top result as certain, even at high confidence.
- If the result is `unclear` or `road_noise`, suggest re recording closer to the source, with windows closed and music off, while accelerating from 20 to 60 km/h.
- Safety first: the person driving should not record. A passenger records.

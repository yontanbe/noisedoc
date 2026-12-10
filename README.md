# NoiseDoc

Shazam for broken machines. Record a strange noise from your car or a home appliance and get, in seconds:

1. A spectrogram with the dominant pitch tracked over time
2. Ranked likely causes (wheel bearing, tire, CV joint, brakes, belt, engine, loose part, electrical hum, motor imbalance)
3. A ready sentence to read to your mechanic, in English and Hebrew

A viral r/ClaudeAI thread had Claude diagnose a rear wheel bearing from a two minute recording, confirmed by the garage. It took 18 minutes of back and forth. NoiseDoc packages the same physics so it takes seconds.

**Website and fault lab:** https://yontanbe.github.io/noisedoc/
**Record in your browser, nothing is uploaded:** https://yontanbe.github.io/noisedoc/app.html

> NoiseDoc ranks possibilities from one recording. It is not a mechanic. Confidence is capped at 0.85 by design. Have a professional confirm before replacing parts, and stop driving if you hear grinding or the car pulls.

## Guides and website

- Website and demo: https://yontanbe.github.io/noisedoc/
- Full guide in English: https://jonathanai.io/blog/noisedoc-car-noise-diagnosis
- מדריך מלא בעברית: https://theailazyleader.com/he/blog/noisedoc-car-noise-diagnosis-guide-hebrew
- More free tools: https://github.com/yontanbe/free-tools

## Install

```bash
uvx --from git+https://github.com/yontanbe/noisedoc noisedoc analyze clip.m4a --speed 20:60
# or
pip install git+https://github.com/yontanbe/noisedoc
```

Phone formats (m4a, mp3, ogg, webm, mp4) need `ffmpeg` on your PATH. WAV works without it.

## Usage

```bash
# Best: record while slowly accelerating from 20 to 60 km/h (a passenger records, phone on the dashboard)
noisedoc analyze hum.m4a --speed 20:60 --tire 205/55R16

# Steady speed
noisedoc analyze hum.m4a --speed 30

# Hebrew, or both languages
noisedoc analyze hum.m4a --speed 30 --lang he
noisedoc analyze hum.m4a --speed 30 --lang both

# Home appliances (washer, fridge, fan, dryer)
noisedoc analyze washer.wav --context home

# JSON for scripts and agents
noisedoc analyze hum.m4a --speed 20:60 --json

# Generate demo sounds
noisedoc sample wheel-bearing --speed 20:60 -o bearing.wav
```

Every run also writes `<file>.noisedoc.png`, the spectrogram.

## How it works

| What it measures | Why it matters |
| --- | --- |
| Tonal peaks per frame, above a running median floor | A bearing hums, a brake squeals, road noise does not |
| Whether the pitch follows speed (speed ramp correlation) | Wheel faults scale with wheel rotation, engine faults do not |
| Wheel order: pitch divided by wheel revolutions per second | Uses tire size: `v / (pi * D)` |
| Kurtosis and impact timing in low and high bands | Thumps (tires) and clicks (CV joints) are impulsive |
| Impacts per wheel revolution | 1 per revolution is a tire or wheel, several is a CV joint |
| Mains harmonics (50 or 60 Hz) | Electrical hum from compressors and transformers |
| Engine firing frequency, when `--rpm` is given | `rpm / 60 * cylinders / 2` |

Rules combine the evidence into ranked scores. Nothing is sent anywhere.

## Use it from Claude Code, Cursor or Codex

### MCP server

```bash
claude mcp add noisedoc -- uvx --from "noisedoc[mcp] @ git+https://github.com/yontanbe/noisedoc" noisedoc-mcp
```

Cursor or any MCP client:

```json
{ "mcpServers": { "noisedoc": { "command": "uvx", "args": ["--from", "noisedoc[mcp] @ git+https://github.com/yontanbe/noisedoc", "noisedoc-mcp"] } } }
```

Tools: `analyze_noise(path, context, speed, tire, rpm, lang)`, `analyze_noise_base64(...)`, `make_sample(kind, out_path, speed)`.

### Skill

Copy `skills/noisedoc` into `~/.claude/skills/` (or your project's `.claude/skills/`). Then drop a recording into Claude Code and say "what is this noise?".

## Development

```bash
pip install -e ".[dev,mcp]"
pytest                       # Python engine, CLI, ffmpeg formats, MCP round trip
cd docs && node --test       # Browser engine
```

The web demo in `docs/` is served by GitHub Pages and has its own dependency free JS port of the engine (`docs/engine.js`), tested against the same synthetic faults.

## License

MIT

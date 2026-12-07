"""MCP server exposing NoiseDoc to Claude Code, Cursor, Codex and any MCP client.

Run:  uvx --from "noisedoc[mcp]" noisedoc-mcp
"""
from __future__ import annotations

import base64
import os
import tempfile

from .audio import SAMPLE_KINDS, TARGET_SR, synth, write_wav
from .cli import analyze_file
from .render import render_text

try:  # mcp >= 2
    from mcp.server.mcpserver import MCPServer as _Server
except ImportError:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server  # type: ignore

server = _Server(
    name="noisedoc",
    instructions=(
        "Analyze recordings of strange car or appliance noises. Always pass the driving speed "
        "(or a ramp like 20:60) for car recordings. Present results as ranked possibilities, never as a certain diagnosis."
    ),
)


@server.tool()
def analyze_noise(path: str, context: str = "car", speed: str | None = None, tire: str | None = None,
                  rpm: float | None = None, lang: str = "en", spectrogram: bool = True) -> dict:
    """Analyze an audio file of a strange noise and rank the likely mechanical causes.

    Args:
        path: Absolute path to the recording (wav, m4a, mp3, ogg, webm, mp4).
        context: "car" or "home" (appliances).
        speed: Car speed in km/h during the recording, e.g. "30", or an acceleration ramp like "20:60".
        tire: Optional tire size like "205/55R16" for exact wheel rotation math.
        rpm: Optional engine RPM.
        lang: "en", "he" or "both" for the summary text.
        spectrogram: Save a spectrogram PNG next to the file and return its path.
    """
    if not os.path.isabs(path):
        path = os.path.abspath(path)
    png = os.path.splitext(path)[0] + ".noisedoc.png" if spectrogram else None
    report = analyze_file(path, context=context, speed=speed, tire=tire, rpm=rpm, png=png)
    out = report.to_dict()
    out["summary"] = render_text(report, lang)
    if png:
        out["spectrogram_png"] = png
    return out


@server.tool()
def analyze_noise_base64(audio_base64: str, filename: str = "clip.wav", context: str = "car",
                         speed: str | None = None, lang: str = "en") -> dict:
    """Same as analyze_noise but for audio sent inline as base64 (when the client has no file path)."""
    suffix = os.path.splitext(filename)[1] or ".wav"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as fh:
        fh.write(base64.b64decode(audio_base64))
        tmp = fh.name
    try:
        report = analyze_file(tmp, context=context, speed=speed)
        out = report.to_dict()
        out["summary"] = render_text(report, lang)
        return out
    finally:
        os.unlink(tmp)


@server.tool()
def make_sample(kind: str, out_path: str, speed: str = "30") -> str:
    """Write a synthetic fault sound for testing.

    kind: wheel-bearing, tire-thump, cv-click, brake-squeal, belt-squeal,
    mains-hum, fan-imbalance, rattle or road-only.
    """
    if kind not in SAMPLE_KINDS:
        raise ValueError(f"kind must be one of {SAMPLE_KINDS}")
    from .analyze import parse_speed
    v0, v1 = parse_speed(speed)
    write_wav(out_path, synth(kind, speed_start=v0, speed_end=v1), TARGET_SR)
    return out_path


def main() -> None:
    server.run()


if __name__ == "__main__":
    main()

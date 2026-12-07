"""noisedoc command line.

    noisedoc analyze clip.m4a --speed 20:60 --tire 205/55R16
    noisedoc analyze fridge.wav --context home --lang he
    noisedoc sample wheel-bearing --speed 20:60 -o bearing.wav
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import __version__
from .analyze import Context, analyze_signal, parse_speed, parse_tire
from .audio import SAMPLE_KINDS, TARGET_SR, load_audio, synth, write_wav
from .render import render_text


def analyze_file(path: str, context: str = "car", speed=None, tire: str | None = None,
                 rpm: float | None = None, cylinders: int = 4, mains: float | None = None,
                 png: str | None = None):
    ctx = Context(kind=context, speed=parse_speed(speed), tire_diameter_m=parse_tire(tire),
                  rpm=rpm, cylinders=cylinders, mains_hz=mains)
    x, sr = load_audio(path)
    report, feats = analyze_signal(x, sr, ctx, path=str(path))
    if png:
        from .plot import save_spectrogram
        save_spectrogram(x, sr, png, report, feats, ctx)
    return report


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="noisedoc", description="Shazam for broken machines. Rank likely causes of a strange noise.")
    p.add_argument("--version", action="version", version=f"noisedoc {__version__}")
    sub = p.add_subparsers(dest="cmd")

    a = sub.add_parser("analyze", help="Analyze a recording")
    a.add_argument("file")
    a.add_argument("--context", choices=["car", "home"], default="car")
    a.add_argument("--speed", help="km/h while recording, e.g. 30, or a ramp like 20:60")
    a.add_argument("--tire", help="Tire size like 205/55R16 (default diameter 0.65 m)")
    a.add_argument("--rpm", type=float, help="Engine RPM if known")
    a.add_argument("--cylinders", type=int, default=4)
    a.add_argument("--mains", type=float, choices=[50.0, 60.0], help="Mains frequency (50 in Israel and Europe)")
    a.add_argument("--lang", choices=["en", "he", "both"], default="en")
    a.add_argument("--json", action="store_true", help="Print the full report as JSON")
    a.add_argument("--png", help="Save a spectrogram image (default: <file>.noisedoc.png)")
    a.add_argument("--no-png", action="store_true")

    s = sub.add_parser("sample", help="Generate a synthetic fault sound for demos and testing")
    s.add_argument("kind", choices=SAMPLE_KINDS)
    s.add_argument("-o", "--out", required=True)
    s.add_argument("--speed", default="30")
    s.add_argument("--seconds", type=float, default=6.0)

    args = p.parse_args(argv)
    if args.cmd is None:
        p.print_help()
        return 0

    try:
        if args.cmd == "sample":
            v0, v1 = parse_speed(args.speed)
            write_wav(args.out, synth(args.kind, seconds=args.seconds, speed_start=v0, speed_end=v1), TARGET_SR)
            print(f"Wrote {args.out}")
            return 0

        png = None if args.no_png else (args.png or str(Path(args.file).with_suffix("")) + ".noisedoc.png")
        report = analyze_file(args.file, args.context, args.speed, args.tire, args.rpm,
                              args.cylinders, args.mains, png)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"noisedoc: {e}", file=sys.stderr)
        return 2

    if args.json:
        out = report.to_dict()
        if png:
            out["spectrogram_png"] = png
        print(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        print(render_text(report, args.lang))
        if png:
            print(f"\nSpectrogram: {png}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

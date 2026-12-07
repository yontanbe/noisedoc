import json
import shutil
import subprocess
import sys

import pytest

from noisedoc.audio import load_audio
from noisedoc.cli import main


def run(argv, capsys):
    code = main(argv)
    out = capsys.readouterr()
    return code, out.out, out.err


def test_sample_then_analyze_text_and_png(tmp_path, capsys):
    wav = tmp_path / "bearing.wav"
    assert run(["sample", "wheel-bearing", "-o", str(wav), "--speed", "20:60"], capsys)[0] == 0
    code, out, _ = run(["analyze", str(wav), "--speed", "20:60", "--lang", "both"], capsys)
    assert code == 0
    assert "1. Wheel bearing" in out
    assert "1. מיסב גלגל" in out
    png = tmp_path / "bearing.noisedoc.png"
    assert png.exists() and png.stat().st_size > 20_000
    assert png.read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"


def test_json_output(tmp_path, capsys):
    wav = tmp_path / "thump.wav"
    run(["sample", "tire-thump", "-o", str(wav)], capsys)
    code, out, _ = run(["analyze", str(wav), "--speed", "30", "--json", "--no-png"], capsys)
    data = json.loads(out)
    assert code == 0
    assert data["candidates"][0]["id"] == "tire_wheel"
    assert "spectrogram_png" not in data
    assert data["elapsed_s"] < 4


def test_tire_size_option(tmp_path, capsys):
    wav = tmp_path / "b.wav"
    run(["sample", "wheel-bearing", "-o", str(wav)], capsys)
    code, out, _ = run(["analyze", str(wav), "--speed", "30", "--tire", "205/55R16", "--json", "--no-png"], capsys)
    assert json.loads(out)["context"]["tire_diameter_m"] == pytest.approx(0.632, abs=0.002)


def test_missing_file_exit_code(capsys):
    code, _, err = run(["analyze", "/nope/missing.wav"], capsys)
    assert code == 2 and "not found" in err


def test_bad_speed_exit_code(tmp_path, capsys):
    wav = tmp_path / "b.wav"
    run(["sample", "road-only", "-o", str(wav)], capsys)
    code, _, err = run(["analyze", str(wav), "--speed", "fast"], capsys)
    assert code == 2


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="ffmpeg not installed")
def test_phone_formats_via_ffmpeg(tmp_path, capsys):
    wav = tmp_path / "b.wav"
    m4a = tmp_path / "b.m4a"
    run(["sample", "wheel-bearing", "-o", str(wav)], capsys)
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", str(m4a)], check=True)
    x, sr = load_audio(m4a)
    assert sr == 32000 and len(x) > sr * 5
    code, out, _ = run(["analyze", str(m4a), "--speed", "30", "--no-png"], capsys)
    assert code == 0 and "1. Wheel bearing" in out


def test_module_entrypoint(tmp_path):
    res = subprocess.run([sys.executable, "-m", "noisedoc.cli", "--version"], capture_output=True, text=True,
                         env={"PYTHONPATH": "src", "PATH": "/usr/bin:/bin"})
    assert res.returncode == 0 and "noisedoc 0.1.0" in res.stdout

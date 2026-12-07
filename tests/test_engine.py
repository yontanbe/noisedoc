import math

import numpy as np
import pytest

from noisedoc.analyze import MAX_CONFIDENCE, Context, analyze_signal, parse_speed, parse_tire
from noisedoc.audio import TARGET_SR, synth, wheel_hz


def top(kind, ctx, seed=5, **kw):
    report, feats = analyze_signal(synth(kind, seed=seed, **kw), TARGET_SR, ctx)
    return report.candidates[0]["id"], report, feats


CAR_CASES = [
    ("wheel-bearing", "wheel_bearing"),
    ("tire-thump", "tire_wheel"),
    ("cv-click", "cv_joint"),
    ("brake-squeal", "brake_squeal"),
    ("belt-squeal", "belt_squeal"),
    ("road-only", "road_noise"),
]


@pytest.mark.parametrize("kind,expected", CAR_CASES)
@pytest.mark.parametrize("seed", [1, 2, 3])
def test_car_faults_rank_first_at_steady_speed(kind, expected, seed):
    got, _, _ = top(kind, Context(kind="car", speed=(30, 30)), seed=seed)
    assert got == expected


@pytest.mark.parametrize("kind,expected", [
    ("wheel-bearing", "wheel_bearing"), ("tire-thump", "tire_wheel"),
    ("cv-click", "cv_joint"), ("belt-squeal", "belt_squeal")])
def test_car_faults_rank_first_during_speed_ramp(kind, expected):
    got, _, _ = top(kind, Context(kind="car", speed=(20, 60)), speed_start=20, speed_end=60)
    assert got == expected


@pytest.mark.parametrize("kind,expected", [
    ("mains-hum", "electrical_hum"), ("fan-imbalance", "motor_imbalance"), ("rattle", "loose_part")])
def test_home_faults(kind, expected):
    got, _, _ = top(kind, Context(kind="home"))
    assert got == expected


def test_bearing_pitch_tracks_speed_ramp():
    _, report, feats = top("wheel-bearing", Context(speed=(20, 60)), speed_start=20, speed_end=60)
    assert feats.speed_corr > 0.8
    assert 25 <= feats.speed_order <= 35  # synth uses order 30
    assert report.candidates[0]["confidence"] == "high"
    assert any("rises with speed" in e for e in report.candidates[0]["evidence_en"])


def test_speed_ramp_raises_confidence_over_unknown_speed():
    _, r_none, _ = top("wheel-bearing", Context())
    _, r_ramp, _ = top("wheel-bearing", Context(speed=(20, 60)), speed_start=20, speed_end=60)
    assert r_ramp.candidates[0]["score"] > r_none.candidates[0]["score"]


def test_thump_is_once_per_wheel_revolution():
    _, _, feats = top("tire-thump", Context(speed=(30, 30)))
    assert abs(feats.rep_order - 1.0) < 0.1
    assert abs(feats.rep_hz - wheel_hz(30)) < 0.4


def test_cv_clicks_per_revolution():
    _, report, feats = top("cv-click", Context(speed=(30, 30)))
    assert round(feats.rep_order) == 3
    assert any("3 clicks per wheel revolution" in e for e in report.candidates[0]["evidence_en"])


def test_brake_vs_belt_is_split_by_pitch_stability():
    _, r_brake, _ = top("brake-squeal", Context(speed=(30, 30)))
    _, r_belt, _ = top("belt-squeal", Context(speed=(30, 30)))
    assert [c["id"] for c in r_brake.candidates][:2] == ["brake_squeal", "belt_squeal"]
    assert [c["id"] for c in r_belt.candidates][:2] == ["belt_squeal", "brake_squeal"]


def test_confidence_is_always_capped():
    for kind in ("wheel-bearing", "mains-hum", "tire-thump"):
        ctx = Context(kind="home" if kind == "mains-hum" else "car", speed=None if kind == "mains-hum" else (20, 60))
        _, report, _ = top(kind, ctx, speed_start=20, speed_end=60)
        assert all(c["score"] <= MAX_CONFIDENCE for c in report.candidates)


def test_engine_rpm_match_beats_bearing():
    # A 4 cylinder engine at 3000 rpm fires at 100 Hz. Make a steady 100 Hz drone.
    t = np.arange(int(6 * TARGET_SR)) / TARGET_SR
    x = np.sin(2 * np.pi * 100 * t) + 0.02 * np.random.default_rng(0).standard_normal(len(t))
    report, _ = analyze_signal(x, TARGET_SR, Context(speed=(50, 50), rpm=3000, mains_hz=60))
    assert report.candidates[0]["id"] == "engine_or_exhaust"


def test_report_contains_both_languages_and_disclaimer():
    _, report, _ = top("wheel-bearing", Context(speed=(30, 30)))
    assert "mechanic" not in report.mechanic_he
    assert "מיסב גלגל" in report.mechanic_he
    assert "Wheel bearing".lower() in report.mechanic_en.lower()
    assert "not a mechanic" in report.disclaimer_en
    assert "לא מכונאי" in report.disclaimer_he


def test_missing_speed_prompts_for_ramp_recording():
    _, report, _ = top("wheel-bearing", Context())
    assert "20:60" in report.questions_en[0]


def test_short_clip_is_rejected():
    with pytest.raises(ValueError):
        analyze_signal(np.zeros(TARGET_SR // 2), TARGET_SR, Context())


def test_silence_does_not_crash_and_is_low_confidence():
    report, _ = analyze_signal(np.zeros(TARGET_SR * 3) + 1e-6, TARGET_SR, Context())
    assert report.candidates[0]["confidence"] in ("low", "medium")


def test_analysis_is_fast():
    report, _ = analyze_signal(synth("wheel-bearing", seconds=30), TARGET_SR, Context(speed=(30, 30)))
    assert report.elapsed_s < 4.0


@pytest.mark.parametrize("size,expected", [("205/55R16", 0.632), ("225/45 ZR17", 0.634), (None, 0.65)])
def test_parse_tire(size, expected):
    assert math.isclose(parse_tire(size), expected, abs_tol=0.002)


def test_parse_tire_rejects_garbage():
    with pytest.raises(ValueError):
        parse_tire("big wheel")


def test_parse_speed():
    assert parse_speed("30") == (30, 30)
    assert parse_speed("20:60") == (20, 60)
    assert parse_speed(None) is None
    with pytest.raises(ValueError):
        parse_speed("1:2:3")

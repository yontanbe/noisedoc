"""Signal features and rule based fault ranking.

NoiseDoc never claims a diagnosis. It measures a few physical properties of a
recording (tonal peaks, impulsiveness, repetition rate, whether the pitch
follows vehicle speed) and ranks the faults those properties are consistent
with. Confidence is capped so a single phone recording can never read as
certain.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass, field, asdict

import numpy as np
from scipy.signal import butter, find_peaks, hilbert, medfilt, sosfiltfilt, spectrogram, welch
from scipy.ndimage import median_filter
from scipy.stats import kurtosis

from .knowledge import FAULTS, Fault

MAX_CONFIDENCE = 0.85
MAINS = (50.0, 60.0)


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------

def parse_tire(size: str | None) -> float:
    """Return tire outer diameter in metres from a size like 205/55R16. Default 0.65 m."""
    if not size:
        return 0.65
    m = re.match(r"^\s*(\d{3})\s*/\s*(\d{2})\s*Z?R\s*(\d{2})\s*$", size.upper())
    if not m:
        raise ValueError(f"Tire size should look like 205/55R16, got: {size}")
    width_mm, aspect, rim_in = int(m.group(1)), int(m.group(2)), int(m.group(3))
    return (rim_in * 25.4 + 2 * width_mm * aspect / 100.0) / 1000.0


def parse_speed(speed: str | float | None) -> tuple[float, float] | None:
    """'30' -> (30, 30); '20:60' -> (20, 60) for a steady acceleration during the clip."""
    if speed is None or speed == "":
        return None
    if isinstance(speed, (int, float)):
        return float(speed), float(speed)
    parts = str(speed).split(":")
    if len(parts) == 1:
        v = float(parts[0])
        return v, v
    if len(parts) == 2:
        return float(parts[0]), float(parts[1])
    raise ValueError("Speed should be a number like 30 or a ramp like 20:60 (km/h)")


@dataclass
class Context:
    kind: str = "car"                  # car | home
    speed: tuple[float, float] | None = None
    tire_diameter_m: float = 0.65
    rpm: float | None = None
    cylinders: int = 4
    mains_hz: float | None = None      # 50 in Israel/Europe, 60 in the US. None = detect both.


# ----------------------------------------------------------------------------
# Features
# ----------------------------------------------------------------------------

@dataclass
class Peak:
    hz: float
    prominence_db: float


@dataclass
class Features:
    duration_s: float
    rms_db: float
    peaks: list[Peak]
    tonality_db: float
    band_share: dict[str, float]
    kurtosis_low: float
    kurtosis_high: float
    rep_hz: float | None
    rep_strength: float
    rep_band: str | None
    ridge_hz: list[float]
    ridge_times: list[float]
    ridge_cv: float
    high_tone_cv: float | None
    hum_tone: tuple[float, float] = (0.0, 0.0)    # (median Hz, median dB above floor) per frame
    high_tone: tuple[float, float] = (0.0, 0.0)
    rep_order: float | None = None        # impacts per wheel revolution
    rep_order_cv: float | None = None
    speed_corr: float | None = None
    speed_order: float | None = None
    speed_order_cv: float | None = None
    wheel_hz: float | None = None
    mains_match: float | None = None


BANDS = {
    "sub_120": (15, 120),
    "low_120_600": (120, 600),
    "mid_600_2k": (600, 2000),
    "high_2k_8k": (2000, 8000),
    "top_8k_16k": (8000, 15500),
}


def _bandpass(x, sr, lo, hi):
    hi = min(hi, sr / 2 * 0.95)
    sos = butter(4, [lo, hi], btype="band", fs=sr, output="sos")
    return sosfiltfilt(sos, x)


def _envelope_rate(x, sr, lo, hi) -> tuple[float | None, float, float]:
    """Repetition rate of bursts in a band. Returns (hz, strength, kurtosis)."""
    band = _bandpass(x, sr, lo, hi)
    k = float(kurtosis(band, fisher=False))
    env = np.abs(hilbert(band))
    dec = max(1, sr // 1000)
    env = env[::dec]
    env_sr = sr / dec
    env = env - env.mean()
    if len(env) < env_sr:  # need at least 1 second
        return None, 0.0, k
    spec = np.abs(np.fft.rfft(env * np.hanning(len(env))))
    freqs = np.fft.rfftfreq(len(env), 1 / env_sr)
    sel = (freqs >= 1.0) & (freqs <= 80.0)
    if not np.any(sel):
        return None, 0.0, k
    s, f = spec[sel], freqs[sel]
    floor = np.median(s) + 1e-12
    peaks, _ = find_peaks(s, height=floor * 4)
    if len(peaks) == 0:
        return None, float(s.max() / floor), k
    top = s[peaks].max()
    # Lowest strong peak is the fundamental; harmonics of an impulse train are also strong.
    strong = [p for p in peaks if s[p] >= 0.5 * top]
    p0 = min(strong, key=lambda p: f[p])
    return float(f[p0]), float(s[p0] / floor), k


def _onsets(x, sr, lo, hi) -> np.ndarray:
    """Times (s) of individual impacts in a band, for impulsive sounds."""
    band = _bandpass(x, sr, lo, hi)
    env = np.abs(hilbert(band))
    dec = max(1, sr // 2000)
    env = env[::dec]
    env_sr = sr / dec
    med = np.median(env)
    mad = np.median(np.abs(env - med)) + 1e-12
    pk, _ = find_peaks(env, height=med + 12 * mad, distance=int(0.03 * env_sr))
    return pk / env_sr


def _wheel_hz_at(t, ctx: Context, duration: float):
    v0, v1 = ctx.speed
    v = v0 + (v1 - v0) * (np.asarray(t) / duration)
    return (v / 3.6) / (math.pi * ctx.tire_diameter_m)


def extract(x: np.ndarray, sr: int, ctx: Context) -> Features:
    x = x - np.mean(x)
    duration = len(x) / sr
    if duration < 1.0:
        raise ValueError("Recording is shorter than 1 second. Record at least 3 to 5 seconds of the noise.")
    rms = float(np.sqrt(np.mean(x ** 2)) + 1e-12)

    nper = min(8192, len(x))
    freqs, psd = welch(x, sr, nperseg=nper)
    psd_db = 10 * np.log10(psd + 1e-20)

    # Tonal peaks: prominence over the local floor.
    sel = (freqs >= 15) & (freqs <= 15500)
    f_sel, db_sel = freqs[sel], psd_db[sel]
    # Height over a running median floor, so spectral notches never fake a tone.
    floor = median_filter(db_sel, size=41, mode="nearest")
    above = db_sel - floor
    idx, _ = find_peaks(above, height=8, distance=3)
    idx = sorted(idx, key=lambda i: above[i], reverse=True)[:8]
    peaks = [Peak(float(f_sel[i]), float(above[i])) for i in idx]

    total = float(np.sum(psd[sel])) + 1e-20
    band_share = {name: float(np.sum(psd[(freqs >= lo) & (freqs < hi)]) / total) for name, (lo, hi) in BANDS.items()}

    rate_low, str_low, k_low = _envelope_rate(x, sr, 60, 600)
    rate_high, str_high, k_high = _envelope_rate(x, sr, 1500, 12000)
    # Prefer the band that is clearly impulsive; fall back to envelope periodicity.
    if k_high > 6 and k_high >= k_low:
        rep_hz, rep_strength, rep_band = rate_high, str_high, "high"
    elif k_low > 6:
        rep_hz, rep_strength, rep_band = rate_low, str_low, "low"
    elif rate_low:
        rep_hz, rep_strength, rep_band = rate_low, str_low, "low"
    elif rate_high:
        rep_hz, rep_strength, rep_band = rate_high, str_high, "high"
    else:
        rep_hz, rep_strength, rep_band = None, 0.0, None

    # Onset timing handles impacts whose rate changes during a speed ramp.
    rep_order = rep_order_cv = None
    if rep_band and max(k_low, k_high) > 6:
        lo, hi = (60, 600) if rep_band == "low" else (1500, 12000)
        on = _onsets(x, sr, lo, hi)
        if len(on) >= 6:
            gaps = np.diff(on)
            rep_hz = float(np.median(1.0 / gaps))
            if ctx.speed:
                ratio = (1.0 / gaps) / _wheel_hz_at(on[:-1] + gaps / 2, ctx, duration)
                rep_order = float(np.median(ratio))
                rep_order_cv = float(np.std(ratio) / (np.mean(ratio) + 1e-9))

    # Frame level tone tracking. Averaging over the whole clip would smear a tone
    # whose pitch moves (speed ramp, warbling belt), so tones are found per frame.
    seg = min(4096, len(x) // 4)
    f_s, t_s, S = spectrogram(x, sr, nperseg=seg, noverlap=seg * 3 // 4)
    S_db = 10 * np.log10(S + 1e-20)
    floor_s = median_filter(S_db, size=(41, 1), mode="nearest")
    above_s = S_db - floor_s

    def track(lo, hi):
        band = (f_s >= lo) & (f_s <= hi)
        fb, ab = f_s[band], above_s[band, :]
        i = np.argmax(ab, axis=0)
        return fb[i], ab[i, np.arange(ab.shape[1])]

    ridge, ridge_prom = track(30, 1200)
    if len(ridge) >= 5:  # remove single frame jumps to a harmonic
        ridge = medfilt(ridge, 5)
    high_f, high_prom = track(1500, 12000)
    ridge_cv = float(np.std(ridge) / (np.mean(ridge) + 1e-9))
    hum_tone = (float(np.median(ridge)), float(np.median(ridge_prom)))
    high_tone = (float(np.median(high_f)), float(np.median(high_prom)))
    high_tone_cv = float(np.std(high_f) / (np.mean(high_f) + 1e-9))

    feats = Features(
        duration_s=duration, rms_db=20 * math.log10(rms), peaks=peaks,
        band_share=band_share, kurtosis_low=k_low, kurtosis_high=k_high,
        tonality_db=max([p.prominence_db for p in peaks] + [hum_tone[1], high_tone[1]]),
        rep_hz=rep_hz, rep_strength=rep_strength, rep_band=rep_band,
        ridge_hz=[float(v) for v in ridge], ridge_times=[float(v) for v in t_s],
        ridge_cv=ridge_cv, high_tone_cv=high_tone_cv, hum_tone=hum_tone, high_tone=high_tone,
        rep_order=rep_order, rep_order_cv=rep_order_cv,
    )

    if ctx.speed:
        v0, v1 = ctx.speed
        speed_t = v0 + (v1 - v0) * (t_s / duration)
        fw = (speed_t / 3.6) / (math.pi * ctx.tire_diameter_m)
        feats.wheel_hz = float(np.mean(fw))
        ratio = ridge / np.maximum(fw, 1e-6)
        feats.speed_order = float(np.median(ratio))
        feats.speed_order_cv = float(np.std(ratio) / (np.mean(ratio) + 1e-9))
        if abs(v1 - v0) >= 8 and len(ridge) >= 4 and np.std(ridge) > 0:
            feats.speed_corr = float(np.corrcoef(ridge, fw)[0, 1])

    feats.mains_match = _mains_match(peaks, ctx.mains_hz)
    return feats


def _mains_match(peaks: list[Peak], mains: float | None) -> float | None:
    """Return the mains frequency if strong peaks sit on its harmonics."""
    cands = [mains] if mains else list(MAINS)
    for base in cands:
        hits = 0
        for p in peaks[:6]:
            for h in (1, 2, 3, 4):
                if abs(p.hz - base * h) <= 2.5 and p.prominence_db >= 10:
                    hits += 1
                    break
        if hits >= 2:
            return base
    return None


# ----------------------------------------------------------------------------
# Ranking
# ----------------------------------------------------------------------------

@dataclass
class Candidate:
    id: str
    name_en: str
    name_he: str
    score: float
    confidence: str
    evidence_en: list[str] = field(default_factory=list)
    evidence_he: list[str] = field(default_factory=list)


def _near_multiple(value: float, base: float, max_mult: int = 6, tol: float = 0.15) -> int | None:
    for k in range(1, max_mult + 1):
        if abs(value - k * base) <= tol * k * base:
            return k
    return None


def score_faults(f: Features, ctx: Context) -> list[Candidate]:
    impulsive_low = f.kurtosis_low > 6
    impulsive_high = f.kurtosis_high > 6
    lowmid = f.band_share["sub_120"] + f.band_share["low_120_600"]
    high = f.band_share["high_2k_8k"] + f.band_share["top_8k_16k"]
    out: dict[str, tuple[float, list[str], list[str]]] = {}

    def add(fid, pts, en, he):
        s, e1, e2 = out.get(fid, (0.0, [], []))
        out[fid] = (s + pts, e1 + ([en] if en else []), e2 + ([he] if he else []))

    # Mains hum: applies everywhere, and explains low tonal peaks away.
    if f.mains_match:
        add("electrical_hum", 0.75, f"Strong peaks on {f.mains_match:.0f} Hz mains harmonics",
            f"שיאים חזקים על ההרמוניות של רשת החשמל {f.mains_match:.0f} הרץ")

    hum_peak = Peak(*f.hum_tone) if f.hum_tone[1] >= 15 else None
    high_peak = Peak(*f.high_tone) if f.high_tone[1] >= 16 else None

    if ctx.kind == "car":
        # ---- Wheel bearing: steady tonal hum in the low range that follows road speed.
        if hum_peak and not f.mains_match and not impulsive_low:
            add("wheel_bearing", 0.35, f"Tonal hum at {hum_peak.hz:.0f} Hz ({hum_peak.prominence_db:.0f} dB above the floor)",
                f"זמזום טונאלי ב־{hum_peak.hz:.0f} הרץ, {hum_peak.prominence_db:.0f} דציבל מעל הרקע")
            if lowmid > 0.5:
                add("wheel_bearing", 0.1, "Energy concentrated below 600 Hz, typical of rumble",
                    "רוב האנרגיה מתחת ל־600 הרץ, אופייני לרעש של מיסב")
            if f.speed_order is not None and 8 <= f.speed_order <= 150:
                add("wheel_bearing", 0.15, f"Pitch is {f.speed_order:.0f} times the wheel rotation rate",
                    f"התדר הוא פי {f.speed_order:.0f} מקצב סיבוב הגלגל")
            if f.rep_band == "low" and f.wheel_hz and f.rep_hz and _near_multiple(f.rep_hz, f.wheel_hz, 2):
                add("wheel_bearing", 0.1, "Hum pulses once per wheel revolution",
                    "הזמזום פועם פעם אחת בכל סיבוב גלגל")
        if f.speed_corr is not None:
            if f.speed_corr > 0.8 and (f.speed_order_cv or 1) < 0.25 and hum_peak:
                add("wheel_bearing", 0.3, f"Pitch rises with speed (correlation {f.speed_corr:.2f})",
                    f"התדר עולה יחד עם המהירות (מתאם {f.speed_corr:.2f})")
            elif f.speed_corr < 0.3 and "wheel_bearing" in out:
                add("wheel_bearing", -0.3, "Pitch does not follow speed",
                    "התדר לא משתנה עם המהירות")
                add("engine_or_exhaust", 0.2, "A hum that ignores road speed usually comes from the engine side",
                    "זמזום שלא תלוי במהירות מגיע בדרך כלל מצד המנוע")

        # ---- Tire or wheel thump: low impulsive bursts once per wheel revolution.
        if impulsive_low and f.rep_band == "low" and f.rep_hz:
            add("tire_wheel", 0.3, f"Low thumps repeating {f.rep_hz:.1f} times per second",
                f"חבטות נמוכות שחוזרות {f.rep_hz:.1f} פעמים בשנייה")
            if f.rep_order is not None:
                k = _near_multiple(f.rep_order, 1.0, 2)
                if k == 1:
                    add("tire_wheel", 0.35, "Exactly one thump per wheel revolution",
                        "בדיוק חבטה אחת לכל סיבוב גלגל")
                elif k is None:
                    add("tire_wheel", -0.15, "", "")
                    add("loose_part", 0.25, "Thump rate is not tied to wheel rotation",
                        "קצב החבטות לא קשור לסיבוב הגלגל")

        # ---- CV joint: sharp metallic clicks, a few per wheel revolution.
        if impulsive_high and f.rep_band == "high" and f.rep_hz:
            add("cv_joint", 0.3, f"Sharp high pitched clicks repeating {f.rep_hz:.1f} times per second",
                f"קליקים חדים בתדר גבוה שחוזרים {f.rep_hz:.1f} פעמים בשנייה")
            if f.rep_order is not None:
                k = _near_multiple(f.rep_order, 1.0, 6)
                if k:
                    add("cv_joint", 0.3, f"{k} clicks per wheel revolution",
                        f"{k} קליקים לכל סיבוב גלגל")
                else:
                    add("cv_joint", -0.15, "", "")
                    add("loose_part", 0.3, "Clicks are not tied to wheel rotation",
                        "הקליקים לא קשורים לסיבוב הגלגל")

        # ---- Squeals: narrow high tone. Stable pitch points to brakes, wandering pitch to a belt.
        if high_peak and not impulsive_high:
            stable = f.high_tone_cv is not None and f.high_tone_cv < 0.01
            if stable:
                add("brake_squeal", 0.55, f"Very steady squeal at {high_peak.hz:.0f} Hz",
                    f"צפצוף יציב מאוד ב־{high_peak.hz:.0f} הרץ")
                add("belt_squeal", 0.25, "High squeal, belt is also possible", "צפצוף גבוה, ייתכן גם רצועה")
            else:
                add("belt_squeal", 0.55, f"Squeal around {high_peak.hz:.0f} Hz with a wandering pitch",
                    f"צפצוף סביב {high_peak.hz:.0f} הרץ עם תדר שזז")
                add("brake_squeal", 0.25, "High squeal, brakes are also possible", "צפצוף גבוה, ייתכן גם בלמים")

        # ---- Engine / exhaust: match firing frequency when RPM is known.
        if ctx.rpm and hum_peak:
            firing = ctx.rpm / 60.0 * ctx.cylinders / 2.0
            k = _near_multiple(hum_peak.hz, firing, 4, tol=0.06)
            if k:
                add("engine_or_exhaust", 0.55, f"Hum matches engine firing frequency x{k} ({firing:.0f} Hz at {ctx.rpm:.0f} rpm)",
                    f"הזמזום תואם לתדר ההצתה של המנוע פי {k} ({firing:.0f} הרץ ב־{ctx.rpm:.0f} סל\"ד)")
                if "wheel_bearing" in out:
                    add("wheel_bearing", -0.2, "", "")

        # ---- Nothing special: broadband road roar.
        if not out and f.tonality_db < 12 and not impulsive_low and not impulsive_high:
            add("road_noise", 0.5, "Broadband noise without a clear tone or repetition",
                "רעש רחב בלי טון ברור ובלי חזרתיות")

    else:  # home appliances
        low_peak = next((p for p in f.peaks if 8 <= p.hz <= 120 and p.prominence_db >= 12), None)
        if low_peak is None and 30 <= f.hum_tone[0] <= 120 and f.hum_tone[1] >= 12:
            low_peak = Peak(*f.hum_tone)
        if low_peak and not f.mains_match:
            add("motor_imbalance", 0.55, f"Strong low tone at {low_peak.hz:.0f} Hz ({low_peak.hz * 60:.0f} rpm)",
                f"טון נמוך וחזק ב־{low_peak.hz:.0f} הרץ ({low_peak.hz * 60:.0f} סיבובים לדקה)")
        if f.mains_match:
            add("motor_imbalance", -0.2, "", "")
        if hum_peak and not f.mains_match and not low_peak and not (impulsive_low or impulsive_high):
            add("appliance_bearing", 0.45, f"Steady hum at {hum_peak.hz:.0f} Hz",
                f"זמזום קבוע ב־{hum_peak.hz:.0f} הרץ")
        if high_peak and not impulsive_high:
            add("appliance_bearing", 0.25, f"Dry squeal at {high_peak.hz:.0f} Hz",
                f"חריקה יבשה ב־{high_peak.hz:.0f} הרץ")
            add("belt_squeal", 0.4, f"Squeal at {high_peak.hz:.0f} Hz", f"צפצוף ב־{high_peak.hz:.0f} הרץ")
        if (impulsive_high or impulsive_low) and f.rep_hz:
            add("loose_part", 0.55, f"Rattling impacts {f.rep_hz:.1f} times per second",
                f"נקישות של רטט {f.rep_hz:.1f} פעמים בשנייה")
        if not out and f.tonality_db < 12:
            add("normal_operation", 0.45, "Broadband noise without a clear tone or repetition",
                "רעש רחב בלי טון ברור ובלי חזרתיות")

    cands = []
    for fid, (s, en, he) in out.items():
        if s <= 0.05:
            continue
        fault: Fault = FAULTS[fid]
        s = min(MAX_CONFIDENCE, s)
        cands.append(Candidate(fid, fault.name_en, fault.name_he, round(s, 2), _label(s), en, he))
    cands.sort(key=lambda c: c.score, reverse=True)
    if not cands:
        fid = "unclear"
        cands.append(Candidate(fid, FAULTS[fid].name_en, FAULTS[fid].name_he, 0.1, "low",
                               ["No pattern matched with enough confidence"], ["אף תבנית לא התאימה בביטחון מספיק"]))
    return cands[:4]


def _label(s: float) -> str:
    return "high" if s >= 0.65 else "medium" if s >= 0.4 else "low"


@dataclass
class Report:
    file: str
    context: dict
    features: dict
    candidates: list[dict]
    mechanic_en: str
    mechanic_he: str
    questions_en: list[str]
    questions_he: list[str]
    disclaimer_en: str
    disclaimer_he: str
    elapsed_s: float = 0.0

    def to_dict(self) -> dict:
        return asdict(self)


DISCLAIMER_EN = ("NoiseDoc ranks possibilities from one recording. It is not a mechanic. "
                 "Have a professional confirm before you replace parts, and stop driving if you hear grinding or the car pulls.")
DISCLAIMER_HE = ("NoiseDoc מדרג אפשרויות מתוך הקלטה אחת. הוא לא מכונאי. "
                 "תן לאיש מקצוע לאשר לפני שמחליפים חלקים, ואם יש חריקת מתכת או שהרכב מושך לצד, עצור ובדוק.")


def build_report(path: str, f: Features, ctx: Context, cands: list[Candidate]) -> Report:
    best = cands[0]
    fault = FAULTS[best.id]
    where_en, where_he = _where(f, ctx)
    mech_en = (f"I hear {fault.sound_en}{where_en}. A sound analysis points to {fault.name_en.lower()} "
               f"as the most likely cause ({best.confidence} confidence). Could you check that first? {fault.check_en}")
    mech_he = (f"יש {fault.sound_he}{where_he}. ניתוח של ההקלטה מצביע על {fault.name_he} "
               f"כסיבה הסבירה ביותר (ביטחון {_he_conf(best.confidence)}). אפשר לבדוק את זה קודם? {fault.check_he}")
    qs_en, qs_he = [], []
    for c in cands[:2]:
        fl = FAULTS[c.id]
        qs_en += fl.questions_en
        qs_he += fl.questions_he
    if ctx.kind == "car" and not ctx.speed:
        qs_en.insert(0, "Record again with the speed noted, ideally while accelerating from 20 to 60 km/h (use --speed 20:60).")
        qs_he.insert(0, "הקלט שוב עם המהירות, הכי טוב תוך כדי האצה מ־20 ל־60 קמ\"ש (עם ‎--speed 20:60).")
    feats = asdict(f)
    feats.pop("ridge_hz"); feats.pop("ridge_times")
    return Report(
        file=path, context=asdict(ctx), features=feats, candidates=[asdict(c) for c in cands],
        mechanic_en=mech_en, mechanic_he=mech_he,
        questions_en=_dedupe(qs_en)[:4], questions_he=_dedupe(qs_he)[:4],
        disclaimer_en=DISCLAIMER_EN, disclaimer_he=DISCLAIMER_HE,
    )


def _where(f: Features, ctx: Context) -> tuple[str, str]:
    if ctx.speed:
        v0, v1 = ctx.speed
        if abs(v1 - v0) >= 8:
            return (f" that changes as I go from {v0:.0f} to {v1:.0f} km/h",
                    f" שמשתנה כשאני עולה מ־{v0:.0f} ל־{v1:.0f} קמ\"ש")
        return f" at about {v0:.0f} km/h", f" בערך ב־{v0:.0f} קמ\"ש"
    return "", ""


def _he_conf(c: str) -> str:
    return {"high": "גבוה", "medium": "בינוני", "low": "נמוך"}[c]


def _dedupe(items):
    seen, out = set(), []
    for i in items:
        if i not in seen:
            seen.add(i)
            out.append(i)
    return out


def analyze_signal(x: np.ndarray, sr: int, ctx: Context, path: str = "<signal>") -> tuple[Report, Features]:
    import time
    t0 = time.perf_counter()
    feats = extract(x, sr, ctx)
    cands = score_faults(feats, ctx)
    report = build_report(path, feats, ctx, cands)
    report.elapsed_s = round(time.perf_counter() - t0, 3)
    return report, feats

"""Spectrogram image with the tracked pitch line and the expected wheel orders."""
from __future__ import annotations

import math

import numpy as np


def save_spectrogram(x: np.ndarray, sr: int, out_path: str, report, feats, ctx) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from scipy.signal import spectrogram

    seg = min(4096, len(x) // 4)
    f, t, S = spectrogram(x, sr, nperseg=seg, noverlap=seg * 3 // 4)
    S_db = 10 * np.log10(S + 1e-20)
    vmax = np.percentile(S_db, 99.5)

    fig, (ax_lo, ax_hi) = plt.subplots(2, 1, figsize=(10, 7), facecolor="#0b0f19",
                                       gridspec_kw={"height_ratios": [3, 2]})
    for ax in (ax_lo, ax_hi):
        ax.set_facecolor("#0b0f19")
        ax.tick_params(colors="#cbd5e1")
        for sp in ax.spines.values():
            sp.set_color("#334155")

    lo = f <= 1500
    ax_lo.pcolormesh(t, f[lo], S_db[lo], shading="auto", cmap="magma", vmin=vmax - 45, vmax=vmax)
    ax_lo.set_ylabel("Hz (0 to 1.5 kHz)", color="#cbd5e1")
    if feats.ridge_hz and feats.hum_tone[1] >= 15:
        ax_lo.plot(feats.ridge_times, feats.ridge_hz, color="#22d3ee", lw=2, label="tracked pitch")
    if ctx.speed and feats.speed_order and feats.hum_tone[1] >= 15:
        v0, v1 = ctx.speed
        speed_t = v0 + (v1 - v0) * (t / (len(x) / sr))
        fw = (speed_t / 3.6) / (math.pi * ctx.tire_diameter_m)
        ax_lo.plot(t, fw * round(feats.speed_order), "--", color="#a3e635", lw=1.5, zorder=5,
                   label=f"wheel order x{round(feats.speed_order)}")
    if ax_lo.get_legend_handles_labels()[0]:
        ax_lo.legend(loc="upper left", facecolor="#111827", labelcolor="#e2e8f0", edgecolor="#334155")

    ax_hi.pcolormesh(t, f / 1000, S_db, shading="auto", cmap="magma", vmin=vmax - 45, vmax=vmax)
    ax_hi.set_ylabel("kHz (full range)", color="#cbd5e1")
    ax_hi.set_xlabel("seconds", color="#cbd5e1")

    best = report.candidates[0]
    title = f"NoiseDoc  |  {best['name_en']}  ({best['confidence']} confidence, {best['score']:.2f})"
    fig.suptitle(title, color="#f8fafc", fontsize=14, fontweight="bold")
    fig.text(0.5, 0.005, "Ranking of possibilities, not a diagnosis. Confirm with a professional.",
             ha="center", color="#94a3b8", fontsize=9)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out_path, dpi=120, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path

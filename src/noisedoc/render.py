"""Human readable report in English, Hebrew or both."""
from __future__ import annotations

BAR = 20


def _bar(score: float) -> str:
    n = round(score * BAR)
    return "#" * n + "." * (BAR - n)


def _block(r, lang: str) -> str:
    he = lang == "he"
    lines = []
    lines.append("NoiseDoc | תוצאה" if he else "NoiseDoc | result")
    lines.append(f"{'זמן ניתוח' if he else 'Analysis time'}: {r.elapsed_s:.2f}s")
    lines.append("")
    lines.append("סיבות אפשריות לפי סדר:" if he else "Likely causes, ranked:")
    conf_he = {"high": "גבוה", "medium": "בינוני", "low": "נמוך"}
    for i, c in enumerate(r.candidates, 1):
        name = c["name_he"] if he else c["name_en"]
        conf = conf_he[c["confidence"]] if he else c["confidence"]
        lines.append(f"{i}. {name}  [{_bar(c['score'])}] {c['score']:.2f} ({conf})")
        for ev in (c["evidence_he"] if he else c["evidence_en"]):
            lines.append(f"   - {ev}")
    lines.append("")
    lines.append("מה להגיד למוסך:" if he else "What to tell the mechanic:")
    lines.append(r.mechanic_he if he else r.mechanic_en)
    qs = r.questions_he if he else r.questions_en
    if qs:
        lines.append("")
        lines.append("כדי לחדד את התוצאה:" if he else "To sharpen the result:")
        for q in qs:
            lines.append(f"- {q}")
    lines.append("")
    lines.append(r.disclaimer_he if he else r.disclaimer_en)
    return "\n".join(lines)


def render_text(report, lang: str = "en") -> str:
    if lang == "both":
        return _block(report, "en") + "\n\n" + "=" * 40 + "\n\n" + _block(report, "he")
    return _block(report, lang)

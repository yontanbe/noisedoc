// NoiseDoc browser engine. A port of the Python rules that runs fully on device.
// Works in the browser and in Node (for tests). No dependencies.

export const MAX_CONFIDENCE = 0.85;

// ---------------------------------------------------------------- DSP helpers

function fft(re, im) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) { [re[i], re[j]] = [re[j], re[i]]; [im[i], im[j]] = [im[j], im[i]]; }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = (-2 * Math.PI) / len, wr = Math.cos(ang), wi = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;
      for (let k = 0; k < len / 2; k++) {
        const a = i + k, b = a + len / 2;
        const tr = re[b] * cr - im[b] * ci, ti = re[b] * ci + im[b] * cr;
        re[b] = re[a] - tr; im[b] = im[a] - ti; re[a] += tr; im[a] += ti;
        const nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
      }
    }
  }
}

const median = (arr) => { const s = Float64Array.from(arr).sort(); const m = s.length >> 1; return s.length % 2 ? s[m] : (s[m - 1] + s[m]) / 2; };
const mean = (a) => a.reduce((x, y) => x + y, 0) / a.length;
const std = (a) => { const m = mean(a); return Math.sqrt(mean(a.map((v) => (v - m) ** 2))); };
const corr = (a, b) => { const ma = mean(a), mb = mean(b); let n = 0, da = 0, db = 0; for (let i = 0; i < a.length; i++) { n += (a[i] - ma) * (b[i] - mb); da += (a[i] - ma) ** 2; db += (b[i] - mb) ** 2; } return n / Math.sqrt(da * db + 1e-20); };

// Running median floor, computed every `step` bins and interpolated (fast enough for phones).
function floorOf(db, lo, hi, win = 41, step = 6) {
  const half = win >> 1, out = new Float64Array(db.length), xs = [], ys = [];
  for (let i = lo; i <= hi; i += step) {
    const a = Math.max(0, i - half), b = Math.min(db.length, i + half + 1);
    xs.push(i); ys.push(median(db.subarray(a, b)));
  }
  for (let i = lo, k = 0; i <= hi; i++) {
    while (k < xs.length - 2 && xs[k + 1] < i) k++;
    const t = Math.min(1, Math.max(0, (i - xs[k]) / ((xs[k + 1] ?? xs[k] + 1) - xs[k])));
    out[i] = ys[k] + t * ((ys[k + 1] ?? ys[k]) - ys[k]);
  }
  return out;
}

function biquadBandpass(x, sr, lo, hi) {
  hi = Math.min(hi, sr * 0.45);
  const f0 = Math.sqrt(lo * hi), Q = f0 / (hi - lo), w = (2 * Math.PI * f0) / sr, al = Math.sin(w) / (2 * Q);
  const a0 = 1 + al, b0 = al / a0, b2 = -al / a0, a1 = (-2 * Math.cos(w)) / a0, a2 = (1 - al) / a0;
  const run = (inp) => { const y = new Float64Array(inp.length); let x1 = 0, x2 = 0, y1 = 0, y2 = 0; for (let i = 0; i < inp.length; i++) { const v = b0 * inp[i] + b2 * x2 - a1 * y1 - a2 * y2; x2 = x1; x1 = inp[i]; y2 = y1; y1 = v; y[i] = v; } return y; };
  return run(run(x));
}

function kurt(x) { const m = mean(x); let s2 = 0, s4 = 0; for (const v of x) { const d = (v - m) ** 2; s2 += d; s4 += d * d; } s2 /= x.length; s4 /= x.length; return s4 / (s2 * s2 + 1e-30); }

function onsets(band, sr) {
  const dec = Math.max(1, Math.floor(sr / 2000)), esr = sr / dec, env = [];
  let lp = 0; const a = Math.exp(-1 / (0.002 * sr));
  for (let i = 0; i < band.length; i++) { lp = a * lp + (1 - a) * Math.abs(band[i]); if (i % dec === 0) env.push(lp); }
  const med = median(env), mad = median(env.map((v) => Math.abs(v - med))) + 1e-12, thr = med + 12 * mad, minGap = Math.floor(0.03 * esr), out = [];
  for (let i = 1; i < env.length - 1; i++) {
    if (env[i] > thr && env[i] >= env[i - 1] && env[i] > env[i + 1]) {
      if (out.length && i - out[out.length - 1] < minGap) { if (env[i] > env[out[out.length - 1]]) out[out.length - 1] = i; } else out.push(i);
    }
  }
  return out.map((i) => i / esr);
}

// ---------------------------------------------------------------- features

export function parseSpeed(s) {
  if (s === null || s === undefined || String(s).trim() === "") return null;
  const p = String(s).split(":").map(Number);
  if (p.some(Number.isNaN) || p.length > 2) throw new Error("Speed should look like 30 or 20:60");
  return p.length === 1 ? [p[0], p[0]] : p;
}

export function parseTire(s) {
  if (!s) return 0.65;
  const m = String(s).toUpperCase().match(/^\s*(\d{3})\s*\/\s*(\d{2})\s*Z?R\s*(\d{2})\s*$/);
  if (!m) throw new Error("Tire size should look like 205/55R16");
  return (Number(m[3]) * 25.4 + (2 * Number(m[1]) * Number(m[2])) / 100) / 1000;
}

export function spectrogram(x, sr) {
  const nfft = 2 ** Math.round(Math.log2(0.128 * sr)), hop = nfft / 4, win = new Float64Array(nfft);
  for (let i = 0; i < nfft; i++) win[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (nfft - 1));
  const frames = [], times = [];
  for (let s = 0; s + nfft <= x.length; s += hop) {
    const re = new Float64Array(nfft), im = new Float64Array(nfft);
    for (let i = 0; i < nfft; i++) re[i] = x[s + i] * win[i];
    fft(re, im);
    const db = new Float64Array(nfft / 2 + 1);
    for (let k = 0; k <= nfft / 2; k++) db[k] = 10 * Math.log10(re[k] * re[k] + im[k] * im[k] + 1e-20);
    frames.push(db); times.push((s + nfft / 2) / sr);
  }
  return { frames, times, binHz: sr / nfft, nfft };
}

export function extract(x, sr, ctx) {
  const duration = x.length / sr;
  if (duration < 1) throw new Error("Recording is shorter than 1 second");
  const m = mean(x); x = Float64Array.from(x, (v) => v - m);
  const spec = spectrogram(x, sr), { frames, times, binHz } = spec;
  const bin = (hz) => Math.min(frames[0].length - 1, Math.round(hz / binHz));

  const track = (lo, hi) => {
    const a = bin(lo), b = bin(hi), fr = [], pr = [];
    for (const db of frames) {
      const fl = floorOf(db, a, b);
      let best = a, bv = -1e9;
      for (let k = a; k <= b; k++) { const v = db[k] - fl[k]; if (v > bv) { bv = v; best = k; } }
      fr.push(best * binHz); pr.push(bv);
    }
    return [fr, pr];
  };
  let [ridge, ridgeProm] = track(30, 1200);
  if (ridge.length >= 5) ridge = ridge.map((_, i) => median(ridge.slice(Math.max(0, i - 2), i + 3)));
  const [highF, highProm] = track(1500, Math.min(12000, sr * 0.45));
  const humTone = [median(ridge), median(ridgeProm)], highTone = [median(highF), median(highProm)];
  const highToneCv = std(highF) / (mean(highF) + 1e-9);

  // Average spectrum for stationary peaks (mains hum, motor tones).
  const avg = new Float64Array(frames[0].length);
  for (const db of frames) for (let k = 0; k < avg.length; k++) avg[k] += 10 ** (db[k] / 10) / frames.length;
  const avgDb = avg.map((v) => 10 * Math.log10(v + 1e-20)), a0 = bin(8), a1 = bin(400), fl = floorOf(avgDb, a0, a1, 41, 2);
  const peaks = [];
  for (let k = a0 + 1; k < a1; k++) { const v = avgDb[k] - fl[k]; if (v >= 10 && avgDb[k] >= avgDb[k - 1] && avgDb[k] > avgDb[k + 1]) peaks.push({ hz: k * binHz, prom: v }); }
  peaks.sort((p, q) => q.prom - p.prom);

  const low = biquadBandpass(x, sr, 60, 600), high = biquadBandpass(x, sr, 1500, 12000);
  const kLow = kurt(low), kHigh = kurt(high);
  let repBand = null, repHz = null, repOrder = null;
  if (kHigh > 6 && kHigh >= kLow) repBand = "high"; else if (kLow > 6) repBand = "low";
  if (repBand) {
    const on = onsets(repBand === "high" ? high : low, sr);
    if (on.length >= 6) {
      const gaps = on.slice(1).map((t, i) => t - on[i]);
      repHz = median(gaps.map((g) => 1 / g));
      if (ctx.speed) repOrder = median(gaps.map((g, i) => (1 / g) / wheelHzAt(on[i] + g / 2, ctx, duration)));
    }
  }

  const f = { duration, peaks: peaks.slice(0, 8), humTone, highTone, highToneCv, kLow, kHigh, repBand, repHz, repOrder, ridge, times, spec };
  f.tonality = Math.max(humTone[1], highTone[1], ...(peaks.length ? [peaks[0].prom] : [0]));
  if (ctx.speed) {
    const fw = times.map((t) => wheelHzAt(t, ctx, duration)), ratio = ridge.map((r, i) => r / fw[i]);
    f.wheelHz = mean(fw); f.speedOrder = median(ratio); f.speedOrderCv = std(ratio) / (mean(ratio) + 1e-9);
    if (Math.abs(ctx.speed[1] - ctx.speed[0]) >= 8 && ridge.length >= 4 && std(ridge) > 0) f.speedCorr = corr(ridge, fw);
  }
  f.mains = mainsMatch(f.peaks, ctx.mainsHz);
  return f;
}

function wheelHzAt(t, ctx, duration) {
  const [v0, v1] = ctx.speed, v = v0 + (v1 - v0) * (t / duration);
  return v / 3.6 / (Math.PI * ctx.tireDiameter);
}

function mainsMatch(peaks, mains) {
  for (const base of mains ? [mains] : [50, 60]) {
    let hits = 0;
    for (const p of peaks.slice(0, 6)) if ([1, 2, 3, 4].some((h) => Math.abs(p.hz - base * h) <= 4) && p.prom >= 10) hits++;
    if (hits >= 2) return base;
  }
  return null;
}

const nearMultiple = (v, base, max = 6, tol = 0.15) => { for (let k = 1; k <= max; k++) if (Math.abs(v - k * base) <= tol * k * base) return k; return null; };

// ---------------------------------------------------------------- knowledge + rules

export const FAULTS = {
  wheel_bearing: { en: "Wheel bearing", he: "מיסב גלגל", sEn: "a humming or droning noise", sHe: "זמזום או המהום", cEn: "Lift the car and spin the wheel by hand, feeling for roughness or play.", cHe: "להרים את הרכב, לסובב את הגלגל ביד ולבדוק חספוס או חופש." },
  tire_wheel: { en: "Tire or wheel (flat spot, bulge, imbalance)", he: "צמיג או חישוק (שטח שטוח, בליטה, חוסר איזון)", sEn: "a rhythmic thumping that follows the wheels", sHe: "חבטה קצבית שהולכת עם הגלגלים", cEn: "Check the tires for bulges or uneven wear and balance the wheels.", cHe: "לבדוק בליטות ושחיקה לא אחידה בצמיגים ולעשות איזון." },
  cv_joint: { en: "CV joint", he: "מפרק הומוקינטי (CV)", sEn: "a clicking noise", sHe: "קליקים", cEn: "Check the CV boots for tears and test with a slow full lock turn.", cHe: "לבדוק שהגומיות של המפרקים שלמות ולבדוק בסיבוב איטי עם הגה עד הסוף." },
  brake_squeal: { en: "Brakes (pads or rotor)", he: "בלמים (רפידות או דיסק)", sEn: "a high pitched squeal", sHe: "צפצוף גבוה", cEn: "Check pad thickness, the wear tab and the rotor surface.", cHe: "לבדוק עובי רפידות, לשונית שחיקה ופני הדיסק." },
  belt_squeal: { en: "Drive belt or pulley", he: "רצועה או גלגלת", sEn: "a squeal that changes with the engine", sHe: "צפצוף שמשתנה עם המנוע", cEn: "Check belt tension, cracks and the tensioner pulleys.", cHe: "לבדוק מתיחות, סדקים וגלגלות מתיחה." },
  engine_or_exhaust: { en: "Engine, exhaust or engine mount", he: "מנוע, אגזוז או תושבת מנוע", sEn: "a drone that follows the engine", sHe: "זמזום שהולך עם המנוע", cEn: "Check exhaust hangers and joints and the engine mounts.", cHe: "לבדוק תליות וחיבורים של האגזוז ואת תושבות המנוע." },
  loose_part: { en: "Loose part or rattle", he: "חלק רופף או רעשן", sEn: "a rattle or knocking", sHe: "טרטור או נקישות", cEn: "Look for loose heat shields, trim and objects.", cHe: "לחפש מגני חום רופפים, כיסויים וחפצים." },
  road_noise: { en: "Normal road or tire noise", he: "רעש כביש או צמיגים רגיל", sEn: "a general road roar", sHe: "רעש כביש כללי", cEn: "Compare on a different road surface.", cHe: "להשוות על כביש עם אספלט אחר." },
  electrical_hum: { en: "Electrical hum (mains, transformer or compressor)", he: "זמזום חשמלי (רשת, שנאי או מדחס)", sEn: "a constant electrical hum", sHe: "זמזום חשמלי קבוע", cEn: "Check if it stops when the device is unplugged.", cHe: "לבדוק אם הזמזום נעלם כשמנתקים מהחשמל." },
  motor_imbalance: { en: "Motor or drum imbalance", he: "חוסר איזון במנוע או בתוף", sEn: "a low droning vibration", sHe: "רעידה נמוכה ומזמזמת", cEn: "Balance the load, level the machine, check shipping bolts.", cHe: "לאזן עומס, לפלס את המכשיר ולבדוק ברגי הובלה." },
  appliance_bearing: { en: "Bearing in the motor or drum", he: "מיסב במנוע או בתוף", sEn: "a steady humming or grinding", sHe: "זמזום קבוע או שחיקה", cEn: "Spin the drum or fan by hand with power off.", cHe: "לסובב את התוף או המאוורר ביד כשהמכשיר מנותק." },
  normal_operation: { en: "Probably normal operation", he: "כנראה פעולה תקינה", sEn: "an operating noise", sHe: "רעש פעולה", cEn: "Compare with a similar device.", cHe: "להשוות למכשיר דומה." },
  unclear: { en: "Unclear", he: "לא ברור", sEn: "an unusual noise", sHe: "רעש חריג", cEn: "Record again closer to the source.", cHe: "להקליט שוב קרוב יותר למקור." },
};

export function scoreFaults(f, ctx) {
  const out = {};
  const add = (id, pts, en, he) => { const c = (out[id] ||= { s: 0, en: [], he: [] }); c.s += pts; if (en) c.en.push(en); if (he) c.he.push(he); };
  const impLow = f.kLow > 6, impHigh = f.kHigh > 6;
  const hum = f.humTone[1] >= 15 ? { hz: f.humTone[0], prom: f.humTone[1] } : null;
  const hi = f.highTone[1] >= 16 ? { hz: f.highTone[0], prom: f.highTone[1] } : null;
  const r = (v) => Math.round(v);

  if (f.mains) add("electrical_hum", 0.75, `Strong peaks on ${f.mains} Hz mains harmonics`, `שיאים חזקים על ההרמוניות של רשת החשמל ${f.mains} הרץ`);

  if (ctx.kind === "car") {
    if (hum && !f.mains && !impLow) {
      add("wheel_bearing", 0.45, `Tonal hum at ${r(hum.hz)} Hz`, `זמזום טונאלי ב־${r(hum.hz)} הרץ`);
      if (f.speedOrder !== undefined && f.speedOrder >= 8 && f.speedOrder <= 150) add("wheel_bearing", 0.15, `Pitch is ${r(f.speedOrder)} times the wheel rotation rate`, `התדר הוא פי ${r(f.speedOrder)} מקצב סיבוב הגלגל`);
    }
    if (f.speedCorr !== undefined) {
      if (f.speedCorr > 0.8 && f.speedOrderCv < 0.25 && hum) add("wheel_bearing", 0.3, `Pitch rises with speed (correlation ${f.speedCorr.toFixed(2)})`, `התדר עולה יחד עם המהירות (מתאם ${f.speedCorr.toFixed(2)})`);
      else if (f.speedCorr < 0.3 && out.wheel_bearing) { add("wheel_bearing", -0.3); add("engine_or_exhaust", 0.2, "Hum ignores road speed", "הזמזום לא תלוי במהירות"); }
    }
    if (impLow && f.repBand === "low" && f.repHz) {
      add("tire_wheel", 0.3, `Low thumps ${f.repHz.toFixed(1)} times per second`, `חבטות נמוכות ${f.repHz.toFixed(1)} פעמים בשנייה`);
      if (f.repOrder != null) { const k = nearMultiple(f.repOrder, 1, 2); if (k === 1) add("tire_wheel", 0.35, "One thump per wheel revolution", "חבטה אחת לכל סיבוב גלגל"); else if (k === null) { add("tire_wheel", -0.15); add("loose_part", 0.25, "Thumps not tied to wheel rotation", "החבטות לא קשורות לסיבוב הגלגל"); } }
    }
    if (impHigh && f.repBand === "high" && f.repHz) {
      add("cv_joint", 0.3, `Sharp clicks ${f.repHz.toFixed(1)} times per second`, `קליקים חדים ${f.repHz.toFixed(1)} פעמים בשנייה`);
      if (f.repOrder != null) { const k = nearMultiple(f.repOrder, 1, 6); if (k) add("cv_joint", 0.3, `${k} clicks per wheel revolution`, `${k} קליקים לכל סיבוב גלגל`); else { add("cv_joint", -0.15); add("loose_part", 0.3, "Clicks not tied to wheel rotation", "הקליקים לא קשורים לסיבוב הגלגל"); } }
    }
    if (hi && !impHigh) {
      if (f.highToneCv < 0.01) { add("brake_squeal", 0.55, `Very steady squeal at ${r(hi.hz)} Hz`, `צפצוף יציב מאוד ב־${r(hi.hz)} הרץ`); add("belt_squeal", 0.25, "Belt also possible", "ייתכן גם רצועה"); }
      else { add("belt_squeal", 0.55, `Squeal around ${r(hi.hz)} Hz with a wandering pitch`, `צפצוף סביב ${r(hi.hz)} הרץ עם תדר שזז`); add("brake_squeal", 0.25, "Brakes also possible", "ייתכן גם בלמים"); }
    }
    if (!Object.keys(out).length && f.tonality < 12 && !impLow && !impHigh) add("road_noise", 0.5, "Broadband noise, no clear tone or repetition", "רעש רחב בלי טון ובלי חזרתיות");
  } else {
    let lowPeak = f.peaks.find((p) => p.hz >= 8 && p.hz <= 120 && p.prom >= 12);
    if (!lowPeak && hum && hum.hz <= 120) lowPeak = hum;
    if (lowPeak && !f.mains) add("motor_imbalance", 0.55, `Strong low tone at ${r(lowPeak.hz)} Hz`, `טון נמוך וחזק ב־${r(lowPeak.hz)} הרץ`);
    if (hum && !f.mains && !lowPeak && !(impLow || impHigh)) add("appliance_bearing", 0.45, `Steady hum at ${r(hum.hz)} Hz`, `זמזום קבוע ב־${r(hum.hz)} הרץ`);
    if (hi && !impHigh) { add("appliance_bearing", 0.25, `Dry squeal at ${r(hi.hz)} Hz`, `חריקה ב־${r(hi.hz)} הרץ`); add("belt_squeal", 0.4, `Squeal at ${r(hi.hz)} Hz`, `צפצוף ב־${r(hi.hz)} הרץ`); }
    if ((impLow || impHigh) && f.repHz) add("loose_part", 0.55, `Rattling impacts ${f.repHz.toFixed(1)} times per second`, `נקישות ${f.repHz.toFixed(1)} פעמים בשנייה`);
    if (!Object.keys(out).length && f.tonality < 12) add("normal_operation", 0.45, "Broadband noise, no clear tone", "רעש רחב בלי טון ברור");
  }

  let c = Object.entries(out).filter(([, v]) => v.s > 0.05).map(([id, v]) => {
    const s = Math.min(MAX_CONFIDENCE, v.s);
    return { id, score: Math.round(s * 100) / 100, confidence: s >= 0.65 ? "high" : s >= 0.4 ? "medium" : "low", en: v.en, he: v.he, name_en: FAULTS[id].en, name_he: FAULTS[id].he };
  }).sort((a, b) => b.score - a.score).slice(0, 4);
  if (!c.length) c = [{ id: "unclear", score: 0.1, confidence: "low", en: ["No pattern matched"], he: ["אף תבנית לא התאימה"], name_en: FAULTS.unclear.en, name_he: FAULTS.unclear.he }];
  return c;
}

export function mechanicSentence(c, ctx, lang) {
  const f = FAULTS[c.id], sp = ctx.speed, ramp = sp && Math.abs(sp[1] - sp[0]) >= 8;
  const confHe = { high: "גבוה", medium: "בינוני", low: "נמוך" }[c.confidence];
  if (lang === "he") {
    const where = sp ? (ramp ? ` שמשתנה כשאני עולה מ־${sp[0]} ל־${sp[1]} קמ"ש` : ` בערך ב־${sp[0]} קמ"ש`) : "";
    return `יש ${f.sHe}${where}. ניתוח של ההקלטה מצביע על ${f.he} כסיבה הסבירה ביותר (ביטחון ${confHe}). אפשר לבדוק את זה קודם? ${f.cHe}`;
  }
  const where = sp ? (ramp ? ` that changes as I go from ${sp[0]} to ${sp[1]} km/h` : ` at about ${sp[0]} km/h`) : "";
  return `I hear ${f.sEn}${where}. A sound analysis points to ${f.en.toLowerCase()} as the most likely cause (${c.confidence} confidence). Could you check that first? ${f.cEn}`;
}

export function analyze(x, sr, opts = {}) {
  const t0 = (globalThis.performance ?? Date).now();
  const ctx = { kind: opts.kind || "car", speed: parseSpeed(opts.speed), tireDiameter: parseTire(opts.tire), mainsHz: opts.mains || null };
  const features = extract(x, sr, ctx);
  const candidates = scoreFaults(features, ctx);
  const elapsed = ((globalThis.performance ?? Date).now() - t0) / 1000;
  return { ctx, features, candidates, elapsed, mechanic: { en: mechanicSentence(candidates[0], ctx, "en"), he: mechanicSentence(candidates[0], ctx, "he") } };
}

// ---------------------------------------------------------------- synthetic samples (demo + tests)

export function synth(kind, { seconds = 6, sr = 32000, speedStart = 30, speedEnd = speedStart, tire = 0.65, seed = 7 } = {}) {
  let s = seed >>> 0; const rnd = () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296);
  const gauss = () => Math.sqrt(-2 * Math.log(rnd() + 1e-12)) * Math.cos(2 * Math.PI * rnd());
  const n = Math.floor(seconds * sr), x = new Float64Array(n);
  let road = 0, wph = 0, prevRev = 0;
  const burst = (center, width) => { const len = Math.max(Math.floor(width * 8), Math.floor(sr * 0.01)); return Float64Array.from({ length: len }, (_, k) => Math.exp(-k / width) * Math.sin((2 * Math.PI * center * k) / sr)); };
  const thump = burst(180, 0.004 * sr), click = burst(3500, 0.0008 * sr), rattle = burst(1200, 0.002 * sr);
  const addBurst = (b, i, g) => { for (let k = 0; k < b.length && i + k < n; k++) x[i + k] += b[k] * g; };
  let beltPh = 0, rattlePrev = 0;
  for (let i = 0; i < n; i++) {
    const t = i / sr, v = speedStart + ((speedEnd - speedStart) * i) / n, fw = v / 3.6 / (Math.PI * tire);
    wph += (2 * Math.PI * fw) / sr; road = 0.95 * road + gauss();
    const bg = kind === "mains-hum" || kind === "fan-imbalance" || kind === "rattle" ? 0.05 * gauss() : 0.03 * road;
    x[i] += bg;
    const rev = Math.floor(wph / (2 * Math.PI)), rev3 = Math.floor((3 * wph) / (2 * Math.PI));
    if (kind === "wheel-bearing") { const p = 30 * wph; x[i] += 0.6 * (Math.sin(p) + 0.5 * Math.sin(2 * p) + 0.25 * Math.sin(3 * p)) * (1 + 0.3 * Math.sin(wph)); }
    else if (kind === "tire-thump" && rev > prevRev) addBurst(thump, i, 1.2 * (0.8 + 0.4 * rnd()));
    else if (kind === "cv-click" && rev3 > Math.floor((3 * (wph - (2 * Math.PI * fw) / sr)) / (2 * Math.PI))) addBurst(click, i, 1.5 * (0.8 + 0.4 * rnd()));
    else if (kind === "brake-squeal") x[i] += 0.5 * Math.sin(2 * Math.PI * 4200 * t);
    else if (kind === "belt-squeal") { beltPh += (2 * Math.PI * (2600 + 150 * Math.sin(2 * Math.PI * 0.7 * t))) / sr; x[i] += 0.5 * Math.sin(beltPh); }
    else if (kind === "mains-hum") x[i] += 0.5 * (Math.sin(2 * Math.PI * 50 * t) + 0.8 * Math.sin(2 * Math.PI * 100 * t) + 0.3 * Math.sin(2 * Math.PI * 150 * t));
    else if (kind === "fan-imbalance") x[i] += 0.7 * (Math.sin(2 * Math.PI * 23 * t) + 0.2 * Math.sin(2 * Math.PI * 46 * t));
    else if (kind === "rattle") { const r9 = Math.floor(9 * t + 0.6 * Math.sin(2 * Math.PI * 0.5 * t) / (2 * Math.PI)); if (r9 > rattlePrev) addBurst(rattle, i, 0.8 + 0.4 * rnd()); rattlePrev = r9; }
    prevRev = rev;
  }
  return x;
}

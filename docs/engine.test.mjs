import { test } from "node:test";
import assert from "node:assert/strict";
import { analyze, synth, parseSpeed, parseTire, MAX_CONFIDENCE } from "./engine.js";

const SR = 32000;
const top = (kind, opts = {}, s = {}) => analyze(synth(kind, { sr: SR, ...s }), SR, opts);

const car = [
  ["wheel-bearing", "wheel_bearing"], ["tire-thump", "tire_wheel"], ["cv-click", "cv_joint"],
  ["brake-squeal", "brake_squeal"], ["belt-squeal", "belt_squeal"], ["road-only", "road_noise"],
];

for (const [kind, expected] of car) {
  test(`car ${kind} at 30 km/h ranks ${expected} first`, () => {
    assert.equal(top(kind, { speed: "30" }).candidates[0].id, expected);
  });
}

for (const [kind, expected] of [["wheel-bearing", "wheel_bearing"], ["tire-thump", "tire_wheel"], ["cv-click", "cv_joint"]]) {
  test(`car ${kind} during a 20 to 60 ramp ranks ${expected} first`, () => {
    assert.equal(top(kind, { speed: "20:60" }, { speedStart: 20, speedEnd: 60 }).candidates[0].id, expected);
  });
}

for (const [kind, expected] of [["mains-hum", "electrical_hum"], ["fan-imbalance", "motor_imbalance"], ["rattle", "loose_part"]]) {
  test(`home ${kind} ranks ${expected} first`, () => {
    assert.equal(top(kind, { kind: "home" }).candidates[0].id, expected);
  });
}

test("bearing pitch follows the speed ramp with high confidence", () => {
  const r = top("wheel-bearing", { speed: "20:60" }, { speedStart: 20, speedEnd: 60 });
  assert.ok(r.features.speedCorr > 0.8, `corr ${r.features.speedCorr}`);
  assert.equal(r.candidates[0].confidence, "high");
  assert.ok(r.candidates[0].score <= MAX_CONFIDENCE);
});

test("works at 48 kHz phone sample rate", () => {
  const r = analyze(synth("wheel-bearing", { sr: 48000 }), 48000, { speed: "30" });
  assert.equal(r.candidates[0].id, "wheel_bearing");
});

test("mechanic sentence in both languages", () => {
  const r = top("wheel-bearing", { speed: "20:60" }, { speedStart: 20, speedEnd: 60 });
  assert.match(r.mechanic.he, /מיסב גלגל/);
  assert.match(r.mechanic.en, /wheel bearing/);
  assert.match(r.mechanic.en, /20 to 60 km\/h/);
});

test("analysis of 6 seconds is fast", () => {
  const r = top("wheel-bearing", { speed: "30" });
  assert.ok(r.elapsed < 4, `took ${r.elapsed}s`);
});

test("parsers", () => {
  assert.deepEqual(parseSpeed("20:60"), [20, 60]);
  assert.equal(parseSpeed(""), null);
  assert.throws(() => parseSpeed("fast"));
  assert.ok(Math.abs(parseTire("205/55R16") - 0.632) < 0.002);
  assert.throws(() => parseTire("huge"));
});

test("short clip throws", () => {
  assert.throws(() => analyze(new Float64Array(SR / 2), SR, {}));
});

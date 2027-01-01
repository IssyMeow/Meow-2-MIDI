import type { Analysis, Note, TrackId } from "@/lib/audio/types";

const TARGET_SR = 22050;
const NFFT = 4096;
const HOP = 1024;
export const MAX_SECONDS = 15 * 60;
export const MAX_FILE_BYTES = 256 * 1024 * 1024;

type Pitch = { midi: number; harm: number; energy: number; freq: number };
type Frame = {
  time: number;
  bass: Pitch;
  vocal: Pitch;
  melody: Pitch;
  fluxLow: number;
  fluxMid: number;
  fluxHigh: number;
};

const SILENT: Pitch = { midi: 0, harm: 0, energy: 0, freq: 0 };

export function resample(input: Float32Array, fromRate: number, toRate: number): Float32Array {
  if (fromRate === toRate) return input.slice();
  const outLen = Math.max(1, Math.floor((input.length * toRate) / fromRate));
  const out = new Float32Array(outLen);
  const ratio = fromRate / toRate;
  for (let i = 0; i < outLen; i++) {
    const x = i * ratio;
    const i0 = Math.floor(x);
    const i1 = Math.min(input.length - 1, i0 + 1);
    const f = x - i0;
    out[i] = input[i0] * (1 - f) + input[i1] * f;
  }
  return out;
}

export function fft(re: Float64Array, im: Float64Array, invert: boolean) {
  const n = re.length;
  for (let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;
    for (; j & bit; bit >>= 1) j ^= bit;
    j ^= bit;
    if (i < j) {
      const tr = re[i];
      re[i] = re[j];
      re[j] = tr;
      const ti = im[i];
      im[i] = im[j];
      im[j] = ti;
    }
  }
  for (let len = 2; len <= n; len <<= 1) {
    const ang = ((2 * Math.PI) / len) * (invert ? -1 : 1);
    const wlenRe = Math.cos(ang);
    const wlenIm = Math.sin(ang);
    for (let i = 0; i < n; i += len) {
      let wRe = 1;
      let wIm = 0;
      const half = len >> 1;
      for (let j = 0; j < half; j++) {
        const uRe = re[i + j];
        const uIm = im[i + j];
        const vRe = re[i + j + half] * wRe - im[i + j + half] * wIm;
        const vIm = re[i + j + half] * wIm + im[i + j + half] * wRe;
        re[i + j] = uRe + vRe;
        im[i + j] = uIm + vIm;
        re[i + j + half] = uRe - vRe;
        im[i + j + half] = uIm - vIm;
        const nextRe = wRe * wlenRe - wIm * wlenIm;
        wIm = wRe * wlenIm + wIm * wlenRe;
        wRe = nextRe;
      }
    }
  }
  if (invert) {
    for (let i = 0; i < n; i++) {
      re[i] /= n;
      im[i] /= n;
    }
  }
}

function percentile(values: number[], p: number): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  const index = Math.min(sorted.length - 1, Math.max(0, Math.round((sorted.length - 1) * p)));
  return sorted[index];
}

export function waveformPeaks(samples: Float32Array, buckets = 720): number[] {
  const peaks = new Array<number>(buckets).fill(0);
  if (samples.length === 0) return peaks;
  const size = samples.length / buckets;
  for (let i = 0; i < buckets; i++) {
    const a = Math.floor(i * size);
    const b = Math.min(samples.length, Math.floor((i + 1) * size));
    let peak = 0;
    for (let j = a; j < b; j++) peak = Math.max(peak, Math.abs(samples[j]));
    peaks[i] = peak;
  }
  return peaks;
}

export function estimateBpm(onsets: number[]): number {
  if (onsets.length < 4) return 120;
  let bestBpm = 120;
  let best = 0;
  for (let bpm = 76; bpm <= 168; bpm++) {
    const period = 60 / bpm;
    let score = 0;
    for (const time of onsets) {
      const phase = (time % period) / period;
      const dist = Math.min(phase, 1 - phase);
      if (dist < 0.07) score += 1;
    }
    if (score > best) {
      best = score;
      bestBpm = bpm;
    }
  }
  return bestBpm;
}

function emptyTracks(): Record<TrackId, Note[]> {
  return { melody: [], bass: [], vocal: [], drums: [] };
}

function bandEdges(loHz: number, hiHz: number) {
  return {
    kLo: Math.max(1, Math.floor((loHz * NFFT) / TARGET_SR)),
    kHi: Math.min(NFFT / 2, Math.ceil((hiHz * NFFT) / TARGET_SR)),
  };
}

function bandPitch(
  mag: Float64Array,
  re: Float64Array,
  im: Float64Array,
  binLo: number,
  binHi: number,
  lagLo: number,
  lagHi: number,
): Pitch {
  const bins = bandEdges(binLo, binHi);
  for (let k = 0; k < NFFT; k++) {
    const bin = k <= NFFT / 2 ? k : NFFT - k;
    const m = bin >= bins.kLo && bin <= bins.kHi ? mag[bin] : 0;
    re[k] = m * m;
    im[k] = 0;
  }
  fft(re, im, true);
  const minLag = Math.max(2, Math.floor(TARGET_SR / lagHi));
  const maxLag = Math.min(NFFT / 2 - 2, Math.ceil(TARGET_SR / lagLo));
  let best = 0;
  for (let lag = minLag; lag <= maxLag; lag++) if (re[lag] > best) best = re[lag];
  const thresh = best * 0.88;
  let chosen = 0;
  for (let lag = minLag; lag <= maxLag; lag++) {
    if (re[lag] >= thresh && re[lag] >= re[lag - 1] && re[lag] >= re[lag + 1]) {
      chosen = lag;
      break;
    }
  }
  if (chosen === 0 || re[0] <= 1e-12) return SILENT;
  const y0 = re[chosen - 1];
  const y1 = re[chosen];
  const y2 = re[chosen + 1];
  const denom = y0 - 2 * y1 + y2;
  let shift = denom === 0 ? 0 : (0.5 * (y0 - y2)) / denom;
  shift = Math.max(-0.5, Math.min(0.5, shift));
  const freq = TARGET_SR / (chosen + shift);
  if (freq < lagLo * 0.9 || freq > lagHi * 1.08) return SILENT;
  const midi = Math.round(69 + 12 * Math.log2(freq / 440));
  let energy = 0;
  for (let k = bins.kLo; k <= bins.kHi; k++) energy += mag[k];
  return {
    midi: Math.max(0, Math.min(127, midi)),
    harm: Math.max(0, Math.min(1, y1 / re[0])),
    energy,
    freq,
  };
}

function bandFlux(mag: Float64Array, prev: Float64Array, loHz: number, hiHz: number) {
  const { kLo, kHi } = bandEdges(loHz, hiHz);
  let flux = 0;
  for (let k = kLo; k <= kHi; k++) {
    const diff = mag[k] - prev[k];
    if (diff > 0) flux += diff;
  }
  return flux;
}

export async function analyze(
  samples: Float32Array,
  sampleRate: number,
  onProgress?: (ratio: number) => void,
): Promise<Analysis> {
  const limited = Math.min(samples.length, Math.floor(sampleRate * MAX_SECONDS));
  const trimmed = limited < samples.length;
  const slice = samples.subarray(0, limited);
  const waveform = waveformPeaks(slice);
  const duration = limited / sampleRate;
  const mono = resample(slice, sampleRate, TARGET_SR);

  if (mono.length < NFFT) {
    return { duration, bpm: 120, waveform, trimmed, tracks: emptyTracks() };
  }

  const re = new Float64Array(NFFT);
  const im = new Float64Array(NFFT);
  const mag = new Float64Array(NFFT / 2 + 1);
  const prev = new Float64Array(NFFT / 2 + 1);
  const frameCount = Math.floor((mono.length - NFFT) / HOP);
  const frames: Frame[] = [];

  for (let index = 0; index < frameCount; index++) {
    const offset = index * HOP;
    for (let i = 0; i < NFFT; i++) {
      const w = 0.5 * (1 - Math.cos((2 * Math.PI * i) / (NFFT - 1)));
      re[i] = mono[offset + i] * w;
      im[i] = 0;
    }
    fft(re, im, false);
    for (let k = 0; k <= NFFT / 2; k++) mag[k] = Math.hypot(re[k], im[k]);

    const fluxLow = bandFlux(mag, prev, 30, 160);
    const fluxMid = bandFlux(mag, prev, 160, 2200);
    const fluxHigh = bandFlux(mag, prev, 2200, 10000);
    prev.set(mag);

    const bass = bandPitch(mag, re, im, 30, 230, 40, 200);
    const vocal = bandPitch(mag, re, im, 220, 740, 200, 680);
    const melody = bandPitch(mag, re, im, 720, 6000, 700, 1800);

    frames.push({
      time: offset / TARGET_SR,
      bass,
      vocal,
      melody,
      fluxLow,
      fluxMid,
      fluxHigh,
    });

    if (onProgress && index % 24 === 0) {
      onProgress(index / frameCount);
      await new Promise((resolve) => setTimeout(resolve, 0));
    }
  }

  const tracks = emptyTracks();
  const loud = (values: number[]) => percentile(values, 0.9);
  const gate = {
    bass: loud(frames.map((frame) => frame.bass.energy)) * 0.16,
    vocal: loud(frames.map((frame) => frame.vocal.energy)) * 0.16,
    melody: loud(frames.map((frame) => frame.melody.energy)) * 0.16,
  };
  const fluxGate = {
    low: percentile(frames.map((frame) => frame.fluxLow), 0.82),
    mid: percentile(frames.map((frame) => frame.fluxMid), 0.86),
    high: percentile(frames.map((frame) => frame.fluxHigh), 0.84),
  };
  const maxFlux = { low: 0, mid: 0, high: 0 };
  for (const frame of frames) {
    maxFlux.low = Math.max(maxFlux.low, frame.fluxLow);
    maxFlux.mid = Math.max(maxFlux.mid, frame.fluxMid);
    maxFlux.high = Math.max(maxFlux.high, frame.fluxHigh);
  }

  const active: Record<Exclude<TrackId, "drums">, { midi: number; start: number; strength: number; vel: number; frames: number } | null> = {
    melody: null,
    bass: null,
    vocal: null,
  };

  const close = (id: Exclude<TrackId, "drums">, end: number) => {
    const note = active[id];
    active[id] = null;
    if (!note || note.frames < 2) return;
    tracks[id].push({
      midi: note.midi,
      start: note.start,
      duration: Math.max(0.08, Math.min(2.6, end - note.start)),
      velocity: Math.max(1, Math.min(127, Math.round(40 + note.vel * 80))),
      strength: Math.max(0, Math.min(1, note.strength / note.frames)),
    });
  };

  const pitched = (pitch: Pitch, floor: number) => pitch.midi > 0 && pitch.harm > 0.16 && pitch.energy > floor;
  const harmonicOf = (fundamental: number, partial: number) => {
    if (fundamental < 30 || partial < 30) return false;
    const ratio = partial / fundamental;
    const nearest = Math.round(ratio);
    return nearest >= 2 && nearest <= 5 && Math.abs(ratio - nearest) < 0.07;
  };

  let last: Record<number, number> = { 36: -1, 38: -1, 42: -1 };
  const onsets: number[] = [];
  const hangLeft: Record<Exclude<TrackId, "drums">, number> = { bass: 0, vocal: 0, melody: 0 };

  for (let index = 0; index < frames.length; index++) {
    const frame = frames[index];
    const next = frames[index + 1];
    const prevFrame = frames[index - 1];
    const peak = (value: number, previous: number, upcoming: number) => value >= previous && value > upcoming;

    const want: Record<Exclude<TrackId, "drums">, boolean> = {
      bass: pitched(frame.bass, gate.bass),
      vocal: pitched(frame.vocal, gate.vocal),
      melody: pitched(frame.melody, gate.melody),
    };
    if (want.vocal && (harmonicOf(frame.bass.freq, frame.vocal.freq) || harmonicOf(frame.melody.freq, frame.vocal.freq))) {
      want.vocal = false;
    }
    if (want.melody && harmonicOf(frame.vocal.freq, frame.melody.freq) && frame.vocal.harm > 0.25) {
      want.melody = false;
    }
    if (want.bass && harmonicOf(frame.vocal.freq, frame.bass.freq) && frame.vocal.harm > 0.25) {
      want.bass = false;
    }

    (["bass", "vocal", "melody"] as const).forEach((id) => {
      const current = active[id];
      const pitch = frame[id];
      if (!current) return;
      const stable = want[id] && Math.abs(pitch.midi - current.midi) <= 1;
      if (stable) {
        hangLeft[id] = 3;
        return;
      }
      if (hangLeft[id] > 0) {
        hangLeft[id] -= 1;
        return;
      }
      close(id, frame.time);
    });

    (["bass", "vocal", "melody"] as const).forEach((id) => {
      if (!want[id]) return;
      const pitch = frame[id];
      const current = active[id];
      const vel = Math.min(1, pitch.harm);
      if (!current) {
        active[id] = { midi: pitch.midi, start: frame.time, strength: pitch.harm, vel, frames: 1 };
      } else {
        current.midi = Math.round((current.midi * current.frames + pitch.midi) / (current.frames + 1));
        current.strength += pitch.harm;
        current.vel = Math.max(current.vel, vel);
        current.frames += 1;
      }
    });

    const addDrum = (midi: 36 | 38 | 42, flux: number, max: number) => {
      if (frame.time - last[midi] < 0.14) return;
      tracks.drums.push({
        midi,
        start: frame.time,
        duration: midi === 42 ? 0.05 : 0.11,
        velocity: Math.max(1, Math.min(127, Math.round(48 + (flux / (max || 1)) * 74))),
        strength: Math.max(0, Math.min(1, flux / (max || 1))),
      });
      last[midi] = frame.time;
      onsets.push(frame.time);
    };

    const prevLow = prevFrame?.fluxLow ?? 0;
    const nextLow = next?.fluxLow ?? 0;
    if (peak(frame.fluxLow, prevLow, nextLow) && frame.fluxLow >= fluxGate.low && frame.fluxLow > frame.fluxMid * 0.55) {
      addDrum(36, frame.fluxLow, maxFlux.low);
    }
    const prevMid = prevFrame?.fluxMid ?? 0;
    const nextMid = next?.fluxMid ?? 0;
    if (
      peak(frame.fluxMid, prevMid, nextMid) &&
      frame.fluxMid >= fluxGate.mid &&
      frame.bass.harm < 0.55 &&
      frame.melody.harm < 0.45
    ) {
      addDrum(38, frame.fluxMid, maxFlux.mid);
    }
    const prevHigh = prevFrame?.fluxHigh ?? 0;
    const nextHigh = next?.fluxHigh ?? 0;
    if (peak(frame.fluxHigh, prevHigh, nextHigh) && frame.fluxHigh >= fluxGate.high && frame.fluxHigh > frame.fluxMid * 0.7) {
      addDrum(42, frame.fluxHigh, maxFlux.high);
    }
  }

  const end = duration;
  (["bass", "vocal", "melody"] as const).forEach((id) => close(id, end));
  for (const id of ["bass", "vocal", "melody"] as const) tracks[id] = mergeGaps(tracks[id]);

  onsets.sort((a, b) => a - b);
  onProgress?.(1);
  return { duration, bpm: estimateBpm(onsets), waveform, trimmed, tracks };
}

function mergeGaps(notes: Note[]): Note[] {
  const merged: Note[] = [];
  const gap = (HOP / TARGET_SR) * 4.5;
  for (const note of notes) {
    const prev = merged[merged.length - 1];
    if (prev && prev.midi === note.midi && note.start - (prev.start + prev.duration) < gap) {
      prev.duration = note.start + note.duration - prev.start;
      prev.strength = Math.max(prev.strength, note.strength);
      prev.velocity = Math.max(prev.velocity, note.velocity);
    } else merged.push({ ...note });
  }
  return merged;
}

export function applyStrictness(notes: Note[], strictness: number, drums: boolean): Note[] {
  const t = Math.min(1, Math.max(0, strictness));
  const minDuration = drums ? 0.03 : 0.05 + t * 0.1;
  const timed = notes.filter((note) => note.duration + 0.0001 >= minDuration);
  if (timed.length === 0 || t === 0) return timed;
  const strengths = timed.map((note) => note.strength).sort((a, b) => a - b);
  const drop = (drums ? 0.75 : 0.7) * t;
  const index = Math.min(strengths.length - 1, Math.floor((strengths.length - 1) * drop));
  const minStrength = strengths[index];
  return timed.filter((note) => note.strength + 0.0001 >= minStrength);
}

export function quantizeNotes(notes: Note[], bpm: number, enabled: boolean): Note[] {
  if (!enabled || bpm <= 0) return notes;
  const grid = 60 / bpm / 4;
  return notes.map((note) => {
    const start = Math.max(0, Math.round(note.start / grid) * grid);
    const end = Math.max(start + grid, Math.round((note.start + note.duration) / grid) * grid);
    return { ...note, start, duration: end - start };
  });
}

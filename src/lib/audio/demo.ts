/** Short arranged mix so the on-device engine has something obvious to find. */
export function renderDemo(sampleRate = 22050): Float32Array {
  const bpm = 120;
  const beat = 60 / bpm;
  const duration = beat * 16;
  const n = Math.floor(duration * sampleRate);
  const out = new Float32Array(n);

  const at = (sec: number) => Math.max(0, Math.min(n - 1, Math.floor(sec * sampleRate)));

  const add = (sec: number, len: number, gain: number, sample: (t: number, i: number) => number) => {
    const start = at(sec);
    const count = Math.min(n - start, Math.floor(len * sampleRate));
    for (let i = 0; i < count; i++) {
      const t = i / sampleRate;
      const env = Math.sin(Math.PI * (i / count)) ** 0.6;
      out[start + i] += gain * env * sample(t, i);
    }
  };

  const tone = (freq: number, partials: number[]) => (t: number) => {
    let s = 0;
    for (let p = 0; p < partials.length; p++) {
      s += partials[p] * Math.sin(2 * Math.PI * freq * (p + 1) * t);
    }
    return s;
  };

  for (let i = 0; i < 16; i++) {
    const t = i * beat;
    add(t, 0.09, 0.55, (u) => Math.sin(2 * Math.PI * (180 * Math.pow(0.4, u / 0.09)) * u));
    if (i % 2 === 1) {
      add(t, 0.14, 0.34, () => Math.random() * 2 - 1);
    }
    if (i % 2 === 0) {
      add(t + beat * 0.5, 0.035, 0.14, () => Math.random() * 2 - 1);
    }
  }

  const bass = [65.41, 65.41, 49, 49, 55, 55, 43.65, 43.65];
  for (let bar = 0; bar < 2; bar++) {
    for (let i = 0; i < bass.length; i++) {
      add((bar * 8 + i) * beat, beat * 0.86, 0.28, tone(bass[i], [1, 0.35, 0.18]));
    }
  }

  const melody: Array<[number, number]> = [
    [0, 784],
    [1, 988],
    [2, 1175],
    [3.5, 988],
    [4, 880],
    [5, 784],
    [6, 880],
    [7, 1175],
  ];
  for (const [beatIndex, freq] of melody) {
    add(beatIndex * beat, beat * 0.8, 0.16, tone(freq, [1, 0.45, 0.2]));
  }

  const vocal: Array<[number, number]> = [
    [8, 330],
    [9, 392],
    [10, 440],
    [11.5, 392],
    [12, 330],
    [13, 294],
    [14, 262],
    [15, 294],
  ];
  for (const [beatIndex, freq] of vocal) {
    add(beatIndex * beat, beat * 0.85, 0.2, (t) => {
      const vib = freq * (1 + 0.012 * Math.sin(2 * Math.PI * 5 * t));
      return Math.sin(2 * Math.PI * vib * t) + 0.35 * Math.sin(2 * Math.PI * vib * 2 * t);
    });
  }

  let peak = 0;
  for (let i = 0; i < n; i++) peak = Math.max(peak, Math.abs(out[i]));
  const scale = peak > 0 ? 0.9 / peak : 1;
  for (let i = 0; i < n; i++) out[i] *= scale;
  return out;
}

import { fft, resample } from "@/lib/audio/analyze";
import type { Note } from "@/lib/audio/types";

const SR = 44100;
const NFFT = 2048;
const HOP = 441;
const BINS = 84;
const FFT_BINS = 1024;
const FPS = 100;
const LABELS = [36, 38, 47, 42, 49] as const;
const BASE_THRESH = [0.22, 0.24, 0.32, 0.22, 0.3];
const HOLD = [0.11, 0.1, 0.12, 0.05, 0.2];

type Spec = { offset: number; shape: number[] };
type Pack = { weights: Float32Array; index: Record<string, Spec>; filter: Float32Array };

let packPromise: Promise<Pack> | null = null;

function asset(path: string) {
  return new URL(path, document.baseURI).href;
}

function loadPack() {
  if (!packPromise) {
    packPromise = (async () => {
      const [weights, index, filter] = await Promise.all([
        fetch(asset("adtof/weights.bin")).then((response) => {
          if (!response.ok) throw new Error("adtof weights");
          return response.arrayBuffer();
        }),
        fetch(asset("adtof/weights.json")).then((response) => {
          if (!response.ok) throw new Error("adtof index");
          return response.json() as Promise<Record<string, Spec>>;
        }),
        fetch(asset("adtof/filterbank.bin")).then((response) => {
          if (!response.ok) throw new Error("adtof filter");
          return response.arrayBuffer();
        }),
      ]);
      return { weights: new Float32Array(weights), index, filter: new Float32Array(filter) };
    })();
  }
  return packPromise;
}

function take(pack: Pack, name: string) {
  const spec = pack.index[name];
  if (!spec) throw new Error(`missing ${name}`);
  const start = spec.offset / 4;
  const count = spec.shape.reduce((product, size) => product * size, 1);
  return pack.weights.subarray(start, start + count);
}

const pause = () => new Promise((resolve) => setTimeout(resolve, 0));

async function spectrogram(audio: Float32Array, filter: Float32Array, onProgress?: (ratio: number) => void) {
  const frames = 1 + Math.floor(audio.length / HOP);
  const spec = new Float32Array(frames * BINS);
  const hann = new Float64Array(NFFT);
  for (let i = 0; i < NFFT; i++) hann[i] = 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (NFFT - 1));
  const re = new Float64Array(NFFT);
  const im = new Float64Array(NFFT);
  const pad = NFFT / 2;
  for (let frame = 0; frame < frames; frame++) {
    const start = frame * HOP - pad;
    for (let i = 0; i < NFFT; i++) {
      const index = start + i;
      re[i] = index >= 0 && index < audio.length ? audio[index] * hann[i] : 0;
      im[i] = 0;
    }
    fft(re, im, false);
    for (let band = 0; band < BINS; band++) {
      let sum = 0;
      const row = band * FFT_BINS;
      for (let bin = 0; bin < FFT_BINS; bin++) sum += filter[row + bin] * Math.hypot(re[bin], im[bin]);
      spec[frame * BINS + band] = Math.log10(1 + sum);
    }
    if (onProgress && frame % 48 === 0) {
      onProgress(frame / frames);
      await pause();
    }
  }
  return spec;
}

async function convBlock(input: Float32Array, inC: number, time: number, freq: number, pack: Pack, block: number) {
  const tf = await import("@tensorflow/tfjs");
  const prefix = `cnn_blocks.${block}`;
  const midC = take(pack, `${prefix}.0.bias`).length;
  const outC = take(pack, `${prefix}.3.bias`).length;
  tf.engine().startScope();
  let copied: Float32Array;
  try {
    let y = tf.tensor4d(input, [1, time, freq, inC]);
    y = convReluBn(tf, y, take(pack, `${prefix}.0.weight`), take(pack, `${prefix}.0.bias`), take(pack, `${prefix}.2.weight`), take(pack, `${prefix}.2.bias`), take(pack, `${prefix}.2.running_mean`), take(pack, `${prefix}.2.running_var`), inC, midC);
    y = convReluBn(tf, y, take(pack, `${prefix}.3.weight`), take(pack, `${prefix}.3.bias`), take(pack, `${prefix}.5.weight`), take(pack, `${prefix}.5.bias`), take(pack, `${prefix}.5.running_mean`), take(pack, `${prefix}.5.running_var`), midC, outC);
    const raw = await y.data();
    copied = new Float32Array(raw);
  } finally {
    tf.engine().endScope();
  }
  const pooled = poolFreqNhwc(copied, time, freq, outC);
  return { data: pooled.data, channels: outC, freq: pooled.freq };
}

type TfModule = typeof import("@tensorflow/tfjs");

function asFilter(weight: Float32Array, outC: number, inC: number) {
  const filter = new Float32Array(9 * inC * outC);
  for (let oc = 0; oc < outC; oc++) {
    for (let ic = 0; ic < inC; ic++) {
      for (let kh = 0; kh < 3; kh++) {
        for (let kw = 0; kw < 3; kw++) {
          filter[((kh * 3 + kw) * inC + ic) * outC + oc] = weight[(((oc * inC + ic) * 3 + kh) * 3 + kw)];
        }
      }
    }
  }
  return filter;
}

function convReluBn(
  tf: TfModule,
  x: import("@tensorflow/tfjs").Tensor4D,
  weight: Float32Array,
  bias: Float32Array,
  gamma: Float32Array,
  beta: Float32Array,
  mean: Float32Array,
  variance: Float32Array,
  inC: number,
  outC: number,
) {
  const filter = tf.tensor4d(asFilter(weight, outC, inC), [3, 3, inC, outC]);
  const conv = tf.conv2d(x, filter, 1, "same");
  const scale = new Float32Array(outC);
  const shift = new Float32Array(outC);
  for (let channel = 0; channel < outC; channel++) {
    scale[channel] = gamma[channel] / Math.sqrt(variance[channel] + 1e-3);
    shift[channel] = beta[channel] - mean[channel] * scale[channel];
  }
  const biasTerm = tf.tensor4d(bias, [1, 1, 1, outC]);
  const scaleTerm = tf.tensor4d(scale, [1, 1, 1, outC]);
  const shiftTerm = tf.tensor4d(shift, [1, 1, 1, outC]);
  return tf.add(tf.mul(tf.relu(tf.add(conv, biasTerm)), scaleTerm), shiftTerm) as import("@tensorflow/tfjs").Tensor4D;
}

function poolFreqNhwc(data: Float32Array, time: number, freq: number, channels: number) {
  const outFreq = Math.ceil(freq / 3);
  const pad = Math.max(0, (outFreq - 1) * 3 + 3 - freq);
  const padLeft = Math.floor(pad / 2);
  const out = new Float32Array(time * outFreq * channels);
  for (let t = 0; t < time; t++) {
    for (let f = 0; f < outFreq; f++) {
      for (let channel = 0; channel < channels; channel++) {
        let max = -Infinity;
        for (let k = 0; k < 3; k++) {
          const src = f * 3 + k - padLeft;
          const value = src < 0 || src >= freq ? 0 : data[(t * freq + src) * channels + channel];
          if (value > max) max = value;
        }
        out[(t * outFreq + f) * channels + channel] = max;
      }
    }
  }
  return { data: out, freq: outFreq };
}

function sigmoid(value: number) {
  if (value > 20) return 1;
  if (value < -20) return 0;
  return 1 / (1 + Math.exp(-value));
}

async function gruDirection(
  sequence: Float32Array,
  time: number,
  input: number,
  hidden: number,
  weightIh: Float32Array,
  weightHh: Float32Array,
  biasIh: Float32Array,
  biasHh: Float32Array,
  reverse: boolean,
) {
  const out = new Float32Array(time * hidden);
  const state = new Float32Array(hidden);
  const inputGate = new Float32Array(hidden * 3);
  const hiddenGate = new Float32Array(hidden * 3);
  for (let step = 0; step < time; step++) {
    const frame = reverse ? time - 1 - step : step;
    const x = frame * input;
    for (let gate = 0; gate < hidden * 3; gate++) {
      let sum = biasIh[gate];
      const row = gate * input;
      for (let i = 0; i < input; i++) sum += weightIh[row + i] * sequence[x + i];
      inputGate[gate] = sum;
      let hiddenSum = biasHh[gate];
      const hiddenRow = gate * hidden;
      for (let i = 0; i < hidden; i++) hiddenSum += weightHh[hiddenRow + i] * state[i];
      hiddenGate[gate] = hiddenSum;
    }
    for (let unit = 0; unit < hidden; unit++) {
      const reset = sigmoid(inputGate[unit] + hiddenGate[unit]);
      const update = sigmoid(inputGate[hidden + unit] + hiddenGate[hidden + unit]);
      const candidate = Math.tanh(inputGate[hidden * 2 + unit] + reset * hiddenGate[hidden * 2 + unit]);
      state[unit] = (1 - update) * candidate + update * state[unit];
      out[frame * hidden + unit] = state[unit];
    }
    if (step % 24 === 23) await pause();
  }
  return out;
}

async function gruLayer(sequence: Float32Array, time: number, input: number, pack: Pack, layer: number) {
  const hidden = 60;
  const prefix = `gru_layers.${layer}`;
  const forward = await gruDirection(
    sequence,
    time,
    input,
    hidden,
    take(pack, `${prefix}.weight_ih_l0`),
    take(pack, `${prefix}.weight_hh_l0`),
    take(pack, `${prefix}.bias_ih_l0`),
    take(pack, `${prefix}.bias_hh_l0`),
    false,
  );
  const backward = await gruDirection(
    sequence,
    time,
    input,
    hidden,
    take(pack, `${prefix}.weight_ih_l0_reverse`),
    take(pack, `${prefix}.weight_hh_l0_reverse`),
    take(pack, `${prefix}.bias_ih_l0_reverse`),
    take(pack, `${prefix}.bias_hh_l0_reverse`),
    true,
  );
  const mixed = new Float32Array(time * hidden * 2);
  for (let frame = 0; frame < time; frame++) {
    mixed.set(forward.subarray(frame * hidden, (frame + 1) * hidden), frame * hidden * 2);
    mixed.set(backward.subarray(frame * hidden, (frame + 1) * hidden), frame * hidden * 2 + hidden);
  }
  return mixed;
}

export async function transcribeDrums(audio: Float32Array, sampleRate: number, onProgress?: (ratio: number) => void) {
  const mono = sampleRate === SR ? audio : resample(audio, sampleRate, SR);
  const pack = await loadPack();
  onProgress?.(0.02);
  const spec = await spectrogram(mono, pack.filter, (ratio) => onProgress?.(0.02 + ratio * 0.2));
  const frames = spec.length / BINS;
  const first = await convBlock(spec, 1, frames, BINS, pack, 0);
  onProgress?.(0.45);
  const second = await convBlock(first.data, first.channels, frames, first.freq, pack, 1);
  const freq = second.freq;
  onProgress?.(0.62);
  let sequence = second.data;
  let width = freq * second.channels;
  for (let layer = 0; layer < 3; layer++) {
    sequence = await gruLayer(sequence, frames, width, pack, layer);
    width = 120;
    onProgress?.(0.62 + ((layer + 1) / 3) * 0.34);
  }
  const weight = take(pack, "output_layer.weight");
  const bias = take(pack, "output_layer.bias");
  const activations = new Float32Array(frames * 5);
  for (let frame = 0; frame < frames; frame++) {
    const row = frame * width;
    for (let cls = 0; cls < 5; cls++) {
      let sum = bias[cls];
      const w = cls * width;
      for (let i = 0; i < width; i++) sum += weight[w + i] * sequence[row + i];
      activations[frame * 5 + cls] = sigmoid(sum);
    }
  }
  onProgress?.(1);
  return activations;
}

function padEdge(values: Float32Array, left: number, right: number) {
  const out = new Float32Array(values.length + left + right);
  if (values.length === 0) return out;
  out.fill(values[0], 0, left);
  out.set(values, left);
  out.fill(values[values.length - 1], left + values.length);
  return out;
}

function smooth(values: Float32Array, left: number, right: number) {
  if (left <= 0 && right <= 0) return values;
  const size = left + 1 + right;
  const padded = padEdge(values, left, right);
  const out = new Float32Array(values.length);
  const inv = 1 / size;
  for (let i = 0; i < values.length; i++) {
    let sum = 0;
    for (let k = 0; k < size; k++) sum += padded[i + k];
    out[i] = sum * inv;
  }
  return out;
}

function windowMax(values: Float32Array, left: number, right: number) {
  const size = left + 1 + right;
  const padded = padEdge(values, left, right);
  const out = new Float32Array(values.length);
  for (let i = 0; i < values.length; i++) {
    let max = padded[i];
    for (let k = 1; k < size; k++) if (padded[i + k] > max) max = padded[i + k];
    out[i] = max;
  }
  return out;
}

/** strictness is 0–1. Higher keeps only stronger hits. */
export function notesFromActivations(activations: Float32Array, strictness: number): Note[] {
  const frames = Math.floor(activations.length / 5);
  const scale = 0.55 + Math.min(1, Math.max(0, strictness)) * 1.35;
  const preAvg = Math.round(0.1 * FPS);
  const postAvg = Math.round(0.01 * FPS);
  const preMax = Math.round(0.02 * FPS);
  const postMax = Math.round(0.01 * FPS);
  const combine = Math.max(1, Math.round(0.02 * FPS));
  const notes: Note[] = [];
  const column = new Float32Array(frames);
  for (let cls = 0; cls < 5; cls++) {
    for (let frame = 0; frame < frames; frame++) column[frame] = activations[frame * 5 + cls];
    const average = smooth(column, preAvg, postAvg);
    const processed = new Float32Array(frames);
    for (let frame = 0; frame < frames; frame++) processed[frame] = Math.max(0, column[frame] - average[frame]);
    const ceiling = windowMax(processed, preMax, postMax);
    const threshold = BASE_THRESH[cls] * scale;
    const peaks: number[] = [];
    for (let frame = 0; frame < frames; frame++) {
      if (processed[frame] >= ceiling[frame] && processed[frame] >= threshold) peaks.push(frame);
    }
    const kept: number[] = [];
    let group: number[] = [];
    const flush = () => {
      if (group.length === 0) return;
      let best = group[0];
      for (const index of group) if (processed[index] > processed[best]) best = index;
      kept.push(best);
      group = [];
    };
    for (const peak of peaks) {
      if (group.length > 0 && peak - group[group.length - 1] > combine) flush();
      group.push(peak);
    }
    flush();
    for (const frame of kept) {
      const strength = Math.max(0, Math.min(1, column[frame]));
      notes.push({
        midi: LABELS[cls],
        start: frame / FPS,
        duration: HOLD[cls],
        velocity: Math.max(1, Math.min(127, Math.round(36 + strength * 90))),
        strength,
      });
    }
  }
  notes.sort((a, b) => a.start - b.start || a.midi - b.midi);
  return notes;
}

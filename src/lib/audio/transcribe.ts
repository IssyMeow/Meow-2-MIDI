import { BasicPitch, noteFramesToTime, outputToNotesPoly } from "@spotify/basic-pitch";
import * as tf from "@tensorflow/tfjs";
import { analyze, estimateBpm, MAX_SECONDS, resample, waveformPeaks } from "@/lib/audio/analyze";
import { notesFromActivations, transcribeDrums } from "@/lib/audio/adtof";
import type { Analysis, Note } from "@/lib/audio/types";

const PITCH_RATE = 22050;
const BASS_MAX = 50;
const VOCAL_MAX = 69;

let pitchModel: BasicPitch | null = null;

function modelUrl() {
  return new URL("basic-pitch/model.json", document.baseURI).href;
}

function monoLine(notes: Note[]) {
  const sorted = notes.slice().sort((a, b) => a.start - b.start || b.strength - a.strength);
  const line: Note[] = [];
  for (const note of sorted) {
    const previous = line[line.length - 1];
    if (!previous || note.start >= previous.start + previous.duration - 0.03) line.push({ ...note });
    else if (note.strength > previous.strength) line[line.length - 1] = { ...note };
  }
  return line;
}

function glue(notes: Note[]) {
  const sorted = notes.slice().sort((a, b) => a.start - b.start || a.midi - b.midi);
  const out: Note[] = [];
  for (const note of sorted) {
    const previous = out[out.length - 1];
    if (previous && previous.midi === note.midi && note.start <= previous.start + previous.duration + 0.09) {
      previous.duration = Math.max(previous.start + previous.duration, note.start + note.duration) - previous.start;
      previous.strength = Math.max(previous.strength, note.strength);
      previous.velocity = Math.max(previous.velocity, note.velocity);
    } else out.push({ ...note });
  }
  return out;
}
function monoLow(notes: Note[]) {
  const sorted = notes.slice().sort((a, b) => a.start - b.start || a.midi - b.midi);
  const line: Note[] = [];
  for (const note of sorted) {
    const previous = line[line.length - 1];
    if (!previous || note.start >= previous.start + previous.duration - 0.04) line.push({ ...note });
    else if (note.midi < previous.midi) line[line.length - 1] = { ...note };
  }
  return line;
}

async function basicPitch(audio: Float32Array, onProgress?: (ratio: number) => void) {
  if (!pitchModel) pitchModel = new BasicPitch(modelUrl());
  await pitchModel.model;
  const fps = Math.floor(PITCH_RATE / 256);
  tf.engine().startScope();
  const frames: number[][] = [];
  const onsets: number[][] = [];
  try {
    const [reshaped, audioLength] = await pitchModel.prepareData(audio);
    const limit = Math.floor(audioLength * (fps / PITCH_RATE));
    const batches = reshaped.shape[0] ?? 0;
    let written = 0;
    for (let index = 0; index < batches && written < limit; index++) {
      onProgress?.(index / Math.max(1, batches));
      const [frameTensor, onsetTensor, contourTensor] = await pitchModel.evaluateSingleFrame(reshaped, index);
      const framesOut = pitchModel.unwrapOutput(frameTensor);
      const onsetsOut = pitchModel.unwrapOutput(onsetTensor);
      const take = Math.min(framesOut.shape[0], limit - written);
      const frameSlice = framesOut.slice([0, 0], [take, -1]);
      const onsetSlice = onsetsOut.slice([0, 0], [take, -1]);
      const frameRows = (await frameSlice.array()) as number[][];
      const onsetRows = (await onsetSlice.array()) as number[][];
      for (const row of frameRows) frames.push(row);
      for (const row of onsetRows) onsets.push(row);
      written += take;
      pitchModel.unwrapOutput(contourTensor);
    }
  } finally {
    tf.engine().endScope();
  }
  return noteFramesToTime(outputToNotesPoly(frames, onsets, 0.34, 0.22, 5, true, null, null, false, 11));
}

function toNote(event: { pitchMidi: number; startTimeSeconds: number; durationSeconds: number; amplitude: number }): Note {
  return {
    midi: event.pitchMidi,
    start: event.startTimeSeconds,
    duration: Math.max(0.05, event.durationSeconds),
    velocity: Math.max(1, Math.min(127, Math.round(28 + Math.min(1, event.amplitude) * 99))),
    strength: Math.max(0, Math.min(1, event.amplitude)),
  };
}

export type TranscribeOptions = {
  stems?: boolean;
  left?: Float32Array;
  right?: Float32Array;
};

async function transcribeStems(
  slice: Float32Array,
  sampleRate: number,
  duration: number,
  waveform: number[],
  trimmed: boolean,
  left: Float32Array,
  right: Float32Array,
  onProgress?: (ratio: number) => void,
): Promise<Analysis> {
  const { separateStems } = await import("@/lib/audio/stems");
  const stems = await separateStems(left, right, sampleRate, (ratio) => onProgress?.(ratio * 0.62));
  const bassEvents = await basicPitch(resample(stems.bass, 44100, PITCH_RATE), (ratio) => onProgress?.(0.62 + ratio * 0.08));
  const vocalEvents = await basicPitch(resample(stems.vocals, 44100, PITCH_RATE), (ratio) => onProgress?.(0.7 + ratio * 0.08));
  const melodyEvents = await basicPitch(resample(stems.other, 44100, PITCH_RATE), (ratio) => onProgress?.(0.78 + ratio * 0.08));
  const tracks: Analysis["tracks"] = {
    melody: glue(melodyEvents.map(toNote).filter((note) => note.midi >= 36)),
    bass: glue(monoLow(bassEvents.map(toNote).filter((note) => note.midi <= 72))),
    vocal: glue(monoLine(vocalEvents.map(toNote))),
    drums: [],
  };
  const activations = await transcribeDrums(stems.drums, 44100, (ratio) => onProgress?.(0.86 + ratio * 0.14));
  let drums = notesFromActivations(activations, 0.4);
  let drumActivations: Float32Array | undefined = activations;
  if (drums.length < 4) {
    const legacy = await analyze(stems.drums, 44100);
    drums = legacy.tracks.drums;
    drumActivations = undefined;
  }
  tracks.drums = drums;
  const onsets = drums.map((note) => note.start);
  const bpm = estimateBpm(onsets.length >= 4 ? onsets : [...tracks.bass, ...tracks.melody, ...tracks.vocal].map((note) => note.start));
  onProgress?.(1);
  return { duration, bpm, waveform, trimmed, tracks, drumActivations };
}

export async function transcribe(
  samples: Float32Array,
  sampleRate: number,
  onProgress?: (ratio: number) => void,
  options?: TranscribeOptions,
): Promise<Analysis> {
  const limited = Math.min(samples.length, Math.floor(sampleRate * MAX_SECONDS));
  const trimmed = limited < samples.length;
  const slice = samples.subarray(0, limited);
  const duration = limited / sampleRate;
  const waveform = waveformPeaks(slice);
  if (options?.stems) {
    const left = (options.left ?? slice).subarray(0, slice.length);
    const right = (options.right ?? options.left ?? slice).subarray(0, slice.length);
    return transcribeStems(slice, sampleRate, duration, waveform, trimmed, left, right, onProgress);
  }
  try {
    onProgress?.(0.04);
    const pitched = resample(slice, sampleRate, PITCH_RATE);
    const events = await basicPitch(pitched, (ratio) => onProgress?.(0.08 + ratio * 0.5));
    if (events.length === 0) throw new Error("no pitched notes");
    const tracks: Analysis["tracks"] = { melody: [], bass: [], vocal: [], drums: [] };
    for (const event of events) {
      const note: Note = {
        midi: event.pitchMidi,
        start: event.startTimeSeconds,
        duration: Math.max(0.05, event.durationSeconds),
        velocity: Math.max(1, Math.min(127, Math.round(28 + Math.min(1, event.amplitude) * 99))),
        strength: Math.max(0, Math.min(1, event.amplitude)),
      };
      if (note.midi <= BASS_MAX) tracks.bass.push(note);
      else if (note.midi <= VOCAL_MAX) tracks.vocal.push(note);
      else tracks.melody.push(note);
    }
    tracks.bass = glue(monoLow(tracks.bass));
    tracks.vocal = glue(monoLine(tracks.vocal));
    tracks.melody = glue(tracks.melody);
    onProgress?.(0.6);
    const activations = await transcribeDrums(slice, sampleRate, (ratio) => onProgress?.(0.6 + ratio * 0.38));
    let drums = notesFromActivations(activations, 0.4);
    let drumActivations: Float32Array | undefined = activations;
    if (drums.length < 4) {
      const legacy = await analyze(slice, sampleRate);
      drums = legacy.tracks.drums;
      drumActivations = undefined;
    }
    tracks.drums = drums;
    const onsets = drums.map((note) => note.start);
    const bpm = estimateBpm(onsets.length >= 4 ? onsets : [...tracks.bass, ...tracks.melody, ...tracks.vocal].map((note) => note.start));
    onProgress?.(1);
    return { duration, bpm, waveform, trimmed, tracks, drumActivations };
  } catch (error) {
    console.error(error);
    const legacy = await analyze(slice, sampleRate, onProgress);
    return { ...legacy, trimmed: trimmed || legacy.trimmed };
  }
}

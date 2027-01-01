export const TRACK_IDS = ["melody", "bass", "vocal", "drums"] as const;
export type TrackId = (typeof TRACK_IDS)[number];

export const SOUND_IDS = ["piano", "trance", "acid", "synthwave"] as const;
export type SoundId = (typeof SOUND_IDS)[number];

export type Note = {
  midi: number;
  start: number;
  duration: number;
  velocity: number;
  strength: number;
};

export type Analysis = {
  duration: number;
  bpm: number;
  waveform: number[];
  trimmed: boolean;
  tracks: Record<TrackId, Note[]>;
  /** ADTOF frame activations, 5 classes × frames, when the drum model ran. */
  drumActivations?: Float32Array;
};

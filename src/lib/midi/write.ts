import type { Note, SoundId, TrackId } from "@/lib/audio/types";

const PROGRAM: Record<SoundId, number> = {
  piano: 0,
  trance: 81,
  acid: 38,
  synthwave: 88,
};

const CHANNEL: Record<TrackId, number> = {
  melody: 0,
  bass: 1,
  vocal: 2,
  drums: 9,
};

function vlq(value: number): number[] {
  let buffer = value & 0x7f;
  const bytes: number[] = [];
  while ((value >>= 7)) {
    buffer <<= 8;
    buffer |= (value & 0x7f) | 0x80;
  }
  while (true) {
    bytes.push(buffer & 0xff);
    if (buffer & 0x80) buffer >>= 8;
    else break;
  }
  return bytes;
}

function chunk(type: string, data: number[]): number[] {
  const head = [...type].map((char) => char.charCodeAt(0));
  const len = data.length;
  head.push((len >>> 24) & 255, (len >>> 16) & 255, (len >>> 8) & 255, len & 255);
  return head.concat(data);
}

export function encodeMidi(options: {
  bpm: number;
  sound: SoundId;
  tracks: { id: TrackId; name: string; notes: Note[] }[];
}): Blob {
  const ppq = 480;
  const bpm = Math.max(40, Math.min(240, Math.round(options.bpm || 120)));
  const toTick = (seconds: number) => Math.max(0, Math.round(seconds * (bpm / 60) * ppq));
  const tempo = Math.round(60000000 / bpm);
  const tracks = options.tracks.length > 0 ? options.tracks : [{ id: "melody" as const, name: "Melody", notes: [] }];

  const trackChunks = tracks.map((track, index) => {
    const channel = CHANNEL[track.id];
    const events: { tick: number; order: number; data: number[] }[] = [];
    if (index === 0) {
      events.push({
        tick: 0,
        order: 0,
        data: [0xff, 0x51, 0x03, (tempo >> 16) & 255, (tempo >> 8) & 255, tempo & 255],
      });
    }
    const name = track.name.slice(0, 32);
    events.push({
      tick: 0,
      order: 1,
      data: [0xff, 0x03, name.length, ...[...name].map((char) => char.charCodeAt(0) & 127)],
    });
    if (track.id !== "drums") {
      events.push({ tick: 0, order: 2, data: [0xc0 | channel, PROGRAM[options.sound]] });
    }
    for (const note of track.notes) {
      const start = toTick(note.start);
      const end = Math.max(start + 1, toTick(note.start + note.duration));
      const velocity = Math.max(1, Math.min(127, note.velocity));
      events.push({ tick: start, order: 4, data: [0x90 | channel, note.midi & 127, velocity] });
      events.push({ tick: end, order: 3, data: [0x80 | channel, note.midi & 127, 0] });
    }
    events.sort((a, b) => a.tick - b.tick || a.order - b.order);
    const data: number[] = [];
    let last = 0;
    for (const event of events) {
      data.push(...vlq(event.tick - last), ...event.data);
      last = event.tick;
    }
    data.push(...vlq(0), 0xff, 0x2f, 0x00);
    return chunk("MTrk", data);
  });

  const format = tracks.length > 1 ? 1 : 0;
  const header = chunk("MThd", [
    0,
    format,
    (tracks.length >> 8) & 255,
    tracks.length & 255,
    (ppq >> 8) & 255,
    ppq & 255,
  ]);
  return new Blob([new Uint8Array(header.concat(...trackChunks))], { type: "audio/midi" });
}

export function downloadBlob(blob: Blob, filename: string) {
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = filename;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1500);
}

import type { Note, SoundId, TrackId } from "@/lib/audio/types";

export type PlayTrack = { id: TrackId; notes: Note[] };

const midiHz = (midi: number) => 440 * 2 ** ((midi - 69) / 12);

export class StudioPlayer {
  private ctx: AudioContext | null = null;
  private live: AudioScheduledSourceNode[] = [];
  private extra: AudioNode[] = [];
  private raf = 0;
  private noise: AudioBuffer | null = null;

  stop() {
    cancelAnimationFrame(this.raf);
    for (const node of this.live) {
      try {
        node.stop();
      } catch {
        /* already stopped */
      }
      node.disconnect();
    }
    for (const node of this.extra) node.disconnect();
    this.live = [];
    this.extra = [];
  }

  async play(options: {
    tracks: PlayTrack[];
    sound: SoundId;
    duration: number;
    mix: AudioBuffer | null;
    onTime: (seconds: number) => void;
    onEnded: () => void;
  }) {
    this.stop();
    const ctx = this.ctx ?? new AudioContext();
    this.ctx = ctx;
    await ctx.resume();
    const t0 = ctx.currentTime + 0.06;
    const master = ctx.createGain();
    master.gain.value = 0.8;
    master.connect(ctx.destination);
    this.extra.push(master);

    const wet = this.ambience(ctx, master, options.sound, t0, options.duration);

    for (const track of options.tracks) {
      for (const note of track.notes) {
        if (note.duration <= 0.02) continue;
        const when = t0 + note.start;
        if (track.id === "drums") this.drum(ctx, master, note, when);
        else this.tone(ctx, master, wet, options.sound, note, when);
      }
    }

    if (options.mix) {
      const source = ctx.createBufferSource();
      source.buffer = options.mix;
      const gain = ctx.createGain();
      gain.gain.value = 0.32;
      source.connect(gain).connect(master);
      source.start(t0);
      this.live.push(source);
      this.extra.push(gain);
    }

    const loop = () => {
      const elapsed = ctx.currentTime - t0;
      options.onTime(Math.max(0, elapsed));
      if (elapsed >= options.duration + 0.05) {
        this.stop();
        options.onEnded();
        return;
      }
      this.raf = requestAnimationFrame(loop);
    };
    this.raf = requestAnimationFrame(loop);
  }

  private ambience(ctx: AudioContext, master: GainNode, sound: SoundId, when: number, duration: number) {
    const delay = ctx.createDelay(0.6);
    delay.delayTime.value = sound === "synthwave" ? 0.02 : 0.18;
    const feedback = ctx.createGain();
    feedback.gain.value = sound === "piano" ? 0.12 : 0.28;
    delay.connect(feedback).connect(delay);
    const wet = ctx.createGain();
    wet.gain.value = sound === "piano" ? 0.08 : 0.26;
    delay.connect(wet).connect(master);
    this.extra.push(delay, feedback, wet);
    if (sound === "synthwave") {
      const lfo = ctx.createOscillator();
      const depth = ctx.createGain();
      lfo.frequency.value = 0.35;
      depth.gain.value = 0.005;
      lfo.connect(depth).connect(delay.delayTime);
      lfo.start(when);
      lfo.stop(when + duration + 0.2);
      this.live.push(lfo);
      this.extra.push(depth);
    }
    return delay;
  }

  private env(ctx: AudioContext, peak: number, when: number, attack: number, duration: number) {
    const gain = ctx.createGain();
    const top = Math.max(0.0002, peak);
    gain.gain.setValueAtTime(0.0001, when);
    gain.gain.exponentialRampToValueAtTime(top, when + attack);
    gain.gain.exponentialRampToValueAtTime(0.0001, when + Math.max(attack + 0.02, duration));
    return gain;
  }

  private tone(ctx: AudioContext, master: GainNode, wet: DelayNode, sound: SoundId, note: Note, when: number) {
    const freq = midiHz(note.midi);
    const vel = note.velocity / 127;
    const duration = Math.min(note.duration, 4);
    const filter = ctx.createBiquadFilter();
    filter.type = "lowpass";
    const gain = this.env(ctx, (sound === "acid" ? 0.22 : 0.16) * vel, when, sound === "piano" ? 0.008 : 0.02, duration);
    filter.connect(gain);
    gain.connect(master);
    gain.connect(wet);
    this.extra.push(filter, gain);

    if (sound === "piano") {
      filter.frequency.value = 2800;
      filter.Q.value = 0.4;
      [1, 0.45, 0.22, 0.1].forEach((amount, partial) => {
        const osc = ctx.createOscillator();
        osc.type = "sine";
        osc.frequency.value = freq * (partial + 1) * (1 + partial * 0.002);
        const partialGain = ctx.createGain();
        partialGain.gain.value = amount;
        osc.connect(partialGain).connect(filter);
        osc.start(when);
        osc.stop(when + duration + 0.05);
        this.live.push(osc);
        this.extra.push(partialGain);
      });
      return;
    }

    if (sound === "acid") {
      filter.Q.value = 16;
      filter.frequency.setValueAtTime(180, when);
      filter.frequency.exponentialRampToValueAtTime(220 + 2800 * vel, when + 0.04);
      filter.frequency.exponentialRampToValueAtTime(140, when + duration);
      const osc = ctx.createOscillator();
      osc.type = "sawtooth";
      osc.frequency.value = freq;
      osc.connect(filter);
      osc.start(when);
      osc.stop(when + duration + 0.05);
      this.live.push(osc);
      return;
    }

    const voices = sound === "trance" ? [-12, 0, 12] : [-7, 7];
    filter.Q.value = sound === "trance" ? 5 : 1.2;
    filter.frequency.setValueAtTime(sound === "trance" ? 900 : 1400, when);
    filter.frequency.exponentialRampToValueAtTime(sound === "trance" ? 3200 : 1800, when + 0.08);
    for (const cents of voices) {
      const osc = ctx.createOscillator();
      osc.type = sound === "synthwave" ? "square" : "sawtooth";
      osc.frequency.value = freq;
      osc.detune.value = cents;
      osc.connect(filter);
      osc.start(when);
      osc.stop(when + duration + 0.05);
      this.live.push(osc);
    }
  }

  private drum(ctx: AudioContext, master: GainNode, note: Note, when: number) {
    const vel = note.velocity / 127;
    const midi = note.midi === 35 ? 36 : note.midi;
    if (midi === 36) {
      const osc = ctx.createOscillator();
      const gain = this.env(ctx, 0.55 * vel, when, 0.004, 0.18);
      osc.frequency.setValueAtTime(150, when);
      osc.frequency.exponentialRampToValueAtTime(46, when + 0.12);
      osc.connect(gain).connect(master);
      osc.start(when);
      osc.stop(when + 0.2);
      this.live.push(osc);
      this.extra.push(gain);
      return;
    }
    const source = ctx.createBufferSource();
    source.buffer = this.noiseBuffer(ctx);
    const filter = ctx.createBiquadFilter();
    const hat = midi === 42 || midi === 44;
    const crash = midi === 49 || midi === 51 || midi === 57;
    const tom = midi === 45 || midi === 47 || midi === 48 || midi === 50;
    const decay = hat ? 0.05 : crash ? 0.32 : tom ? 0.14 : 0.16;
    const gain = this.env(ctx, (hat ? 0.16 : crash ? 0.22 : 0.28) * vel, when, 0.003, decay);
    if (hat || crash) {
      filter.type = "highpass";
      filter.frequency.value = crash ? 3200 : 6500;
    } else if (tom) {
      filter.type = "bandpass";
      filter.frequency.value = 280;
      filter.Q.value = 1.4;
    } else {
      filter.type = "bandpass";
      filter.frequency.value = 1800;
      filter.Q.value = 0.7;
    }
    source.connect(filter).connect(gain).connect(master);
    source.start(when, Math.random() * 0.4);
    source.stop(when + decay + 0.04);
    this.live.push(source);
    this.extra.push(filter, gain);
  }

  private noiseBuffer(ctx: AudioContext) {
    if (this.noise && this.noise.sampleRate === ctx.sampleRate) return this.noise;
    const buffer = ctx.createBuffer(1, ctx.sampleRate, ctx.sampleRate);
    const data = buffer.getChannelData(0);
    for (let i = 0; i < data.length; i++) data[i] = Math.random() * 2 - 1;
    this.noise = buffer;
    return buffer;
  }
}

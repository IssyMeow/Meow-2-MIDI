import { useEffect, useMemo, useRef, useState, type ReactNode } from "react";
import { clsx } from "clsx";
import { applyStrictness, MAX_FILE_BYTES, MAX_SECONDS, quantizeNotes, waveformPeaks } from "@/lib/audio/analyze";
import { notesFromActivations } from "@/lib/audio/adtof";
import { renderDemo } from "@/lib/audio/demo";
import { StudioPlayer } from "@/lib/audio/synth";
import { SOUND_IDS, TRACK_IDS, type Analysis, type Note, type SoundId, type TrackId } from "@/lib/audio/types";
import { copy, APP_VERSION, type Lang } from "@/lib/i18n";
import { downloadBlob, encodeMidi } from "@/lib/midi/write";
import brandUrl from "../../../public/brand.png";

type Phase = "empty" | "ready" | "analyzing" | "done";
type Loaded = { buffer: AudioBuffer; mono: Float32Array; sampleRate: number };

function mixdown(buffer: AudioBuffer) {
  const out = new Float32Array(buffer.length);
  const scale = 1 / buffer.numberOfChannels;
  for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
    const data = buffer.getChannelData(channel);
    for (let i = 0; i < data.length; i++) out[i] += data[i] * scale;
  }
  return out;
}

const NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"];

function noteName(midi: number) {
  const pitch = ((midi % 12) + 12) % 12;
  return `${NAMES[pitch]}${Math.floor(midi / 12) - 1}`;
}

function drumName(midi: number, text: { kick: string; snare: string; hat: string; tom: string; crash: string }) {
  if (midi === 35 || midi === 36) return text.kick;
  if (midi === 38 || midi === 40) return text.snare;
  if (midi === 45 || midi === 47 || midi === 48 || midi === 50) return text.tom;
  if (midi === 49 || midi === 51 || midi === 57) return text.crash;
  return text.hat;
}

function clock(seconds: number) {
  const whole = Math.max(0, Math.round(seconds));
  const minutes = Math.floor(whole / 60);
  const rest = whole % 60;
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

function Waveform({ peaks }: { peaks: number[] }) {
  const shown = peaks.length > 240 ? peaks.filter((_, index) => index % Math.ceil(peaks.length / 240) === 0) : peaks;
  return (
    <div className="flex h-28 items-stretch gap-px">
      {shown.map((peak, index) => (
        <div key={index} className="relative h-full min-w-px flex-1">
          <div
            className="absolute inset-x-0 top-1/2 -translate-y-1/2 bg-trace"
            style={{ height: `${Math.max(6, peak * 92)}%`, opacity: 0.55 + peak * 0.45 }}
          />
        </div>
      ))}
    </div>
  );
}

function PianoRoll({ notes, drums, duration }: { notes: Note[]; drums: boolean; duration: number }) {
  let end = Math.max(duration, 0.01);
  let low = 127;
  let high = 0;
  for (const note of notes) {
    low = Math.min(low, note.midi);
    high = Math.max(high, note.midi);
    end = Math.max(end, note.start + note.duration);
  }
  if (high - low < 6) {
    low = Math.max(0, low - 3);
    high = Math.min(127, high + 3);
  }
  const span = Math.max(1, high - low);
  return (
    <div className="relative h-28">
      {notes.map((note, index) => (
        <span
          key={`${note.midi}-${note.start}-${index}`}
          className={clsx("absolute rounded-sm", drums ? "bg-amber" : "bg-redpad")}
          style={{
            left: `${(note.start / end) * 100}%`,
            width: `${Math.max(0.6, (note.duration / end) * 100)}%`,
            top: `${8 + ((high - note.midi) / span) * 78}%`,
            height: `${Math.max(6, 70 / (span + 1))}%`,
            opacity: 0.55 + note.strength * 0.45,
          }}
        />
      ))}
    </div>
  );
}

function Rubber({
  children,
  onClick,
  disabled,
  pressed,
  className,
}: {
  children: ReactNode;
  onClick?: () => void;
  disabled?: boolean;
  pressed?: boolean;
  className?: string;
}) {
  return (
    <button
      type="button"
      disabled={disabled}
      onClick={onClick}
      className={clsx("rubber", pressed && "rubber-on", className)}
    >
      {children}
    </button>
  );
}

export function Studio() {
  const [lang, setLang] = useState<Lang>("de");
  const [hydrated, setHydrated] = useState(false);
  const [phase, setPhase] = useState<Phase>("empty");
  const [fileName, setFileName] = useState("");
  const [error, setError] = useState("");
  const [progress, setProgress] = useState(0);
  const [peaks, setPeaks] = useState<number[]>([]);
  const [duration, setDuration] = useState(0);
  const [trimmed, setTrimmed] = useState(false);
  const [analysis, setAnalysis] = useState<Analysis | null>(null);
  const [strictness, setStrictness] = useState<Record<TrackId, number>>({
    melody: 40,
    bass: 40,
    vocal: 40,
    drums: 40,
  });
  const [sound, setSound] = useState<SoundId>("piano");
  const [quantize, setQuantize] = useState(false);
  const [mixOriginal, setMixOriginal] = useState(false);
  const [loop, setLoop] = useState(false);
  const [muted, setMuted] = useState<Record<TrackId, boolean>>({
    melody: false,
    bass: false,
    vocal: false,
    drums: false,
  });
  const [playhead, setPlayhead] = useState(0);
  const [playing, setPlaying] = useState<null | "all" | TrackId>(null);
  const [jobKind, setJobKind] = useState<"fast" | "stems" | null>(null);
  const [drag, setDrag] = useState(false);
  const [help, setHelp] = useState(false);
  const audioRef = useRef<Loaded | null>(null);
  const playerRef = useRef<StudioPlayer | null>(null);
  const jobRef = useRef(0);
  const actions = useRef({
    play: (_which: "all" | TrackId) => {},
    stop: () => {},
    playing: null as null | "all" | TrackId,
    ready: false,
  });
  const loopRef = useRef(false);
  const fileRef = useRef<HTMLInputElement>(null);
  const text = copy[lang];

  useEffect(() => {
    const raw = localStorage.getItem("stem2midi");
    if (raw) {
      try {
        const saved = JSON.parse(raw) as {
          lang?: Lang;
          sound?: SoundId;
          quantize?: boolean;
          loop?: boolean;
          muted?: Record<TrackId, boolean>;
          strictness?: Record<TrackId, number>;
        };
        if (saved.lang === "de" || saved.lang === "en") setLang(saved.lang);
        if (saved.sound && SOUND_IDS.includes(saved.sound)) setSound(saved.sound);
        if (typeof saved.quantize === "boolean") setQuantize(saved.quantize);
        if (typeof saved.loop === "boolean") setLoop(saved.loop);
        if (saved.muted) setMuted((current) => ({ ...current, ...saved.muted }));
        if (saved.strictness) setStrictness((current) => ({ ...current, ...saved.strictness }));
      } catch {
        /* keep defaults */
      }
    }
    setHydrated(true);
  }, []);

  useEffect(() => {
    if (!hydrated) return;
    localStorage.setItem("stem2midi", JSON.stringify({ lang, sound, quantize, loop, muted, strictness }));
    document.documentElement.lang = lang;
  }, [hydrated, lang, sound, quantize, loop, muted, strictness]);

  useEffect(() => () => playerRef.current?.stop(), []);

  const views = useMemo(() => {
    if (!analysis) return null;
    const next = {} as Record<TrackId, Note[]>;
    for (const id of TRACK_IDS) {
      const filtered =
        id === "drums" && analysis.drumActivations
          ? notesFromActivations(analysis.drumActivations, strictness[id] / 100)
          : applyStrictness(analysis.tracks[id], strictness[id] / 100, id === "drums");
      next[id] = quantizeNotes(filtered, analysis.bpm, quantize);
    }
    return next;
  }, [analysis, strictness, quantize]);

  function stop() {
    playerRef.current?.stop();
    setPlaying(null);
    setPlayhead(0);
  }

  function adopt(loaded: Loaded, name: string, wasTrimmed: boolean) {
    jobRef.current += 1;
    stop();
    audioRef.current = loaded;
    setFileName(name);
    setPeaks(waveformPeaks(loaded.mono));
    setDuration(Math.min(loaded.buffer.duration, MAX_SECONDS));
    setTrimmed(wasTrimmed);
    setAnalysis(null);
    setError("");
    setProgress(0);
    setPhase("ready");
  }

  async function loadFile(file: File) {
    const looksAudio = file.type.startsWith("audio/") || /\.(wav|mp3|flac|ogg|m4a|aac|aiff|aif)$/i.test(file.name);
    if (!looksAudio) {
      setError(text.badFile);
      return;
    }
    if (file.size > MAX_FILE_BYTES) {
      setError(text.tooBig);
      return;
    }
    try {
      const ctx = new AudioContext();
      const buffer = await ctx.decodeAudioData(await file.arrayBuffer());
      await ctx.close();
      const seconds = Math.min(buffer.duration, MAX_SECONDS);
      const frames = Math.floor(seconds * buffer.sampleRate);
      const cut = buffer.length > frames ? new AudioBuffer({ length: frames, numberOfChannels: buffer.numberOfChannels, sampleRate: buffer.sampleRate }) : buffer;
      if (cut !== buffer) {
        for (let channel = 0; channel < buffer.numberOfChannels; channel++) {
          cut.copyToChannel(buffer.getChannelData(channel).subarray(0, frames), channel);
        }
      }
      adopt({ buffer: cut, mono: mixdown(cut), sampleRate: cut.sampleRate }, file.name, buffer.duration > MAX_SECONDS + 0.05);
    } catch {
      setError(text.decode);
    }
  }

  function loadDemo() {
    const sampleRate = 22050;
    const mono = renderDemo(sampleRate);
    const buffer = new AudioBuffer({ length: mono.length, numberOfChannels: 1, sampleRate });
    buffer.getChannelData(0).set(mono);
    adopt({ buffer, mono, sampleRate }, text.demoName, false);
  }

  async function runAnalysis(stems = false) {
    const loaded = audioRef.current;
    if (!loaded || phase === "analyzing") return;
    const job = ++jobRef.current;
    const hadNotes = Boolean(analysis);
    stop();
    setError("");
    setJobKind(stems ? "stems" : "fast");
    setPhase("analyzing");
    setProgress(0.04);
    await new Promise((resolve) => setTimeout(resolve, 30));
    try {
      const { transcribe } = await import("@/lib/audio/transcribe");
      const right = loaded.buffer.numberOfChannels > 1 ? loaded.buffer.getChannelData(1) : loaded.buffer.getChannelData(0);
      const result = await transcribe(loaded.mono, loaded.sampleRate, (fraction) => {
        if (job === jobRef.current) setProgress(0.04 + fraction * 0.96);
      }, {
        stems,
        left: loaded.buffer.getChannelData(0),
        right,
      });
      if (job !== jobRef.current) return;
      setAnalysis(result);
      setPhase("done");
      setProgress(1);
    } catch (error) {
      console.error(error);
      if (job !== jobRef.current) return;
      setError(stems ? text.stemFail : text.failed);
      setPhase(hadNotes ? "done" : "ready");
    }
  }

  loopRef.current = loop;

  function play(which: "all" | TrackId) {
    if (!analysis || !views) return;
    const ids = which === "all" ? TRACK_IDS.filter((id) => !muted[id]) : [which];
    if (ids.length === 0) return;
    const tracks = ids.map((id) => ({ id, notes: views[id] }));
    if (!playerRef.current) playerRef.current = new StudioPlayer();
    setPlaying(which);
    playerRef.current.play({
      tracks,
      sound,
      duration,
      mix: mixOriginal ? audioRef.current?.buffer ?? null : null,
      onTime: setPlayhead,
      onEnded: () => {
        if (loopRef.current && duration > 0.2) {
          actions.current.play(which);
          return;
        }
        setPlaying(null);
        setPlayhead(0);
      },
    });
  }

  function exportTracks(ids: TrackId[]) {
    if (!analysis || !views) return;
    const blob = encodeMidi({
      bpm: analysis.bpm,
      sound,
      tracks: ids.map((id) => ({ id, name: text.tracks[id], notes: views[id] })),
    });
    const name = ids.length === 1 ? `meow2midi-${ids[0]}.mid` : "meow2midi.mid";
    downloadBlob(blob, name);
  }

  actions.current = { play, stop, playing, ready: Boolean(analysis) };

  useEffect(() => {
    const onKey = (event: KeyboardEvent) => {
      if (event.code !== "Space" || event.repeat) return;
      const target = event.target as HTMLElement | null;
      if (target && (target.tagName === "INPUT" || target.tagName === "TEXTAREA")) return;
      event.preventDefault();
      if (actions.current.playing) actions.current.stop();
      else if (actions.current.ready) actions.current.play("all");
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  const head = playhead > 0 && duration > 0 ? Math.min(100, (playhead / duration) * 100) : 0;
  const status = error || (phase === "analyzing" ? (jobKind === "stems" ? text.stemming : text.analyzing) : phase === "done" ? text.done : text.ready);

  return (
    <main
      className={clsx("face min-h-screen text-ink", drag && "outline outline-2 outline-amber")}
      onDragOver={(event) => {
        event.preventDefault();
        setDrag(true);
      }}
      onDragLeave={() => setDrag(false)}
      onDrop={(event) => {
        event.preventDefault();
        setDrag(false);
        const file = event.dataTransfer.files?.[0];
        if (file) void loadFile(file);
      }}
    >
      <div className="relative mx-auto flex max-w-6xl flex-col gap-3 px-5 pt-10 pb-8">
        <header className="flex flex-col gap-3">
          <img className="brand" src={brandUrl} alt="MEOW 2 MIDI" />
          <div className="flex items-start gap-3">
          <div className="min-w-0">
            <h1 className="text-lg leading-none font-bold tracking-[0.18em] text-white sm:text-[22px]">MEOW 2 MIDI</h1>
            <p className="mt-1 max-w-xl text-xs leading-relaxed text-white/70">{text.tagline}</p>
          </div>
          <div className="ml-auto flex flex-wrap justify-end gap-2">
            <Rubber className="rubber-fit" pressed={help} onClick={() => setHelp(true)}>
              {text.help}
            </Rubber>
            <Rubber className="rubber-fit" pressed={lang === "de"} onClick={() => setLang("de")}>
              DE
            </Rubber>
            <Rubber className="rubber-fit" pressed={lang === "en"} onClick={() => setLang("en")}>
              EN
            </Rubber>
          </div>
          </div>
        </header>

        <div className="grid grid-cols-2 gap-2 lg:grid-cols-4">
          <Rubber className="w-full" pressed={phase !== "empty"} onClick={() => fileRef.current?.click()}>
            {text.load}
          </Rubber>
          <Rubber className="w-full" onClick={loadDemo}>
            {text.demo}
          </Rubber>
          <Rubber
            className="w-full whitespace-nowrap"
            pressed={phase === "done" && jobKind !== "stems"}
            disabled={phase === "empty" || phase === "analyzing"}
            onClick={() => void runAnalysis(false)}
          >
            {phase === "analyzing" && jobKind !== "stems" ? text.analyzing : text.analyze}
          </Rubber>
          <Rubber
            className="w-full whitespace-nowrap"
            pressed={phase === "done" && jobKind === "stems"}
            disabled={phase === "empty" || phase === "analyzing"}
            onClick={() => void runAnalysis(true)}
          >
            {phase === "analyzing" && jobKind === "stems" ? text.analyzing : text.stem}
          </Rubber>
          <input
            ref={fileRef}
            className="hidden"
            type="file"
            accept="audio/*,.wav,.mp3,.flac,.ogg,.m4a,.aac"
            onChange={(event) => {
              const file = event.target.files?.[0];
              if (file) void loadFile(file);
              event.target.value = "";
            }}
          />
        </div>

        <div className="grid gap-3 md:grid-cols-[320px_1fr]">
          <section className="card flex min-h-32 flex-col p-3.5">
            <p className="truncate text-[15px] font-semibold text-ink">{fileName || text.noFile}</p>
            <p className="mt-1 truncate text-xs text-muted">
              {duration > 0 ? `${clock(duration)}${trimmed ? ` · ${text.trimmed}` : ""}` : text.drop}
            </p>
            <p className={clsx("mt-auto pt-3 text-xs font-medium", error ? "text-display" : "text-amber")}>{status}</p>
            <div className="mt-2 h-1 overflow-hidden rounded-sm bg-line/20">
              <div className="h-full bg-line" style={{ width: phase === "analyzing" ? `${Math.round(progress * 100)}%` : phase === "done" ? "100%" : "0%" }} />
            </div>
            <p className="mt-2 text-[11px] leading-relaxed text-muted">{text.engine}</p>
          </section>

          <section className="card relative overflow-hidden p-3">
            {peaks.length > 0 ? <Waveform peaks={peaks} /> : <div className="flex h-28 items-center justify-center text-sm text-muted">{text.empty}</div>}
            {head > 0 && <div className="pointer-events-none absolute inset-y-3 w-px bg-display" style={{ left: `${head}%` }} />}
            <div className="mt-2 flex items-end justify-between">
              <span className="font-mono text-2xl tracking-widest text-display">{analysis ? analysis.bpm : "---"}</span>
              <span className="font-mono text-[10px] tracking-widest text-muted">{text.bpm}</span>
            </div>
          </section>
        </div>

        <section className="deck p-3">
          <p className="font-mono text-[10px] tracking-[0.22em] text-muted uppercase">{text.synth}</p>
          <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-4">
            {SOUND_IDS.map((id) => (
              <Rubber key={id} className="w-full" pressed={sound === id} onClick={() => setSound(id)}>
                {text.sounds[id]}
              </Rubber>
            ))}
          </div>
          <div className="deck-rule my-3" />
          <p className="font-mono text-[10px] tracking-[0.22em] text-muted uppercase">{text.transport}</p>
          <div className="mt-2 grid grid-cols-2 gap-2 sm:grid-cols-3 lg:grid-cols-5">
            <Rubber className="w-full" pressed={quantize} disabled={!analysis} onClick={() => setQuantize((value) => !value)}>
              {text.quantize}
            </Rubber>
            <Rubber className="w-full" pressed={mixOriginal} disabled={!analysis} onClick={() => setMixOriginal((value) => !value)}>
              {text.original}
            </Rubber>
            <Rubber className="w-full" pressed={loop} disabled={!analysis} onClick={() => setLoop((value) => !value)}>
              {text.loop}
            </Rubber>
            <Rubber
              className="w-full"
              disabled={!analysis || TRACK_IDS.every((id) => muted[id])}
              pressed={Boolean(playing)}
              onClick={() => (playing ? stop() : play("all"))}
            >
              {playing ? text.stop : text.playAll}
            </Rubber>
            <Rubber className="col-span-2 w-full sm:col-span-1" disabled={!analysis} onClick={() => exportTracks([...TRACK_IDS])}>
              {text.exportAll}
            </Rubber>
          </div>
        </section>

        <div className="grid gap-3 md:grid-cols-2">
          {TRACK_IDS.map((id) => {
            const notes = views?.[id] ?? [];
            return (
              <section key={id} className="card flex flex-col gap-3 p-3">
                <div className="flex items-center justify-between gap-2">
                  <h2 className="text-sm font-semibold tracking-widest text-white uppercase">{text.tracks[id]}</h2>
                  <span className="font-mono text-xs text-display">
                    {notes.length} {text.notes}
                  </span>
                </div>
                <div className="relative overflow-hidden">
                  <PianoRoll notes={notes} drums={id === "drums"} duration={duration} />
                  {notes.length === 0 && (
                    <p className="pointer-events-none absolute inset-0 flex items-center justify-center px-4 text-center text-xs text-muted">
                      {analysis ? text.noNotes : text.empty}
                    </p>
                  )}
                  {head > 0 && notes.length > 0 && (
                    <div className="pointer-events-none absolute inset-y-0 w-px bg-display" style={{ left: `${head}%` }} />
                  )}
                </div>
                <p className="h-4 truncate font-mono text-xs tracking-wide text-display">
                  {notes
                    .slice(0, 18)
                    .map((note) => (id === "drums" ? drumName(note.midi, text) : noteName(note.midi)))
                    .join("  ")}
                </p>
                <label className="flex flex-col gap-1">
                  <span className="flex items-center justify-between text-xs tracking-wider text-muted">
                    <span>{text.strictness}</span>
                    <span className="font-mono text-display">{strictness[id]}</span>
                  </span>
                  <span className="flex h-8 items-center">
                    <input
                      type="range"
                      min={0}
                      max={100}
                      value={strictness[id]}
                      aria-label={text.strictness}
                      disabled={!analysis}
                      onChange={(event) =>
                        setStrictness((current) => ({ ...current, [id]: Number(event.target.value) }))
                      }
                    />
                  </span>
                  <span className="text-xs text-muted">{text.higher}</span>
                </label>
                <div className="grid grid-cols-3 gap-2">
                  <Rubber
                    className="w-full"
                    disabled={!analysis}
                    pressed={playing === id}
                    onClick={() => (playing === id ? stop() : play(id))}
                  >
                    {playing === id ? text.stop : text.play}
                  </Rubber>
                  <Rubber
                    className="w-full"
                    disabled={!analysis}
                    pressed={muted[id]}
                    onClick={() => setMuted((current) => ({ ...current, [id]: !current[id] }))}
                  >
                    {text.mute}
                  </Rubber>
                  <Rubber className="w-full" disabled={!analysis} onClick={() => exportTracks([id])}>
                    {text.export}
                  </Rubber>
                </div>
              </section>
            );
          })}
        </div>

        <p className="text-right font-mono text-[10px] text-display">v{APP_VERSION}</p>
      </div>
      {help && (
        <div className="fixed inset-0 z-40 overflow-y-auto bg-black/75 px-4 py-8" onClick={() => setHelp(false)}>
          <article className="card mx-auto w-full max-w-2xl p-5" onClick={(event) => event.stopPropagation()}>
            <div className="flex items-start justify-between gap-3">
              <h2 className="text-lg font-bold tracking-[0.14em] text-white">{text.helpTitle}</h2>
              <Rubber className="rubber-fit" onClick={() => setHelp(false)}>
                {text.close}
              </Rubber>
            </div>
            <h3 className="mt-4 font-mono text-[10px] tracking-[0.22em] text-amber uppercase">{text.aboutTitle}</h3>
            {text.about.map((paragraph) => (
              <p key={paragraph} className="mt-2 text-sm leading-relaxed text-white/80">
                {paragraph}
              </p>
            ))}
            <h3 className="mt-5 font-mono text-[10px] tracking-[0.22em] text-amber uppercase">{text.howTitle}</h3>
            <ol className="mt-2 list-decimal space-y-2 pl-5 text-sm leading-relaxed text-white/80">
              {text.how.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
            <h3 className="mt-5 font-mono text-[10px] tracking-[0.22em] text-amber uppercase">{text.historyTitle}</h3>
            <ul className="mt-2 space-y-2">
              {text.history.map((item) => (
                <li key={item.version} className="text-sm leading-relaxed text-white/80">
                  <span className="font-mono text-display">v{item.version}</span> {item.text}
                </li>
              ))}
            </ul>
          </article>
        </div>
      )}
    </main>
  );
}

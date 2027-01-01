import { resample } from "@/lib/audio/analyze";

const RATE = 44100;

export type Stems = {
  drums: Float32Array;
  bass: Float32Array;
  other: Float32Array;
  vocals: Float32Array;
};

type HostStems = {
  drums: ArrayBuffer;
  bass: ArrayBuffer;
  other: ArrayBuffer;
  vocals: ArrayBuffer;
};

declare global {
  interface Window {
    meow?: {
      separate: (sampleRate: number, left: ArrayBuffer, right: ArrayBuffer) => Promise<HostStems>;
    };
  }
}

type Processor = {
  onProgress: (info: { progress: number }) => void;
  loadModel: (path?: string) => Promise<unknown>;
  separate: (
    left: Float32Array,
    right: Float32Array,
  ) => Promise<{
    drums: { left: Float32Array; right: Float32Array };
    bass: { left: Float32Array; right: Float32Array };
    other: { left: Float32Array; right: Float32Array };
    vocals: { left: Float32Array; right: Float32Array };
  }>;
};

let loading: Promise<Processor> | null = null;

function asset(path: string) {
  return new URL(path, document.baseURI).href;
}

function mix(stem: { left: Float32Array; right: Float32Array }) {
  const out = new Float32Array(stem.left.length);
  for (let i = 0; i < out.length; i++) out[i] = 0.5 * (stem.left[i] + stem.right[i]);
  return out;
}

function pack(audio: Float32Array): ArrayBuffer {
  const copy = new ArrayBuffer(audio.byteLength);
  new Uint8Array(copy).set(new Uint8Array(audio.buffer, audio.byteOffset, audio.byteLength));
  return copy;
}

function unpack(buffer: ArrayBuffer) {
  return new Float32Array(buffer);
}

async function separateDesktop(left: Float32Array, right: Float32Array, sampleRate: number) {
  const bridge = window.meow;
  if (!bridge?.separate) return null;
  const raw = await bridge.separate(sampleRate, pack(left), pack(right));
  return {
    drums: unpack(raw.drums),
    bass: unpack(raw.bass),
    other: unpack(raw.other),
    vocals: unpack(raw.vocals),
  };
}

async function separateHttp(left: Float32Array, right: Float32Array, sampleRate: number) {
  const body = new ArrayBuffer(12 + (left.length + right.length) * 4);
  const view = new DataView(body);
  view.setUint32(0, sampleRate, true);
  view.setUint32(4, left.length, true);
  view.setUint32(8, right.length, true);
  new Float32Array(body, 12, left.length).set(left);
  new Float32Array(body, 12 + left.length * 4, right.length).set(right);
  const response = await fetch(new URL("api/stems", document.baseURI), {
    method: "POST",
    body,
  });
  if (response.status === 404) return null;
  if (!response.ok) throw new Error("Stem-Analyse fehlgeschlagen.");
  const buffer = await response.arrayBuffer();
  const header = new DataView(buffer);
  const count = header.getUint32(0, true);
  const need = 4 + count * 16;
  if (buffer.byteLength < need || count < 1) throw new Error("Stem-Analyse fehlgeschlagen.");
  return {
    drums: new Float32Array(buffer.slice(4, 4 + count * 4)),
    bass: new Float32Array(buffer.slice(4 + count * 4, 4 + count * 8)),
    other: new Float32Array(buffer.slice(4 + count * 8, 4 + count * 12)),
    vocals: new Float32Array(buffer.slice(4 + count * 12, 4 + count * 16)),
  };
}

async function processor() {
  if (!loading) {
    loading = (async () => {
      const ort = await import("onnxruntime-web/wasm");
      ort.env.wasm.numThreads = 1;
      ort.env.wasm.wasmPaths = asset("ort/");
      const { DemucsProcessor } = await import("demucs-web");
      const engine = new DemucsProcessor({
        ort,
        modelPath: asset("models/htdemucs.onnx"),
        sessionOptions: {
          executionProviders: ["wasm"],
          graphOptimizationLevel: "disabled",
        },
      });
      await engine.loadModel(asset("models/htdemucs.onnx"));
      return engine;
    })().catch((error) => {
      loading = null;
      throw error;
    });
  }
  return loading;
}

export async function separateStems(
  left: Float32Array,
  right: Float32Array,
  sampleRate: number,
  onProgress?: (ratio: number) => void,
): Promise<Stems> {
  onProgress?.(0.04);
  let eased = 0.04;
  const timer = setInterval(() => {
    eased = Math.min(0.58, eased + 0.02);
    onProgress?.(eased);
  }, 500);
  try {
    const desktop = await separateDesktop(left, right, sampleRate);
    if (desktop) return desktop;
    const remote = await separateHttp(left, right, sampleRate);
    if (remote) return remote;
  } finally {
    clearInterval(timer);
  }
  onProgress?.(0.08);
  const engine = await processor();
  onProgress?.(0.16);
  const left44 = sampleRate === RATE ? left : resample(left, sampleRate, RATE);
  const right44 = sampleRate === RATE ? right : resample(right, sampleRate, RATE);
  engine.onProgress = ({ progress }) => onProgress?.(0.16 + Math.min(1, progress) * 0.84);
  const stems = await engine.separate(left44, right44);
  onProgress?.(1);
  return {
    drums: mix(stems.drums),
    bass: mix(stems.bass),
    other: mix(stems.other),
    vocals: mix(stems.vocals),
  };
}

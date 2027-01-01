const fs = require("fs");
const path = require("path");
const { pathToFileURL } = require("url");

const RATE = 44100;

let enginePromise = null;

function unpackedRoot() {
  if (__dirname.includes(`${path.sep}app.asar`)) {
    return __dirname.replace(`${path.sep}app.asar`, `${path.sep}app.asar.unpacked`);
  }
  return __dirname;
}

function modelFile() {
  const root = unpackedRoot();
  const candidates = [
    path.join(root, "www", "models", "htdemucs.onnx"),
    path.join(__dirname, "www", "models", "htdemucs.onnx"),
    path.join(__dirname, "..", "public", "models", "htdemucs.onnx"),
  ];
  for (const file of candidates) {
    if (fs.existsSync(file)) return file;
  }
  throw new Error("Stem-Modell fehlt");
}

function resample(input, from, to) {
  if (from === to) return input;
  const length = Math.max(1, Math.round((input.length * to) / from));
  const out = new Float32Array(length);
  const scale = (input.length - 1) / Math.max(1, length - 1);
  for (let i = 0; i < length; i++) {
    const pos = i * scale;
    const index = Math.floor(pos);
    const frac = pos - index;
    const a = input[index] || 0;
    const b = input[Math.min(index + 1, input.length - 1)] || 0;
    out[i] = a + (b - a) * frac;
  }
  return out;
}

function mix(stem) {
  const out = new Float32Array(stem.left.length);
  for (let i = 0; i < out.length; i++) out[i] = 0.5 * (stem.left[i] + stem.right[i]);
  return out;
}

async function engine() {
  if (!enginePromise) {
    enginePromise = (async () => {
      const ort = require("onnxruntime-node");
      const vendor = path.join(unpackedRoot(), "vendor", "demucs", "index.js");
      const { DemucsProcessor } = await import(pathToFileURL(vendor).href);
      const processor = new DemucsProcessor({
        ort,
        sessionOptions: {
          executionProviders: ["cpu"],
          graphOptimizationLevel: "disabled",
          enableCpuMemArena: false,
          enableMemPattern: false,
          intraOpNumThreads: 2,
          interOpNumThreads: 1,
        },
      });
      const file = modelFile();
      const bytes = fs.readFileSync(file);
      const model = bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
      await processor.loadModel(model);
      return processor;
    })().catch((error) => {
      enginePromise = null;
      throw error;
    });
  }
  return enginePromise;
}

async function separate(left, right, sampleRate, onProgress) {
  const left44 = sampleRate === RATE ? left : resample(left, sampleRate, RATE);
  const right44 = sampleRate === RATE ? right : resample(right, sampleRate, RATE);
  const processor = await engine();
  processor.onProgress = ({ progress }) => onProgress?.(Math.max(0, Math.min(1, progress)));
  const stems = await processor.separate(left44, right44);
  return {
    drums: mix(stems.drums),
    bass: mix(stems.bass),
    other: mix(stems.other),
    vocals: mix(stems.vocals),
  };
}

module.exports = { separate };

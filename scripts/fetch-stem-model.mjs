import { createWriteStream } from "node:fs";
import { mkdir, stat } from "node:fs/promises";
import { dirname, join } from "node:path";
import { pipeline } from "node:stream/promises";
import { fileURLToPath } from "node:url";

const root = join(dirname(fileURLToPath(import.meta.url)), "..");
const target = join(root, "public", "models", "htdemucs.onnx");
const url = "https://huggingface.co/timcsy/demucs-web-onnx/resolve/main/htdemucs_embedded.onnx";

try {
  const info = await stat(target);
  if (info.size > 100_000_000) {
    console.log("stem model already present");
    process.exit(0);
  }
} catch {
  /* download */
}

await mkdir(dirname(target), { recursive: true });
const response = await fetch(url);
if (!response.ok || !response.body) throw new Error(`model download failed: ${response.status}`);
await pipeline(response.body, createWriteStream(target));
console.log("stem model saved");

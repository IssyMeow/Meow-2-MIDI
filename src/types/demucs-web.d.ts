declare module "demucs-web" {
  export class DemucsProcessor {
    constructor(options?: {
      ort?: unknown;
      modelPath?: string;
      sessionOptions?: Record<string, unknown>;
      onProgress?: (info: { progress: number }) => void;
      onDownloadProgress?: (loaded: number, total: number) => void;
    });
    onProgress: (info: { progress: number }) => void;
    loadModel(path?: string | ArrayBuffer): Promise<unknown>;
    separate(
      left: Float32Array,
      right: Float32Array,
    ): Promise<{
      drums: { left: Float32Array; right: Float32Array };
      bass: { left: Float32Array; right: Float32Array };
      other: { left: Float32Array; right: Float32Array };
      vocals: { left: Float32Array; right: Float32Array };
    }>;
  }
}

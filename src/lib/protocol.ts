// Messages between the page and the inference worker.
import type { Dtype, Manifest } from './manifest';

export interface Score {
  label: string;
  score: number;
}

export interface Classified {
  scores: Score[];
  /** Number of windows the text was split into. */
  windows: number;
}

export interface Check {
  /** Largest difference from an example's reference scores. */
  maxDiff: number;
  /** 1-based index of the example with that difference. */
  example: number;
}

export type ToWorker =
  | { type: 'load'; manifest: Manifest; device: 'auto' | 'webgpu' | 'wasm'; dtype: Dtype; scoring: number }
  | { type: 'classify'; id: number; text: string };

export type FromWorker =
  | { type: 'progress'; stage: 'runtime' | 'model'; loaded: number; total: number }
  | { type: 'ready'; device: 'webgpu' | 'wasm'; labels: string[]; check?: Check; dtype: string; runtime: { transformers: string; ort: string } }
  | ({ type: 'result'; id: number } & Classified)
  | { type: 'error'; id?: number; message: string };

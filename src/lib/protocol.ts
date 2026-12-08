// Messages between the page and the inference worker.
import type { Config } from './config';

export interface Score {
  label: string;
  score: number;
}

export type ToWorker =
  | { type: 'load'; config: Config }
  | { type: 'classify'; id: number; text: string };

export type FromWorker =
  | { type: 'progress'; stage: 'runtime' | 'model'; loaded: number; total: number }
  | { type: 'ready'; device: 'webgpu' | 'wasm' }
  | { type: 'result'; id: number; scores: Score[] }
  | { type: 'error'; id?: number; message: string };

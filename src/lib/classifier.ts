// Page-side handle on the inference worker.
import type { Config } from './config';
import type { FromWorker, Score, ToWorker } from './protocol';

export interface Handlers {
  onProgress(stage: 'runtime' | 'model', loaded: number, total: number): void;
  onReady(device: 'webgpu' | 'wasm'): void;
  onError(message: string): void;
}

export class Classifier {
  private worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  private pending = new Map<number, { resolve(s: Score[]): void; reject(e: Error): void }>();
  private nextId = 1;

  constructor(config: Config, h: Handlers) {
    this.worker.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      if (m.type === 'progress') h.onProgress(m.stage, m.loaded, m.total);
      else if (m.type === 'ready') h.onReady(m.device);
      else if (m.type === 'result') this.settle(m.id)?.resolve(m.scores);
      else if (m.type === 'error') {
        if (m.id !== undefined) this.settle(m.id)?.reject(new Error(m.message));
        else h.onError(m.message);
      }
    };
    this.worker.onerror = (e) => h.onError(e.message || 'The model worker failed to start.');
    this.send({ type: 'load', config });
  }

  classify(text: string): Promise<Score[]> {
    const id = this.nextId++;
    return new Promise((resolve, reject) => {
      this.pending.set(id, { resolve, reject });
      this.send({ type: 'classify', id, text });
    });
  }

  private settle(id: number) {
    const p = this.pending.get(id);
    this.pending.delete(id);
    return p;
  }

  private send(m: ToWorker) {
    this.worker.postMessage(m);
  }
}

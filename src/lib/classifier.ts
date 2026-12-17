// Page-side handle on the inference worker.
import type { Dtype, Manifest } from './manifest';
import type { Classified, FromWorker, ToWorker } from './protocol';
import { SCORING } from './scoring';

export type Ready = Omit<Extract<FromWorker, { type: 'ready' }>, 'type'>;

export interface Handlers {
  onProgress(stage: 'runtime' | 'model', loaded: number, total: number): void;
  onReady(info: Ready): void;
  onError(message: string): void;
}

export class Classifier {
  private worker = new Worker(new URL('./worker.ts', import.meta.url), { type: 'module' });
  private pending = new Map<number, { resolve(c: Classified): void; reject(e: Error): void }>();
  private nextId = 1;

  constructor(manifest: Manifest, device: 'auto' | 'webgpu' | 'wasm', dtype: Dtype, h: Handlers, scoring = SCORING) {
    this.worker.onmessage = (e: MessageEvent<FromWorker>) => {
      const m = e.data;
      if (m.type === 'progress') h.onProgress(m.stage, m.loaded, m.total);
      else if (m.type === 'ready') {
        const { type: _, ...info } = m;
        h.onReady(info);
      }
      else if (m.type === 'result') this.settle(m.id)?.resolve({ scores: m.scores, windows: m.windows });
      else if (m.type === 'error') {
        if (m.id !== undefined) this.settle(m.id)?.reject(new Error(m.message));
        else h.onError(m.message);
      }
    };
    this.worker.onerror = (e) => h.onError(e.message || 'The model worker failed to start.');
    this.send({ type: 'load', manifest, device, dtype, scoring });
  }

  terminate(): void {
    this.worker.terminate();
  }

  classify(text: string): Promise<Classified> {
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

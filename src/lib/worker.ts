/// <reference lib="webworker" />
// Runs the model off the main thread. Weights are fetched once and kept in the
// browser's Cache API by transformers.js; nothing typed here is sent anywhere.
import { env, pipeline, type TextClassificationPipeline } from '@huggingface/transformers';
import { isHubId, type Config } from './config';
import type { FromWorker, Score, ToWorker } from './protocol';

declare const self: DedicatedWorkerGlobalScope;
const post = (m: FromWorker) => self.postMessage(m);

const HUB_HOST = env.remoteHost;
const HUB_TEMPLATE = env.remotePathTemplate;
const baseFetch = env.fetch;

// transformers.js resolves files as <remoteHost>/<template with {model}>/<file>
// and only accepts `owner/name` model IDs. To load from an arbitrary folder URL,
// we point it at a placeholder host whose path encodes the real URL, and
// translate back in `env.fetch`. Cache keys stay unique per folder.
const PLACEHOLDER = 'https://url.loupette.invalid/';
const DUMMY_ID = 'url/model';

env.allowLocalModels = false;
env.fetch = (input: string | URL, init?: RequestInit) => {
  const url = String(input);
  if (url.startsWith(PLACEHOLDER)) {
    const [encoded, ...rest] = url.slice(PLACEHOLDER.length).split('/');
    const base = decodeURIComponent(encoded).replace(/\/+$/, '');
    // rest = ['url', 'model', ...file path]
    return baseFetch(`${base}/${rest.slice(2).join('/')}`, init);
  }
  return baseFetch(input, init);
};

// Serve ONNX Runtime from this site instead of a CDN, so the app keeps working
// offline and loads nothing from third parties but the model itself. The .wasm
// arrives in parts (see scripts/copy-ort.mjs); join them and hand ORT the bytes.
env.useWasmCache = false;

interface OrtManifest {
  variants: Record<string, { mjs: string; parts: string[]; bytes: number }>;
}

async function loadRuntime(webgpu: boolean): Promise<void> {
  const ort = env.backends.onnx;
  if (!ort.wasm || ort.wasm.wasmBinary) return;
  const manifest: OrtManifest = await (await fetch('/ort/manifest.json')).json();
  const v = manifest.variants[webgpu ? 'ort-wasm-simd-threaded.asyncify' : 'ort-wasm-simd-threaded'];
  const binary = new Uint8Array(v.bytes);
  let offset = 0;
  for (const part of v.parts) {
    const res = await fetch(part);
    if (!res.ok || !res.body) throw new Error('Could not load the inference runtime.');
    const reader = res.body.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      binary.set(value, offset);
      offset += value.length;
      post({ type: 'progress', stage: 'runtime', loaded: offset, total: v.bytes });
    }
  }
  ort.wasm.wasmBinary = binary.buffer;
  ort.wasm.wasmPaths = { mjs: new URL(v.mjs, self.location.origin).href };
}

async function hasWebGPU(): Promise<boolean> {
  try {
    const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
    return !!gpu && !!(await gpu.requestAdapter());
  } catch {
    return false;
  }
}

let classifier: TextClassificationPipeline | null = null;

async function load(config: Config): Promise<void> {
  const webgpu = config.device === 'wasm' ? false : await hasWebGPU();
  if (config.device === 'webgpu' && !webgpu) throw new Error('WebGPU is not available in this browser.');
  await loadRuntime(webgpu);

  let id = config.model;
  if (isHubId(config.model)) {
    env.remoteHost = HUB_HOST;
    env.remotePathTemplate = HUB_TEMPLATE;
  } else {
    env.remoteHost = PLACEHOLDER + encodeURIComponent(config.model.replace(/\/+$/, ''));
    env.remotePathTemplate = '{model}/';
    id = DUMMY_ID;
  }

  const device = webgpu ? 'webgpu' : 'wasm';
  classifier = (await pipeline('text-classification', id, {
    device,
    dtype: config.dtype === 'auto' ? undefined : config.dtype,
    progress_callback: (p: { status: string; loaded?: number; total?: number }) => {
      if (p.status === 'progress_total') post({ type: 'progress', stage: 'model', loaded: p.loaded ?? 0, total: p.total ?? 0 });
    },
  })) as TextClassificationPipeline;

  // Warm up so the first real request is not slowed by shader compilation.
  await classifier('warm up', { top_k: null });
  post({ type: 'ready', device });
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  if (msg.type === 'load') {
    try {
      await load(msg.config);
    } catch (err) {
      post({ type: 'error', message: describe(err) });
    }
  } else if (msg.type === 'classify') {
    if (!classifier) return post({ type: 'error', id: msg.id, message: 'Model is not loaded.' });
    try {
      const out = (await classifier(msg.text, { top_k: null })) as Score[];
      post({ type: 'result', id: msg.id, scores: out.map(({ label, score }) => ({ label, score })) });
    } catch (err) {
      post({ type: 'error', id: msg.id, message: describe(err) });
    }
  }
};

function describe(err: unknown): string {
  const m = err instanceof Error ? err.message : String(err);
  if (/Failed to fetch|NetworkError|Load failed/i.test(m)) {
    return 'Could not download the model. Check the URL, and that its host allows cross-origin requests (CORS).';
  }
  return m.replace(PLACEHOLDER, '');
}

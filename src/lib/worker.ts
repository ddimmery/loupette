/// <reference lib="webworker" />
// Runs the model off the main thread. Weights are fetched once and kept in the
// browser's Cache API; nothing typed here is sent anywhere.
//
// Two kinds of model, both described by a manifest:
//   - a sequence-classification ONNX model with its own head (config.json
//     id2label), run as is;
//   - an encoder ONNX model plus a small head in a .safetensors file, which
//     this worker pools and applies on the CPU.
import {
  AutoModel,
  AutoModelForSequenceClassification,
  AutoTokenizer,
  env,
  type PreTrainedModel,
  type PreTrainedTokenizer,
  type Tensor as HFTensor,
} from '@huggingface/transformers';
import { activate, applyLayers, loadLayers, pickLayers, pool, type LoadedLayer } from './head';
import { isHubId, type Dtype, type Manifest, type Output } from './manifest';
import type { Check, Classified, FromWorker, ToWorker } from './protocol';
import { SafetensorsFile, type Tensor } from './safetensors';
import { SCORING_CUTS_CLOSING_TOKENS } from './scoring';
import { aggregate, focusLabel, preprocess, windows } from './text';
import { closingTokens, keepClosingTokens } from './tokens';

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
  version: string;
  variants: Record<string, { mjs: string; parts: string[]; bytes: number }>;
}

let ortVersion = 'unknown';

async function loadRuntime(webgpu: boolean): Promise<void> {
  const ort = env.backends.onnx;
  if (!ort.wasm || ort.wasm.wasmBinary) return;
  const manifest: OrtManifest = await (await fetch('/ort/manifest.json')).json();
  ortVersion = manifest.version;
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

/** Point transformers.js at a Hub ID or a folder URL; returns the ID to load. */
function locate(model: string): { id: string; revision?: string } {
  // A folder on the Hub reached by URL (e.g. "./" in a Hub-hosted loupette.json)
  // loads as the Hub ID it is, so it shares the Hub's cache.
  const hub = model.match(/^https:\/\/huggingface\.co\/([\w.-]+\/[\w.-]+)\/resolve\/([^/]+)\/?$/);
  if (isHubId(model) || hub) {
    env.remoteHost = HUB_HOST;
    env.remotePathTemplate = HUB_TEMPLATE;
    return hub ? { id: hub[1], revision: decodeURIComponent(hub[2]) } : { id: model };
  }
  env.remoteHost = PLACEHOLDER + encodeURIComponent(model.replace(/\/+$/, ''));
  env.remotePathTemplate = '{model}/';
  return { id: DUMMY_ID };
}

// Head tensors are small; keep the last good copy so the app works offline.
const HEAD_CACHE = 'loupette-heads';
async function cachedTensor(url: string, name: string, read: () => Promise<Tensor>): Promise<Tensor> {
  const key = `https://head.loupette.invalid/?u=${encodeURIComponent(url)}&t=${encodeURIComponent(name)}`;
  try {
    const t = await read();
    caches
      .open(HEAD_CACHE)
      .then((c) => c.put(key, new Response(t.data.slice().buffer, { headers: { 'x-shape': t.shape.join(',') } })))
      .catch(() => {});
    return t;
  } catch (err) {
    const hit = await caches.open(HEAD_CACHE).then((c) => c.match(key)).catch(() => undefined);
    if (!hit) throw err;
    return { shape: hit.headers.get('x-shape')!.split(',').map(Number), data: new Float32Array(await hit.arrayBuffer()) };
  }
}

async function openHead(url: string): Promise<SafetensorsFile | null> {
  try {
    return await SafetensorsFile.open(url);
  } catch (err) {
    if (await caches.has(HEAD_CACHE)) return null; // offline: tensors may be cached
    throw err;
  }
}

interface Loaded {
  manifest: Manifest;
  tokenizer: PreTrainedTokenizer;
  model: PreTrainedModel;
  labels: string[];
  output: Output;
  head?: { pooling: 'mean' | 'cls'; layers: LoadedLayer[]; hidden: number };
  maxLength?: number;
  /** Special tokens to keep at the end of a truncated text. */
  closing: number[];
}

let loaded: Loaded | null = null;

async function load(manifest: Manifest, deviceChoice: 'auto' | 'webgpu' | 'wasm', dtypeChoice: Dtype, scoring: number): Promise<void> {
  const webgpu = deviceChoice === 'wasm' ? false : await hasWebGPU();
  if (deviceChoice === 'webgpu' && !webgpu) throw new Error('WebGPU is not available in this browser.');
  await loadRuntime(webgpu);

  const { id, revision } = locate(manifest.model);
  const device = webgpu ? 'webgpu' : 'wasm';
  const dtype = dtypeChoice !== 'auto' ? dtypeChoice : manifest.dtype && manifest.dtype !== 'auto' ? manifest.dtype : undefined;

  // Sum per-file progress across the tokenizer and model downloads.
  const files = new Map<string, { loaded: number; total: number }>();
  const progress_callback = (p: { status: string; file?: string; loaded?: number; total?: number }) => {
    if (p.status !== 'progress' || !p.file) return;
    files.set(p.file, { loaded: p.loaded ?? 0, total: p.total ?? 0 });
    let l = 0;
    let t = 0;
    for (const f of files.values()) (l += f.loaded), (t += f.total);
    post({ type: 'progress', stage: 'model', loaded: l, total: t });
  };

  const tokenizer = await AutoTokenizer.from_pretrained(id, { revision, progress_callback });
  const Model = manifest.head ? AutoModel : AutoModelForSequenceClassification;
  let model: PreTrainedModel;
  // What a report records: the precision chosen, or the runtime's default for the device.
  let used = dtype ?? 'default';
  try {
    model = await Model.from_pretrained(id, { device, dtype, revision, progress_callback });
  } catch (err) {
    // With no precision chosen, transformers.js picks one per device (8-bit on
    // WebAssembly). Many folders only have onnx/model.onnx: fall back to it.
    if (dtype || !/Could not locate file/i.test(String(err))) throw err;
    model = await Model.from_pretrained(id, { device, dtype: 'fp32', revision, progress_callback });
    used = 'fp32';
  }
  const cfg = model.config as unknown as { hidden_size?: number; id2label?: Record<string, string>; problem_type?: string };

  let labels: string[];
  let output: Output;
  let head: Loaded['head'];
  if (manifest.head) {
    const hidden = cfg.hidden_size;
    if (!hidden) throw new Error("The model's config.json has no hidden_size, so the head's input size is unknown.");
    const url = manifest.head.weights;
    const file = await openHead(url);
    const layerSpec = file ? pickLayers(file, manifest.head, hidden) : manifest.head.layers;
    if (!layerSpec) throw new Error('Could not read the head weights. Check your connection.');
    const read = (name: string) => cachedTensor(url, name, () => (file ? file.read(name) : Promise.reject(new Error('offline'))));
    const layers = await loadLayers(layerSpec, read, hidden);
    const n = layers.at(-1)!.out;
    output = manifest.head.output ?? (n === 1 ? 'sigmoid' : 'softmax');
    const width = output === 'sigmoid' && n === 1 ? 2 : n;
    labels = manifest.labels ?? (width === 2 && n === 1 ? ['Negative', 'Positive'] : Array.from({ length: n }, (_, i) => `LABEL_${i}`));
    if (labels.length !== width) throw new Error(`The manifest lists ${labels.length} labels, but the head produces ${width} scores.`);
    head = { pooling: manifest.head.pooling ?? 'mean', layers, hidden };
  } else {
    const id2label = cfg.id2label ?? {};
    const n = Object.keys(id2label).length;
    labels = manifest.labels ?? Array.from({ length: n }, (_, i) => id2label[i] ?? `LABEL_${i}`);
    output = cfg.problem_type === 'multi_label_classification' || n === 1 ? 'sigmoid' : 'softmax';
    if (manifest.labels && n && manifest.labels.length !== (n === 1 && output === 'sigmoid' ? 2 : n)) {
      throw new Error(`The manifest lists ${manifest.labels.length} labels, but the model has ${n} outputs.`);
    }
  }

  // Deprecated: version 1 left truncated texts without their closing tokens.
  const closing = scoring === SCORING_CUTS_CLOSING_TOKENS ? [] : closingTokens(tokenizer);
  loaded = { manifest, tokenizer, model, labels, output, head, maxLength: manifest.max_length, closing };

  // Warm up so the first real request is not slowed by shader compilation, and
  // check the examples' reference scores, if the manifest has any.
  await classify('warm up');
  let check: Check | undefined;
  for (const [i, ex] of (manifest.examples ?? []).entries()) {
    if (!ex.expect) continue;
    const { scores } = await classify(ex.text);
    for (const [label, want] of Object.entries(ex.expect)) {
      const got = scores.find((s) => s.label === label)?.score;
      const diff = got === undefined ? Infinity : Math.abs(got - want);
      if (!check || diff > check.maxDiff) check = { maxDiff: diff, example: i + 1 };
    }
  }
  post({ type: 'ready', device, labels, check, dtype: used, runtime: { transformers: env.version, ort: ortVersion } });
}

const BATCH = 8;

async function scoreBatch(texts: string[]): Promise<number[][]> {
  const L = loaded!;
  const enc = L.tokenizer(texts, { padding: true, truncation: true, max_length: L.maxLength });
  keepClosingTokens(enc, L.closing);
  const out = (await L.model(enc)) as Record<string, HFTensor>;
  if (!L.head) {
    const logits = out.logits;
    const [B, n] = logits.dims;
    const data = logits.data as Float32Array;
    return Array.from({ length: B }, (_, b) => activate(data.subarray(b * n, (b + 1) * n), L.output));
  }
  const h = out.last_hidden_state;
  if (!h || h.dims.length !== 3 || h.dims[2] !== L.head.hidden) {
    // E.g. a masked-LM export, whose only output is vocabulary logits.
    throw new Error(
      `The model outputs ${Object.keys(out).join(', ')}, not the hidden states a head is applied to. ` +
        'Export the encoder for feature extraction (see tools/export.py) and use that as the model.',
    );
  }
  const dims = h.dims as [number, number, number];
  const mask = (enc as unknown as { attention_mask: HFTensor }).attention_mask.data as ArrayLike<number | bigint>;
  const data = h.type === 'float32' ? (h.data as Float32Array) : Float32Array.from(h.data as ArrayLike<number>);
  return pool(data, mask, dims, L.head.pooling).map((v) => activate(applyLayers(v, L.head!.layers), L.output));
}

async function classify(text: string): Promise<Classified> {
  const L = loaded!;
  const prepared = preprocess(text, L.manifest.preprocess);
  const parts = windows(prepared, L.manifest.window);
  const rows: number[][] = [];
  for (let i = 0; i < parts.length; i += BATCH) rows.push(...(await scoreBatch(parts.slice(i, i + BATCH))));
  const scores = aggregate(rows, L.manifest.window, focusLabel(L.manifest, L.labels));
  return { scores: L.labels.map((label, i) => ({ label, score: scores[i] })), windows: parts.length };
}

self.onmessage = async (e: MessageEvent<ToWorker>) => {
  const msg = e.data;
  if (msg.type === 'load') {
    try {
      await load(msg.manifest, msg.device, msg.dtype, msg.scoring);
    } catch (err) {
      post({ type: 'error', message: describe(err) });
    }
  } else if (msg.type === 'classify') {
    if (!loaded) return post({ type: 'error', id: msg.id, message: 'Model is not loaded.' });
    try {
      post({ type: 'result', id: msg.id, ...(await classify(msg.text)) });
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
  // Show folder URLs as they were given, not as encoded for transformers.js.
  return m.replace(/(?:https:\/\/url\.loupette\.invalid\/)?(https?%3A%2F%2F[^/\s"]+)\/url\/model\//g, (_, enc: string) => decodeURIComponent(enc) + '/');
}

// A manifest (`loupette.json`) describes how to run a classifier: which ONNX
// model to load, an optional small head applied on top of it, and how to
// prepare text and read the scores. A bare model ID or folder is the same as
// a manifest that names only `model`. See docs/manifest.md.

export const DTYPES = ['auto', 'fp32', 'fp16', 'q8', 'q4'] as const;
export type Dtype = (typeof DTYPES)[number];

export const POOLINGS = ['mean', 'cls'] as const;
export const OUTPUTS = ['sigmoid', 'softmax'] as const;
export const ACTIVATIONS = ['none', 'tanh', 'relu', 'gelu'] as const;
export const AGGREGATES = ['mean', 'max', 'kth'] as const;

export type Pooling = (typeof POOLINGS)[number];
export type Output = (typeof OUTPUTS)[number];
export type Activation = (typeof ACTIVATIONS)[number];
export type Aggregate = (typeof AGGREGATES)[number];

export interface Layer {
  /** Tensor name of a weight in PyTorch `nn.Linear` layout: [out, in]. */
  weight: string;
  bias?: string;
  /** Applied after this layer; the last layer uses `head.output` instead. */
  activation?: Activation;
}

export interface Head {
  /** URL of a .safetensors file. Only the named tensors are downloaded. */
  weights: string;
  /** How token vectors become one vector per text. Default `mean`. */
  pooling?: Pooling;
  /** Linear layers, in order. Omit to find the single [n, hidden] weight automatically. */
  layers?: Layer[];
  /** Default: `sigmoid` for one output, `softmax` otherwise. */
  output?: Output;
}

export interface Preprocess {
  /** Unicode normalization form applied first. */
  normalize?: 'NFC' | 'NFD' | 'NFKC' | 'NFKD';
  /** Regex replacements in order: [pattern, replacement, flags = "g"], JavaScript syntax ($1 for groups). */
  replace?: [string, string, string?][];
}

export interface Window {
  /** Words per window. Texts at most `words + min_tail` long are scored whole. */
  words: number;
  /** Words between window starts. Default: `words`. */
  stride?: number;
  /** A final window shorter than this is dropped. Default 0. */
  min_tail?: number;
  /** How window scores become one score per label. Default `mean`. */
  aggregate?: Aggregate;
  /** For `kth`: use the k-th highest window score. Default 2. */
  k?: number;
}

export interface Decision {
  /** The label being decided on, e.g. "AI". */
  label: string;
  /** Named thresholds on that label's score; the first is the default. */
  thresholds: Record<string, number>;
}

export interface Example {
  text: string;
  /** Reference scores by label, e.g. from the Python implementation, checked after loading. */
  expect?: Record<string, number>;
}

export interface Manifest {
  name?: string;
  description?: string;
  /** Hugging Face model ID or URL of a transformers.js folder. Relative URLs start with ./ or ../. Default "./". */
  model: string;
  /** Hub branch, tag or commit. */
  revision?: string;
  /** Default precision. */
  dtype?: Dtype;
  /** Output labels. With one sigmoid output: [negative, positive]. Default: the model's id2label. */
  labels?: string[];
  head?: Head;
  /** Token limit per window. Default: the tokenizer's. */
  max_length?: number;
  preprocess?: Preprocess;
  window?: Window;
  decision?: Decision;
  examples?: Example[];
}

const HUB_ID = /^[\w.-]+\/[\w.-]+$/;
const RELATIVE = /^\.{1,2}(\/|$)/;

export function isHubId(s: string): boolean {
  return HUB_ID.test(s) && !RELATIVE.test(s);
}

export class ManifestError extends Error {}

const fail = (m: string): never => {
  throw new ManifestError(m);
};
const str = (v: unknown, what: string): string =>
  typeof v === 'string' && v.trim() ? v.trim() : fail(`${what} must be a non-empty string.`);
const optStr = (v: unknown, what: string) => (v == null || v === '' ? undefined : str(v, what));
const num = (v: unknown, what: string, min = -Infinity): number =>
  typeof v === 'number' && Number.isFinite(v) && v >= min ? v : fail(`${what} must be a number${min > -Infinity ? ` ≥ ${min}` : ''}.`);
const optNum = (v: unknown, what: string, min?: number) => (v == null ? undefined : num(v, what, min));
function oneOf<T extends string>(v: unknown, options: readonly T[], what: string): T | undefined {
  if (v == null || v === '') return undefined;
  return (options as readonly unknown[]).includes(v) ? (v as T) : fail(`${what} must be one of ${options.join(', ')}.`);
}
const obj = (v: unknown, what: string): Record<string, unknown> =>
  v && typeof v === 'object' && !Array.isArray(v) ? (v as Record<string, unknown>) : fail(`${what} must be an object.`);
const arr = (v: unknown, what: string): unknown[] => (Array.isArray(v) ? v : fail(`${what} must be a list.`));

/** Resolve a URL field against the manifest's own URL. Hub IDs pass through. */
function resolveUrl(ref: string, base: string | undefined, what: string, allowHub: boolean): string {
  if (allowHub && isHubId(ref)) return ref;
  try {
    const u = base ? new URL(ref, base) : new URL(ref);
    if (u.protocol !== 'https:' && u.protocol !== 'http:') throw 0;
    return u.href;
  } catch {
    return fail(
      base || /^[a-z][\w+.-]*:/i.test(ref)
        ? `${what} must be ${allowHub ? 'a Hugging Face ID or ' : ''}an http(s) URL.`
        : `${what} is a relative path ("${ref}"), which only works in a loupette.json file. Use a full URL.`,
    );
  }
}

/**
 * Validate a manifest and resolve its URLs against `base`, the URL it was read
 * from (none for one embedded in a link). Unknown keys are dropped.
 */
export function parseManifest(input: unknown, base?: string): Manifest {
  const o = obj(input, 'The manifest');
  const m: Manifest = { model: resolveUrl(optStr(o.model, '"model"') ?? './', base, '"model"', true) };

  m.name = optStr(o.name, '"name"');
  m.description = optStr(o.description, '"description"');
  m.revision = optStr(o.revision, '"revision"');
  m.dtype = oneOf(o.dtype, DTYPES, '"dtype"');
  if (o.labels != null) m.labels = arr(o.labels, '"labels"').map((l, i) => str(l, `labels[${i}]`));
  m.max_length = optNum(o.max_length, '"max_length"', 1);

  if (o.head != null) {
    const h = obj(o.head, '"head"');
    m.head = {
      weights: resolveUrl(str(h.weights, 'head.weights'), base, 'head.weights', false),
      pooling: oneOf(h.pooling, POOLINGS, 'head.pooling'),
      output: oneOf(h.output, OUTPUTS, 'head.output'),
    };
    if (h.layers != null) {
      const layers = arr(h.layers, 'head.layers');
      if (!layers.length) fail('head.layers must not be empty.');
      m.head.layers = layers.map((l, i) => {
        const L = obj(l, `head.layers[${i}]`);
        return {
          weight: str(L.weight, `head.layers[${i}].weight`),
          bias: optStr(L.bias, `head.layers[${i}].bias`),
          activation: oneOf(L.activation, ACTIVATIONS, `head.layers[${i}].activation`),
        };
      });
    }
  }

  if (o.preprocess != null) {
    const p = obj(o.preprocess, '"preprocess"');
    m.preprocess = { normalize: oneOf(p.normalize, ['NFC', 'NFD', 'NFKC', 'NFKD'] as const, 'preprocess.normalize') };
    if (p.replace != null) {
      m.preprocess.replace = arr(p.replace, 'preprocess.replace').map((r, i) => {
        const [pattern, replacement = '', flags] = arr(r, `preprocess.replace[${i}]`);
        const rule: [string, string, string?] = [
          typeof pattern === 'string' && pattern ? pattern : fail(`preprocess.replace[${i}] needs a pattern.`),
          typeof replacement === 'string' ? replacement : fail(`preprocess.replace[${i}] replacement must be a string.`),
        ];
        if (flags != null) rule.push(str(flags, `preprocess.replace[${i}] flags`));
        try {
          new RegExp(rule[0], rule[2] ?? 'g');
        } catch (e) {
          fail(`preprocess.replace[${i}]: ${(e as Error).message}`);
        }
        return rule;
      });
    }
  }

  if (o.window != null) {
    const w = obj(o.window, '"window"');
    m.window = {
      words: num(w.words, 'window.words', 1),
      stride: optNum(w.stride, 'window.stride', 1),
      min_tail: optNum(w.min_tail, 'window.min_tail', 0),
      aggregate: oneOf(w.aggregate, AGGREGATES, 'window.aggregate'),
      k: optNum(w.k, 'window.k', 1),
    };
  }

  if (o.decision != null) {
    const d = obj(o.decision, '"decision"');
    const t = obj(d.thresholds, 'decision.thresholds');
    const thresholds: Record<string, number> = {};
    for (const [k, v] of Object.entries(t)) thresholds[k] = num(v, `decision.thresholds["${k}"]`);
    if (!Object.keys(thresholds).length) fail('decision.thresholds must name at least one threshold.');
    m.decision = { label: str(d.label, 'decision.label'), thresholds };
  }

  if (o.examples != null) {
    m.examples = arr(o.examples, '"examples"').map((e, i) => {
      const E = typeof e === 'string' ? { text: e } : obj(e, `examples[${i}]`);
      const ex: Example = { text: str(E.text, `examples[${i}].text`) };
      if (E.expect != null) {
        ex.expect = {};
        for (const [k, v] of Object.entries(obj(E.expect, `examples[${i}].expect`))) ex.expect[k] = num(v, `examples[${i}].expect["${k}"]`);
      }
      return ex;
    });
  }

  return prune(m);
}

/** Drop undefined and empty values so serialized manifests stay small. */
export function prune<T>(v: T): T {
  if (Array.isArray(v)) return v.map(prune) as T;
  if (v && typeof v === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, x] of Object.entries(v)) {
      const y = prune(x);
      if (y === undefined || y === '' || (typeof y === 'object' && y !== null && !Array.isArray(y) && !Object.keys(y).length)) continue;
      out[k] = y;
    }
    return out as T;
  }
  return v;
}

// Manifests embedded in links: base64url of the JSON, so a link is one opaque,
// copy-safe token.
export function encodeManifest(m: Manifest): string {
  const bytes = new TextEncoder().encode(JSON.stringify(prune(m)));
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

export function decodeManifest(token: string): Manifest {
  let json: string;
  try {
    const bin = atob(token.replace(/-/g, '+').replace(/_/g, '/'));
    json = new TextDecoder().decode(Uint8Array.from(bin, (c) => c.charCodeAt(0)));
  } catch {
    throw new ManifestError('The model description in this link is damaged.');
  }
  return parseManifest(JSON.parse(json));
}

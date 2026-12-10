// A manifest (`loupette.json`) describes how to run a classifier: which ONNX
// model to load, an optional small head applied on top of it, and how to
// prepare text and read the scores. A bare model ID or folder is the same as
// a manifest that names only `model`. See docs/loupette-json.md.

export const DTYPES = ['auto', 'fp32', 'fp16', 'q8', 'q4'] as const;
export type Dtype = (typeof DTYPES)[number];

export const POOLINGS = ['mean', 'cls'] as const;
export const OUTPUTS = ['sigmoid', 'softmax'] as const;
export const ACTIVATIONS = ['none', 'tanh', 'relu', 'gelu'] as const;
export const AGGREGATES = ['mean', 'max', 'second'] as const;

/**
 * Named text-preparation steps, for the common cases; anything else is a
 * [pattern, replacement] rule. Implemented in text.ts.
 */
export const STEPS = {
  nfc: 'Unicode NFC normalization',
  nfkc: 'Unicode NFKC normalization (also folds full-width and compatibility characters)',
  newlines: 'Windows and old Mac line endings to \\n',
  straight_quotes: 'Curly quotes and ``…\'\' to straight quotes',
  mask_digits: 'Each number, like 1,250.50, to 0',
  blank_lines: 'Three or more line breaks to two',
  collapse_whitespace: 'Runs of whitespace to one space',
  lowercase: 'Lowercase',
  strip_urls: 'Remove http(s) URLs',
} as const;
export type StepName = keyof typeof STEPS;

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

/**
 * A replacement rule: a JavaScript regex, its replacement ($1 for groups), and
 * optional flags. Without flags, every match is replaced and the pattern is
 * Unicode-aware (so \p{L} works) unless it only compiles without that.
 */
export type Rule = [string, string, string?];

/**
 * A Hugging Face tokenizers normalizer, as in the "normalizer" of a
 * tokenizer.json: e.g. { "type": "NFKC" } or { "type": "Replace",
 * "pattern": { "Regex": "\\d+" }, "content": "0" }. Run by the same
 * JavaScript code transformers.js uses for tokenizers.
 */
export interface Normalizer {
  type: string;
  [key: string]: unknown;
}
export const NORMALIZER_TYPES = [
  'NFC', 'NFD', 'NFKC', 'NFKD', 'Lowercase', 'Strip', 'StripAccents', 'Replace', 'Prepend', 'BertNormalizer', 'Precompiled', 'Sequence',
] as const;

export type Step = StepName | Rule | Normalizer;

export interface Window {
  /** Words per window. Texts at most `words + min_tail` long are scored whole. */
  words: number;
  /** Words between window starts. Default: `words`. */
  stride?: number;
  /** A final window shorter than this is dropped. Default 0. */
  min_tail?: number;
  /** `mean` of each label, or the window with the `max` or `second` highest score. Default `mean`. */
  aggregate?: Aggregate;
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
  /** Who made the model, shown under the description. */
  author?: string;
  /** Absolute URL of the model's original page, linked under the description. */
  homepage?: string;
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
  /** Text preparation steps, in order. The result is always trimmed. */
  preprocess?: Step[];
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

/** Reject unknown keys, so a typo like "label" for "labels" is reported instead of ignored. */
function known(o: Record<string, unknown>, keys: readonly string[], what: string): void {
  for (const k of Object.keys(o)) {
    if (keys.includes(k) || k === '$schema' || k === '$comment') continue;
    const near = keys.find((x) => x.startsWith(k.slice(0, 3)) || k.startsWith(x.slice(0, 3)));
    fail(`${what} has an unknown field "${k}".${near ? ` Did you mean "${near}"?` : ''} Fields are ${keys.join(', ')}.`);
  }
}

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
  known(o, ['name', 'description', 'author', 'homepage', 'model', 'revision', 'dtype', 'head', 'labels', 'max_length', 'preprocess', 'window', 'decision', 'examples'], 'The manifest');
  const m: Manifest = { model: resolveUrl(optStr(o.model, '"model"') ?? './', base, '"model"', true) };

  m.name = optStr(o.name, '"name"');
  m.description = optStr(o.description, '"description"');
  m.author = optStr(o.author, '"author"');
  const homepage = optStr(o.homepage, '"homepage"');
  if (homepage != null) m.homepage = resolveUrl(homepage, undefined, '"homepage"', false);
  m.revision = optStr(o.revision, '"revision"');
  m.dtype = oneOf(o.dtype, DTYPES, '"dtype"');
  if (o.labels != null) m.labels = arr(o.labels, '"labels"').map((l, i) => str(l, `labels[${i}]`));
  m.max_length = optNum(o.max_length, '"max_length"', 1);

  if (o.head != null) {
    // "head": "head.safetensors" is short for { "weights": "head.safetensors" }.
    const h = typeof o.head === 'string' ? { weights: o.head } : obj(o.head, '"head"');
    known(h, ['weights', 'pooling', 'layers', 'output'], '"head"');
    m.head = {
      weights: resolveUrl(str(h.weights, 'head.weights'), base, typeof o.head === 'string' ? '"head"' : 'head.weights', false),
      pooling: oneOf(h.pooling, POOLINGS, 'head.pooling'),
      output: oneOf(h.output, OUTPUTS, 'head.output'),
    };
    if (h.layers != null) {
      const layers = arr(h.layers, 'head.layers');
      if (!layers.length) fail('head.layers must not be empty.');
      m.head.layers = layers.map((l, i) => {
        const L = obj(l, `head.layers[${i}]`);
        known(L, ['weight', 'bias', 'activation'], `head.layers[${i}]`);
        return {
          weight: str(L.weight, `head.layers[${i}].weight`),
          bias: optStr(L.bias, `head.layers[${i}].bias`),
          activation: oneOf(L.activation, ACTIVATIONS, `head.layers[${i}].activation`),
        };
      });
    }
  }

  if (o.preprocess != null) {
    // A single normalizer object, as pasted from a tokenizer.json, is a one-step list.
    const steps = o.preprocess && typeof o.preprocess === 'object' && !Array.isArray(o.preprocess) ? [o.preprocess] : o.preprocess;
    m.preprocess = arr(steps, '"preprocess"').map((step, i) => parseStep(step, `preprocess[${i}]`));
  }

  if (o.window != null) {
    const w = obj(o.window, '"window"');
    known(w, ['words', 'stride', 'min_tail', 'aggregate'], '"window"');
    m.window = {
      words: num(w.words, 'window.words', 1),
      stride: optNum(w.stride, 'window.stride', 1),
      min_tail: optNum(w.min_tail, 'window.min_tail', 0),
      aggregate: oneOf(w.aggregate, AGGREGATES, 'window.aggregate'),
    };
  }

  if (o.decision != null) {
    const d = obj(o.decision, '"decision"');
    known(d, ['label', 'threshold', 'thresholds'], '"decision"');
    const thresholds: Record<string, number> = {};
    // "threshold": 0.5 is short for a single, unnamed operating point.
    if (d.threshold != null) thresholds[String(d.threshold)] = num(d.threshold, 'decision.threshold');
    if (d.thresholds != null) {
      for (const [k, v] of Object.entries(obj(d.thresholds, 'decision.thresholds'))) thresholds[k] = num(v, `decision.thresholds["${k}"]`);
    }
    if (!Object.keys(thresholds).length) fail('decision needs a threshold.');
    m.decision = { label: str(d.label, 'decision.label'), thresholds };
  }

  if (o.examples != null) {
    m.examples = arr(o.examples, '"examples"').map((e, i) => {
      const E = typeof e === 'string' ? { text: e } : obj(e, `examples[${i}]`);
      known(E, ['text', 'expect'], `examples[${i}]`);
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

/** Compile a rule's pattern: Unicode-aware unless flags are given or it only compiles without. */
export function compileRule(pattern: string, flags?: string): RegExp {
  if (flags != null) return new RegExp(pattern, flags);
  try {
    return new RegExp(pattern, 'gu');
  } catch {
    return new RegExp(pattern, 'g');
  }
}

export function parseStep(step: unknown, what: string): Step {
  if (step && typeof step === 'object' && !Array.isArray(step)) return parseNormalizer(step as Record<string, unknown>, what);
  if (typeof step === 'string') {
    const name = step.trim().toLowerCase();
    if (name in STEPS) return name as StepName;
    return fail(`${what}: "${step}" is not a step. Steps are ${Object.keys(STEPS).join(', ')}; or give a ["pattern", "replacement"] rule.`);
  }
  const [pattern, replacement = '', flags] = arr(step, what);
  const rule: Rule = [
    typeof pattern === 'string' && pattern ? pattern : fail(`${what} needs a pattern.`),
    typeof replacement === 'string' ? replacement : fail(`${what}: the replacement must be a string.`),
  ];
  if (flags != null) rule.push(str(flags, `${what} flags`));
  try {
    compileRule(rule[0], rule[2]);
  } catch (e) {
    fail(`${what}: ${(e as Error).message}`);
  }
  return rule;
}

function parseNormalizer(n: Record<string, unknown>, what: string): Normalizer {
  const type = n.type;
  if (typeof type !== 'string' || !(NORMALIZER_TYPES as readonly string[]).includes(type)) {
    return fail(`${what}: a normalizer needs a "type", one of ${NORMALIZER_TYPES.join(', ')}.`);
  }
  if (type === 'Sequence') {
    arr(n.normalizers, `${what}.normalizers`).forEach((x, i) => parseNormalizer(obj(x, `${what}.normalizers[${i}]`), `${what}.normalizers[${i}]`));
  } else if (type === 'Replace') {
    const p = obj(n.pattern, `${what}.pattern`);
    if (typeof p.String !== 'string' && typeof p.Regex !== 'string') fail(`${what}.pattern needs "String" or "Regex".`);
    if (typeof n.content !== 'string') fail(`${what}.content must be a string.`);
  } else if (type === 'Prepend' && typeof n.prepend !== 'string') {
    fail(`${what}.prepend must be a string.`);
  } else if (type === 'Precompiled' && n.precompiled_charsmap == null) {
    fail(`${what}.precompiled_charsmap is missing.`);
  }
  return n as Normalizer;
}

/** The shortest equivalent form, for writing loupette.json and links. */
export function compact(m: Manifest): Record<string, unknown> {
  const out: Record<string, unknown> = { ...prune(m) };
  const h = m.head;
  if (h && !h.pooling && !h.output && !h.layers) out.head = h.weights;
  const t = m.decision && Object.entries(m.decision.thresholds);
  if (t?.length === 1 && t[0][0] === String(t[0][1])) out.decision = { label: m.decision!.label, threshold: t[0][1] };
  return out;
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

// URL-safe base64 without padding, for tokens in links.
export function toBase64Url(bytes: Uint8Array): string {
  let bin = '';
  for (const b of bytes) bin += String.fromCharCode(b);
  return btoa(bin).replace(/\+/g, '-').replace(/\//g, '_').replace(/=+$/, '');
}

/** Throws on input that isn't base64. */
export function fromBase64Url(token: string): Uint8Array {
  const bin = atob(token.replace(/-/g, '+').replace(/_/g, '/'));
  return Uint8Array.from(bin, (c) => c.charCodeAt(0));
}

// Manifests embedded in links: base64url of the JSON, so a link is one opaque,
// copy-safe token.
export function encodeManifest(m: Manifest): string {
  return toBase64Url(new TextEncoder().encode(JSON.stringify(compact(m))));
}

export function decodeManifest(token: string): Manifest {
  let json: string;
  try {
    json = new TextDecoder().decode(fromBase64Url(token));
  } catch {
    throw new ManifestError('The model description in this link is damaged.');
  }
  return parseManifest(JSON.parse(json));
}

// Checks a loupette.json in three passes, each a list of findings: what the
// file says (no network), whether the files it names can be reached, and,
// once the model has run, whether its scores match the reference scores.
import { pickLayers } from './head';
import { isHubId, ManifestError, parseManifest, type Dtype, type Manifest } from './manifest';
import { SafetensorsFile } from './safetensors';
import { modelFile, statusOf } from './source';

/** ok: passed. error: the file won't work as meant. warn: it may not. note: worth knowing. */
export type Level = 'ok' | 'error' | 'warn' | 'note';
export interface Finding {
  level: Level;
  text: string;
}

/** Scores may differ from the reference by this much and still pass, as on the run page. */
export const TOLERANCE = 0.01;

const ok = (text: string): Finding => ({ level: 'ok', text });
const error = (text: string): Finding => ({ level: 'error', text });
const warn = (text: string): Finding => ({ level: 'warn', text });
const note = (text: string): Finding => ({ level: 'note', text });

/** Parse JSON, saying where a syntax error is. */
export function parseJson(text: string): { json: unknown } | { error: string } {
  try {
    return { json: JSON.parse(text) };
  } catch (e) {
    const msg = (e as Error).message;
    const pos = Number(msg.match(/position (\d+)/)?.[1]);
    if (!Number.isFinite(pos) || /line \d+/.test(msg)) return { error: `Not valid JSON: ${msg}` };
    const before = text.slice(0, pos).split('\n');
    return { error: `Not valid JSON at line ${before.length}, column ${before.at(-1)!.length + 1}: ${msg.replace(/ in JSON at position \d+.*$/, '')}.` };
  }
}

/** Parse a manifest, as an error finding instead of an exception. */
export function readManifest(json: unknown, base?: string): { manifest: Manifest } | { error: Finding } {
  try {
    return { manifest: parseManifest(json, base) };
  } catch (e) {
    if (e instanceof ManifestError) return { error: error(e.message) };
    throw e;
  }
}

const words = (t: string) => t.split(/\s+/).filter(Boolean).length;

/** What can be told from the file alone. */
export function lint(m: Manifest, from?: string): Finding[] {
  const out: Finding[] = [ok('Every field is known and well-formed.')];
  const labels = m.labels;

  if (labels && new Set(labels).size !== labels.length) out.push(error('"labels" lists the same label twice.'));
  if (m.decision && labels && !labels.includes(m.decision.label)) {
    out.push(error(`decision.label "${m.decision.label}" is not one of the labels (${labels.join(', ')}), so no verdict would be shown.`));
  }
  if (m.decision) {
    const odd = Object.entries(m.decision.thresholds).filter(([, v]) => v < 0 || v > 1);
    if (odd.length) out.push(warn(`Thresholds are compared with scores between 0 and 1; ${odd.map(([k]) => `"${k}"`).join(', ')} can never or always match.`));
  }

  // A gist, or any other file that isn't next to its model, must name the model by full address.
  const gist = /^https:\/\/gist\.githubusercontent\.com\//;
  if (from && gist.test(from)) {
    if (gist.test(m.model)) out.push(error('"model" points into the gist, which can only hold the manifest. Give a Hugging Face ID or the full URL of the model folder.'));
    if (m.head && gist.test(m.head.weights)) out.push(error('"head" points into the gist. Give the full URL of the .safetensors file.'));
  }

  const examples = m.examples ?? [];
  const expected = examples.filter((e) => e.expect);
  if (!examples.length) {
    out.push(warn('No examples. Add 2–5, with "expect" scores from the original implementation, so the setup can be checked.'));
  } else if (!expected.length) {
    out.push(warn('No example has "expect" scores, so nothing confirms that scores here match the original implementation.'));
  }
  if (labels) {
    for (const [i, e] of examples.entries()) {
      const unknown = Object.keys(e.expect ?? {}).filter((k) => !labels.includes(k));
      if (unknown.length) out.push(error(`examples[${i}].expect names ${unknown.map((k) => `"${k}"`).join(', ')}, which ${unknown.length > 1 ? 'are not labels' : 'is not a label'}.`));
    }
  }
  if (m.window && expected.length && !expected.some((e) => words(e.text) > m.window!.words + (m.window!.min_tail ?? 0))) {
    out.push(warn(`No example with "expect" is longer than ${m.window.words + (m.window.min_tail ?? 0)} words, so splitting into windows isn't checked.`));
  }
  if (m.decision && m.dtype !== 'fp32') {
    out.push(warn('Thresholds are usually calibrated at full precision, but "dtype" is not "fp32", so the browser may use 8-bit weights.'));
  }
  if (m.max_length == null) out.push(note('No "max_length": the tokenizer\'s own limit is used, which can be longer than the model was trained on.'));
  return out;
}

const ONNX: Record<Dtype, string> = {
  auto: 'model.onnx',
  fp32: 'model.onnx',
  fp16: 'model_fp16.onnx',
  q8: 'model_quantized.onnx',
  q4: 'model_q4.onnx',
};

interface ModelConfig {
  architectures?: string[];
  hidden_size?: number;
  id2label?: Record<string, string>;
}

/** Whether the files the manifest names are there. */
export async function probe(m: Manifest, fetchFn: typeof fetch = fetch): Promise<Finding[]> {
  const out: Finding[] = [];
  const hub = m.model.match(/^https:\/\/huggingface\.co\/([\w.-]+\/[\w.-]+)\/resolve\/([^/]+)\/?$/);
  const where = isHubId(m.model)
    ? `${m.model}${m.revision ? ` at ${m.revision}` : ''}`
    : hub
      ? `${hub[1]}${hub[2] === 'main' ? '' : ` at ${decodeURIComponent(hub[2])}`}`
      : m.model;

  let cfg: ModelConfig | undefined;
  try {
    const res = await fetchFn(modelFile(m, 'config.json'), { cache: 'no-cache' });
    if (res.ok) cfg = (await res.json()) as ModelConfig;
    else out.push(error(`${where} has no config.json (HTTP ${res.status}). "model" must be a folder in the transformers.js layout.`));
  } catch {
    out.push(error(`Could not reach ${where}. Check the address, and that its host allows cross-origin requests (CORS).`));
    return out;
  }
  if (!cfg) return out;

  const files = ['tokenizer.json', `onnx/${ONNX[m.dtype ?? 'auto']}`];
  const missing: string[] = [];
  for (const f of files) {
    const s = await statusOf(modelFile(m, f));
    if (s === 404 || s === 401) missing.push(f);
  }
  if (missing.length) {
    const onnx = missing.find((f) => f.startsWith('onnx/'));
    out.push(
      error(
        `${where} is missing ${missing.join(' and ')}.` +
          (onnx && m.dtype && m.dtype !== 'fp32' && m.dtype !== 'auto' ? ` Set "dtype" to "fp32", or add ${onnx}.` : onnx ? ' Export the model to ONNX (tools/export.py).' : ''),
      ),
    );
  } else {
    out.push(ok(`Found the model at ${where}${cfg.architectures?.[0] ? ` (${cfg.architectures[0]})` : ''}.`));
  }

  if (m.head) {
    if (cfg.architectures?.some((a) => /For(MaskedLM|CausalLM)$/.test(a))) {
      out.push(warn(`The model is exported as ${cfg.architectures[0]}, which outputs vocabulary logits, not the hidden states a head needs. Export the encoder with tools/export.py.`));
    }
    try {
      const file = await SafetensorsFile.open(m.head.weights, (u, i) => fetchFn(u, i));
      if (!cfg.hidden_size) {
        out.push(error("The model's config.json has no hidden_size, so the head can't be checked or run."));
      } else {
        const layers = pickLayers(file, m.head, cfg.hidden_size);
        const shapes = layers.map((l) => {
          const t = file.header[l.weight];
          if (!t) throw new Error(`The head weights have no tensor "${l.weight}".`);
          return t.shape;
        });
        let width = cfg.hidden_size;
        for (const [i, s] of shapes.entries()) {
          if (s.length !== 2 || s[1] !== width) throw new Error(`Head layer ${i + 1} ("${layers[i].weight}") has shape [${s}], expected [n, ${width}].`);
          width = s[0];
        }
        const outputs = width === 1 && (m.head.output ?? 'sigmoid') === 'sigmoid' ? 2 : width;
        out.push(ok(`Found the head: ${layers.map((l) => l.weight).join(' → ')}, ${width} output${width > 1 ? 's' : ''}.`));
        if (m.labels && m.labels.length !== outputs) out.push(error(`The head produces ${outputs} scores, but "labels" lists ${m.labels.length}.`));
      }
    } catch (e) {
      out.push(error((e as Error).message));
    }
  } else if (cfg.id2label) {
    const n = Object.keys(cfg.id2label).length;
    if (m.labels && m.labels.length !== (n === 1 ? 2 : n)) out.push(error(`The model has ${n} output${n > 1 ? 's' : ''}, but "labels" lists ${m.labels.length}.`));
  } else {
    out.push(error("The model's config.json has no id2label, so it isn't a classifier. Add a \"head\", or export it as a text-classification model."));
  }
  return out;
}

export interface ExampleResult {
  /** Largest difference from `expect`, or undefined without one. */
  maxDiff?: number;
  /** Labels in `expect` the model doesn't produce. */
  missing: string[];
}

export function compare(expect: Record<string, number> | undefined, scores: { label: string; score: number }[]): ExampleResult {
  if (!expect) return { missing: [] };
  let maxDiff = 0;
  const missing: string[] = [];
  for (const [label, want] of Object.entries(expect)) {
    const got = scores.find((s) => s.label === label)?.score;
    if (got === undefined) missing.push(label);
    else maxDiff = Math.max(maxDiff, Math.abs(got - want));
  }
  return { maxDiff, missing };
}

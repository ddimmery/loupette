// Text preparation and score aggregation, as a manifest describes them.
import { SequenceNormalizer } from '@huggingface/tokenizers';
import { compileRule, type Manifest, type Normalizer, type Step, type StepName, type Window } from './manifest';

const STEP_FNS: Record<StepName, (t: string) => string> = {
  nfc: (t) => t.normalize('NFC'),
  nfkc: (t) => t.normalize('NFKC'),
  newlines: (t) => t.replace(/\r\n?/g, '\n'),
  straight_quotes: (t) => t.replace(/``|''|[\u201c\u201d]/g, '"').replace(/[\u2018\u2019]/g, "'"),
  mask_digits: (t) => t.replace(/\p{Nd}+(?:[.,]\p{Nd}+)*/gu, '0'),
  blank_lines: (t) => t.replace(/\n{3,}/g, '\n\n'),
  collapse_whitespace: (t) => t.replace(/\s+/g, ' '),
  lowercase: (t) => t.toLowerCase(),
  strip_urls: (t) => t.replace(/\bhttps?:\/\/\S+/gi, ''),
};

// Tokenizer normalizers run on Hugging Face's own JavaScript implementation,
// built once per config object.
const normalizers = new WeakMap<Normalizer, (t: string) => string>();

/**
 * In Python and Rust, a Replace normalizer inserts its content literally; the
 * JavaScript port passes it to String.replaceAll, which would expand $1 and $&.
 * Escape `$` so both give the same result.
 */
function literalContent(n: Normalizer): Normalizer {
  if (n.type === 'Replace' && typeof n.content === 'string') return { ...n, content: n.content.replace(/\$/g, '$$$$') };
  if (n.type === 'Sequence' && Array.isArray(n.normalizers)) return { ...n, normalizers: n.normalizers.map((x) => literalContent(x as Normalizer)) };
  return n;
}

function runNormalizer(n: Normalizer, text: string): string {
  let fn = normalizers.get(n);
  if (!fn) {
    const seq = new SequenceNormalizer({ type: 'Sequence', normalizers: [literalContent(n)] } as never);
    fn = (t) => seq.normalize(t);
    normalizers.set(n, fn);
  }
  return fn(text);
}

/** Apply preparation steps in order, then trim. */
export function preprocess(text: string, steps: Step[] = []): string {
  let t = text;
  for (const step of steps) {
    if (typeof step === 'string') t = STEP_FNS[step](t);
    else if (Array.isArray(step)) t = t.replace(compileRule(step[0], step[2]), step[1]);
    else t = runNormalizer(step, t);
  }
  return t.trim();
}

/**
 * Split long texts into overlapping word windows, so nothing past the model's
 * token limit is silently cut off. Words are whitespace-separated runs, as in
 * Python's str.split().
 */
export function windows(text: string, w?: Window): string[] {
  if (!w) return [text];
  const words = text.split(/\s+/).filter(Boolean);
  const n = words.length;
  const size = w.words;
  const stride = w.stride ?? size;
  const minTail = w.min_tail ?? 0;
  if (n <= size + minTail) return [text];
  const out: string[] = [];
  for (let start = 0; start < n; start += stride) {
    const end = Math.min(n, start + size);
    if (out.length && end - start < minTail) break;
    out.push(words.slice(start, end).join(' '));
    if (end === n) break;
  }
  return out;
}

/**
 * Combine per-window scores (rows) into one row. `mean` averages each label.
 * `max` and `second` pick one window, ranked by the score of label `focus`, and
 * return that window's scores, so a binary model's scores still sum to one.
 * Without a focus, each label is ranked on its own.
 */
export function aggregate(rows: number[][], w?: Window, focus?: number): number[] {
  if (rows.length === 1) return rows[0];
  const how = w?.aggregate ?? 'mean';
  if (how === 'mean') return rows[0].map((_, j) => rows.reduce((a, r) => a + r[j], 0) / rows.length);
  const k = Math.min(how === 'max' ? 1 : 2, rows.length);
  if (focus !== undefined) return [...rows].sort((a, b) => b[focus] - a[focus])[k - 1];
  return rows[0].map((_, j) => rows.map((r) => r[j]).sort((a, b) => b - a)[k - 1]);
}

/** The label that `max`/`second` windows are ranked by: the decision label, else a binary model's positive label. */
export function focusLabel(m: Manifest, labels: string[]): number | undefined {
  const i = m.decision ? labels.indexOf(m.decision.label) : -1;
  if (i >= 0) return i;
  return labels.length === 2 ? 1 : undefined;
}

export interface Verdict {
  label: string;
  /** Threshold name and value used. */
  point: string;
  threshold: number;
  score: number;
  positive: boolean;
  /** What to call a negative result: the other label of a binary model. */
  otherwise: string;
}

/** One sentence on how the verdict was reached. */
export function describeVerdict(v: Verdict): string {
  return (
    `${v.label} score ${v.score.toFixed(4)} is ${v.positive ? 'at or above' : 'below'} the threshold ${v.threshold.toFixed(4)}` +
    (v.point === String(v.threshold) ? '.' : ` (${v.point}).`)
  );
}

export function decide(m: Manifest, labels: string[], scores: number[], point?: string): Verdict | null {
  const d = m.decision;
  if (!d) return null;
  const i = labels.indexOf(d.label);
  if (i < 0) return null;
  const name = point && point in d.thresholds ? point : Object.keys(d.thresholds)[0];
  const threshold = d.thresholds[name];
  const otherwise = labels.length === 2 ? labels[1 - i] : `Not ${d.label}`;
  return { label: d.label, point: name, threshold, score: scores[i], positive: scores[i] >= threshold, otherwise };
}

// Text preparation and score aggregation, as a manifest describes them.
import { compileRule, type Manifest, type Step, type StepName, type Window } from './manifest';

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

/** Apply preparation steps in order, then trim. */
export function preprocess(text: string, steps: Step[] = []): string {
  let t = text;
  for (const step of steps) {
    t = typeof step === 'string' ? STEP_FNS[step](t) : t.replace(compileRule(step[0], step[2]), step[1]);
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

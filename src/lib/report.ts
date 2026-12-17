// A report records one classification so others can check it: what ran (the
// settings, hashed) and what it ran on (the text, hashed). It is made and
// checked in the browser; nothing here talks to a server. Reports travel as
// metadata inside a PNG (the full report) and as a /verify link (the essentials).
import { compact, fromBase64Url, toBase64Url, type Manifest } from './manifest';
import type { Pins } from './pin';
import type { Score } from './protocol';
import { SCORING } from './scoring';
import type { Verdict } from './text';

declare const __LOUPETTE_COMMIT__: string | undefined;
/** The build of Loupette that made a report. */
export const APP_VERSION = typeof __LOUPETTE_COMMIT__ === 'string' && __LOUPETTE_COMMIT__ ? __LOUPETTE_COMMIT__ : 'dev';

export interface Runtime {
  transformers: string;
  ort: string;
}

/** Everything that decides the scores, apart from the text. */
export interface Settings {
  /** The manifest as declared (compact form). Absent in a report read from a link. */
  manifest?: Record<string, unknown>;
  /** Hugging Face refs → the commits that were loaded. */
  pins: Pins;
  /** Model files that couldn't be pinned (non-Hub URLs, or offline). */
  unpinned: string[];
  device: 'webgpu' | 'wasm';
  /** Precision used: fp32, fp16, q8, q4, or `default` (the runtime's choice for the device). */
  dtype: string;
  runtime: Runtime;
  /** Scoring version (see scoring.ts). Absent in version 1 reports, which predate it. */
  scoring?: number;
}

export interface Report {
  v: 1;
  /** Loupette build. */
  app: string;
  /** The /run link fragment that opens the model; empty for models embedded in a link. */
  config: string;
  name: string;
  settings: Settings;
  settings_sha256: string;
  text: {
    /** SHA-256 of the UTF-8 text exactly as classified. */
    sha256: string;
    /** Unicode code points. */
    chars: number;
    windows: number;
    /** The text itself, only when the person chose to include it. */
    content?: string;
  };
  scores: Score[];
  verdict?: Pick<Verdict, 'label' | 'point' | 'threshold' | 'positive' | 'otherwise'>;
  /** ISO 8601, UTC. */
  created: string;
  /** Short ID: 16 hex of the hash of the fields above that a link also carries. */
  id: string;
}

/** The scoring version a report's scores were made with. */
export const scoringOf = (r: Report) => r.settings.scoring ?? 1;

/** JSON with object keys sorted at every level, so equal values hash equally. */
export function canonicalJson(v: unknown): string {
  return JSON.stringify(v, (_, x) =>
    x && typeof x === 'object' && !Array.isArray(x)
      ? Object.fromEntries(Object.keys(x).sort().filter((k) => x[k] !== undefined).map((k) => [k, x[k]]))
      : x,
  );
}

export async function sha256Hex(data: string | Uint8Array): Promise<string> {
  const bytes = typeof data === 'string' ? new TextEncoder().encode(data) : data;
  const digest = await crypto.subtle.digest('SHA-256', bytes as BufferSource);
  return Array.from(new Uint8Array(digest), (b) => b.toString(16).padStart(2, '0')).join('');
}

export function settingsOf(manifest: Manifest, s: Omit<Settings, 'manifest'>): Settings {
  const { pins, unpinned, device, dtype, runtime, scoring } = s;
  return { manifest: compact(manifest), pins, unpinned: [...unpinned].sort(), device, dtype, runtime, scoring };
}

export function settingsHash(s: Settings): Promise<string> {
  if (!s.manifest) throw new Error('The settings have no manifest to hash.');
  return sha256Hex(canonicalJson(s));
}

type IdFields = Pick<Report, 'app' | 'settings_sha256' | 'scores' | 'created' | 'text'>;

export async function reportId(r: IdFields): Promise<string> {
  const { sha256, chars, windows } = r.text;
  const h = await sha256Hex(canonicalJson({ app: r.app, settings_sha256: r.settings_sha256, text: { sha256, chars, windows }, scores: r.scores, created: r.created }));
  return h.slice(0, 16);
}

export interface ReportInput {
  config: string;
  name: string;
  manifest: Manifest;
  pins: Pins;
  unpinned: string[];
  device: 'webgpu' | 'wasm';
  dtype: string;
  runtime: Runtime;
  text: string;
  windows: number;
  scores: Score[];
  verdict?: Verdict | null;
  created?: Date;
}

export async function makeReport(i: ReportInput): Promise<Report> {
  const settings = settingsOf(i.manifest, { pins: i.pins, unpinned: i.unpinned, device: i.device, dtype: i.dtype, runtime: i.runtime, scoring: SCORING });
  const v = i.verdict;
  const r: Omit<Report, 'id'> = {
    v: 1,
    app: APP_VERSION,
    config: i.config,
    name: i.name,
    settings,
    settings_sha256: await settingsHash(settings),
    text: { sha256: await sha256Hex(i.text), chars: [...i.text].length, windows: i.windows },
    // Six significant digits: plenty for a classifier score, and keeps links short.
    scores: i.scores.map(({ label, score }) => ({ label, score: Number(score.toPrecision(6)) })),
    verdict: v ? { label: v.label, point: v.point, threshold: v.threshold, positive: v.positive, otherwise: v.otherwise } : undefined,
    created: (i.created ?? new Date()).toISOString().replace(/\.\d{3}Z$/, 'Z'),
  };
  return { ...r, id: await reportId(r) };
}

/** What can be checked about a report without the text. */
export async function checkReport(r: Report): Promise<{ id: boolean; settings: boolean | null }> {
  return {
    id: (await reportId(r)) === r.id,
    settings: r.settings.manifest ? (await settingsHash(r.settings)) === r.settings_sha256 : null,
  };
}

// ---- Links: the essentials, short enough for a QR code. Never the text or the manifest.
// A /verify link is plain fragment parameters, mostly URL-safe as they are:
//   a=<app> m=<model source> p=<repo@rev>~<commit> u=<unpinned> d=<device>
//   t=<dtype> rt=<transformers.js>~<ort> e=<scoring version, if not 1>
//   s=<settings hash> h=<text hash>
//   l=<chars> w=<windows> sc=<label>~<score> vl,vt,vp,vo=<verdict>
//   at=<created> i=<report id>
// Hashes and commits are base64url bytes: a third shorter than hex.

const hexToB64 = (hex: string) => toBase64Url(Uint8Array.from(hex.match(/../g) ?? [], (h) => parseInt(h, 16)));
const b64ToHex = (b64: string) => Array.from(fromBase64Url(b64), (b) => b.toString(16).padStart(2, '0')).join('');
const HEX = /^[0-9a-f]+$/;

/** Split "a~b" at the last ~, so the first part may contain one. */
function pair(s: string): [string, string] {
  const i = s.lastIndexOf('~');
  return i < 0 ? [s, ''] : [s.slice(0, i), s.slice(i + 1)];
}

/** The fragment of a /verify link, or null if it would be too long for a QR code. */
export function linkToken(r: Report, max = 900): string | null {
  const s = r.settings;
  const q = new URLSearchParams();
  q.set('a', r.app);
  // A model embedded in a /run link would make this long; the image carries it.
  const model = new URLSearchParams(r.config).get('model');
  if (model) q.set('m', model);
  for (const [ref, sha] of Object.entries(s.pins)) q.append('p', `${ref}~${hexToB64(sha)}`);
  for (const u of s.unpinned) q.append('u', u);
  q.set('d', s.device);
  q.set('t', s.dtype);
  q.set('rt', `${s.runtime.transformers}~${s.runtime.ort}`);
  if (s.scoring !== undefined) q.set('e', String(s.scoring));
  q.set('s', hexToB64(r.settings_sha256));
  q.set('h', hexToB64(r.text.sha256));
  q.set('l', String(r.text.chars));
  q.set('w', String(r.text.windows));
  for (const x of r.scores) q.append('sc', `${x.label}~${x.score}`);
  if (r.verdict) {
    q.set('vl', r.verdict.label);
    q.set('vt', String(r.verdict.threshold));
    q.set('vp', r.verdict.positive ? '1' : '0');
    q.set('vo', r.verdict.otherwise);
  }
  q.set('at', r.created);
  q.set('i', hexToB64(r.id));
  // ':', '/', '@' and '~' are legal in a fragment; unescaped, the link is shorter.
  const token = q.toString().replace(/%3A/gi, ':').replace(/%2F/gi, '/').replace(/%40/gi, '@').replace(/%7E/gi, '~');
  return token.length <= max ? token : null;
}

/** Whether a URL fragment is a /verify link. */
export const isLinkToken = (hash: string) => new URLSearchParams(hash.replace(/^#/, '')).has('h');

export function fromLinkToken(hash: string): Report {
  const q = new URLSearchParams(hash.replace(/^#/, ''));
  const need = (k: string) => q.get(k) ?? fail();
  const fail = (): never => {
    throw new Error('This report link is damaged.');
  };
  try {
    const hex = (k: string) => {
      const h = b64ToHex(need(k));
      return HEX.test(h) ? h : fail();
    };
    const num = (k: string) => (Number.isFinite(Number(need(k))) ? Number(need(k)) : fail());
    const [transformers, ort] = pair(need('rt'));
    const device = need('d');
    if (device !== 'webgpu' && device !== 'wasm') fail();
    const scores = q.getAll('sc').map((x) => {
      const [label, score] = pair(x);
      return Number.isFinite(Number(score)) && score !== '' ? { label, score: Number(score) } : fail();
    });
    if (!scores.length) fail();
    const scoring = q.get('e');
    if (scoring !== null && !/^[1-9]\d{0,5}$/.test(scoring)) fail();
    const model = q.get('m');
    return {
      v: 1,
      app: need('a'),
      config: model ? new URLSearchParams({ model }).toString().replace(/%3A/gi, ':').replace(/%2F/gi, '/') : '',
      name: '',
      settings: {
        pins: Object.fromEntries(q.getAll('p').map((x) => {
          const [ref, sha] = pair(x);
          return [ref, b64ToHex(sha)];
        })),
        unpinned: q.getAll('u'),
        device: device as Settings['device'],
        dtype: need('t'),
        runtime: { transformers, ort },
        ...(scoring !== null && { scoring: Number(scoring) }),
      },
      settings_sha256: hex('s'),
      text: { sha256: hex('h'), chars: num('l'), windows: num('w') },
      scores,
      verdict: q.has('vl')
        ? { label: need('vl'), threshold: num('vt'), point: need('vt'), positive: need('vp') === '1', otherwise: need('vo') }
        : undefined,
      created: need('at'),
      id: hex('i'),
    };
  } catch {
    return fail();
  }
}

export function verifyUrl(token: string, origin = location.origin): string {
  return `${origin}/verify#${token}`;
}

/** Full report, as embedded in the image. */
export function parseReport(json: string): Report {
  const r = JSON.parse(json);
  if (!r || r.v !== 1 || !r.settings || typeof r.settings_sha256 !== 'string' || !r.text || !Array.isArray(r.scores)) {
    throw new Error('This is not a Loupette report.');
  }
  const { scoring } = r.settings;
  if (scoring !== undefined && !(Number.isInteger(scoring) && scoring > 0)) throw new Error('This report is damaged.');
  return r as Report;
}

// ---- PNG metadata: the full report in an iTXt chunk.

export const PNG_KEYWORD = 'loupette-report';
const PNG_SIGNATURE = [137, 80, 78, 71, 13, 10, 26, 10];

let crcTable: Uint32Array | undefined;
export function crc32(bytes: Uint8Array): number {
  if (!crcTable) {
    crcTable = new Uint32Array(256);
    for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      crcTable[n] = c >>> 0;
    }
  }
  let c = 0xffffffff;
  for (const b of bytes) c = crcTable[(c ^ b) & 0xff] ^ (c >>> 8);
  return (c ^ 0xffffffff) >>> 0;
}

function isPng(b: Uint8Array): boolean {
  return b.length > 8 && PNG_SIGNATURE.every((x, i) => b[i] === x);
}

/** Add an uncompressed iTXt chunk just before IEND. */
export function addPngText(png: Uint8Array, keyword: string, text: string): Uint8Array {
  if (!isPng(png)) throw new Error('Not a PNG image.');
  const enc = new TextEncoder();
  const kw = enc.encode(keyword);
  const body = enc.encode(text);
  // keyword \0 compression-flag compression-method language \0 translated-keyword \0 text
  const data = new Uint8Array(kw.length + 5 + body.length);
  data.set(kw, 0);
  data.set(body, kw.length + 5);
  const chunk = new Uint8Array(12 + data.length);
  const view = new DataView(chunk.buffer);
  view.setUint32(0, data.length);
  chunk.set(enc.encode('iTXt'), 4);
  chunk.set(data, 8);
  view.setUint32(8 + data.length, crc32(chunk.subarray(4, 8 + data.length)));
  const iend = png.length - 12; // IEND is always the last, empty chunk
  const out = new Uint8Array(png.length + chunk.length);
  out.set(png.subarray(0, iend), 0);
  out.set(chunk, iend);
  out.set(png.subarray(iend), iend + chunk.length);
  return out;
}

/** The text of the first uncompressed iTXt or tEXt chunk with this keyword. */
export function readPngText(png: Uint8Array, keyword: string): string | null {
  if (!isPng(png)) return null;
  const view = new DataView(png.buffer, png.byteOffset, png.byteLength);
  const dec = new TextDecoder();
  for (let off = 8; off + 12 <= png.length; ) {
    const len = view.getUint32(off);
    const type = dec.decode(png.subarray(off + 4, off + 8));
    const data = png.subarray(off + 8, off + 8 + len);
    if (type === 'iTXt' || type === 'tEXt') {
      const z = data.indexOf(0);
      if (z > 0 && dec.decode(data.subarray(0, z)) === keyword) {
        if (type === 'tEXt') return new TextDecoder('latin1').decode(data.subarray(z + 1));
        if (data[z + 1] !== 0) return null; // compressed: not written by Loupette
        const lang = data.indexOf(0, z + 3);
        const translated = data.indexOf(0, lang + 1);
        return dec.decode(data.subarray(translated + 1));
      }
    }
    if (type === 'IEND') break;
    off += 12 + len;
  }
  return null;
}

/** Hex in groups of four, for reading aloud or comparing by eye. */
export function groupHex(hex: string, size = 4): string {
  return hex.match(new RegExp(`.{1,${size}}`, 'g'))?.join(' ') ?? hex;
}

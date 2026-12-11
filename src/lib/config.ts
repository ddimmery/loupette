// A configuration is everything needed to open a model. It travels in the URL
// fragment (`/run#model=…`), which browsers never send to the server. The
// model is anything resolveSource() understands, re-read on each visit.
import { DTYPES, type Dtype, type Manifest } from './manifest';
import { isValidSource, normalizeSource } from './source';

export { DTYPES, type Dtype };
export const DEVICES = ['auto', 'webgpu', 'wasm'] as const;
export type Device = (typeof DEVICES)[number];

export interface Config {
  /** A Hugging Face ID, model folder, GitHub repo or loupette.json URL. */
  source: string;
  /** Optional display name. */
  name?: string;
  device: Device;
  dtype: Dtype;
}

export const DEFAULTS = { device: 'auto', dtype: 'auto' } as const;

export function normalize(input: Partial<Config> & { source: string }): Config {
  const source = normalizeSource(input.source);
  const name = input.name?.trim() || undefined;
  const device = (DEVICES as readonly string[]).includes(input.device ?? '') ? input.device! : DEFAULTS.device;
  const dtype = (DTYPES as readonly string[]).includes(input.dtype ?? '') ? input.dtype! : DEFAULTS.dtype;
  return { source, name, device, dtype };
}

/** Serialize to a fragment string, omitting defaults so links stay short. */
export function toFragment(c: Config): string {
  const p = new URLSearchParams();
  p.set('model', c.source);
  if (c.name) p.set('name', c.name);
  if (c.device !== DEFAULTS.device) p.set('device', c.device);
  if (c.dtype !== DEFAULTS.dtype) p.set('dtype', c.dtype);
  // ':' and '/' are legal in a fragment; leaving them unescaped keeps the
  // model URL readable in a shared link.
  return p.toString().replace(/%3A/gi, ':').replace(/%2F/gi, '/');
}

/** Parse a fragment; null if it names no model. */
export function fromFragment(hash: string): Config | null {
  const p = new URLSearchParams(hash.replace(/^#/, ''));
  const source = p.get('model')?.trim();
  if (!source || !isValidSource(source)) return null;
  return normalize({
    source,
    name: p.get('name') ?? undefined,
    device: (p.get('device') ?? undefined) as Device | undefined,
    dtype: (p.get('dtype') ?? undefined) as Dtype | undefined,
  });
}

export function runUrl(c: Config, origin = location.origin): string {
  return `${origin}/run#${toFragment(c)}`;
}

/** A short label for the model: its own name, else the last part of its address. */
export function displayName(c: Config, m?: Manifest): string {
  const name = c.name ?? m?.name;
  if (name) return name;
  const ref = c.source;
  try {
    const u = new URL(ref);
    const parts = u.pathname.split('/').filter(Boolean).filter((p) => p !== 'loupette.json');
    if (/github\.com$/.test(u.hostname) || /huggingface\.co$/.test(u.hostname)) return parts.slice(0, 2).join('/');
    return parts.at(-1) ?? u.host;
  } catch {
    return ref;
  }
}

/** Identity for de-duplicating recents: same model and setup. */
export function configKey(c: Config): string {
  return `${c.source}|${c.device}|${c.dtype}`;
}

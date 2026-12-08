// A configuration is everything needed to open a model. It travels in the
// URL fragment (`/run#model=…`), which browsers never send to the server.

export const DEVICES = ['auto', 'webgpu', 'wasm'] as const;
export const DTYPES = ['auto', 'fp32', 'fp16', 'q8', 'q4'] as const;

export type Device = (typeof DEVICES)[number];
export type Dtype = (typeof DTYPES)[number];

export interface Config {
  /** Base URL of a model folder, or a Hugging Face model ID (`owner/name`). */
  model: string;
  /** Optional display name. */
  name?: string;
  device: Device;
  dtype: Dtype;
}

export const DEFAULTS: Omit<Config, 'model'> = { device: 'auto', dtype: 'auto' };

const HUB_ID = /^[\w.-]+\/[\w.-]+$/;

export function isHubId(model: string): boolean {
  return HUB_ID.test(model);
}

export function isValidModel(model: string): boolean {
  if (isHubId(model)) return true;
  try {
    const u = new URL(model);
    return u.protocol === 'https:' || u.protocol === 'http:';
  } catch {
    return false;
  }
}

export function normalize(input: Partial<Config> & { model: string }): Config {
  const model = input.model.trim();
  const name = input.name?.trim() || undefined;
  const device = (DEVICES as readonly string[]).includes(input.device ?? '') ? input.device! : DEFAULTS.device;
  const dtype = (DTYPES as readonly string[]).includes(input.dtype ?? '') ? input.dtype! : DEFAULTS.dtype;
  return { model, name, device, dtype };
}

/** Serialize to a fragment string, omitting defaults so links stay short. */
export function toFragment(c: Config): string {
  const p = new URLSearchParams();
  p.set('model', c.model);
  if (c.name) p.set('name', c.name);
  if (c.device !== DEFAULTS.device) p.set('device', c.device);
  if (c.dtype !== DEFAULTS.dtype) p.set('dtype', c.dtype);
  // ':' and '/' are legal in a fragment; leaving them unescaped keeps the
  // model URL readable in a shared link.
  return p.toString().replace(/%3A/gi, ':').replace(/%2F/gi, '/');
}

export function fromFragment(hash: string): Config | null {
  const p = new URLSearchParams(hash.replace(/^#/, ''));
  const model = p.get('model');
  if (!model || !isValidModel(model.trim())) return null;
  return normalize({
    model,
    name: p.get('name') ?? undefined,
    device: (p.get('device') ?? undefined) as Device | undefined,
    dtype: (p.get('dtype') ?? undefined) as Dtype | undefined,
  });
}

export function runUrl(c: Config, origin = location.origin): string {
  return `${origin}/run#${toFragment(c)}`;
}

export function displayName(c: Config): string {
  if (c.name) return c.name;
  if (isHubId(c.model)) return c.model;
  const u = new URL(c.model);
  const parts = u.pathname.split('/').filter(Boolean);
  return parts.at(-1) ?? u.host;
}

/** Identity for de-duplicating recents: same model and setup. */
export function configKey(c: Config): string {
  return `${c.model}|${c.device}|${c.dtype}`;
}

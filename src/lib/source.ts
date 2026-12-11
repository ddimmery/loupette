// Turns whatever someone pastes (a Hugging Face ID or URL, a GitHub repo or
// gist, a manifest URL, a model folder) into a manifest. Where a loupette.json is
// expected but absent, the input is treated as a bare transformers.js model.
import { isHubId, ManifestError, parseManifest, type Manifest } from './manifest';

export const MANIFEST_FILE = 'loupette.json';

interface Plan {
  /** Where to look for a manifest. */
  manifest: string;
  /** Where else to look, in order, if there is nothing at `manifest`. */
  also?: string[];
  /** What to load if there is none; undefined means a manifest is required. */
  fallback?: Manifest;
}

const trimSlash = (s: string) => s.replace(/\/+$/, '');

/** Accept `github.com/…` and `huggingface.co/…` without a scheme. */
export function normalizeSource(input: string): string {
  const s = input.trim();
  if (/^(www\.)?(github\.com|gist\.github\.com|huggingface\.co|hf\.co)\//i.test(s)) return `https://${s}`;
  return s;
}

export function isValidSource(input: string): boolean {
  const s = normalizeSource(input);
  if (isHubId(s)) return true;
  try {
    const u = new URL(s);
    return u.protocol === 'https:' || u.protocol === 'http:';
  } catch {
    return false;
  }
}

export function plan(input: string): Plan {
  const s = normalizeSource(input);
  if (isHubId(s)) {
    return { manifest: `https://huggingface.co/${s}/resolve/main/${MANIFEST_FILE}`, fallback: { model: s } };
  }
  const u = new URL(s);
  const parts = u.pathname.split('/').filter(Boolean);

  // https://huggingface.co/owner/name[/tree|blob|resolve/rev[/path]]
  if (/^(www\.)?(huggingface\.co|hf\.co)$/i.test(u.hostname) && parts.length >= 2 && !['datasets', 'spaces'].includes(parts[0])) {
    const [owner, name, kind, rev = 'main', ...rest] = parts;
    const id = `${owner}/${name}`;
    const root = `https://huggingface.co/${id}/resolve/${rev}/`;
    if (kind && rest.at(-1)?.endsWith('.json')) return { manifest: root + rest.join('/') };
    const dir = rest.length ? rest.join('/') + '/' : '';
    return {
      manifest: root + dir + MANIFEST_FILE,
      fallback: dir ? { model: root + dir } : { model: id, revision: rev === 'main' ? undefined : rev },
    };
  }

  // https://gist.github.com/user/id[/revision], or a raw gist URL. Raw gist
  // files send CORS headers but need the owner's name in the path. A gist
  // holds only the manifest: there is no model to fall back to. Its file is
  // loupette.json, or else the gist's only (or first) file.
  if (/^gist\.(github|githubusercontent)\.com$/i.test(u.hostname)) {
    const raw = u.hostname.toLowerCase().startsWith('gist.githubusercontent');
    const [user, id, ...rest] = parts;
    if (!id) {
      throw new ManifestError(
        user && /^[0-9a-f]+$/i.test(user)
          ? `Include the owner's name in the gist address: gist.github.com/<user>/${user}.`
          : "Give the gist's full address, like gist.github.com/you/1a2b3c….",
      );
    }
    if (raw && rest.at(-1)?.endsWith('.json')) return { manifest: u.href };
    const rev = raw ? rest.slice(1).find((p) => /^[0-9a-f]{40}$/i.test(p)) : rest.find((p) => /^[0-9a-f]{40}$/i.test(p));
    const root = `https://gist.githubusercontent.com/${user}/${id}/raw${rev ? `/${rev}` : ''}`;
    return { manifest: `${root}/${MANIFEST_FILE}`, also: [root] };
  }

  // https://github.com/owner/repo[/tree|blob/ref[/path]] -> raw.githubusercontent.com,
  // which, unlike github.com and its release downloads, sends CORS headers.
  if (/^(www\.)?github\.com$/i.test(u.hostname) && parts.length >= 2) {
    const [owner, repo, kind, ref = 'HEAD', ...rest] = parts;
    const raw = `https://raw.githubusercontent.com/${owner}/${repo.replace(/\.git$/, '')}/${ref}/`;
    if (kind && rest.at(-1)?.endsWith('.json')) return { manifest: raw + rest.join('/') };
    const dir = rest.length ? rest.join('/') + '/' : '';
    return { manifest: raw + dir + MANIFEST_FILE, fallback: { model: raw + dir } };
  }

  if (u.pathname.endsWith('.json')) return { manifest: u.href };
  return { manifest: `${trimSlash(u.href)}/${MANIFEST_FILE}`, fallback: { model: trimSlash(u.href) } };
}

/** The URL of a file in a manifest's model folder. */
export function modelFile(m: Manifest, path: string): string {
  return isHubId(m.model)
    ? `https://huggingface.co/${m.model}/resolve/${encodeURIComponent(m.revision ?? 'main')}/${path}`
    : `${trimSlash(m.model)}/${path}`;
}

/** Where a bare model's config.json lives. */
export function configUrl(m: Manifest): string {
  return modelFile(m, 'config.json');
}

/** HTTP status of a URL, or 0 if it couldn't be reached. */
export async function statusOf(url: string): Promise<number> {
  try {
    const res = await fetch(url, { method: 'HEAD', cache: 'no-cache' });
    return res.status;
  } catch {
    return 0;
  }
}

const CACHE = 'loupette-manifests';

/** Network first; the last good copy keeps links working offline. */
async function fetchJson(url: string): Promise<{ status: number; json?: unknown }> {
  let res: Response | undefined;
  try {
    res = await fetch(url, { cache: 'no-cache' });
  } catch {
    const hit = await caches?.open(CACHE).then((c) => c.match(url)).catch(() => undefined);
    if (hit) return { status: 200, json: await hit.json() };
    return { status: 0 };
  }
  if (!res.ok) return { status: res.status };
  const text = await res.text();
  let json: unknown;
  try {
    json = JSON.parse(text);
  } catch {
    throw new ManifestError(`${url} is not valid JSON.`);
  }
  caches?.open(CACHE).then((c) => c.put(url, new Response(text, { headers: { 'content-type': 'application/json' } }))).catch(() => {});
  return { status: 200, json };
}

export interface Resolved {
  manifest: Manifest;
  /** The loupette.json that was read, if any. */
  from?: string;
}

/** Where the manifest for an address is, and what it says, unparsed. */
export async function fetchManifest(input: string): Promise<{ url: string; json?: unknown; status: number; plan: Plan }> {
  const p = plan(input);
  let first: { url: string; json?: unknown; status: number } | undefined;
  for (const url of [p.manifest, ...(p.also ?? [])]) {
    const { status, json } = await fetchJson(url);
    first ??= { url, status, json };
    if (json !== undefined) return { url, json, status, plan: p };
    if (status !== 404) break;
  }
  return { ...first!, plan: p };
}

export async function resolveSource(input: string): Promise<Resolved> {
  const { url, status, json, plan: p } = await fetchManifest(input);
  if (json !== undefined) {
    try {
      return { manifest: parseManifest(json, url), from: url };
    } catch (e) {
      throw new ManifestError(`${url}: ${(e as Error).message}`);
    }
  }
  if (p.fallback) {
    // Without a loupette.json the address must be a transformers.js model. Say
    // so plainly when it isn't, rather than letting the loader fail on a
    // missing config. Network failures fall through to the loader's own errors.
    const missing = status === 0 ? 0 : await statusOf(configUrl(p.fallback));
    if (missing === 401 || missing === 404) {
      throw new ManifestError(
        missing === 401 && isHubId(p.fallback.model)
          ? `${p.fallback.model} doesn't exist on Hugging Face, or is private. Loupette can only open public models.`
          : `There is nothing at ${input.trim()} that Loupette can run: no ${MANIFEST_FILE}, and no config.json of a transformers.js (ONNX) model. ` +
              `Models in other formats, such as scikit-learn pickles, can't run in Loupette.`,
      );
    }
    return { manifest: p.fallback };
  }
  throw new ManifestError(
    status === 0
      ? `Could not read ${p.manifest}. Check the address, and that its host allows cross-origin requests (CORS).`
      : `Could not read ${p.manifest} (HTTP ${status}).`,
  );
}

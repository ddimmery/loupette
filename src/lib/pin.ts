// Pins the Hugging Face files a manifest names to commits, so a report can say
// exactly which weights ran. A branch like `main` moves; a commit doesn't. The
// page loads the pinned manifest, so what ran is the commit that's reported.
// Only repository names and branch names are sent to Hugging Face; never text.
import { isHubId, type Manifest } from './manifest';

/** A Hugging Face repository at a branch, tag or commit. */
export interface Ref {
  repo: string;
  rev: string;
}

/** `owner/name@rev` → 40-hex commit. */
export type Pins = Record<string, string>;

const HUB_RESOLVE = /^https:\/\/huggingface\.co\/([\w.-]+\/[\w.-]+)\/resolve\/([^/]+)\/(.*)$/;
const COMMIT = /^[0-9a-f]{40}$/;

export const refKey = (r: Ref) => `${r.repo}@${r.rev}`;

function hubRef(url: string): Ref | null {
  const m = url.match(HUB_RESOLVE);
  return m ? { repo: m[1], rev: decodeURIComponent(m[2]) } : null;
}

/** The Hub repositories a manifest loads from, and the other URLs, which can't be pinned. */
export function hubRefs(m: Manifest): { refs: Ref[]; unpinned: string[] } {
  const refs = new Map<string, Ref>();
  const unpinned: string[] = [];
  const add = (url: string, rev?: string) => {
    const r = isHubId(url) ? { repo: url, rev: rev ?? 'main' } : hubRef(url);
    if (r) refs.set(refKey(r), r);
    else unpinned.push(url);
  };
  add(m.model, m.revision);
  if (m.head) add(m.head.weights);
  return { refs: [...refs.values()], unpinned };
}

const KEY = 'loupette:pins';

function stored(): Pins {
  try {
    const v = JSON.parse(localStorage.getItem(KEY) ?? '{}');
    return v && typeof v === 'object' ? v : {};
  } catch {
    return {};
  }
}

function store(pins: Pins): void {
  try {
    localStorage.setItem(KEY, JSON.stringify({ ...stored(), ...pins }));
  } catch {
    /* no storage: pins are re-resolved next time */
  }
}

/**
 * Ask Hugging Face which commit each ref points to. Offline, the last answer
 * seen on this device is used; refs with neither are returned as unpinned.
 */
export async function resolvePins(refs: Ref[], fetchFn: typeof fetch = fetch): Promise<{ pins: Pins; unpinned: string[] }> {
  const pins: Pins = {};
  const unpinned: string[] = [];
  const fresh: Pins = {};
  const last = stored();
  await Promise.all(
    refs.map(async (r) => {
      const key = refKey(r);
      if (COMMIT.test(r.rev)) return void (pins[key] = r.rev);
      try {
        const res = await fetchFn(`https://huggingface.co/api/models/${r.repo}/revision/${encodeURIComponent(r.rev)}`, { cache: 'no-cache' });
        const sha = res.ok ? (await res.json())?.sha : undefined;
        if (typeof sha === 'string' && COMMIT.test(sha)) return void (pins[key] = fresh[key] = sha);
      } catch {
        /* offline: fall back below */
      }
      if (last[key]) pins[key] = last[key];
      else unpinned.push(key);
    }),
  );
  store(fresh);
  return { pins, unpinned };
}

/** A copy of the manifest that loads the pinned commits instead of branches. */
export function pinManifest(m: Manifest, pins: Pins): Manifest {
  const out: Manifest = { ...m };
  const pinUrl = (url: string) => {
    const r = hubRef(url);
    const sha = r && pins[refKey(r)];
    return sha ? url.replace(HUB_RESOLVE, (_, repo: string, _rev: string, rest: string) => `https://huggingface.co/${repo}/resolve/${sha}/${rest}`) : url;
  };
  if (isHubId(m.model)) {
    const sha = pins[refKey({ repo: m.model, rev: m.revision ?? 'main' })];
    if (sha) out.revision = sha;
  } else {
    out.model = pinUrl(m.model);
  }
  if (m.head) out.head = { ...m.head, weights: pinUrl(m.head.weights) };
  return out;
}

/** The commit the model itself is pinned to, if any. */
export function modelCommit(m: Manifest, pins: Pins): string | undefined {
  const r = isHubId(m.model) ? { repo: m.model, rev: m.revision ?? 'main' } : hubRef(m.model);
  return r ? pins[refKey(r)] : undefined;
}

// Recently opened configurations, kept in localStorage on this device only.
import { configKey, normalize, type Config } from './config';

const KEY = 'loupette:recent';
const MAX = 8;

export interface Recent {
  config: Config;
  /** The model's name when it was last opened, if its manifest had one. */
  title?: string;
  usedAt: number;
}

export function listRecent(): Recent[] {
  try {
    const raw = JSON.parse(localStorage.getItem(KEY) ?? '[]');
    if (!Array.isArray(raw)) return [];
    return raw
      .filter((r) => r && r.config && (typeof r.config.source === 'string' || typeof r.config.spec === 'object'))
      .map((r) => ({
        config: normalize(r.config),
        title: typeof r.title === 'string' ? r.title : undefined,
        usedAt: Number(r.usedAt) || 0,
      }));
  } catch {
    return [];
  }
}

function save(items: Recent[]): void {
  try {
    localStorage.setItem(KEY, JSON.stringify(items.slice(0, MAX)));
  } catch {
    /* storage full or disabled: recents are a convenience, not a requirement */
  }
}

export function addRecent(config: Config, title?: string): void {
  const key = configKey(config);
  save([{ config, title, usedAt: Date.now() }, ...listRecent().filter((r) => configKey(r.config) !== key)]);
}

export function removeRecent(config: Config): void {
  const key = configKey(config);
  save(listRecent().filter((r) => configKey(r.config) !== key));
}

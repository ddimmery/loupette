import { readFileSync } from 'node:fs';
import { describe, expect, it, vi } from 'vitest';
import { parseManifest } from '../src/lib/manifest';
import { hubRefs, modelCommit, pinManifest, resolvePins } from '../src/lib/pin';
import {
  addPngText,
  canonicalJson,
  checkReport,
  crc32,
  fromLinkToken,
  isLinkToken,
  linkToken,
  makeReport,
  parseReport,
  PNG_KEYWORD,
  readPngText,
  reportId,
  scoringOf,
  settingsHash,
  settingsOf,
  sha256Hex,
  type ReportInput,
} from '../src/lib/report';
import { SCORING } from '../src/lib/scoring';

const wizard = JSON.parse(readFileSync(new URL('../examples/wizard-boxer/loupette.json', import.meta.url), 'utf8'));
const econAi = JSON.parse(readFileSync(new URL('../examples/econ-ai-detector/loupette.json', import.meta.url), 'utf8'));
const SHA = 'd97b8c5f23f93b955acca6cc2873747a340494fc';
const SHA2 = '0123456789abcdef0123456789abcdef01234567';

// A 1×1 PNG.
const PNG = Uint8Array.from(
  atob('iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=='),
  (c) => c.charCodeAt(0),
);

function input(over: Partial<ReportInput> = {}): ReportInput {
  return {
    config: 'model=ddimmery/econ-ai-detector-v3',
    name: 'Econ AI Detector',
    manifest: parseManifest(econAi),
    pins: { 'ddimmery/econ-ai-detector-v3@main': SHA },
    unpinned: [],
    device: 'webgpu',
    dtype: 'fp32',
    runtime: { transformers: '4.3.2', ort: '1.24.1' },
    text: 'Some text — with “quotes”.',
    windows: 1,
    scores: [
      { label: 'Human', score: 0.00012 },
      { label: 'AI', score: 0.99988 },
    ],
    verdict: { label: 'AI', point: '50%', threshold: 0.5, score: 0.99988, positive: true, otherwise: 'Human' },
    created: new Date('2026-12-10T14:32:05.123Z'),
    ...over,
  };
}

describe('hashing', () => {
  it('sorts keys at every level', () => {
    expect(canonicalJson({ b: 1, a: { d: [{ y: 1, x: 2 }], c: undefined } })).toBe('{"a":{"d":[{"x":2,"y":1}]},"b":1}');
  });

  it('computes SHA-256', async () => {
    expect(await sha256Hex('abc')).toBe('ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad');
    expect(await sha256Hex('é')).toBe(await sha256Hex(new TextEncoder().encode('é')));
  });
});

describe('reports', () => {
  it('hashes the exact text', async () => {
    const r = await makeReport(input());
    expect(r.text).toEqual({ sha256: await sha256Hex('Some text — with “quotes”.'), chars: 26, windows: 1 });
    expect(r.created).toBe('2026-12-10T14:32:05Z');
    expect(r.id).toMatch(/^[0-9a-f]{16}$/);
  });

  it('changes the settings hash with anything that affects scores', async () => {
    const base = (await makeReport(input())).settings_sha256;
    const variants = [
      input({ dtype: 'q8' }),
      input({ device: 'wasm' }),
      input({ pins: { 'ddimmery/econ-ai-detector-v3@main': SHA2 } }),
      input({ runtime: { transformers: '4.3.3', ort: '1.24.1' } }),
      input({ manifest: parseManifest({ ...econAi, max_length: 256 }) }),
    ];
    for (const v of variants) expect((await makeReport(v)).settings_sha256).not.toBe(base);
    expect((await makeReport(input({ created: new Date(), text: 'other', name: 'x' }))).settings_sha256).toBe(base);
  });

  it('checks its own consistency', async () => {
    const r = await makeReport(input());
    expect(await checkReport(r)).toEqual({ id: true, settings: true });
    expect(await checkReport({ ...r, scores: [{ label: 'AI', score: 0.1 }] })).toMatchObject({ id: false });
    expect(await checkReport({ ...r, settings: { ...r.settings, dtype: 'q4' } })).toMatchObject({ settings: false });
  });

  it('keeps the same ID with or without the text', async () => {
    const r = await makeReport(input());
    expect(await reportId({ ...r, text: { ...r.text, content: 'Some text — with “quotes”.' } })).toBe(r.id);
  });

  it('puts only the essentials in a link', async () => {
    const r = await makeReport(input({ scores: [{ label: 'Human', score: 0.000032855735241694726 }, { label: 'AI~x', score: 0.9999671442647583 }] }));
    expect(r.scores[0].score).toBe(0.0000328557);
    const token = linkToken({ ...r, text: { ...r.text, content: 'SECRET' } })!;
    expect(token.length).toBeLessThan(400);
    expect(token).not.toMatch(/SECRET|preprocess|nfkc|%/);
    expect(token).toContain('m=ddimmery/econ-ai-detector-v3');
    expect(isLinkToken('#' + token)).toBe(true);
    const back = fromLinkToken('#' + token);
    expect(back.settings.manifest).toBeUndefined();
    expect(back).toMatchObject({ id: r.id, settings_sha256: r.settings_sha256, config: r.config, scores: r.scores, created: r.created });
    expect(back.settings).toEqual({ ...r.settings, manifest: undefined });
    expect(back.text).toEqual({ sha256: r.text.sha256, chars: r.text.chars, windows: 1 });
    expect(back.verdict).toMatchObject({ label: 'AI', threshold: 0.5, positive: true, otherwise: 'Human' });
    expect(await checkReport(back)).toEqual({ id: true, settings: null });
  });

  it('rejects damaged links', async () => {
    const token = linkToken(await makeReport(input()))!;
    expect(isLinkToken('#model=o/n')).toBe(false);
    expect(() => fromLinkToken('h=nope')).toThrow(/damaged/);
    expect(() => fromLinkToken(token.replace(/&sc=[^&]*/g, ''))).toThrow(/damaged/);
    expect(() => fromLinkToken(token.replace(/d=webgpu/, 'd=cpu'))).toThrow(/damaged/);
  });

  it('leaves embedded models out of links', async () => {
    const r = await makeReport(input({ config: 'spec=' + 'x'.repeat(5000) }));
    expect(fromLinkToken(linkToken(r)!).config).toBe('');
  });
});

describe('scoring versions', () => {
  // Made by Loupette before reports recorded a scoring version.
  const old = JSON.parse(readFileSync(new URL('./report-v1.json', import.meta.url), 'utf8'));

  it('reads reports without one as version 1', async () => {
    const image = parseReport(JSON.stringify(old.report));
    expect(scoringOf(image)).toBe(1);
    expect(await checkReport(image)).toEqual({ id: true, settings: true });
    expect(linkToken(image)).toBe(old.link);
    const link = fromLinkToken(old.link);
    expect(scoringOf(link)).toBe(1);
    expect(await checkReport(link)).toEqual({ id: true, settings: null });
    // /verify compares a link's hash with the model description it finds today.
    expect(await settingsHash(settingsOf(parseManifest(old.report.settings.manifest), link.settings))).toBe(old.report.settings_sha256);
  });

  it('records the current version in images and links', async () => {
    const r = await makeReport(input());
    expect(scoringOf(parseReport(JSON.stringify(r)))).toBe(SCORING);
    const link = fromLinkToken(linkToken(r)!);
    expect(scoringOf(link)).toBe(SCORING);
    expect(await settingsHash(settingsOf(parseManifest(econAi), link.settings))).toBe(r.settings_sha256);
  });

  it('notices a changed version, and rejects a malformed one', async () => {
    const r = await makeReport(input());
    expect(await checkReport({ ...r, settings: { ...r.settings, scoring: undefined } })).toMatchObject({ settings: false });
    expect(() => parseReport(JSON.stringify({ ...r, settings: { ...r.settings, scoring: '2' } }))).toThrow(/damaged/);
    for (const e of ['0', '-1', '1.5', 'x', '']) expect(() => fromLinkToken(linkToken(r)!.replace(/&e=2/, `&e=${e}`))).toThrow(/damaged/);
  });
});

describe('PNG metadata', () => {
  it('computes CRC-32', () => {
    expect(crc32(new TextEncoder().encode('123456789'))).toBe(0xcbf43926);
  });

  it('round-trips a report through an iTXt chunk', async () => {
    const r = await makeReport(input());
    const json = JSON.stringify({ ...r, text: { ...r.text, content: 'Ünïcode ✓' } });
    const png = addPngText(PNG, PNG_KEYWORD, json);
    expect(png.length).toBeGreaterThan(PNG.length);
    expect(Array.from(png.subarray(-12, -4), (b) => String.fromCharCode(b)).join('')).toContain('IEND');
    expect(readPngText(PNG, PNG_KEYWORD)).toBeNull();
    const back = parseReport(readPngText(png, PNG_KEYWORD)!);
    expect(back.text.content).toBe('Ünïcode ✓');
    expect(await checkReport(back)).toEqual({ id: true, settings: true });
    expect(readPngText(png, 'other')).toBeNull();
    expect(() => addPngText(new Uint8Array(20), PNG_KEYWORD, 'x')).toThrow(/PNG/);
  });

  it('writes valid chunk CRCs', () => {
    const png = addPngText(PNG, PNG_KEYWORD, '{}');
    const view = new DataView(png.buffer);
    for (let off = 8; off < png.length; ) {
      const len = view.getUint32(off);
      expect(view.getUint32(off + 8 + len)).toBe(crc32(png.subarray(off + 4, off + 8 + len)));
      off += 12 + len;
    }
  });
});

describe('pins', () => {
  it('finds Hub refs in model IDs and URLs', () => {
    const w = parseManifest(wizard, 'https://huggingface.co/ddimmery/wizard-boxer-v3/resolve/main/loupette.json');
    const { refs, unpinned } = hubRefs(w);
    expect(unpinned).toEqual([]);
    expect(refs.map((r) => `${r.repo}@${r.rev}`)).toContain('ddimmery/wizard-boxer-v3@main');
    expect(hubRefs(parseManifest({ model: 'o/n', revision: 'v2' })).refs).toEqual([{ repo: 'o/n', rev: 'v2' }]);
    expect(hubRefs(parseManifest({ model: 'https://x.org/m/' }))).toEqual({ refs: [], unpinned: ['https://x.org/m/'] });
  });

  it('rewrites the manifest to load commits', () => {
    const m = parseManifest({ model: 'https://huggingface.co/o/n/resolve/main/onnx/', head: 'https://huggingface.co/o/h/resolve/v1/head.safetensors' });
    const p = pinManifest(m, { 'o/n@main': SHA, 'o/h@v1': SHA2 });
    expect(p.model).toBe(`https://huggingface.co/o/n/resolve/${SHA}/onnx/`);
    expect(p.head!.weights).toBe(`https://huggingface.co/o/h/resolve/${SHA2}/head.safetensors`);
    expect(m.model).toContain('/main/');
    expect(modelCommit(m, { 'o/n@main': SHA })).toBe(SHA);
    const id = pinManifest(parseManifest({ model: 'o/n' }), { 'o/n@main': SHA });
    expect(id).toEqual({ model: 'o/n', revision: SHA });
    expect(pinManifest(parseManifest({ model: 'o/n' }), {})).toEqual({ model: 'o/n' });
  });

  it('asks Hugging Face for commits, and falls back to the last answer', async () => {
    const store = new Map<string, string>();
    vi.stubGlobal('localStorage', { getItem: (k: string) => store.get(k) ?? null, setItem: (k: string, v: string) => store.set(k, v) });
    const ok = vi.fn(async () => new Response(JSON.stringify({ sha: SHA })));
    const refs = [{ repo: 'o/n', rev: 'main' }, { repo: 'o/c', rev: SHA2 }];
    expect(await resolvePins(refs, ok as unknown as typeof fetch)).toEqual({ pins: { 'o/n@main': SHA, [`o/c@${SHA2}`]: SHA2 }, unpinned: [] });
    expect(ok).toHaveBeenCalledTimes(1);
    expect(String((ok.mock.calls[0] as unknown[])[0])).toBe('https://huggingface.co/api/models/o/n/revision/main');
    const offline = (async () => {
      throw new TypeError('Failed to fetch');
    }) as unknown as typeof fetch;
    expect(await resolvePins([{ repo: 'o/n', rev: 'main' }, { repo: 'o/x', rev: 'main' }], offline)).toEqual({ pins: { 'o/n@main': SHA }, unpinned: ['o/x@main'] });
    vi.unstubAllGlobals();
  });
});

import { readFileSync } from 'node:fs';
import { PreTrainedTokenizer } from '@huggingface/transformers';
import { afterEach, describe, expect, it, vi } from 'vitest';
import { fromFragment, toFragment } from '../src/lib/config';
import { activate, applyLayers, pickLayers, pool } from '../src/lib/head';
import { compact, parseManifest } from '../src/lib/manifest';
import { SafetensorsFile } from '../src/lib/safetensors';
import { configUrl, plan, resolveSource } from '../src/lib/source';
import { aggregate, decide, focusLabel, preprocess, windows } from '../src/lib/text';
import { closingTokens, keepClosingTokens } from '../src/lib/tokens';

const wizard = JSON.parse(readFileSync(new URL('../examples/wizard-boxer/loupette.json', import.meta.url), 'utf8'));
const econAi = JSON.parse(readFileSync(new URL('../examples/econ-ai-detector/loupette.json', import.meta.url), 'utf8'));

describe('manifest', () => {
  it('resolves relative URLs against the manifest', () => {
    const m = parseManifest({ ...wizard, model: './', head: 'head.safetensors' }, 'https://huggingface.co/o/n/resolve/main/loupette.json');
    expect(m.model).toBe('https://huggingface.co/o/n/resolve/main/');
    expect(m.head!.weights).toBe('https://huggingface.co/o/n/resolve/main/head.safetensors');
    expect(m.window).toEqual({ words: 300, stride: 250, min_tail: 80, aggregate: 'second' });
  });

  it('reads the credit fields', () => {
    const m = parseManifest(wizard, 'https://x.org/');
    expect(m).toMatchObject({ author: 'Benjamin Recht', homepage: 'https://github.com/benjamin-recht/wizard-boxer' });
    expect(() => parseManifest({ homepage: '../page' }, 'https://x.org/a/loupette.json')).toThrow(/homepage/);
  });

  it('keeps Hub IDs and defaults the model to the manifest folder', () => {
    expect(parseManifest({ model: 'owner/name' }, 'https://x.org/a/loupette.json').model).toBe('owner/name');
    expect(parseManifest({}, 'https://x.org/a/loupette.json').model).toBe('https://x.org/a/');
  });

  it('rejects relative paths without a base, and bad values', () => {
    expect(() => parseManifest({ model: 'o/n', head: { weights: 'head.safetensors' } })).toThrow(/relative path/);
    expect(() => parseManifest({ model: 'o/n', dtype: 'int3' })).toThrow(/dtype/);
    expect(() => parseManifest({ model: 'o/n', preprocess: [['(', 'x']] })).toThrow(/preprocess\[0\]/);
    expect(() => parseManifest({ model: 'o/n', preprocess: ['smart_quotes'] })).toThrow(/not a step.*straight_quotes/);
  });

  it('accepts and writes the short forms', () => {
    const m = parseManifest({ model: 'o/n', head: 'https://x.org/h.safetensors', decision: { label: 'AI', threshold: 0.7 } });
    expect(m.head).toEqual({ weights: 'https://x.org/h.safetensors' });
    expect(m.decision).toEqual({ label: 'AI', thresholds: { '0.7': 0.7 } });
    expect(compact(m)).toEqual({ model: 'o/n', head: 'https://x.org/h.safetensors', decision: { label: 'AI', threshold: 0.7 } });
    expect(parseManifest({ model: 'o/n', preprocess: [' NFKC '] }).preprocess).toEqual(['nfkc']);
  });
});

describe('links', () => {
  it('keeps old #model= links working', () => {
    expect(fromFragment('#model=Xenova/toxic-bert&dtype=q8')).toMatchObject({ source: 'Xenova/toxic-bert', dtype: 'q8', device: 'auto' });
  });

  it('round-trips sources and options', () => {
    const c = fromFragment('#model=github.com/benjamin-recht/wizard-boxer')!;
    expect(c.source).toBe('https://github.com/benjamin-recht/wizard-boxer');
    expect(toFragment(c)).toBe('model=https://github.com/benjamin-recht/wizard-boxer');
    expect(fromFragment('#' + toFragment({ source: 'o/n', name: 'X', device: 'wasm', dtype: 'auto' }))).toEqual({ source: 'o/n', name: 'X', device: 'wasm', dtype: 'auto' });
    expect(fromFragment('#spec=abc')).toBeNull();
  });
});

describe('discovery', () => {
  it('maps Hub IDs and URLs', () => {
    expect(plan('o/n')).toEqual({ manifest: 'https://huggingface.co/o/n/resolve/main/loupette.json', fallback: { model: 'o/n' } });
    expect(plan('https://huggingface.co/o/n/tree/v2')).toMatchObject({
      manifest: 'https://huggingface.co/o/n/resolve/v2/loupette.json',
      fallback: { model: 'o/n', revision: 'v2' },
    });
  });

  it('reads GitHub repos through raw.githubusercontent.com', () => {
    expect(plan('github.com/benjamin-recht/wizard-boxer').manifest).toBe(
      'https://raw.githubusercontent.com/benjamin-recht/wizard-boxer/HEAD/loupette.json',
    );
    expect(plan('https://github.com/a/b/tree/main/standalone').manifest).toBe('https://raw.githubusercontent.com/a/b/main/standalone/loupette.json');
    expect(plan('https://github.com/a/b/blob/dev/models/x.json')).toEqual({ manifest: 'https://raw.githubusercontent.com/a/b/dev/models/x.json' });
  });

  it('reads gists through gist.githubusercontent.com', () => {
    const root = 'https://gist.githubusercontent.com/you/1a2b3c/raw';
    expect(plan('gist.github.com/you/1a2b3c')).toEqual({ manifest: `${root}/loupette.json`, also: [root] });
    const rev = 'f'.repeat(40);
    expect(plan(`https://gist.github.com/you/1a2b3c/${rev}`).manifest).toBe(`${root}/${rev}/loupette.json`);
    expect(plan(`${root}/${rev}/detector.json`)).toEqual({ manifest: `${root}/${rev}/detector.json` });
    expect(plan(root)).toEqual({ manifest: `${root}/loupette.json`, also: [root] });
    expect(() => plan('https://gist.github.com/1a2b3c')).toThrow(/owner's name.*gist\.github\.com\/<user>\/1a2b3c/);
  });

  it('treats other URLs as a manifest or a folder', () => {
    expect(plan('https://x.org/m.json')).toEqual({ manifest: 'https://x.org/m.json' });
    expect(configUrl({ model: 'o/n' })).toBe('https://huggingface.co/o/n/resolve/main/config.json');
    expect(configUrl({ model: 'o/n', revision: 'v2' })).toBe('https://huggingface.co/o/n/resolve/v2/config.json');
    expect(configUrl({ model: 'https://x.org/models/a/' })).toBe('https://x.org/models/a/config.json');
    expect(plan('https://x.org/models/a/')).toEqual({ manifest: 'https://x.org/models/a/loupette.json', fallback: { model: 'https://x.org/models/a' } });
  });
});

describe('resolveSource', () => {
  afterEach(() => vi.unstubAllGlobals());
  const stub = (status: (url: string) => number) =>
    vi.stubGlobal('fetch', async (url: string) => new Response(status(url) === 200 ? '{}' : null, { status: status(url) }));

  it('explains a repo with neither loupette.json nor config.json', async () => {
    stub(() => 404);
    await expect(resolveSource('o/n')).rejects.toThrow(/nothing at o\/n that Loupette can run/);
    stub(() => 401);
    await expect(resolveSource('o/n')).rejects.toThrow(/doesn't exist on Hugging Face, or is private/);
  });

  it("reads a gist's only file when it isn't named loupette.json", async () => {
    vi.stubGlobal('caches', undefined);
    vi.stubGlobal('fetch', async (url: string) =>
      url.endsWith('/raw') ? new Response('{"model": "o/n", "name": "From a gist"}', { status: 200 }) : new Response(null, { status: 404 }),
    );
    const r = await resolveSource('gist.github.com/you/1a2b3c');
    expect(r).toEqual({ manifest: { model: 'o/n', name: 'From a gist' }, from: 'https://gist.githubusercontent.com/you/1a2b3c/raw' });
  });

  it('falls back to a bare model that has a config.json', async () => {
    stub((url) => (url.endsWith('config.json') ? 200 : 404));
    await expect(resolveSource('o/n')).resolves.toEqual({ manifest: { model: 'o/n' } });
  });
});

describe('text', () => {
  const pre = parseManifest(wizard, 'https://x.org/').preprocess;

  it("matches wizard-boxer's normalize_text", () => {
    // Expected output from wizard-boxer v3's Python normalize_text(mask_digits=True, collapse_whitespace=True).
    const raw =
      'See [this](_URL_3_) at 11:40.\r\nIt cost $1,250.50 ``ok\'\' “quoted” it’s\n\n\n\nend.Next ＡＢ ٣\ninfor-\n  mation, a claim.12 Then "x".3 more';
    expect(preprocess(raw, pre)).toBe('See this at 0:0. It cost $0 "ok" "quoted" it\'s end. Next AB 0 information, a claim. Then "x". more');
  });

  it('runs the other named steps and makes rules Unicode-aware', () => {
    expect(preprocess('  See HTTPS://x.org/a?b and  http://y.io\t now ', ['strip_urls', 'collapse_whitespace', 'lowercase'])).toBe(
      'see and now',
    );
    expect(preprocess('Ça va', [['\\p{Lu}', '_']])).toBe('_a va');
    expect(preprocess('a\\-b', [['\\-', '+']])).toBe('a\\+b'); // only valid without the u flag
  });

  it('windows like wizard-boxer', () => {
    const text = Array.from({ length: 425 }, (_, i) => `w${i}`).join(' ');
    const w = windows(text, { words: 300, stride: 250, min_tail: 80 });
    expect(w.map((s) => s.split(' ').length)).toEqual([300, 175]);
    expect(windows(text.split(' ').slice(0, 380).join(' '), { words: 300, stride: 250, min_tail: 80 })).toHaveLength(1);
  });

  it("matches econ-ai-detector's normalize and windows", () => {
    const econ = parseManifest(econAi, 'https://x.org/');
    // Expected output from econ-ai-detector's Python preprocess.normalize.
    const raw = "It cost $1,250.50 in 2019—about 3.5% “more” than it’s ``worth''\r\n\n\tthe eﬃcient ﬁrm − – x ٣ ＡＢ  end ";
    expect(preprocess(raw, econ.preprocess)).toBe('It cost $0 in 0-about 0% "more" than it\'s ``worth\'\' the efficient firm - - x 0 AB end');
    // Window sizes from its Python preprocess.windows on each example.
    const sizes = econ.examples!.map((e) => windows(preprocess(e.text, econ.preprocess), econ.window).map((w) => w.split(' ').length));
    expect(sizes).toEqual([[250, 176], [167], [250, 131], [250, 250, 250]]);
  });

  it('picks whole rows for second and max when there is a focus label', () => {
    const rows = [[0.1, 0.9], [0.01, 0.99], [0.5, 0.5]];
    expect(aggregate(rows, { words: 1, aggregate: 'second' }, 1)).toEqual([0.1, 0.9]);
    expect(aggregate(rows, { words: 1, aggregate: 'max' }, 1)).toEqual([0.01, 0.99]);
    expect(aggregate(rows, { words: 1 })[1]).toBeCloseTo(0.79667, 4);
    expect(focusLabel(parseManifest(wizard, 'https://x.org/'), ['Human', 'AI'])).toBe(1);
  });

  it('decides against the named threshold', () => {
    const m = parseManifest(wizard, 'https://x.org/');
    expect(decide(m, ['Human', 'AI'], [0.1, 0.9])).toMatchObject({ positive: true, point: '1 in 1,000 false positives' });
    expect(decide(m, ['Human', 'AI'], [0.3, 0.7])).toMatchObject({ positive: false, otherwise: 'Human' });
    expect(decide(m, ['Human', 'AI'], [0.1, 0.9], '1 in 10,000 false positives')).toMatchObject({ positive: false, otherwise: 'Human' });
  });
});

describe('head', () => {
  it('pools, applies layers and activates', () => {
    const hidden = new Float32Array([1, 2, 3, 4, 100, 100]); // 1 text, 3 tokens, dim 2; last token is padding
    const [v] = pool(hidden, [1, 1, 0], [1, 3, 2], 'mean');
    expect(Array.from(v)).toEqual([2, 3]);
    expect(Array.from(pool(hidden, [1, 1, 0], [1, 3, 2], 'cls')[0])).toEqual([1, 2]);
    const y = applyLayers(v, [{ w: new Float32Array([1, -1]), b: new Float32Array([0.5]), out: 1, in: 2, activation: 'none' }]);
    expect(y[0]).toBeCloseTo(-0.5);
    const [neg, pos] = activate(y, 'sigmoid');
    expect(neg + pos).toBeCloseTo(1);
    expect(activate([0, Math.log(3)], 'softmax')[1]).toBeCloseTo(0.75);
  });
});

describe('safetensors', () => {
  function file(): Uint8Array {
    const head = new Float32Array([1, 2, 3]);
    const emb = new Uint16Array([0x3c00, 0xc000, 0x3c00, 0xc000, 0, 0]); // fp16 [6, 1] (1, -2, ...)
    const header = JSON.stringify({
      __metadata__: { format: 'pt' },
      'encoder.emb': { dtype: 'F16', shape: [3, 2], data_offsets: [0, 12] },
      'head.weight': { dtype: 'F32', shape: [1, 2], data_offsets: [12, 20] },
      'head.bias': { dtype: 'F32', shape: [1], data_offsets: [20, 24] },
    });
    const h = new TextEncoder().encode(header);
    const out = new Uint8Array(8 + h.length + 24);
    new DataView(out.buffer).setBigUint64(0, BigInt(h.length), true);
    out.set(h, 8);
    out.set(new Uint8Array(emb.buffer), 8 + h.length);
    out.set(new Uint8Array(head.buffer), 8 + h.length + 12);
    return out;
  }

  for (const ranges of [true, false]) {
    it(`reads named tensors ${ranges ? 'with' : 'without'} Range support`, async () => {
      const bytes = file();
      const requests: string[] = [];
      const fake = async (_: string, init?: RequestInit) => {
        const r = (init?.headers as Record<string, string>)?.Range ?? '';
        requests.push(r);
        const m = /bytes=(\d+)-(\d+)/.exec(r);
        if (!ranges || !m) return new Response(bytes.slice(), { status: 200 });
        return new Response(bytes.slice(+m[1], Math.min(+m[2] + 1, bytes.length)), { status: 206 });
      };
      const f = await SafetensorsFile.open('https://x.org/c.safetensors', fake);
      const layers = pickLayers(f, { weights: '' }, 2);
      expect(layers).toEqual([{ weight: 'head.weight', bias: 'head.bias' }]);
      expect(Array.from((await f.read('head.weight')).data)).toEqual([1, 2]);
      expect(Array.from((await f.read('encoder.emb')).data)).toEqual([1, -2, 1, -2, 0, 0]);
      expect(requests).toHaveLength(ranges ? 3 : 1);
    });
  }
});

describe('tokenizer normalizers', () => {
  // Configs and expected outputs generated with the Python tokenizers library (0.22).
  const vectors = JSON.parse(readFileSync(new URL('./normalizers.json', import.meta.url), 'utf8'));

  for (const [name, { config, expected }] of Object.entries<{ config: object; expected: string }>(vectors.cases)) {
    it(`matches Python tokenizers: ${name}`, () => {
      const m = parseManifest({ model: 'o/n', preprocess: [config] });
      // preprocess() trims its result.
      expect(preprocess(vectors.text, m.preprocess)).toBe(expected.trim());
    });
  }

  it('accepts a normalizer block pasted from tokenizer.json, mixed with steps', () => {
    const m = parseManifest({ model: 'o/n', preprocess: vectors.cases.sequence.config });
    expect(m.preprocess).toHaveLength(1);
    const mixed = parseManifest({ model: 'o/n', preprocess: ['straight_quotes', { type: 'Lowercase' }, ['\\s+', ' ']] });
    expect(preprocess('“A”\n\nB', mixed.preprocess)).toBe('"a" b');
  });

  it('rejects malformed normalizers', () => {
    expect(() => parseManifest({ model: 'o/n', preprocess: [{ type: 'Lowercse' }] })).toThrow(/needs a "type"/);
    expect(() => parseManifest({ model: 'o/n', preprocess: [{ type: 'Replace', pattern: {}, content: '' }] })).toThrow(/String" or "Regex/);
  });
});

describe('truncation', () => {
  // Tokenizers and token IDs generated with Python transformers: one batch of
  // texts over, at and under the limit.
  const vectors = JSON.parse(readFileSync(new URL('./truncation.json', import.meta.url), 'utf8'));
  const closing: Record<string, number[]> = { 'two closing tokens': [3, 4], 'opening token only': [], 'no special tokens': [] };

  for (const [name, c] of Object.entries<{ tokenizer: object; config: object; input_ids: number[][]; attention_mask: number[][] }>(vectors.cases)) {
    it(`matches Python transformers: ${name}`, () => {
      const tokenizer = new PreTrainedTokenizer(c.tokenizer, c.config);
      expect(closingTokens(tokenizer)).toEqual(closing[name] ?? [3]);
      const enc = tokenizer(vectors.texts, { padding: true, truncation: true, max_length: vectors.max_length });
      keepClosingTokens(enc, closingTokens(tokenizer));
      const rows = (t: { tolist(): bigint[][] }) => t.tolist().map((r) => r.map(Number));
      expect(rows(enc.input_ids)).toEqual(c.input_ids);
      expect(rows(enc.attention_mask)).toEqual(c.attention_mask);
    });
  }
});

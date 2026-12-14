import { readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import { compare, lint, parseJson, probe, readManifest } from '../src/lib/check';
import { parseManifest } from '../src/lib/manifest';

const econAi = JSON.parse(readFileSync(new URL('../examples/econ-ai-detector/loupette.json', import.meta.url), 'utf8'));
const levels = (fs: { level: string; text: string }[], level: string) => fs.filter((f) => f.level === level).map((f) => f.text);

describe('check', () => {
  it('says where a JSON syntax error is', () => {
    const r = parseJson('{\n  "model": "o/n",\n}');
    expect('error' in r && r.error).toMatch(/line 3/);
  });

  it('reports manifest errors as findings', () => {
    const r = readManifest({ model: 'o/n', label: ['a'] });
    expect('error' in r && r.error.text).toMatch(/unknown field "label".*"labels"/);
  });

  it('passes the econ-ai-detector example with no errors or warnings', () => {
    const fs = lint(parseManifest(econAi, 'https://x.org/loupette.json'));
    expect(levels(fs, 'error')).toEqual([]);
    expect(levels(fs, 'warn')).toEqual([]);
  });

  it('catches labels that do not line up', () => {
    const m = parseManifest({
      model: 'o/n',
      labels: ['Human', 'AI'],
      decision: { label: 'ai', threshold: 0.5 },
      examples: [{ text: 'x', expect: { Machine: 1 } }],
    });
    const errors = levels(lint(m), 'error');
    expect(errors.some((t) => /decision.label "ai"/.test(t))).toBe(true);
    expect(errors.some((t) => /examples\[0\].expect names "Machine"/.test(t))).toBe(true);
  });

  it('warns about missing reference scores, unchecked windows and precision', () => {
    const m = parseManifest({ model: 'o/n', window: { words: 10 }, decision: { label: 'AI', threshold: 0.5 }, examples: [{ text: 'short', expect: { AI: 1 } }] });
    const warns = levels(lint(m), 'warn').join('\n');
    expect(warns).toMatch(/longer than 10 words/);
    expect(warns).toMatch(/fp32/);
    expect(levels(lint(parseManifest({ model: 'o/n' })), 'warn').join()).toMatch(/No examples/);
  });

  it('rejects a gist manifest whose model is the gist itself', () => {
    const from = 'https://gist.githubusercontent.com/you/1a2b3c/raw/loupette.json';
    const m = parseManifest({}, from);
    expect(levels(lint(m, from), 'error').join()).toMatch(/points into the gist/);
  });

  it('checks the model folder and its outputs', async () => {
    const files: Record<string, unknown> = {
      'config.json': { architectures: ['RobertaForSequenceClassification'], id2label: { 0: 'Human', 1: 'AI' } },
      'tokenizer.json': {},
      'onnx/model.onnx': {},
    };
    const fake = (async (url: string) => {
      const f = Object.keys(files).find((k) => url.endsWith('/' + k));
      return f ? new Response(JSON.stringify(files[f]), { status: 200 }) : new Response(null, { status: 404 });
    }) as typeof fetch;
    const orig = globalThis.fetch;
    globalThis.fetch = fake;
    try {
      const good = await probe(parseManifest({ model: 'o/n', labels: ['Human', 'AI'], dtype: 'fp32' }), fake);
      expect(levels(good, 'error')).toEqual([]);
      expect(levels(good, 'ok').join()).toMatch(/RobertaForSequenceClassification/);
      const bad = await probe(parseManifest({ model: 'o/n', labels: ['a', 'b', 'c'], dtype: 'q8' }), fake);
      expect(levels(bad, 'error').join('\n')).toMatch(/missing onnx\/model_quantized.onnx[\s\S]*2 outputs, but "labels" lists 3/);
    } finally {
      globalThis.fetch = orig;
    }
  });

  it('compares scores with the reference', () => {
    expect(compare({ AI: 0.9 }, [{ label: 'AI', score: 0.905 }])).toEqual({ maxDiff: expect.closeTo(0.005), missing: [] });
    expect(compare({ Bot: 0.9 }, [{ label: 'AI', score: 0.9 }]).missing).toEqual(['Bot']);
  });
});

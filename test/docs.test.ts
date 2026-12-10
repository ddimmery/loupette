import { readFileSync } from 'node:fs';
import Ajv2020 from 'ajv/dist/2020';
import { describe, expect, it } from 'vitest';
import {
  ACTIVATIONS, AGGREGATES, DTYPES, NORMALIZER_TYPES, OUTPUTS, POOLINGS, STEPS, parseManifest,
} from '../src/lib/manifest';

const schema = JSON.parse(readFileSync('public/loupette.schema.json', 'utf8'));
const validate = new Ajv2020({ strict: false }).compile(schema);
const guide = readFileSync('docs/loupette-json.md', 'utf8');
const base = 'https://example.com/m/loupette.json';

// Every complete manifest in the guide: ```json blocks holding an object.
const blocks = [...guide.matchAll(/```json\n([\s\S]*?)```/g)]
  .map((m) => m[1].trim())
  .filter((s) => s.startsWith('{'));

describe('guide and schema', () => {
  it('has complete examples', () => expect(blocks.length).toBeGreaterThanOrEqual(4));

  it.each(blocks.map((b, i) => [i, b]))('example %i parses and validates', (_, block) => {
    const json = JSON.parse(block as string);
    expect(() => parseManifest(json, base)).not.toThrow();
    expect(validate(json), JSON.stringify(validate.errors)).toBe(true);
  });

  it('validates the wizard-boxer example', () => {
    const json = JSON.parse(readFileSync('examples/wizard-boxer/loupette.json', 'utf8'));
    expect(validate(json), JSON.stringify(validate.errors)).toBe(true);
    expect(() => parseManifest(json, base)).not.toThrow();
  });

  it('lists the same values as the code', () => {
    const p = schema.properties;
    const head = p.head.oneOf[1].properties;
    expect(p.dtype.enum).toEqual([...DTYPES]);
    expect(head.pooling.enum).toEqual([...POOLINGS]);
    expect(head.output.enum).toEqual([...OUTPUTS]);
    expect(head.layers.items.properties.activation.enum).toEqual([...ACTIVATIONS]);
    expect(p.window.properties.aggregate.enum).toEqual([...AGGREGATES]);
    expect(schema.$defs.step.oneOf[0].enum).toEqual(Object.keys(STEPS));
    expect(schema.$defs.normalizer.properties.type.enum).toEqual([...NORMALIZER_TYPES]);
  });

  it('agrees with the parser on unknown fields', () => {
    const bad = { model: 'a/b', label: ['x'] };
    expect(validate(bad)).toBe(false);
    expect(() => parseManifest(bad)).toThrow(/Did you mean "labels"/);
    expect(() => parseManifest({ model: 'a/b', head: { weights: 'h.safetensors', pool: 'cls' } }, base)).toThrow(/pool/);
    expect(() => parseManifest({ $schema: schema.$id, $comment: 'hi', model: 'a/b' })).not.toThrow();
  });
});

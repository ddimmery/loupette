// Copies the ONNX Runtime WebAssembly builds that transformers.js needs into
// public/ort/<version>/, so they are served from this site rather than a CDN.
//
// Cloudflare Pages rejects files over 25 MiB and the WebGPU build is ~27 MB,
// so each .wasm is split into parts; the worker fetches and joins them (see
// src/lib/worker.ts). public/ort/manifest.json lists what was written.
import { copyFileSync, existsSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { createRequire } from 'node:module';
import { dirname, join } from 'node:path';

const PART_BYTES = 20 * 1024 * 1024;
const VARIANTS = ['ort-wasm-simd-threaded', 'ort-wasm-simd-threaded.asyncify'];

const require = createRequire(import.meta.url);
const fromTransformers = createRequire(require.resolve('@huggingface/transformers'));
let root = dirname(fromTransformers.resolve('onnxruntime-web'));
while (!existsSync(join(root, 'package.json'))) root = dirname(root);
const { version } = JSON.parse(readFileSync(join(root, 'package.json'), 'utf8'));
const dist = join(root, 'dist');

const outRoot = new URL('../public/ort/', import.meta.url).pathname;
const out = join(outRoot, version);
rmSync(outRoot, { recursive: true, force: true });
mkdirSync(out, { recursive: true });

const manifest = { version, variants: {} };
for (const name of VARIANTS) {
  copyFileSync(join(dist, `${name}.mjs`), join(out, `${name}.mjs`));
  const wasm = readFileSync(join(dist, `${name}.wasm`));
  const parts = [];
  for (let i = 0, off = 0; off < wasm.length; i++, off += PART_BYTES) {
    const file = `${name}.wasm.${i}`;
    writeFileSync(join(out, file), wasm.subarray(off, off + PART_BYTES));
    parts.push(`/ort/${version}/${file}`);
  }
  manifest.variants[name] = { mjs: `/ort/${version}/${name}.mjs`, parts, bytes: wasm.length };
}
writeFileSync(join(outRoot, 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log(`copy-ort: onnxruntime-web ${version} -> public/ort/`);

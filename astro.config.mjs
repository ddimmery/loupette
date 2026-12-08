// @ts-check
import { defineConfig } from 'astro/config';

export default defineConfig({
  site: 'https://loupette.pages.dev',
  output: 'static',
  // /run rather than /run/: links read cleaner and Cloudflare Pages serves
  // run.html at /run without a redirect.
  trailingSlash: 'never',
  build: { format: 'file', inlineStylesheets: 'always' },
  vite: {
    resolve: {
      // onnxruntime-web otherwise bundles its 27 MB WebGPU .wasm into _astro/,
      // over Cloudflare Pages' 25 MiB file limit. With this condition it loads
      // the runtime we self-host in public/ort/ (see scripts/copy-ort.mjs).
      // The rest is Vite's default client conditions.
      conditions: ['onnxruntime-web-use-extern-wasm', 'module', 'browser', 'development|production'],
    },
    worker: { format: 'es' },
    optimizeDeps: { exclude: ['@huggingface/transformers'] },
  },
});

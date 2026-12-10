// @ts-check
import { execSync } from 'node:child_process';
import { defineConfig } from 'astro/config';

// The build that made a report, recorded in it: the deploy's commit, else git's.
function commit() {
  const env = process.env.CF_PAGES_COMMIT_SHA || process.env.GITHUB_SHA;
  if (env) return env.slice(0, 12);
  try {
    return execSync('git rev-parse --short=12 HEAD', { stdio: ['ignore', 'pipe', 'ignore'] }).toString().trim();
  } catch {
    return 'dev';
  }
}

export default defineConfig({
  site: 'https://loupette.pages.dev',
  output: 'static',
  // /run rather than /run/: links read cleaner and Cloudflare Pages serves
  // run.html at /run without a redirect.
  trailingSlash: 'never',
  build: { format: 'file', inlineStylesheets: 'always' },
  vite: {
    define: { __LOUPETTE_COMMIT__: JSON.stringify(commit()) },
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

# Loupette

Run text classifiers entirely in your browser. Text never leaves the device:
the model is downloaded once, cached locally, and runs on WebGPU, falling back
to WebAssembly where WebGPU isn't available.

Loupette ships no classifier and hosts no weights. It opens any model exported
as ONNX weights plus a tokenizer, from any CORS-enabled host or the Hugging
Face Hub.

## Using it

- **Home page.** Enter a model URL or Hugging Face ID. Recently opened
  configurations are kept in `localStorage`.
- **Shared links.** `/run#model=…` opens straight to a text box. The whole
  configuration lives in the URL fragment, which browsers never send to a server.

| Parameter | Values                                   | Default |
| --------- | ---------------------------------------- | ------- |
| `model`   | folder URL, or Hugging Face `owner/name` | —       |
| `name`    | display name                             | derived |
| `device`  | `auto`, `webgpu`, `wasm`                 | `auto`  |
| `dtype`   | `auto`, `fp32`, `fp16`, `q8`, `q4`       | `auto`  |

A model folder follows the [transformers.js](https://huggingface.co/docs/transformers.js)
layout: `config.json` (with `id2label`), `tokenizer.json`,
`tokenizer_config.json`, and `onnx/model.onnx`. Quantized variants use
transformers.js suffixes (`onnx/model_quantized.onnx` for `q8`,
`model_fp16.onnx`, `model_q4.onnx`). Setting
`"problem_type": "multi_label_classification"` in `config.json` gives
independent sigmoid scores instead of a softmax. The host must send CORS
headers.

## Development

Requires Node 22.

```sh
npm install
npm run dev      # http://localhost:4321
npm run build    # static site in dist/
npm run check    # astro check
```

## How it fits together

```
src/lib/config.ts      configuration <-> URL fragment
src/lib/recent.ts      recently used configurations (localStorage)
src/lib/worker.ts      transformers.js pipeline in a Web Worker
src/lib/classifier.ts  page-side handle on the worker
src/pages/index.astro  home: open a model, recents
src/pages/run.astro    the classifier view shared links land on
scripts/copy-ort.mjs   self-hosts ONNX Runtime wasm under public/ort/
scripts/build-sw.mjs   writes dist/sw.js (offline app shell)
```

- **No third parties.** ONNX Runtime is served from this site, not a CDN.
  Cloudflare Pages caps files at 25 MiB and the WebGPU runtime is ~27 MB, so
  `copy-ort.mjs` splits each `.wasm` into parts, and the worker joins them.
  The `onnxruntime-web-use-extern-wasm` resolve condition in
  `astro.config.mjs` stops Vite from bundling a second copy.
- **Caching.** transformers.js stores model files in the Cache API. The
  service worker precaches the app shell and caches the runtime on first use,
  so everything works offline after the first visit.
- **Threads.** `public/_headers` sets COOP/COEP (`credentialless`), which
  enables multi-threaded WebAssembly while still allowing CORS fetches of
  weights from any host.

## Deploy

Static output on Cloudflare Pages. `.github/workflows/deploy.yml` builds on
every push and pull request and deploys `main`. It needs a Pages project named
`loupette` and two repository secrets: `CLOUDFLARE_API_TOKEN` (Pages: Edit)
and `CLOUDFLARE_ACCOUNT_ID`.

## Type

[MgOpen Cosmetica](https://tracker.debian.org/pkg/fonts-mgopen), a clone of
Optima, is used for all text. Its MgOpen license is permissive, in the style of
the Bitstream Vera license: use, redistribution and commercial use are allowed,
and modified glyphs must ship under another name. The files in
`src/assets/fonts/` are the upstream TTFs (Debian `fonts-mgopen` 1.1),
re-wrapped losslessly as woff2 with no glyph changes. The license is in
`src/assets/fonts/LICENSE-MgOpen.txt`.
[Monaspace Argon](https://github.com/githubnext/monaspace) (OFL 1.1, via
Fontsource) sets model URLs.

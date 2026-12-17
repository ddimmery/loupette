# Loupette

Run text classifiers entirely in your browser. Text never leaves the device:
the model is downloaded once, cached locally, and runs on WebGPU, falling back
to WebAssembly where WebGPU isn't available.

Loupette ships no classifier and hosts no weights. It opens ONNX models from
the Hugging Face Hub or any CORS-enabled host. These can be full
classifiers, or a base encoder with a small fine-tuned head in a
`.safetensors` file.

## Using it

- **A link.** `/run#model=owner/name` opens a Hugging Face text classifier
  straight to a text box. The configuration lives in the URL fragment,
  which browsers never send to a server.
- **A gist or repository.** Put a [`loupette.json`](docs/loupette-json.md) in
  a GitHub gist, or next to your code, and share
  `/run#model=gist.github.com/you/<id>` or `/run#model=github.com/you/repo`.
  A gist is enough to describe someone else's model on Hugging Face. It names the base model,
  the head weights, labels, text preprocessing, long-text windows, decision
  thresholds and reference examples.
- **An AI assistant.** Porting a model (converting it, translating its
  text cleanup, checking its scores) is work for a coding agent, so there is
  no form. [`/new`](https://loupette.org/new) explains the steps and gives
  a prompt that sends an agent to the guide; agents can also start at
  [`/llms.txt`](https://loupette.org/llms.txt).

[`/check`](https://loupette.org/check) checks a `loupette.json` by
address (`/check#model=…`) or pasted: its fields, the files it names, and
the examples' scores against their `expect` values. Loading errors on the
run page link to it.

| Parameter | Values                                                            | Default |
| --------- | ----------------------------------------------------------------- | ------- |
| `model`   | Hub ID, Hub, GitHub or gist URL, `loupette.json` URL, or folder URL | —     |
| `name`    | display name                                                      | derived |
| `device`  | `auto`, `webgpu`, `wasm`                                          | `auto`  |
| `dtype`   | `auto`, `fp32`, `fp16`, `q8`, `q4`                                | manifest's, else `auto` |

### Reports

After classifying, a thumbnail of the report image appears: click it to copy
the PNG, or use **Download**. The image records the result so others can
check it. It is drawn in the browser; nothing
is uploaded.

- **Text SHA-256**: the hash of the exact text classified (after trimming), the
  same as `printf '%s' "$TEXT" | sha256sum`. The text itself is in the image
  only if you tick **Include text**.
- **Settings SHA-256**: the hash of everything else that decides the scores:
  the manifest, the Hugging Face commit each file was loaded from, the device,
  the precision, the runtime versions and the scoring version. Branches like `main` are resolved to
  commits before loading (one request to the Hugging Face API, carrying only
  the repository name), so the reported commit is the one that ran.
- **Report ID**: 16 hex digits of a hash over both hashes, the scores, the time
  and the Loupette build.

The full report is embedded in the PNG as an `iTXt` chunk named
`loupette-report`; a QR code links to `/verify#…` with the essentials (never
the text) in the URL fragment. [`/verify`](https://loupette.org/verify)
opens either, checks the ID and the settings hash, hashes pasted text locally,
and can rerun the model at the pinned commit to reproduce the scores. Hashes of
short or guessable texts can be confirmed by guessing, so share a report of a
private text only with people who may know it.

The scoring version (`src/lib/scoring.ts`) goes up when a change to Loupette
gives different scores for the same model and text. `/verify` reproduces a
report with the version it was made with, so older reports keep working.

[docs/loupette-json.md](docs/loupette-json.md) is a step-by-step guide to
writing `loupette.json`, written to be followed by people and AI assistants
alike; the site serves it at `/docs/loupette-json.md`, with a JSON Schema at
`/loupette.schema.json` and an index at `/llms.txt`.
[examples/wizard-boxer](examples/wizard-boxer) is a worked example that
ports an existing Python detector (Wizard Boxer v3), cleanup and windows
included; open it at
<https://loupette.org/run#model=ddimmery/wizard-boxer-v3>.
[examples/econ-ai-detector](examples/econ-ai-detector) ports the neural
half of Paul Goldsmith-Pinkham's economics-paper detector, a plain
text-classification model with no separate head; open it at
<https://loupette.org/run#model=ddimmery/econ-ai-detector-v3>.

## Development

Requires Node 22.

```sh
npm install
npm run dev      # http://localhost:4321
npm run build    # static site in dist/
npm run check    # astro check
npm test         # unit tests (vitest)
```

## How it fits together

```
src/lib/manifest.ts    loupette.json format: validation
src/lib/check.ts       checks of a manifest, its files and its examples
src/lib/source.ts      input (Hub ID, GitHub repo, URL) -> manifest
src/lib/config.ts      configuration <-> URL fragment
src/lib/recent.ts      recently used configurations (localStorage)
src/lib/worker.ts      encoder/classifier in a Web Worker
src/lib/head.ts        pooling and linear head, run on the CPU
src/lib/safetensors.ts reads named tensors with HTTP range requests
src/lib/tokens.ts      truncation that keeps closing special tokens
src/lib/scoring.ts     scoring versions, for reproducing older reports
src/lib/text.ts        preprocessing, windows, aggregation, verdicts
src/lib/classifier.ts  page-side handle on the worker
src/lib/pin.ts         Hugging Face branches -> commits, for loading and reports
src/lib/report.ts      reports: hashes, /verify links, PNG metadata
src/lib/report-image.ts draws a report as a PNG card (canvas, QR code)
src/pages/index.astro  home: open a model, recents
src/pages/run.astro    the classifier view shared links land on
src/pages/new.astro    how to add a model, and a prompt for an agent
src/pages/check.astro  checks a loupette.json and runs its examples
src/pages/about.astro  about the project
src/pages/verify.astro checks a report image or link
tools/export.py        fine-tuned PyTorch checkpoint -> ONNX + head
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
and `CLOUDFLARE_ACCOUNT_ID`. The site is served at <https://loupette.org>, a custom
domain on that project.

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

## License

Apache License 2.0; see [LICENSE](LICENSE). The fonts keep their own licenses
(above), and each example model keeps its original license.

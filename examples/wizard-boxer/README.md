# Wizard Boxer in Loupette

[`loupette.json`](loupette.json) describes the v2 neural detector from
[benjamin-recht/wizard-boxer](https://github.com/benjamin-recht/wizard-boxer).
It reproduces `standalone/predict.py`:

- the same text normalization, including digit masking;
- 300-word windows with a 250-word stride, scored by the second-highest window;
- the saved operating points as selectable thresholds.

The three `examples` carry `predict.py --json` scores. In Chromium on
WebAssembly at fp32, Loupette matches them to four decimals (0.5888, 0.9999,
and 0.8953 over two windows).

The released checkpoint (`v2_r2_ft.safetensors`) fine-tunes all of
ModernBERT, so the browser needs it as ONNX. It is also on GitHub Releases,
which browsers can't download from because it sends no CORS headers. To
publish it:

```sh
uv run tools/export.py --backbone answerdotai/ModernBERT-base \
  --checkpoint v2_r2_ft.safetensors --out wizard-boxer-v2 \
  --labels Human,AI --max-length 512 --name "Wizard Boxer v2"
cp examples/wizard-boxer/loupette.json wizard-boxer-v2/
hf upload <you>/wizard-boxer-v2 wizard-boxer-v2
```

This takes about 30 seconds on a laptop CPU. Then:

- `https://loupette.pages.dev/run#model=<you>/wizard-boxer-v2` opens it.
- To link from the GitHub repo instead, commit a `loupette.json` there with
  `"model": "<you>/wizard-boxer-v2"` and
  `"head": {"weights": "https://huggingface.co/<you>/wizard-boxer-v2/resolve/main/head.safetensors"}`.
  `#model=github.com/benjamin-recht/wizard-boxer` then opens it.

The bag-of-words model (`--model bow`, a scikit-learn pipeline) can't run in
Loupette.

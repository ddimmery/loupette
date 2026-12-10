# Wizard Boxer in Loupette

[`loupette.json`](loupette.json) describes the v3 neural detector (release
v0.3.1, checkpoint `v3_r1_ft`) from
[benjamin-recht/wizard-boxer](https://github.com/benjamin-recht/wizard-boxer).
It reproduces `standalone/predict.py --version v3` (the default):

- the same text cleanup: NFKC, PDF fixes (rejoining words hyphenated across
  line breaks, dropping footnote numbers after punctuation), digit masking,
  and collapsing all whitespace to single spaces;
- 300-word windows with a 250-word stride, scored by the second-highest window;
- the saved operating points as selectable thresholds: `fpr_0.001` (0.87391,
  the default), `fpr_0.0001` (0.99909) and 0.5.

## Open it

`loupette.json` loads its weights from the first of these unofficial ONNX
conversions on Hugging Face. Each repo also holds its own manifest, so the
Hub ID alone opens it:

| Model | Hugging Face | Open in Loupette |
| --- | --- | --- |
| v3 (v0.3.1) | [ddimmery/wizard-boxer-v3](https://huggingface.co/ddimmery/wizard-boxer-v3) | <https://loupette.pages.dev/run#model=ddimmery/wizard-boxer-v3> |
| v2 (v0.2.0) | [ddimmery/wizard-boxer-v2](https://huggingface.co/ddimmery/wizard-boxer-v2) | <https://loupette.pages.dev/run#model=ddimmery/wizard-boxer-v2> |

The v3 bag-of-words model is mirrored unchanged at
[ddimmery/wizard-boxer-tfidf](https://huggingface.co/ddimmery/wizard-boxer-tfidf).
It is a scikit-learn pipeline, so it can't run in Loupette.

The weights are Benjamin Recht's, fine-tuned from ModernBERT-base (Apache
2.0); each repo carries the upstream `NOTICE`.

Because the manifest names the weights by absolute address, it works from
anywhere. This folder opens with
`#model=github.com/ddimmery/loupette/tree/main/examples/wizard-boxer`, and
committing the same file to the root of the upstream repo would make
`#model=github.com/benjamin-recht/wizard-boxer` open it.

## How they were made

The released checkpoints fine-tune all of ModernBERT, so the browser needs
them as ONNX. GitHub Releases sends no CORS headers, so browsers can't
download from it directly. Each Hugging Face repo was built like this
(about 30 seconds on a laptop CPU):

```sh
curl -LO https://github.com/benjamin-recht/wizard-boxer/releases/download/v0.3.1/v3_r1_ft.safetensors
uv run tools/export.py --backbone answerdotai/ModernBERT-base \
  --checkpoint v3_r1_ft.safetensors --out wizard-boxer-v3 \
  --labels Human,AI --max-length 512 --name "Wizard Boxer v3"
cp examples/wizard-boxer/loupette.json wizard-boxer-v3/  # or set "model": "./", "head": "head.safetensors"
hf upload <you>/wizard-boxer-v3 wizard-boxer-v3
```

For v2, use `v0.2.0/v2_r2_ft.safetensors` and the
[v2 manifest](https://huggingface.co/ddimmery/wizard-boxer-v2/blob/main/loupette.json).

## Reference scores

The three `examples` don't have `expect` scores for v3 yet. To add them, run
the reference implementation on each text and copy `p_ai` (as `"AI"`) and
`1 - p_ai` (as `"Human"`) into `expect`:

```sh
cd wizard-boxer/standalone
uv run predict.py --json --device cpu --file example.txt
```

With v2, Loupette matched `predict.py` to four decimals in Chromium on
WebAssembly at fp32.

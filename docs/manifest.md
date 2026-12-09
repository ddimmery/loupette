# Opening models in Loupette

There are three ways to open a model, from least to most setup:

1. **A link.** Paste a Hugging Face ID or URL on the home page, or share
   `https://loupette.pages.dev/run#model=owner/name`. Any
   [transformers.js](https://huggingface.co/docs/transformers.js) text
   classifier opens like this with no changes.
2. **A repository with a `loupette.json`.** Commit a manifest to a GitHub
   repository or Hugging Face model repo and share
   `/run#model=github.com/you/repo` (or `#model=you/name`). The link stays
   short, and changes to the manifest reach everyone who uses it.
3. **The form.** [`/new`](https://loupette.pages.dev/new) builds the same
   manifest from a few fields and gives you a link with the manifest embedded
   in it (`/run#spec=…`), plus the `loupette.json` to commit if you want
   option 2.

## What `#model=` accepts

| Input                                   | Looks for                                                         | Without a manifest           |
| --------------------------------------- | ----------------------------------------------------------------- | ---------------------------- |
| `owner/name`                            | `huggingface.co/owner/name/resolve/main/loupette.json`            | the Hub model itself         |
| `huggingface.co/owner/name/tree/rev`    | `…/resolve/rev/loupette.json`                                     | the Hub model at `rev`       |
| `github.com/owner/repo`                 | `raw.githubusercontent.com/owner/repo/HEAD/loupette.json`         | error                        |
| `github.com/owner/repo/tree/ref/dir`    | `…/ref/dir/loupette.json`                                         | error                        |
| `github.com/…/blob/ref/path/x.json`     | that file                                                         | error                        |
| `https://…/anything.json`               | that file                                                         | error                        |
| `https://…/folder`                      | `folder/loupette.json`                                            | the folder as a model        |

The last good copy of each manifest is cached, so links keep working
offline. Every file must come from a host that sends CORS headers. Hugging
Face and `raw.githubusercontent.com` do. GitHub release downloads and
`github.com` pages don't, so files there can't be loaded from a browser.

## Two kinds of model

**A classifier with its own head.** This is an ONNX export for
`text-classification`, with `id2label` in `config.json`. Loupette runs it as
is. Labels come from `id2label` unless the manifest sets `labels`. Scores use
a softmax, or a sigmoid when `problem_type` is `multi_label_classification` or
there is one output.

**An encoder plus a small head.** Many fine-tuned classifiers are a base
encoder (BERT, RoBERTa, ModernBERT, …) with an `nn.Linear` on its pooled
output. Loupette runs the encoder as ONNX, pools its `last_hidden_state`, and
applies the head on the CPU from a `.safetensors` file:

- **Frozen encoder (only the head was trained).** You need no conversion
  beyond the base model. Point `model` at an ONNX export of the base encoder
  and `head.weights` at your checkpoint. Loupette reads the file's header
  and then only the head's tensors, using HTTP range requests, so
  `head.weights` can be a whole multi-GB checkpoint. The base export must
  output hidden states. Many Hub exports (including
  `answerdotai/ModernBERT-base`'s own) are masked-LM models that output
  only vocabulary logits. For those, run
  `uv run tools/export.py --backbone <id> --out <dir>` once and upload the
  result. Loupette reports this case clearly instead of computing nonsense.
- **Fine-tuned encoder (some or all layers changed).** Run
  [`tools/export.py`](../tools/export.py) with `--checkpoint`. It writes the
  fine-tuned encoder as ONNX, the remaining tensors as `head.safetensors`,
  and a starting `loupette.json`. It also writes reference scores from
  PyTorch and checks the ONNX output against them. Upload the folder to
  Hugging Face.

## Fields

Every field is optional except `model`, which defaults to `"./"` (the folder
the manifest is in). In a `loupette.json`, URLs may be relative to the
manifest. Relative `model` paths start with `./` or `../`, so they can't be
confused with Hub IDs. In a link (`#spec=`), URLs must be absolute.

```jsonc
{
  "name": "Wizard Boxer v2",
  "description": "Shown under the name.",

  // Hub ID or folder URL in the transformers.js layout:
  // config.json, tokenizer.json, tokenizer_config.json, onnx/model.onnx
  // (+ model_quantized.onnx for q8, model_fp16.onnx, model_q4.onnx).
  "model": "./",
  "revision": "main",          // Hub branch, tag or commit
  "dtype": "fp32",             // default precision: fp32, fp16, q8, q4

  "head": {
    "weights": "head.safetensors",
    "pooling": "mean",         // or "cls" (first token)
    // Optional. By default the head is the one [n, hidden] weight with
    // n < hidden, and its bias. Give layers for anything else:
    "layers": [
      { "weight": "dense.weight", "bias": "dense.bias", "activation": "tanh" },
      { "weight": "out_proj.weight", "bias": "out_proj.bias" }
    ],
    "output": "sigmoid"        // default: sigmoid for 1 output, else softmax
  },

  // Output order. One sigmoid output gives two scores: [negative, positive].
  "labels": ["Human", "AI"],
  "max_length": 512,           // tokens per window; default: the tokenizer's

  // Applied in order before tokenizing: Unicode normalization, then
  // JavaScript regex replacements [pattern, replacement, flags = "g"].
  "preprocess": {
    "normalize": "NFKC",
    "replace": [["\\p{Nd}+(?:[.,]\\p{Nd}+)*", "0", "gu"]]
  },

  // Score long texts as overlapping word windows. Texts of at most
  // words + min_tail words are scored whole.
  "window": {
    "words": 300, "stride": 250, "min_tail": 80,
    "aggregate": "kth", "k": 2  // or "mean" (per label), "max"
  },

  // Show a verdict. The first threshold is the default; others are offered.
  "decision": {
    "label": "AI",
    "thresholds": { "1 in 1,000 false positives": 0.5, "1 in 10,000": 0.99613 }
  },

  // Offered as one-click examples. With "expect", checked after loading:
  // Loupette warns if its scores differ from these by more than 0.01.
  "examples": [{ "text": "…", "expect": { "Human": 0.41125, "AI": 0.58875 } }]
}
```

With `max` or `kth`, windows are ranked by the decision label's score (or a
binary model's second label), and that window's scores are shown whole.

Take `expect` values from your own reference implementation, run on the raw
example text. Then the check covers preprocessing, windowing and precision
as well as the model. Quantized precisions (`q8`, `q4`) can move scores a
lot. For wizard-boxer, `q8` turns 0.589 into 0.094. Calibrated detectors
should set `"dtype": "fp32"`.

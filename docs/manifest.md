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

Only `model` is required, and it defaults to `"./"` (the folder the
manifest is in). A classifier that already has its own head needs nothing
else:

```json
{ "model": "owner/name" }
```

A frozen base model with a trained linear head, plus labels:

```json
{
  "model": "you/encoder-onnx",
  "head": "https://huggingface.co/you/my-head/resolve/main/model.safetensors",
  "labels": ["Human", "AI"]
}
```

The full wizard-boxer manifest is in
[examples/wizard-boxer](../examples/wizard-boxer/loupette.json).

| Field         | Meaning |
| ------------- | ------- |
| `name`, `description` | Shown on the page. |
| `model`       | Hugging Face ID, or URL of a folder in the transformers.js layout (`config.json`, `tokenizer.json`, `tokenizer_config.json`, `onnx/model.onnx`; `model_quantized.onnx` for q8, `model_fp16.onnx`, `model_q4.onnx`). Relative paths start with `./` or `../`. |
| `revision`    | Hub branch, tag or commit. |
| `dtype`       | Default precision: `fp32`, `fp16`, `q8`, `q4`. Calibrated detectors should say `fp32`. |
| `head`        | URL of a `.safetensors` file with the head. See [Heads](#heads). |
| `labels`      | Labels in output order. With one sigmoid output: `[negative, positive]`. Default: the model's `id2label`. |
| `max_length`  | Tokens per text or window. Default: the tokenizer's, which can be much longer than the model was trained on. |
| `preprocess`  | Text preparation steps. See [Text preparation](#text-preparation). |
| `window`      | Score long texts as overlapping windows. See [Long texts](#long-texts). |
| `decision`    | Show a verdict: `{ "label": "AI", "threshold": 0.5 }`, or several named thresholds as `"thresholds": { "strict": 0.99, "lenient": 0.5 }`. The first is the default; the page offers the others. |
| `examples`    | One-click examples: `[{ "text": "…", "expect": { "AI": 0.58875, "Human": 0.41125 } }]`. With `expect`, Loupette checks its scores after loading and warns if any differs by more than 0.01. |

In a `loupette.json`, URLs may be relative to the manifest. In a link
(`#spec=`), they must be absolute.

### Heads

`"head": "head.safetensors"` is enough for the usual case: one `nn.Linear`
on the mean of the token vectors. Loupette finds the one weight shaped
`[n, hidden]` (with `n` smaller than `hidden`) and its bias. That works even
inside a full checkpoint, since embedding and encoder weights have other
shapes. For anything else, use the long form:

```json
"head": {
  "weights": "head.safetensors",
  "pooling": "cls",
  "layers": [
    { "weight": "dense.weight", "bias": "dense.bias", "activation": "tanh" },
    { "weight": "out_proj.weight", "bias": "out_proj.bias" }
  ],
  "output": "softmax"
}
```

`pooling` is `mean` (default) or `cls` (first token). `activation` is
`tanh`, `relu`, `gelu` or none. `output` defaults to `sigmoid` for one
output and `softmax` for more.

### Text preparation

Text often needs cleaning before tokenizing, the way the training data was
cleaned. There are two places to put that.

**First choice: the tokenizer itself.** A `tokenizer.json` can have a
`normalizer`, a pipeline that Hugging Face tokenizers run on every text in
Python and Rust, and that transformers.js runs in the browser. If your
cleanup lives there, Loupette applies it with no configuration, and training
and inference can't drift apart:

```json
"normalizer": {
  "type": "Sequence",
  "normalizers": [
    { "type": "NFKC" },
    { "type": "Replace", "pattern": { "Regex": "\\p{Nd}+(?:[.,]\\p{Nd}+)*" }, "content": "0" },
    { "type": "Lowercase" }
  ]
}
```

The types are `NFC`, `NFD`, `NFKC`, `NFKD`, `Lowercase`, `Strip`,
`StripAccents`, `Replace` (pattern `String` or `Regex`), `Prepend`,
`BertNormalizer`, `Precompiled` and `Sequence`; see the
[tokenizers docs](https://huggingface.co/docs/tokenizers/api/normalizers).
In Python, `tokenizer.backend_tokenizer.normalizer.normalize_str(text)`
shows what it does.

**Otherwise: `preprocess` in `loupette.json`.** Use this when the cleanup
happens in your code rather than the tokenizer, as in wizard-boxer.
`preprocess` is a list of steps applied in order; the result is always
trimmed. A step is one of three things:

1. **A tokenizer normalizer**, written exactly as above, e.g.
   `{ "type": "NFKC" }`. You can also paste a whole `normalizer` block as
   `preprocess`. Loupette runs these with Hugging Face's JavaScript
   implementation.

2. **A named step**, shorthand for common cleanups:

   | Step                  | Does |
   | --------------------- | ---- |
   | `nfkc`                | Unicode NFKC normalization (also turns full-width letters and digits into ASCII); same as `{"type": "NFKC"}` |
   | `nfc`                 | Unicode NFC normalization; same as `{"type": "NFC"}` |
   | `newlines`            | `\r\n` and `\r` to `\n` |
   | `straight_quotes`     | `“ ”` and LaTeX-style ` `` ` / `''` to `"`; `‘ ’` to `'` |
   | `mask_digits`         | each number, like `1,250.50` or `٣`, to `0` |
   | `blank_lines`         | three or more line breaks to two |
   | `collapse_whitespace` | runs of whitespace to one space |
   | `lowercase`           | lowercase |
   | `strip_urls`          | remove `http(s)://…` |

3. **A rule**, `["pattern", "replacement"]`: a JavaScript regular expression
   and what to put in its place. Unlike a `Replace` normalizer, a rule can
   use groups: `$1` is the first. Every match is replaced, and patterns are
   Unicode-aware, so `\p{L}` (any letter) works. Add a third element to set
   flags yourself, e.g. `"gi"`. JSON doubles backslashes: the regex `\d+` is
   written `"\\d+"`. Python's `re.sub(r"_URL_\d+_", "", text)` becomes
   `["_URL_\\d+_", ""]`, and `\1` in a replacement becomes `$1`.

A `Replace` normalizer's `content` is inserted literally, as in Python:
`"$1"` stays `$1`. (The JavaScript tokenizers library would expand it;
Loupette follows Python.)

The form at `/new` takes one step per line: a step name,
`pattern => replacement`, or a normalizer as one-line JSON. It has a box to
try the steps on sample text.

### Long texts

```json
"window": { "words": 300, "stride": 250, "min_tail": 80, "aggregate": "second" }
```

Texts longer than `words + min_tail` words are split into windows of
`words` words, starting every `stride` words (default: no overlap). A final
window shorter than `min_tail` is dropped. `aggregate` combines the window
scores:
- `mean` (default) averages each label.
- `max` and `second` take the window with the highest or second-highest score
  for the decision label (or a binary model's second label), and show all of
  that window's scores.

### Matching a reference implementation

Take `expect` values from your own implementation, run on the raw example
text. Then the check covers text preparation, windowing and precision as
well as the model. Quantized precisions (`q8`, `q4`) can move scores a lot.
For wizard-boxer, `q8` turns 0.589 into 0.094.

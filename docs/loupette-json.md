# How to write a loupette.json

A `loupette.json` tells [Loupette](https://loupette.org) how to run a
text classifier in the browser: which ONNX model to load, an optional small
head to apply on top, how to clean text first, and how to show the scores.
Put it in a GitHub gist, a GitHub repository or a Hugging Face model repo,
and anyone can open the model at `https://loupette.org/run#model=<address>`.

This page is written for both people and AI agents. Follow the procedure
in order. Everything you need is on this page.

- Checker: `https://loupette.org/check#model=<address>` validates the
  file, finds the files it names, and runs its examples (Step 13).
- JSON Schema: <https://loupette.org/loupette.schema.json>. Add
  `"$schema": "https://loupette.org/loupette.schema.json"` to the file
  to get validation in editors.
- Source of truth for parsing: `src/lib/manifest.ts` in
  <https://github.com/ddimmery/loupette>

## The shortest correct files

A text classifier already exported for transformers.js (its `config.json`
has `id2label`, and the repo has `onnx/model.onnx`):

```json
{ "model": "owner/name" }
```

You don't even need the file for that one: `#model=owner/name` works on its
own. Write a `loupette.json` when you need a name, labels, text cleanup,
windows for long texts, a verdict, or a separate head.

A base encoder plus a trained linear head in a `.safetensors` file:

```json
{
  "model": "you/encoder-onnx",
  "head": "https://huggingface.co/you/my-classifier/resolve/main/model.safetensors",
  "labels": ["Human", "AI"],
  "max_length": 512
}
```

## Procedure

### Step 1. Find out what kind of model it is

Look at the training or inference code and the saved weights. One of these
applies:

| Situation | What to use |
| --- | --- |
| A Hugging Face `AutoModelForSequenceClassification` model (or a pipeline `text-classification` model). | **Kind A.** Find an existing ONNX copy on the Hub (e.g. under `onnx-community/` or `Xenova/`), or export with `optimum-cli export onnx --task text-classification <model> <out>` and move `<out>/model.onnx` into `<out>/onnx/`. Set `model` to it. No `head`. |
| A base encoder whose weights were **not** changed (frozen), plus a small head (`nn.Linear`, or a few linear layers) trained on pooled token vectors. | **Kind B.** `model` is an ONNX export of the base encoder that outputs hidden states. `head` is the `.safetensors` file containing the head (it may be the whole checkpoint). |
| A base encoder that was fine-tuned (all or some layers), plus a small head. | **Kind C.** Run `tools/export.py --checkpoint` (see Step 3). It writes the fine-tuned encoder as ONNX and the head as `head.safetensors`. Then it is Kind B with `"model": "./"` and `"head": "head.safetensors"`. |
| Anything that isn't a transformer encoder (scikit-learn, bag-of-words, LLM prompting, a generative model). | Not supported. |

Signs of each kind in PyTorch code:
- `requires_grad = False` on all encoder parameters, or only the head in the
  optimizer: Kind B.
- The whole model in the optimizer, or "unfreeze the last k layers": Kind C.
- A state dict with keys like `encoder.layers.0...` **and** `head.weight` is
  a full checkpoint. It is still Kind B if the encoder was frozen, because
  Loupette reads only the head's tensors from it.

### Step 2. Make sure every file is reachable from a browser

Browsers can only fetch files from hosts that send CORS headers.

- Works: Hugging Face (`huggingface.co/.../resolve/...`),
  `raw.githubusercontent.com`, most object storage with CORS enabled.
- Does **not** work: GitHub release downloads
  (`github.com/.../releases/download/...`), `github.com/.../blob/...` pages,
  Google Drive, Dropbox share links.

If the weights are only on GitHub Releases, upload them to a Hugging Face
model repo. GitHub repos are fine for the `loupette.json` itself and for
small files (under 100 MB).

### Step 3. Get the ONNX model (`model`)

`model` must point at a folder in the transformers.js layout:

```
config.json
tokenizer.json
tokenizer_config.json
onnx/model.onnx              (fp32; required)
onnx/model_quantized.onnx    (optional, used for dtype "q8")
onnx/model_fp16.onnx         (optional, for "fp16")
onnx/model_q4.onnx           (optional, for "q4")
```

For Kind B, the ONNX model must output `last_hidden_state`. **Check this.**
Many Hub exports of base models are masked-LM exports that output only
`logits` over the vocabulary. For example, both
`answerdotai/ModernBERT-base` and `onnx-community/ModernBERT-base-ONNX` are.
To check in Python:

```python
import onnxruntime as ort
from huggingface_hub import hf_hub_download
s = ort.InferenceSession(hf_hub_download("<repo>", "onnx/model.onnx"))
print([o.name for o in s.get_outputs()])   # need "last_hidden_state"
```

If it lacks `last_hidden_state`, export the base encoder yourself:

```sh
uv run https://raw.githubusercontent.com/ddimmery/loupette/main/tools/export.py \
  --backbone <hub-id> --out <dir>
hf upload <you>/<name> <dir>
```

For Kind C, export the fine-tuned checkpoint (a `.safetensors` state dict
of the whole classifier):

```sh
uv run https://raw.githubusercontent.com/ddimmery/loupette/main/tools/export.py \
  --backbone <hub-id> --checkpoint model.safetensors --out <dir> \
  --labels Human,AI --max-length 512 --example "some text" --example "more text"
```

This writes `onnx/`, the tokenizer, `head.safetensors`, and a starting
`loupette.json` with reference scores from PyTorch. It checks that the
ONNX model matches PyTorch and fails if it doesn't. Upload the folder to
Hugging Face. The `loupette.json` can live in that folder (then
`"model": "./"`) or anywhere else with absolute URLs.

### Step 4. Describe the head (`head`), Kind B and C only

Usually one string is enough:

```json
"head": "head.safetensors"
```

That means: mean-pool `last_hidden_state` over the attention mask, then
apply the single linear layer found in the file. Loupette picks the one 2-D
weight shaped `[n, hidden]` with `n < hidden`, plus the tensor with the same
name ending in `bias`. That rule skips embeddings and encoder weights, so it
also works on a full checkpoint.

Use the object form when the head differs from that:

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

Each field maps to the PyTorch code like this:

| PyTorch | Field |
| --- | --- |
| `(h * mask).sum(1) / mask.sum(1)` (mean over real tokens) | `"pooling": "mean"` (default) |
| `h[:, 0]` (first token, `[CLS]` or `<s>`) | `"pooling": "cls"` |
| `nn.Linear(in, out)` with `state_dict` key `X.weight` | `{ "weight": "X.weight", "bias": "X.bias" }` (weights are in PyTorch's `[out, in]` layout) |
| `torch.tanh` / `nn.ReLU` / `nn.GELU` between layers | `"activation": "tanh"` / `"relu"` / `"gelu"` on the layer **before** it (gelu uses the tanh approximation) |
| `nn.Dropout` | nothing; it does nothing at inference |
| `torch.sigmoid(logits)` or `BCEWithLogitsLoss` | `"output": "sigmoid"` (default when there is one output) |
| `softmax(logits)` or `CrossEntropyLoss` | `"output": "softmax"` (default for 2+ outputs) |

Rules:
- `layers` lists tensors by their exact names in the safetensors file. List
  them in order.
- The first layer's input size must equal the encoder's `hidden_size`.
- The last layer has no activation; `output` is applied to it.
- Weights may be F32, F16 or BF16.

### Step 5. Labels (`labels`)

- One sigmoid output (`nn.Linear(hidden, 1)`): two labels, negative first:
  `["Human", "AI"]` means the sigmoid output is P(AI).
- N outputs: N labels, in output index order.
- Kind A: leave it out to use `id2label` from `config.json`.

### Step 6. Token limit (`max_length`)

Set it to the `max_length` used in training (look for
`tokenizer(..., truncation=True, max_length=...)`). Otherwise the
tokenizer's own limit is used, which can be much longer than the model was
trained on (8192 for ModernBERT). Longer text is cut to this many tokens,
keeping the tokenizer's closing special tokens (`[SEP]`, `</s>`), as Python
`transformers` does.

### Step 7. Text cleanup (`preprocess`)

Find every transformation applied to text before the tokenizer in the
training and inference code. If there are none, leave `preprocess` out.

If the cleanup is already inside the tokenizer (the `normalizer` in
`tokenizer.json`), Loupette applies it automatically. Don't repeat it.

Otherwise, translate each operation, in order, into a list of steps. A step
is one of:

1. **A named step** (a string):

   | Step | Does | Python equivalent |
   | --- | --- | --- |
   | `"nfkc"` | Unicode NFKC normalization | `unicodedata.normalize("NFKC", t)` |
   | `"nfc"` | Unicode NFC normalization | `unicodedata.normalize("NFC", t)` |
   | `"newlines"` | `\r\n` and `\r` to `\n` | `t.replace("\r\n", "\n").replace("\r", "\n")` |
   | `"straight_quotes"` | `“` `”` `` `` `` `''` to `"`; `‘` `’` to `'` | the corresponding `.replace` calls |
   | `"mask_digits"` | every number (`12`, `1,250.50`, `٣`) to `0` | `re.sub(r"\d+(?:[.,]\d+)*", "0", t)` |
   | `"blank_lines"` | 3+ line breaks to 2 | `re.sub(r"\n{3,}", "\n\n", t)` |
   | `"collapse_whitespace"` | whitespace runs to one space | `re.sub(r"\s+", " ", t)` |
   | `"lowercase"` | lowercase | `t.lower()` |
   | `"strip_urls"` | remove `http(s)://…` | `re.sub(r"https?://\S+", "", t, flags=re.I)` |

2. **A rule** `["pattern", "replacement"]`: a JavaScript regular
   expression, replacing every match. Use it for anything the named steps
   don't cover.

   - Translate Python `re.sub(r"PATTERN", r"REPL", t)` to
     `["PATTERN", "REPL"]`, with these changes:
     - Double each backslash for JSON: `r"\d+"` becomes `"\\d+"`.
     - Group references `\1`, `\g<1>` become `$1`. A literal `$` in the
       replacement becomes `$$`.
     - Named groups `(?P<x>…)` become `(?<x>…)`, and `(?P=x)` becomes `\k<x>`.
     - Inline flags such as `(?i)` aren't allowed; give flags as a third
       element instead: `["pattern", "repl", "gi"]`.
   - Without a third element, the flags are `gu` (all matches, Unicode). `g`
     alone is used if the pattern only compiles without `u`. Under `u`,
     `\d` matches only ASCII digits; Python's `\d` matches any Unicode digit,
     so write `\\p{Nd}` to be exact.
   - A plain string replacement `t.replace("a", "b")` is a rule with the
     string escaped as a regex: `["a", "b"]`, or `["\\.", ","]` for `.`.

3. **A Hugging Face tokenizers normalizer** (an object), exactly as in a
   `tokenizer.json`: `{ "type": "NFKC" }`, `{ "type": "Lowercase" }`,
   `{ "type": "StripAccents" }` (after `NFD`), `{ "type": "Strip" }`,
   `{ "type": "Replace", "pattern": { "Regex": "\\d+" }, "content": "0" }`,
   `{ "type": "Replace", "pattern": { "String": "“" }, "content": "\"" }`,
   `{ "type": "Sequence", "normalizers": [ … ] }`, `BertNormalizer`,
   `Prepend`, `Precompiled`. A whole `normalizer` block can be pasted as the
   value of `preprocess`. `Replace` content is inserted literally (no group
   references), as in Python.

Always: the result is trimmed of leading and trailing whitespace after the
last step.

A full translation from wizard-boxer v3's Python (`normalize_text` with
`mask_digits=True, collapse_whitespace=True`):

```python
text = unicodedata.normalize("NFKC", text)
text = text.replace("\r\n", "\n").replace("\r", "\n")
text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
text = re.sub(r"(?<=[A-Za-z\)\"'])([.?!,;])(\d{1,3})(?=\s+[A-Z]|\s|$)", r"\1", text)
text = re.sub(r"\[([^\]]+)\]\(_URL_\d+_\)", r"\1", text)
text = re.sub(r"_URL_\d+_", "", text)
text = re.sub(r"([a-z])\.([A-Z][a-z])", r"\1. \2", text)
text = text.replace("``", '"').replace("''", '"')
text = text.replace("‘", "'").replace("’", "'")
text = text.replace("“", '"').replace("”", '"')
text = re.sub(r"\d+(?:[.,]\d+)*", "0", text)
text = re.sub(r"\s+", " ", text).strip()
```

```json
"preprocess": [
  "nfkc",
  "newlines",
  ["([A-Za-z])-\\s*\\n\\s*([a-z])", "$1$2"],
  ["(?<=[A-Za-z)\"'])([.?!,;])(\\d{1,3})(?=\\s+[A-Z]|\\s|$)", "$1"],
  ["\\[([^\\]]+)\\]\\(_URL_\\d+_\\)", "$1"],
  ["_URL_\\d+_", ""],
  ["([a-z])\\.([A-Z][a-z])", "$1. $2"],
  "straight_quotes",
  "mask_digits",
  "collapse_whitespace"
]
```

### Step 8. Long texts (`window`)

If the reference code splits long texts into chunks of words and combines
the scores, describe it; otherwise leave `window` out (text past
`max_length` tokens is then cut off, as in Step 6).

```json
"window": { "words": 300, "stride": 250, "min_tail": 80, "aggregate": "second" }
```

- Words are whitespace-separated, as in Python's `str.split()`.
- A text of at most `words + min_tail` words is scored whole.
- Otherwise windows start every `stride` words (default: `words`, no
  overlap) and hold `words` words. A final window shorter than `min_tail`
  (default 0) is dropped. The window that reaches the end stops the split.
- `aggregate`: `"mean"` (default) averages each label's score over windows.
  `"max"` and `"second"` take the window with the highest or second-highest
  score for the decision label (or, for a two-label model without a
  decision, the second label), and report that window's scores.

Cleanup (Step 7) is applied before splitting.

### Step 9. Verdict (`decision`)

To show a verdict such as "AI" or "Human", name the label and its
threshold:

```json
"decision": { "label": "AI", "threshold": 0.5 }
```

A score at or above the threshold shows the label; below it shows the other
label of a two-label model, or "Not <label>". For several calibrated
operating points, name them. The first is the default, and the page offers
the others:

```json
"decision": {
  "label": "AI",
  "thresholds": { "1 in 1,000 false positives": 0.87391, "1 in 10,000 false positives": 0.99909, "50%": 0.5 }
}
```

### Step 10. Precision (`dtype`)

Leave it out for ordinary classifiers. Set `"dtype": "fp32"` when scores
are compared to calibrated thresholds or reference values. Quantized
weights (`q8`, `q4`) can change scores a lot: for wizard-boxer v2, `q8` moved
one score from 0.589 to 0.094. Only use a `dtype` whose file exists in
`onnx/` (Step 3).

### Step 11. Reference examples (`examples`)

Add 2–5 example texts with the scores the **original implementation**
gives for them. Run it on the raw text, including its own cleanup and
windowing. Loupette offers the examples as buttons. After loading, it
scores them and warns if any score differs from `expect` by more than 0.01.
This is how you, or an agent, verify that the manifest is right.

```json
"examples": [
  { "text": "A paragraph of at least fifty words …", "expect": { "Human": 0.41125, "AI": 0.58875 } }
]
```

- Keys of `expect` are labels from Step 5.
- Include at least one example that exercises the cleanup (digits, quotes,
  line breaks) and, if you used `window`, one longer than
  `words + min_tail` words.
- `tools/export.py` fills in `expect` from PyTorch, but without your
  cleanup or windows. Replace those values with the full pipeline's output.

### Step 12. Name it and publish

Add `name` (shown as the page title) and optionally `description` (one or
two sentences shown under it). If you are publishing someone else's model,
credit them with `author` (shown as "By …") and `homepage`, the absolute
URL of the original page (shown as a link):

```json
"author": "Benjamin Recht",
"homepage": "https://github.com/benjamin-recht/wizard-boxer"
```

Then put `loupette.json` where a browser can read it:

- **A GitHub gist:** open with `#model=gist.github.com/<user>/<id>`. Name
  the file `loupette.json`, or make it the gist's only file. This is the
  quickest way to describe a model you don't control: the gist holds only
  the manifest, so `model` (and `head`) must be a Hugging Face ID or a full
  URL. Add `/<revision>` to pin a gist revision.
- **GitHub repo root:** `#model=github.com/owner/repo`.
- **GitHub subfolder or branch:** `#model=github.com/owner/repo/tree/<ref>/<dir>`.
- **Hugging Face model repo root:** `#model=owner/name`.
- **Any other file:** `#model=https://host/path/to/file.json`, from a host
  that sends CORS headers.

The full link is `https://loupette.org/run#model=<that>`.

Relative URLs in `model` and `head` resolve against the `loupette.json`'s
own URL. A relative `model` must start with `./` or `../`; without that, a
value like `owner/name` is read as a Hugging Face ID. For
`raw.githubusercontent.com`, `HEAD` is the default branch.

### Step 13. Verify

Open `https://loupette.org/check#model=<address>`, with the same
address as in Step 12 (or paste the file's contents into the box on
<https://loupette.org/check>). It checks, in order:

1. the file: JSON syntax, unknown or ill-formed fields, labels that don't
   line up with `decision` or `expect`, and missing reference scores;
2. the files it names: the model's `config.json`, `tokenizer.json` and the
   ONNX file for `dtype`, the head's tensors and shapes, and the number of
   outputs against `labels`;
3. the scores: it loads the model and scores every example, comparing with
   `expect` (to within 0.01).

The first line of the result, the element `#summary`, ends in a state in
its `data-result` attribute: `pass`, `fail`, or `unverified` (no errors, but
no `expect` scores to compare with). Each finding below it is marked ✓
(passed), ✗ (must fix), ! (may be wrong) or · (worth knowing). Fix every ✗
and recheck until it passes. An agent with a headless browser can wait for
`data-result` to leave `running` and read the page's text.

## Field reference

All fields are optional except that `model` defaults to `"./"`. Unknown
fields are an error, to catch typos. `$schema` and `$comment` are allowed.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | string | derived from the address | Page title. |
| `description` | string | — | Shown under the title. |
| `author` | string | — | Shown as "By …" under the description. |
| `homepage` | string | — | Absolute URL of the model's original page, linked under the description. |
| `model` | string | `"./"` | Hugging Face ID `owner/name`, or absolute URL, or relative URL starting with `./`/`../`, of a transformers.js folder (Step 3). |
| `revision` | string | `"main"` | Hub branch, tag or commit for a Hub ID `model`. |
| `dtype` | `"fp32"` \| `"fp16"` \| `"q8"` \| `"q4"` \| `"auto"` | `"auto"` | Precision. `auto` picks per device (8-bit on WebAssembly) and falls back to `fp32` if that file is missing. |
| `head` | string \| object | — | `.safetensors` URL, or `{ weights, pooling, layers, output }` (Step 4). |
| `head.weights` | string | required | URL of the `.safetensors` file. |
| `head.pooling` | `"mean"` \| `"cls"` | `"mean"` | Token vectors to one vector. |
| `head.layers` | array of `{ weight, bias?, activation? }` | found automatically | Linear layers in order. `activation`: `"none"`, `"tanh"`, `"relu"`, `"gelu"`. |
| `head.output` | `"sigmoid"` \| `"softmax"` | sigmoid for 1 output, else softmax | Final activation. |
| `labels` | string[] | `id2label`, or `["Negative", "Positive"]` | Output labels (Step 5). |
| `max_length` | integer ≥ 1 | tokenizer's limit | Tokens per text or window. |
| `preprocess` | array of steps, or one normalizer object | — | Text cleanup (Step 7). |
| `window` | `{ words, stride?, min_tail?, aggregate? }` | — | Long texts (Step 8). `aggregate`: `"mean"`, `"max"`, `"second"`. |
| `decision` | `{ label, threshold }` or `{ label, thresholds }` | — | Verdict (Step 9). |
| `examples` | array of `{ text, expect? }` or strings | — | Example buttons and reference check (Step 11). |

## Errors and fixes

| Message (abridged) | Cause | Fix |
| --- | --- | --- |
| Could not read …/loupette.json (HTTP 404) | No file at that address. | Check the path and branch; use `/tree/<ref>/<dir>` for subfolders. |
| …allows cross-origin requests (CORS) | The host sends no CORS headers (e.g. GitHub Releases). | Move the file to Hugging Face (Step 2). |
| The model outputs logits, not the hidden states a head is applied to | `model` is a masked-LM export. | Export the base encoder (Step 3). |
| Could not locate file: …/onnx/model_quantized.onnx | `dtype` names a file that isn't there. | Remove `dtype` or set `"fp32"`. |
| several possible output layers / no [n, H] weight | Automatic head detection failed. | Use `head.layers` (Step 4). |
| The manifest lists N labels, but the head produces M scores | Wrong number of labels. | One sigmoid output needs 2 labels (Step 5). |
| … is not a step | Misspelled step name. | Use a name from the Step 7 table. |
| Scores here differ from the model's reference scores by up to … | Cleanup, windows, `max_length`, pooling or precision differ from the original. | Compare each against the code; set `"dtype": "fp32"`. |

## Complete examples

A Kind A classifier with a name and a verdict:

```json
{
  "$schema": "https://loupette.org/loupette.schema.json",
  "name": "Toxicity",
  "model": "Xenova/toxic-bert",
  "decision": { "label": "toxic", "threshold": 0.5 }
}
```

A Kind B frozen-encoder head with CLS pooling and a two-layer head:

```json
{
  "$schema": "https://loupette.org/loupette.schema.json",
  "name": "Topic classifier",
  "model": "you/roberta-base-features",
  "head": {
    "weights": "https://huggingface.co/you/topic-head/resolve/main/head.safetensors",
    "pooling": "cls",
    "layers": [
      { "weight": "dense.weight", "bias": "dense.bias", "activation": "tanh" },
      { "weight": "out_proj.weight", "bias": "out_proj.bias" }
    ]
  },
  "labels": ["World", "Sports", "Business", "Science"],
  "max_length": 256,
  "preprocess": ["nfkc", "collapse_whitespace"]
}
```

A Kind C fine-tuned detector (wizard-boxer v3), stored next to its exported
weights on Hugging Face:

```json
{
  "$schema": "https://loupette.org/loupette.schema.json",
  "name": "Wizard Boxer v3",
  "description": "Open AI-text detector (v0.3.1): ModernBERT-base fine-tuned on human and AI-mirrored text, with PDF cleanup and hard-negative mining. Trained on English passages of 50+ words.",
  "author": "Benjamin Recht",
  "homepage": "https://github.com/benjamin-recht/wizard-boxer",
  "model": "./",
  "dtype": "fp32",
  "head": "head.safetensors",
  "labels": ["Human", "AI"],
  "max_length": 512,
  "preprocess": [
    "nfkc",
    "newlines",
    ["([A-Za-z])-\\s*\\n\\s*([a-z])", "$1$2"],
    ["(?<=[A-Za-z)\"'])([.?!,;])(\\d{1,3})(?=\\s+[A-Z]|\\s|$)", "$1"],
    ["\\[([^\\]]+)\\]\\(_URL_\\d+_\\)", "$1"],
    ["_URL_\\d+_", ""],
    ["([a-z])\\.([A-Z][a-z])", "$1. $2"],
    "straight_quotes",
    "mask_digits",
    "collapse_whitespace"
  ],
  "window": { "words": 300, "stride": 250, "min_tail": 80, "aggregate": "second" },
  "decision": {
    "label": "AI",
    "thresholds": { "1 in 1,000 false positives": 0.87391, "1 in 10,000 false positives": 0.99909, "50%": 0.5 }
  },
  "examples": [
    { "text": "Remote work has fundamentally reshaped the modern workplace, offering both significant opportunities and notable challenges." }
  ]
}
```

(The real file, with full example texts, is
[examples/wizard-boxer/loupette.json](../examples/wizard-boxer/loupette.json).)

## How Loupette finds the file

| `#model=` value | Reads | If there is no loupette.json |
| --- | --- | --- |
| `owner/name` | `https://huggingface.co/owner/name/resolve/main/loupette.json` | loads the Hub model itself (Kind A) |
| `huggingface.co/owner/name/tree/<rev>[/<dir>]` | `…/resolve/<rev>/[<dir>/]loupette.json` | loads the model at that revision |
| `github.com/owner/repo` | `https://raw.githubusercontent.com/owner/repo/HEAD/loupette.json` | error |
| `github.com/owner/repo/tree/<ref>/<dir>` | `…/<ref>/<dir>/loupette.json` | error |
| `github.com/owner/repo/blob/<ref>/<path>.json` | that file | error |
| `gist.github.com/<user>/<id>[/<revision>]` | `https://gist.githubusercontent.com/<user>/<id>/raw[/<revision>]/loupette.json`, else the gist's first file | error |
| `https://…/<file>.json` | that file | error |
| `https://…/<folder>` | `<folder>/loupette.json` | loads the folder as a model |

The last good copy of each file is cached, so links keep working offline.

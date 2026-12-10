# Econ AI Detector in Loupette

[`loupette.json`](loupette.json) runs the neural half of Paul
Goldsmith-Pinkham's v3 detector of AI-written text in economics working
papers, from
[paulgp/econ-ai-detector](https://github.com/paulgp/econ-ai-detector). The
network is DistilRoBERTa-base fine-tuned by the author and published as
[`paulgp85/econ-ai-detector-distilroberta-v3`](https://huggingface.co/paulgp85/econ-ai-detector-distilroberta-v3).
The manifest reproduces the package's `preprocess.normalize` and
`preprocess.windows`:

- the same text cleanup: NFKC, curly quotes and dashes straightened, every
  number masked to `0`, and all whitespace collapsed to single spaces;
- consecutive 250-word windows (a final window under 120 words is dropped),
  384 tokens each, scored by the second-highest window;
- P(AI) as the two-way softmax, so P(AI) = sigmoid(margin), where upstream
  uses the margin `logits[1] - logits[0]`.

## Open it

| Model | Hugging Face | Open in Loupette |
| --- | --- | --- |
| v3, neural half | [ddimmery/econ-ai-detector-v3](https://huggingface.co/ddimmery/econ-ai-detector-v3) | <https://loupette.pages.dev/run#model=ddimmery/econ-ai-detector-v3> |

That repo is an unofficial ONNX conversion. It isn't affiliated with or
endorsed by the author. This folder also opens with
`#model=github.com/ddimmery/loupette/tree/main/examples/econ-ai-detector`.

## What it can't do

Upstream flags a paper only if its second-highest window clears thresholds
for **both** this network and a word and character TF-IDF logistic
regression (`models/lr_v3.joblib`). Loupette runs only transformer encoders,
so the TF-IDF half is left out. In practice:

- The default threshold, P(AI) ≥ 0.99944, is the neural cutoff of the 0.1%
  operating point (margin 7.4827). Clearing it is necessary for an upstream
  flag but not sufficient, so **the published false-positive rates don't
  apply** to a verdict here. The 0.5% and 1% points use negative neural
  cutoffs (P(AI) ≥ 0.024 and 0.004) that only mean something together with
  the TF-IDF model, so they aren't offered.
- Upstream's prose gate (sentence segmentation with pysbd, which drops front
  matter, tables, math and reference fragments) isn't reproduced. Paste
  clean body prose, as upstream recommends anyway.
- Upstream needs at least two windows to flag anything. Loupette scores a
  text of up to 370 words as one window and shows its score. For texts of
  251–369 words upstream keeps only the first 250 words, where Loupette
  scores the whole text (up to 384 tokens).

Read upstream's "What you should know before trusting a number" too: the
thresholds were calibrated on economics working-paper prose only.

## The examples

| # | Text | Windows | P(AI) | Upstream (both halves, 0.1%) |
| --- | --- | --- | --- | --- |
| 1 | Adam Smith's pin factory (*Wealth of Nations*, Project Gutenberg) | 2 | 0.00002 | not flagged |
| 2 | An AI-written paper introduction, 167 words | 1 | 0.99997 | not flagged: one window |
| 3 | Two AI-written introduction paragraphs, 381 words | 2 | 0.99988 | **flagged** |
| 4 | Example 3 followed by Smith's passage | 3 | 0.00199 | not flagged: one AI window |

Example 4 shows the k = 2 rule at work: only its first window reads as AI,
so the second-highest window decides, and it reads as human.

The `expect` scores come from the upstream package at commit `1128544`,
using its own `windows()` and `Detector.nn_margins()`, as sigmoid(margin)
of the second-highest window. Loupette matched them in Chromium on
WebAssembly at fp32.

```sh
git clone https://github.com/paulgp/econ-ai-detector
uv run --with-editable ./econ-ai-detector python -c '
import math, sys
from econ_ai_detector import Detector
from econ_ai_detector.preprocess import windows
m = sorted(Detector().nn_margins(windows(sys.stdin.read())), reverse=True)
k = m[1] if len(m) > 1 else m[0]
print({"Human": 1 - 1 / (1 + math.exp(-k)), "AI": 1 / (1 + math.exp(-k))})' < example.txt
```

The editable install matters: `pip install git+…` leaves out the `models/`
folder, so `Detector()` can't find `lr_v3.joblib`.

## How it was made

The network is a standard `RobertaForSequenceClassification`, so it needs no
`head`. Only the ONNX export is needed (a few seconds on a laptop CPU):

```sh
uv run --with optimum-onnx --with onnxruntime python - <<'EOF'
from optimum.exporters.onnx import main_export
main_export("paulgp85/econ-ai-detector-distilroberta-v3", output="export",
            task="text-classification", do_validation=False)
EOF
mkdir -p econ-ai-detector-v3/onnx && mv export/model.onnx econ-ai-detector-v3/onnx/
# Then copy over tokenizer.json, tokenizer_config.json and config.json (with id2label
# {0: Human, 1: AI} added), optionally make onnx/model_quantized.onnx with
# onnxruntime.quantization.quantize_dynamic, and add this loupette.json with
# "model": "./".
hf upload <you>/econ-ai-detector-v3 econ-ai-detector-v3
```

The fp32 ONNX margins matched PyTorch to within 1e-5. The 8-bit version moved
them by up to 0.09.

## Credit

Model, training data, thresholds and preprocessing are by Paul
Goldsmith-Pinkham. Please cite *The Missing AI Paper Boom* (2026) when using
the detector or its numbers. The network is Apache-2.0 (from
distilroberta-base). Upstream's code is MIT. The Smith excerpt is in the
public domain. The AI-written examples were written for this folder by
Claude.

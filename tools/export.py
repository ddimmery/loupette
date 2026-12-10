#!/usr/bin/env python3
# /// script
# requires-python = ">=3.10"
# dependencies = [
#     "torch>=2.3",
#     "transformers>=4.48",
#     "safetensors>=0.4",
#     "optimum-onnx>=0.1",
#     "onnx>=1.16",
#     "onnxruntime>=1.20",
# ]
# ///
"""Export a fine-tuned encoder + head classifier for Loupette.

Many classifiers are a Hugging Face encoder (BERT, RoBERTa, ModernBERT, ...)
with a small head on top, saved as one PyTorch state dict:

    encoder.*   the encoder's weights (fine-tuned, partly or fully)
    head.*      e.g. nn.Linear(hidden, n_labels) over pooled token vectors

If the encoder was frozen, you don't need this script: point loupette.json's
`model` at the base model on the Hub and `head.weights` at the checkpoint.
That needs an ONNX export of the base model that outputs hidden states
(`last_hidden_state`); many Hub exports are masked-LM models that output only
vocabulary logits. Run this script without --checkpoint to make one.

If any encoder weight changed, the browser needs those weights as ONNX. This
script writes a folder Loupette can open directly:

    config.json, tokenizer files   from the base model
    onnx/model.onnx                the fine-tuned encoder (fp32)
    onnx/model_quantized.onnx      8-bit version (smaller, for --dtype q8)
    onnx/model_fp16.onnx           with --fp16
    head.safetensors               everything in the checkpoint but the encoder
    loupette.json                  a starting manifest, with reference scores

Upload the folder to a Hugging Face model repo (or any host that sends CORS
headers), then open it in Loupette by its ID:

    uv run tools/export.py --backbone answerdotai/ModernBERT-base \\
        --checkpoint model.safetensors --out my-model --labels Human,AI \\
        --max-length 512
    hf upload you/my-model my-model
    https://loupette.pages.dev/run#model=you/my-model
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

DEFAULT_EXAMPLES = [
    "The committee will meet on Thursday to review the budget proposal and vote on the new hiring plan.",
    "honestly i didnt think the movie was that good but my friends loved it so whatever lol",
]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--backbone", required=True, help="Hugging Face ID of the base model, e.g. answerdotai/ModernBERT-base")
    ap.add_argument("--checkpoint", type=Path, help="The classifier's state dict (.safetensors); omit to export the base encoder alone")
    ap.add_argument("--out", required=True, type=Path, help="Output folder")
    ap.add_argument("--encoder-prefix", default=None, help="Key prefix of encoder weights (default: detected, e.g. 'encoder.')")
    ap.add_argument("--pooling", choices=["mean", "cls"], default="mean")
    ap.add_argument("--max-length", type=int, default=None, help="Token limit used in training")
    ap.add_argument("--labels", default=None, help="Comma-separated labels, e.g. Human,AI")
    ap.add_argument("--name", default=None)
    ap.add_argument("--example", action="append", default=None, help="Example text for reference scores (repeatable)")
    ap.add_argument("--fp16", action="store_true", help="Also write onnx/model_fp16.onnx (for WebGPU)")
    ap.add_argument("--no-quantize", action="store_true", help="Skip onnx/model_quantized.onnx")
    ap.add_argument("--opset", type=int, default=None)
    args = ap.parse_args()

    from safetensors.torch import load_file, save_file
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    config = AutoConfig.from_pretrained(args.backbone)
    if args.checkpoint is None:
        # The base encoder alone, for heads trained on a frozen encoder.
        export_encoder(AutoModel.from_pretrained(args.backbone).float().eval(), AutoTokenizer.from_pretrained(args.backbone), args)
        print(f"Wrote {args.out}/. Upload it and use it as the manifest's \"model\".", file=sys.stderr)
        return

    sd = load_file(str(args.checkpoint))
    encoder = AutoModel.from_config(config)
    enc_keys = set(encoder.state_dict().keys())

    prefix = args.encoder_prefix
    if prefix is None:
        prefix = detect_prefix(sd.keys(), enc_keys)
        print(f"Encoder prefix: {prefix!r}", file=sys.stderr)
    enc_sd = {k[len(prefix):]: v for k, v in sd.items() if k.startswith(prefix) and k[len(prefix):] in enc_keys}
    head_sd = {k: v.contiguous() for k, v in sd.items() if not (k.startswith(prefix) and k[len(prefix):] in enc_keys)}
    if not head_sd:
        sys.exit("No head weights found: every tensor in the checkpoint belongs to the encoder.")

    missing = enc_keys - set(enc_sd)
    if missing:
        # A partial fine-tune (e.g. only the last layers): start from the base weights.
        print(f"{len(missing)} encoder tensors not in the checkpoint; taking them from {args.backbone}.", file=sys.stderr)
        encoder = AutoModel.from_pretrained(args.backbone)
    encoder.load_state_dict({k: v.float() for k, v in enc_sd.items()}, strict=not missing)
    encoder = encoder.float().eval()
    tokenizer = AutoTokenizer.from_pretrained(args.backbone)

    out = args.out
    export_encoder(encoder, tokenizer, args)
    save_file(head_sd, str(out / "head.safetensors"))

    # Reference scores from PyTorch, checked against ONNX here and by Loupette in the browser.
    layers = head_layers(head_sd, config.hidden_size)
    n_out = layers[-1][0].shape[0]
    labels = [s.strip() for s in args.labels.split(",")] if args.labels else None
    examples = args.example or DEFAULT_EXAMPLES
    ref = [scores(pooled_torch(encoder, tokenizer, t, args.pooling, args.max_length), layers) for t in examples]
    check_onnx(out / "onnx" / "model.onnx", tokenizer, examples, args, layers, ref)
    if not labels:
        labels = ["Negative", "Positive"] if n_out == 1 else [f"LABEL_{i}" for i in range(n_out)]

    head: dict = {"weights": "head.safetensors"}
    if args.pooling != "mean":
        head["pooling"] = args.pooling
    if len(layers) > 1:
        head["layers"] = [{"weight": w, **({"bias": b} if b else {})} for _, _, w, b in layers]
    manifest: dict = {"$schema": "https://loupette.pages.dev/loupette.schema.json", "name": args.name or args.out.name, "model": "./", "head": head if len(head) > 1 else head["weights"]}
    manifest["labels"] = labels
    if args.max_length:
        manifest["max_length"] = args.max_length
    manifest["examples"] = [
        {"text": t, "expect": {l: round(float(s), 5) for l, s in zip(labels, r)}} for t, r in zip(examples, ref)
    ]
    (out / "loupette.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    print(f"Wrote {out}/. Edit loupette.json (labels, preprocess, window, decision; see https://loupette.pages.dev/docs/loupette-json.md), then upload the folder.", file=sys.stderr)


def export_encoder(encoder, tokenizer, args) -> None:
    """Write config, tokenizer and onnx/ in the transformers.js layout."""
    out = args.out
    (out / "onnx").mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        encoder.save_pretrained(tmp / "hf")
        tokenizer.save_pretrained(tmp / "hf")
        from optimum.exporters.onnx import main_export

        main_export(str(tmp / "hf"), output=str(tmp / "onnx"), task="feature-extraction", opset=args.opset, do_validation=False)
        shutil.move(tmp / "onnx" / "model.onnx", out / "onnx" / "model.onnx")
        if (tmp / "onnx" / "model.onnx_data").exists():
            shutil.move(tmp / "onnx" / "model.onnx_data", out / "onnx" / "model.onnx_data")
        for f in (tmp / "onnx").iterdir():
            if f.suffix == ".json" or f.name in ("tokenizer.model", "vocab.txt", "merges.txt", "spiece.model", "sentencepiece.bpe.model"):
                shutil.copy(f, out / f.name)

    if not args.no_quantize:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        quantize_dynamic(str(out / "onnx" / "model.onnx"), str(out / "onnx" / "model_quantized.onnx"), weight_type=QuantType.QInt8)
    if args.fp16:
        import onnx
        from onnxruntime.transformers.float16 import convert_float_to_float16

        m = convert_float_to_float16(onnx.load(str(out / "onnx" / "model.onnx")), keep_io_types=True)
        onnx.save(m, str(out / "onnx" / "model_fp16.onnx"))


def detect_prefix(keys, enc_keys: set[str]) -> str:
    """The prefix p for which the most checkpoint keys are p + an encoder key."""
    best, best_n = "", 0
    for k in keys:
        parts = k.split(".")
        for i in range(len(parts)):
            p = ".".join(parts[:i]) + ("." if i else "")
            if k[len(p):] in enc_keys:
                n = sum(1 for kk in keys if kk.startswith(p) and kk[len(p):] in enc_keys)
                if n > best_n:
                    best, best_n = p, n
                break
    if not best_n:
        sys.exit("Could not match the checkpoint's keys to the backbone; pass --encoder-prefix.")
    return best


def head_layers(head_sd, hidden: int):
    """Linear layers of the head, in order, as (weight, bias, weight_name, bias_name)."""
    ws = {k: v for k, v in head_sd.items() if k.endswith("weight") and v.ndim == 2}
    chain, width = [], hidden
    while True:
        nxt = [k for k, v in ws.items() if v.shape[1] == width and k not in [c[2] for c in chain]]
        if len(nxt) != 1:
            break
        w = nxt[0]
        b = w[: -len("weight")] + "bias"
        chain.append((ws[w].float().numpy(), head_sd[b].float().numpy() if b in head_sd else None, w, b if b in head_sd else None))
        width = ws[w].shape[0]
    if not chain:
        sys.exit(f"No head layer takes the encoder's {hidden}-dimensional output.")
    if len(chain) > 1:
        print("Head has several layers; Loupette applies no activation between them unless loupette.json sets one.", file=sys.stderr)
    return chain


def pooled_torch(encoder, tokenizer, text, pooling, max_length):
    import torch

    enc = tokenizer([text], truncation=True, max_length=max_length, return_tensors="pt")
    with torch.no_grad():
        h = encoder(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).last_hidden_state
    return pool(h.numpy(), enc["attention_mask"].numpy(), pooling)[0]


def pool(h, mask, pooling):
    if pooling == "cls":
        return h[:, 0]
    m = mask[..., None].astype(h.dtype)
    return (h * m).sum(1) / np.maximum(m.sum(1), 1e-6)


def scores(v, layers):
    x = v
    for w, b, _, _ in layers:
        x = w @ x + (b if b is not None else 0)
    if len(x) == 1:
        p = 1 / (1 + np.exp(-x[0]))
        return [1 - p, p]
    e = np.exp(x - x.max())
    return list(e / e.sum())


def check_onnx(path, tokenizer, examples, args, layers, ref):
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path))
    names = {i.name for i in sess.get_inputs()}
    worst = 0.0
    for text, r in zip(examples, ref):
        enc = tokenizer([text], truncation=True, max_length=args.max_length, return_tensors="np")
        feeds = {k: v.astype(np.int64) for k, v in enc.items() if k in names}
        h = sess.run(None, feeds)[0]
        s = scores(pool(h, enc["attention_mask"], args.pooling)[0], layers)
        worst = max(worst, float(np.max(np.abs(np.array(s) - np.array(r)))))
    print(f"ONNX vs PyTorch: max score difference {worst:.2e}", file=sys.stderr)
    if worst > 1e-3:
        sys.exit("The ONNX export does not match PyTorch.")


if __name__ == "__main__":
    main()

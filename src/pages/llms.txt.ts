import type { APIRoute } from 'astro';

const text = `# Loupette

> Loupette runs text classifiers in the browser. A model is described by a
> loupette.json file; a link to a Hugging Face model, a repository or a folder
> containing one opens a page that scores text locally.

## Docs

- [How to write loupette.json](/docs/loupette-json.md): step-by-step guide, field reference, errors and complete examples
- [JSON Schema](/loupette.schema.json): machine-checkable definition of loupette.json
- [Builder](/new): fill in a form to get a link and a loupette.json
- [Verify](/verify): check a report image saved from a classification: model commit, settings hash, text hash, and a rerun of the scores

## Examples

- [wizard-boxer](https://github.com/ddimmery/loupette/tree/main/examples/wizard-boxer): fine-tuned ModernBERT detector ([open it](/run#model=ddimmery/wizard-boxer-v3)); encoder from Hugging Face plus a small safetensors head
- [econ-ai-detector](https://github.com/ddimmery/loupette/tree/main/examples/econ-ai-detector): fine-tuned DistilRoBERTa classifier ([open it](/run#model=ddimmery/econ-ai-detector-v3)); a plain text-classification ONNX export with no head, and the neural half of a two-model rule
- [Export script](https://github.com/ddimmery/loupette/blob/main/tools/export.py): turns a PyTorch checkpoint into a folder Loupette can load
`;

export const GET: APIRoute = () =>
  new Response(text, { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });

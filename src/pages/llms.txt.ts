import type { APIRoute } from 'astro';

const text = `# Loupette

> Loupette runs text classifiers in the browser. A model is described by a
> loupette.json file; a link to a Hugging Face model, a repository or a folder
> containing one opens a page that scores text locally.

To make a model run in Loupette, follow the guide below from Step 1: convert
the model if needed, write its loupette.json (a GitHub gist is enough when
the model is already on Hugging Face), check it with /check#model=... until it
passes, and give the person the /run#model=... link. There is no form; the file is the
whole configuration.

## Docs

- [How to write loupette.json](/docs/loupette-json.md): step-by-step guide, field reference, errors and complete examples
- [Check](/check): /check#model=<address> validates a loupette.json, finds the files it names and runs its examples against their expected scores; the result is in #summary[data-result] (pass, fail or unverified)
- [JSON Schema](/loupette.schema.json): machine-checkable definition of loupette.json
- [Verify](/verify): check a report image saved from a classification: model commit, settings hash, text hash, and a rerun of the scores

## Examples

- [wizard-boxer](https://github.com/ddimmery/loupette/tree/main/examples/wizard-boxer): fine-tuned ModernBERT detector ([open it](/run#model=ddimmery/wizard-boxer-v3)); encoder from Hugging Face plus a small safetensors head
- [econ-ai-detector](https://github.com/ddimmery/loupette/tree/main/examples/econ-ai-detector): fine-tuned DistilRoBERTa classifier ([open it](/run#model=ddimmery/econ-ai-detector-v3)); a plain text-classification ONNX export with no head, and the neural half of a two-model rule
- [Export script](https://github.com/ddimmery/loupette/blob/main/tools/export.py): turns a PyTorch checkpoint into a folder Loupette can load
`;

export const GET: APIRoute = () =>
  new Response(text, { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });

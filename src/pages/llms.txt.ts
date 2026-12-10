import type { APIRoute } from 'astro';

const text = `# Loupette

> Loupette runs text classifiers in the browser. A model is described by a
> loupette.json file; a link to a Hugging Face model, a repository or a folder
> containing one opens a page that scores text locally.

## Docs

- [How to write loupette.json](/docs/loupette-json.md): step-by-step guide, field reference, errors and complete examples
- [JSON Schema](/loupette.schema.json): machine-checkable definition of loupette.json
- [Builder](/new): fill in a form to get a link and a loupette.json

## Examples

- [wizard-boxer](https://github.com/ddimmery/loupette/tree/main/examples/wizard-boxer): fine-tuned ModernBERT detector ([open it](/run#model=ddimmery/wizard-boxer-v3)); encoder from Hugging Face plus a small safetensors head
- [Export script](https://github.com/ddimmery/loupette/blob/main/tools/export.py): turns a PyTorch checkpoint into a folder Loupette can load
`;

export const GET: APIRoute = () =>
  new Response(text, { headers: { 'Content-Type': 'text/plain; charset=utf-8' } });

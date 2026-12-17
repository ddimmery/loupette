// Truncation as Python transformers does it. transformers.js adds the special
// tokens and then cuts a long text to length, losing the closing ones ([SEP],
// </s>) that the model was trained to see.
import type { PreTrainedTokenizer, Tensor } from '@huggingface/transformers';

/** The special tokens a tokenizer puts after a text; empty if it adds none. */
export function closingTokens(tokenizer: PreTrainedTokenizer): number[] {
  const all = tokenizer.encode('a');
  const text = tokenizer.encode('a', { add_special_tokens: false });
  for (let start = all.length - text.length; start >= 0; start--) {
    if (text.every((id, i) => id === all[start + i])) return all.slice(start + text.length);
  }
  return [];
}

/**
 * Put the closing tokens back on truncated rows, in place. A truncated row has
 * no padding. So does one that just fits, but it already ends in these tokens.
 */
export function keepClosingTokens(enc: { input_ids: Tensor; attention_mask: Tensor }, closing: number[]): void {
  const [rows, length] = enc.input_ids.dims;
  const ids = enc.input_ids.data as BigInt64Array;
  const mask = enc.attention_mask.data as BigInt64Array;
  const tail = BigInt64Array.from(closing.slice(-length), BigInt);
  for (let end = length; end <= rows * length; end += length) {
    if (mask.subarray(end - length, end).every((m) => m === 1n)) ids.set(tail, end - tail.length);
  }
}

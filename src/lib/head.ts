// A small classification head run on the CPU over the base model's output:
// pooling, then one or more linear layers in PyTorch nn.Linear layout.
import type { Activation, Head, Layer, Output } from './manifest';
import type { SafetensorsFile, Tensor } from './safetensors';

export interface LoadedLayer {
  /** [out, in], row-major. */
  w: Float32Array;
  b?: Float32Array;
  out: number;
  in: number;
  activation: Activation;
}

/**
 * Pick the head's layers. Without explicit layers, the head is the single
 * weight shaped [n, hidden] with n < hidden: that excludes embeddings
 * ([vocab, hidden]) and square or wider encoder projections, so a head can be
 * found even inside a full fine-tuned checkpoint.
 */
export function pickLayers(file: SafetensorsFile, head: Head, hidden: number): Layer[] {
  if (head.layers) return head.layers;
  const candidates = Object.entries(file.header)
    .filter(([, t]) => t.shape.length === 2 && t.shape[1] === hidden && t.shape[0] < hidden)
    .map(([name]) => name);
  if (candidates.length !== 1) {
    throw new Error(
      candidates.length
        ? `The head weights have several possible output layers (${candidates.join(', ')}); list them in head.layers.`
        : `The head weights have no [n, ${hidden}] weight to apply to the model's ${hidden}-dimensional output; list the layers in head.layers.`,
    );
  }
  const weight = candidates[0];
  const bias = weight.replace(/weight$/, 'bias');
  return [{ weight, bias: bias !== weight && file.header[bias] ? bias : undefined }];
}

export async function loadLayers(layers: Layer[], read: (name: string) => Promise<Tensor>, hidden: number): Promise<LoadedLayer[]> {
  const out: LoadedLayer[] = [];
  let width = hidden;
  for (const [i, l] of layers.entries()) {
    const w = await read(l.weight);
    if (w.shape.length !== 2 || w.shape[1] !== width) {
      throw new Error(`Head layer ${i + 1} ("${l.weight}") has shape [${w.shape}], expected [n, ${width}].`);
    }
    const b = l.bias ? await read(l.bias) : undefined;
    if (b && b.data.length !== w.shape[0]) throw new Error(`Head bias "${l.bias}" has ${b.data.length} values, expected ${w.shape[0]}.`);
    out.push({ w: w.data, b: b?.data, out: w.shape[0], in: w.shape[1], activation: l.activation ?? 'none' });
    width = w.shape[0];
  }
  return out;
}

/**
 * Pool token vectors into one vector per text.
 * hidden: [batch, tokens, dim] row-major; mask: [batch, tokens].
 */
export function pool(hidden: Float32Array, mask: ArrayLike<number | bigint>, dims: [number, number, number], how: 'mean' | 'cls'): Float32Array[] {
  const [B, T, D] = dims;
  const out: Float32Array[] = [];
  for (let b = 0; b < B; b++) {
    const v = new Float32Array(D);
    if (how === 'cls') {
      v.set(hidden.subarray(b * T * D, b * T * D + D));
    } else {
      let n = 0;
      for (let t = 0; t < T; t++) {
        if (!Number(mask[b * T + t])) continue;
        n++;
        const off = (b * T + t) * D;
        for (let d = 0; d < D; d++) v[d] += hidden[off + d];
      }
      for (let d = 0; d < D; d++) v[d] /= Math.max(n, 1e-6);
    }
    out.push(v);
  }
  return out;
}

const ACT: Record<Activation, (x: number) => number> = {
  none: (x) => x,
  tanh: Math.tanh,
  relu: (x) => Math.max(0, x),
  // tanh approximation, as in most BERT-family heads.
  gelu: (x) => 0.5 * x * (1 + Math.tanh(Math.sqrt(2 / Math.PI) * (x + 0.044715 * x ** 3))),
};

export function applyLayers(v: Float32Array, layers: LoadedLayer[]): Float32Array {
  let x = v;
  layers.forEach((l, i) => {
    const y = new Float32Array(l.out);
    for (let o = 0; o < l.out; o++) {
      let s = l.b ? l.b[o] : 0;
      const row = o * l.in;
      for (let j = 0; j < l.in; j++) s += l.w[row + j] * x[j];
      y[o] = i < layers.length - 1 ? ACT[l.activation](s) : s;
    }
    x = y;
  });
  return x;
}

/** Logits to scores. One sigmoid output becomes [1 - p, p] for [negative, positive]. */
export function activate(logits: ArrayLike<number>, output: Output): number[] {
  const z = Array.from(logits);
  if (output === 'sigmoid') {
    const p = z.map((x) => 1 / (1 + Math.exp(-x)));
    return p.length === 1 ? [1 - p[0], p[0]] : p;
  }
  const m = Math.max(...z);
  const e = z.map((x) => Math.exp(x - m));
  const s = e.reduce((a, b) => a + b, 0);
  return e.map((x) => x / s);
}

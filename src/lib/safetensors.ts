// Reads named tensors from a .safetensors file over HTTP. The format is an
// 8-byte header length, a JSON header of byte offsets, then raw data, so with
// Range requests a small head can be read out of a large checkpoint without
// downloading the rest.

export interface TensorInfo {
  dtype: string;
  shape: number[];
  data_offsets: [number, number];
}

export type Header = Record<string, TensorInfo>;

export interface Tensor {
  shape: number[];
  data: Float32Array;
}

type Fetch = (url: string, init?: RequestInit) => Promise<Response>;

export class SafetensorsFile {
  private constructor(
    private url: string,
    private doFetch: Fetch,
    readonly header: Header,
    private dataStart: number,
    /** Set when the host ignored Range and sent the whole file. */
    private whole?: ArrayBuffer,
  ) {}

  static async open(url: string, doFetch: Fetch = (u, i) => fetch(u, i)): Promise<SafetensorsFile> {
    const first = await doFetch(url, { headers: { Range: 'bytes=0-65535' } });
    if (!first.ok) throw new Error(`Could not read the head weights (HTTP ${first.status}).`);
    let buf = await first.arrayBuffer();
    const whole = first.status === 200 ? buf : undefined;
    if (buf.byteLength < 8) throw new Error('The head weights file is not a safetensors file.');
    const n = Number(new DataView(buf).getBigUint64(0, true));
    if (n > 100_000_000) throw new Error('The head weights file is not a safetensors file.');
    if (buf.byteLength < 8 + n) {
      const more = await doFetch(url, { headers: { Range: `bytes=0-${8 + n - 1}` } });
      if (!more.ok) throw new Error(`Could not read the head weights (HTTP ${more.status}).`);
      buf = await more.arrayBuffer();
    }
    let header: Header;
    try {
      header = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 8, n)));
    } catch {
      throw new Error('The head weights file is not a safetensors file.');
    }
    delete (header as Record<string, unknown>).__metadata__;
    return new SafetensorsFile(url, doFetch, header, 8 + n, whole);
  }

  names(): string[] {
    return Object.keys(this.header);
  }

  async read(name: string): Promise<Tensor> {
    const info = this.header[name];
    if (!info) throw new Error(`The head weights have no tensor named "${name}".`);
    const [a, b] = info.data_offsets;
    let bytes: ArrayBuffer;
    if (this.whole) {
      bytes = this.whole.slice(this.dataStart + a, this.dataStart + b);
    } else {
      const res = await this.doFetch(this.url, { headers: { Range: `bytes=${this.dataStart + a}-${this.dataStart + b - 1}` } });
      if (!res.ok) throw new Error(`Could not read the head weights (HTTP ${res.status}).`);
      bytes = await res.arrayBuffer();
      // A host that ignores Range on this request sends everything.
      if (res.status === 200) bytes = bytes.slice(this.dataStart + a, this.dataStart + b);
    }
    return { shape: info.shape, data: toFloat32(bytes, info.dtype) };
  }
}

function toFloat32(buf: ArrayBuffer, dtype: string): Float32Array {
  switch (dtype) {
    case 'F32':
      return new Float32Array(buf.slice(0));
    case 'F64':
      return Float32Array.from(new Float64Array(buf.slice(0)));
    case 'F16': {
      const h = new Uint16Array(buf.slice(0));
      const out = new Float32Array(h.length);
      for (let i = 0; i < h.length; i++) out[i] = f16(h[i]);
      return out;
    }
    case 'BF16': {
      const h = new Uint16Array(buf.slice(0));
      const out = new Float32Array(h.length);
      const u = new Uint32Array(out.buffer);
      for (let i = 0; i < h.length; i++) u[i] = h[i] << 16;
      return out;
    }
    default:
      throw new Error(`Head weights in ${dtype} are not supported; use F32, F16 or BF16.`);
  }
}

function f16(h: number): number {
  const s = h & 0x8000 ? -1 : 1;
  const e = (h >> 10) & 0x1f;
  const f = h & 0x3ff;
  if (e === 0) return s * 2 ** -14 * (f / 1024);
  if (e === 31) return f ? NaN : s * Infinity;
  return s * 2 ** (e - 15) * (1 + f / 1024);
}

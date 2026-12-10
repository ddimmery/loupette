// Draws a report as a PNG card in the browser, with the full report embedded
// as PNG metadata. Layout: details on the left; a QR code to /verify, the
// report ID and the date on the right. The text appears only if asked for.
import qrcode from 'qrcode-generator';
import { addPngText, groupHex, PNG_KEYWORD, type Report } from './report';
import { MARK_BARREL, MARK_BARS, MARK_BAR_WIDTH } from './mark';

const W = 1200;
const MIN_H = 630;
const PAD_X = 56;
const PAD_Y = 48;
const SIDE = 260; // right column width
const GAP = 48;
const LEFT_W = W - 2 * PAD_X - SIDE - GAP - 40;
const SIDE_X = W - PAD_X - SIDE;
const MAX_LABELS = 4;
const TEXT_LINES = 12;

interface Theme {
  paper: string;
  raised: string;
  ink: string;
  soft: string;
  muted: string;
  rule: string;
  accent: string;
  bar: string;
}

function theme(): Theme {
  const css = getComputedStyle(document.documentElement);
  const v = (name: string, fallback: string) => css.getPropertyValue(name).trim() || fallback;
  return {
    paper: v('--paper', '#fcfcfd'),
    raised: v('--paper-raised', '#f1f2f4'),
    ink: v('--ink', '#1b1c1e'),
    soft: v('--ink-soft', '#3e4145'),
    muted: v('--ink-muted', '#5f6368'),
    rule: v('--rule', '#e1e3e6'),
    accent: v('--accent', '#ba0020'),
    bar: v('--bar', '#3e4145'),
  };
}

const SANS = `'MgOpen Cosmetica', Optima, Candara, 'Gill Sans', sans-serif`;
const MONO = `'Monaspace Argon', ui-monospace, SFMono-Regular, Menlo, monospace`;
const sans = (px: number, bold = false) => `${bold ? 700 : 400} ${px}px ${SANS}`;
const mono = (px: number) => `400 ${px}px ${MONO}`;

async function loadFonts(): Promise<void> {
  await Promise.all([sans(20), sans(20, true), mono(16)].map((f) => document.fonts.load(f).catch(() => [])));
}

/** Greedy word wrap; a word longer than the line is broken by characters. */
function wrap(ctx: CanvasRenderingContext2D, text: string, width: number): string[] {
  const fits = (s: string) => ctx.measureText(s).width <= width;
  const lines: string[] = [];
  for (const para of text.split('\n')) {
    let line = '';
    for (const word of para.split(/(\s+)/)) {
      if (fits(line + word)) {
        line += word;
        continue;
      }
      if (line.trim()) lines.push(line.trimEnd());
      line = word.trimStart();
      while (!fits(line)) {
        let i = 1;
        while (i < line.length && fits(line.slice(0, i + 1))) i++;
        lines.push(line.slice(0, i));
        line = line.slice(i);
      }
    }
    lines.push(line.trimEnd());
  }
  return lines;
}

function ellipsize(ctx: CanvasRenderingContext2D, text: string, width: number): string {
  if (ctx.measureText(text).width <= width) return text;
  let s = text;
  while (s && ctx.measureText(s + '…').width > width) s = s.slice(0, -1);
  return s + '…';
}

function roundRect(ctx: CanvasRenderingContext2D, x: number, y: number, w: number, h: number, r: number) {
  ctx.beginPath();
  ctx.roundRect(x, y, w, h, r);
  ctx.fill();
}

const pct = (s: number) => `${(s * 100).toFixed(s > 0.999 || s < 0.001 ? 2 : 1)}%`;
const shortSource = (r: Report) => {
  const p = new URLSearchParams(r.config);
  const m = p.get('model') ?? (typeof r.settings.manifest?.model === 'string' ? r.settings.manifest.model : '') ?? '';
  return m.replace(/^https?:\/\//, '');
};
const commit = (r: Report) => Object.values(r.settings.pins)[0]?.slice(0, 7);

export function formatDate(iso: string): string {
  const d = new Date(iso);
  const date = d.toLocaleDateString('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' });
  return `${date}, ${d.toISOString().slice(11, 16)} UTC`;
}

export function deviceName(d: string): string {
  return d === 'webgpu' ? 'WebGPU' : d === 'wasm' ? 'WebAssembly' : d;
}

/**
 * Lay out and (if `paint`) draw the card. Returns the height it needs, so the
 * first pass sizes the canvas and the second draws.
 */
function layout(ctx: CanvasRenderingContext2D, r: Report, link: string | null, t: Theme, H: number, paint: boolean): number {
  const fill = (style: string) => (ctx.fillStyle = style);
  const text = (s: string, x: number, y: number, font: string, color: string, align: CanvasTextAlign = 'left') => {
    if (!paint) return;
    ctx.font = font;
    ctx.textAlign = align;
    fill(color);
    ctx.fillText(s, x, y);
  };
  ctx.textBaseline = 'alphabetic';

  if (paint) {
    fill(t.paper);
    ctx.fillRect(0, 0, W, H);
  }

  // Brand: the loupe mark and a caption.
  let y = PAD_Y;
  if (paint) {
    ctx.save();
    ctx.translate(PAD_X, y);
    ctx.scale(28 / 24, 28 / 24);
    fill(t.accent);
    ctx.fill(new Path2D(MARK_BARREL), 'evenodd');
    ctx.strokeStyle = t.accent;
    ctx.lineWidth = MARK_BAR_WIDTH;
    ctx.lineCap = 'round';
    ctx.stroke(new Path2D(MARK_BARS));
    ctx.restore();
  }
  text('Loupette · classification report', PAD_X + 38, y + 21, sans(20), t.muted);
  y += 28 + 44;

  // Model name, up to two lines.
  ctx.font = sans(34, true);
  const title = wrap(ctx, r.name || shortSource(r) || 'Model', LEFT_W);
  const titleLines = title.length > 2 ? [title[0], ellipsize(ctx, title.slice(1).join(' '), LEFT_W)] : title;
  for (const line of titleLines) {
    text(line, PAD_X, y, sans(34, true), t.ink);
    y += 40;
  }
  // Where it came from, and how it ran.
  ctx.font = mono(15);
  const c = commit(r);
  const sub = ellipsize(ctx, [shortSource(r) + (c ? ` @ ${c}` : r.settings.unpinned.length ? ' (unpinned)' : ''), deviceName(r.settings.device), r.settings.dtype].filter(Boolean).join(' · '), LEFT_W);
  text(sub, PAD_X, y - 6, mono(15), t.muted);
  y += 22;

  // Verdict.
  const v = r.verdict;
  if (v) {
    ctx.font = sans(16);
    const score = r.scores.find((s) => s.label === v.label)?.score ?? NaN;
    const why =
      `${v.label} score ${score.toFixed(4)} is ${v.positive ? 'at or above' : 'below'} the threshold ${v.threshold.toFixed(4)}` +
      (v.point === String(v.threshold) ? '.' : ` (${v.point}).`);
    const lines = wrap(ctx, why, LEFT_W - 40).slice(0, 2);
    const h = 16 + 34 + lines.length * 22 + 14;
    if (paint) {
      fill(t.raised);
      roundRect(ctx, PAD_X, y, LEFT_W, h, 8);
    }
    text(v.positive ? v.label : v.otherwise, PAD_X + 20, y + 16 + 28, sans(30, true), v.positive ? t.accent : t.ink);
    lines.forEach((l, i) => text(l, PAD_X + 20, y + 16 + 34 + 18 + i * 22, sans(16), t.muted));
    y += h + 16;
  } else {
    y += 8;
  }

  // Scores, highest first.
  const sorted = [...r.scores].sort((a, b) => b.score - a.score);
  const shown = sorted.slice(0, MAX_LABELS);
  const labelW = 150;
  const scoreW = 90;
  const barX = PAD_X + labelW + 16;
  const barW = LEFT_W - labelW - scoreW - 32;
  shown.forEach((s, i) => {
    const cy = y + 18;
    ctx.font = sans(20, true);
    text(ellipsize(ctx, s.label, labelW), PAD_X, cy + 7, sans(20, true), t.ink);
    if (paint) {
      fill(t.raised);
      roundRect(ctx, barX, cy - 4.5, barW, 9, 4.5);
      fill(i === 0 ? t.accent : t.bar);
      roundRect(ctx, barX, cy - 4.5, Math.max(4.5, barW * s.score), 9, 4.5);
    }
    text(pct(s.score), PAD_X + LEFT_W, cy + 7, sans(20), t.soft, 'right');
    y += 38;
  });
  if (sorted.length > shown.length) {
    text(`and ${sorted.length - shown.length} more labels`, PAD_X, y + 14, sans(15), t.muted);
    y += 24;
  }
  y += 18;

  // Hashes: two lines of eight groups each.
  const hashRow = (label: string, hex: string) => {
    text(label, PAD_X, y + 18, sans(15), t.muted);
    text(groupHex(hex.slice(0, 32)), PAD_X + 160, y + 18, mono(17), t.ink);
    text(groupHex(hex.slice(32)), PAD_X + 160, y + 41, mono(17), t.ink);
    y += 60;
  };
  hashRow('Text SHA-256', r.text.sha256);
  hashRow('Settings SHA-256', r.settings_sha256);

  // The text itself, if included.
  const content = r.text.content;
  if (content != null) {
    y += 8;
    ctx.font = sans(16);
    const all = wrap(ctx, content, LEFT_W - 40).filter((l, i, a) => l || (i > 0 && a[i - 1]));
    let lines = all.slice(0, TEXT_LINES);
    if (all.length > TEXT_LINES) {
      const shownChars = [...lines.join(' ')].length;
      const rest = Math.max(0, r.text.chars - shownChars);
      lines[lines.length - 1] = ellipsize(ctx, lines[lines.length - 1] + ' …', LEFT_W - 40);
      lines = [...lines, `About ${rest.toLocaleString('en')} more characters. The full text is inside this image.`];
    }
    const h = 20 + 22 + lines.length * 24 + 12;
    if (paint) {
      fill(t.raised);
      roundRect(ctx, PAD_X, y, LEFT_W, h, 8);
    }
    text('Text', PAD_X + 20, y + 20 + 14, sans(15), t.muted);
    lines.forEach((l, i) => {
      const note = all.length > TEXT_LINES && i === lines.length - 1;
      text(l, PAD_X + 20, y + 20 + 22 + 18 + i * 24, note ? sans(15) : sans(16), note ? t.muted : t.ink);
    });
    y += h;
  }
  const leftBottom = y + PAD_Y - 8;

  // Right column.
  if (paint) {
    ctx.strokeStyle = t.rule;
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(SIDE_X - 40 + 0.5, PAD_Y);
    ctx.lineTo(SIDE_X - 40 + 0.5, H - PAD_Y);
    ctx.stroke();
  }
  let sy = PAD_Y;
  if (link) {
    // Low error correction keeps the code sparse; it is printed and scanned on screens.
    const qr = qrcode(0, 'L');
    qr.addData(link, 'Byte');
    qr.make();
    const n = qr.getModuleCount();
    // A light tile with a quiet zone, so it scans in dark mode too.
    const quiet = 3;
    const cell = SIDE / (n + 2 * quiet);
    if (paint) {
      ctx.fillStyle = '#ffffff';
      roundRect(ctx, SIDE_X, sy, SIDE, SIDE, 8);
      ctx.fillStyle = '#1b1c1e';
      for (let row = 0; row < n; row++)
        for (let col = 0; col < n; col++)
          if (qr.isDark(row, col)) ctx.fillRect(SIDE_X + (col + quiet) * cell, sy + (row + quiet) * cell, cell + 0.35, cell + 0.35);
    }
    sy += SIDE + 26;
    text('Scan to verify', SIDE_X + SIDE / 2, sy, sans(15), t.muted, 'center');
    sy += 20;
    text(new URL(link).host + '/verify', SIDE_X + SIDE / 2, sy, sans(15), t.muted, 'center');
  } else {
    ctx.font = sans(16);
    for (const l of wrap(ctx, `To check this report, open this image at ${location.host}/verify.`, SIDE)) {
      text(l, SIDE_X, sy + 16, sans(16), t.muted);
      sy += 24;
    }
  }

  const meta = [
    `${r.text.chars.toLocaleString('en')} characters · ${r.text.windows} window${r.text.windows === 1 ? '' : 's'}`,
    formatDate(r.created),
    'Text never left the browser.',
  ];
  let by = H - PAD_Y - meta.length * 22 - 64;
  text('Report ID', SIDE_X, by, sans(15), t.muted);
  text(groupHex(r.id).replace(/ /g, '-'), SIDE_X, by + 30, mono(21), t.ink);
  by += 64;
  for (const m of meta) {
    text(m, SIDE_X, by, sans(15), t.muted);
    by += 22;
  }
  const rightBottom = sy + 40 + 64 + meta.length * 22 + PAD_Y;

  return Math.max(MIN_H, Math.ceil(leftBottom), Math.ceil(rightBottom));
}

/** Render the card and embed the full report. `link` is the /verify URL for the QR code. */
export async function reportImage(r: Report, link: string | null, scale = 2): Promise<Blob> {
  await loadFonts();
  const t = theme();
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;
  const H = layout(ctx, r, link, t, MIN_H, false);
  canvas.width = W * scale;
  canvas.height = H * scale;
  ctx.scale(scale, scale);
  layout(ctx, r, link, t, H, true);
  const blob = await new Promise<Blob>((resolve, reject) => canvas.toBlob((b) => (b ? resolve(b) : reject(new Error('Could not draw the report.'))), 'image/png'));
  const png = addPngText(new Uint8Array(await blob.arrayBuffer()), PNG_KEYWORD, JSON.stringify(r));
  return new Blob([png as BlobPart], { type: 'image/png' });
}

import type { APIRoute } from 'astro';
import guide from '../../../docs/loupette-json.md?raw';

// The guide to writing loupette.json, served as plain Markdown so people and
// AI assistants can read it directly.
export const GET: APIRoute = () =>
  new Response(guide, { headers: { 'Content-Type': 'text/markdown; charset=utf-8' } });

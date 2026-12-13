import { cpSync, existsSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const __dirname = dirname(fileURLToPath(import.meta.url));
const frontendRoot = resolve(__dirname, '..');
const pdfjsRoot = resolve(frontendRoot, 'node_modules', 'pdfjs-dist');
const targetRoot = resolve(frontendRoot, 'public', 'pdfjs');

const ASSET_DIRS = ['wasm', 'cmaps', 'standard_fonts', 'iccs'];

if (!existsSync(pdfjsRoot)) {
  console.warn('[copy-pdfjs-assets] pdfjs-dist not found in node_modules; skipping copy.');
  process.exit(0);
}

mkdirSync(targetRoot, { recursive: true });

for (const dirName of ASSET_DIRS) {
  const src = resolve(pdfjsRoot, dirName);
  const dest = resolve(targetRoot, dirName);
  if (existsSync(src)) {
    cpSync(src, dest, { recursive: true, force: true });
  }
}

console.log('[copy-pdfjs-assets] Synced pdfjs-dist assets (wasm, cmaps, standard_fonts, iccs) to public/pdfjs/.');

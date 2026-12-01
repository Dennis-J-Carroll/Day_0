// Packs dist/ into one self-contained HTML page (for publishing as a claude.ai artifact).
// Usage: npm run build && node scripts/build-artifact.mjs <out.html>
import { readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const dist = new URL('../dist/', import.meta.url).pathname;
const out = process.argv[2] ?? join(dist, 'dozen-artifact.html');
const html = readFileSync(join(dist, 'index.html'), 'utf8');
const css = [...html.matchAll(/<link rel="stylesheet"[^>]*href="\.\/([^"]+)"[^>]*>/g)].map((m) => readFileSync(join(dist, m[1]), 'utf8'));
const js = [...html.matchAll(/<script type="module"[^>]*src="\.\/([^"]+)"[^>]*><\/script>/g)].map((m) => readFileSync(join(dist, m[1]), 'utf8'));
if (!css.length || !js.length) throw new Error('could not find built assets in dist/index.html');
if (js.some((s) => s.includes('</script'))) throw new Error('bundle contains </script');

const page = `<title>Dozen</title>
<meta name="theme-color" content="#0d0f14">
<style>${css.join('\n')}</style>
<div id="root"></div>
<script type="module">${js.join('\n')}</script>
`;
writeFileSync(out, page);
console.log(`wrote ${out} (${(page.length / 1024).toFixed(0)} KB)`);

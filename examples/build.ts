// Builds an example: node --experimental-strip-types examples/build.ts <name> [outDir]
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { buildNro } from '../tools/native.ts';

const here = path.dirname(fileURLToPath(import.meta.url));
const name = process.argv[2] ?? 'sprites';
const outDir = process.argv[3] ?? path.join(here, name, 'build');
const t0 = Date.now();
const r = await buildNro({
  name: `nxk_${name}`,
  outDir,
  objDir: path.join(outDir, 'obj'),
  sources: [path.join(here, name, 'main.cpp')],
  title: `NXKit ${name}`,
  author: 'NXKit',
  log: (l) => console.log(l),
});
console.log(`${r.nro} (${r.compiled} compiled, ${r.cached} cached, ${Date.now() - t0} ms)`);

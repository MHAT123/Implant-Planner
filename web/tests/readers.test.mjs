// node web/tests/readers.test.mjs REF.json FILE_OR_DIR...  — each input must read to the reference volume
import {readFileSync, readdirSync, statSync} from 'node:fs';
import {join, basename} from 'node:path';
import {readVolumeFiles} from '../js/importers.js';
const ref = JSON.parse(readFileSync(process.argv[2], 'utf8'));
let fails = 0;
for (const input of process.argv.slice(3)) {
  const paths = statSync(input).isDirectory() ? readdirSync(input).map(f => join(input, f)) : [input];
  const files = paths.map(p => new File([readFileSync(p)], basename(p)));
  const t0 = Date.now(), v = await readVolumeFiles(files);
  const n = v.dims[0] * v.dims[1], want = new Map(ref.pts.map((p, i) => [p[2], []])); ref.pts.forEach((p, i) => want.get(p[2]).push(i));
  let sum = 0n, bad = 0;
  for await (const {k, data} of v.slices()) { let s = 0; for (let i = 0; i < n; i++) s += data[i]; sum += BigInt(s);
    for (const i of want.get(k) || []) { const p = ref.pts[i]; if (data[p[1] * v.dims[0] + p[0]] !== ref.vals[i]) bad++; } }
  const geo = Math.max(...v.origin.map((x, i) => Math.abs(x - ref.origin[i])), ...v.matrix.flat().map((x, i) => Math.abs(x - ref.matrix.flat()[i])));
  const ok = bad === 0 && sum === BigInt(ref.sum) && geo < 1e-4 && v.dims.join() === ref.dims.join();
  if (!ok) fails++;
  console.log(`${ok ? 'PASS' : 'FAIL'} ${input}: dims ${v.dims} geometry error ${geo.toExponential(1)} voxel mismatches ${bad} sum ${sum === BigInt(ref.sum) ? 'equal' : 'DIFFERENT'} (${Date.now() - t0} ms)`);
}
process.exit(fails ? 1 : 0);

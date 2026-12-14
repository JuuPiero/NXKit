/**
 * NXKit build driver: compiles C / C++ sources with devkitA64 (parallel, object cache by dependency
 * mtimes), compiles the kit's GLSL shaders with uam into an embedded source, links against libnx +
 * deko3d and packs a .nro (nacp, icon, romfs folder).
 *
 * Engine-independent: callers pass their sources, include dirs, defines and app metadata.
 */
import { spawn } from 'node:child_process';
import crypto from 'node:crypto';
import fs from 'node:fs';
import os from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

/** NXKit's own folder (tools/..): pass `root` when this file is bundled elsewhere. */
export function nxkitPaths(root?: string) {
  const r = root ?? path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
  const native = path.join(r, 'native');
  const src = path.join(native, 'src');
  return {
    root: r,
    include: path.join(native, 'include'),
    sources: fs.readdirSync(src).filter((f) => /\.(c|cpp)$/.test(f)).map((f) => path.join(src, f)),
    shaders: path.join(native, 'shaders'),
    /** DejaVu Sans (free license, assets/fonts/DejaVu-LICENSE.txt): a default font for text baking */
    defaultFont: path.join(r, 'assets', 'fonts', 'DejaVuSans.ttf'),
  };
}

/** devkitPro root: $DEVKITPRO (Windows path or an msys /opt/devkitpro that exists), else common installs. */
export function defaultDevkitPro(): string {
  const env = process.env.DEVKITPRO;
  const candidates = [env && !env.startsWith('/opt/') ? env : '', 'C:/devkitPro', 'D:/devkitPro', 'E:/devkitPro', 'E:/App/devkitPro', 'D:/App/devkitPro', '/opt/devkitpro'];
  for (const c of candidates) if (c && fs.existsSync(path.join(c, 'libnx', 'switch.specs'))) return c;
  return env ?? 'C:/devkitPro';
}

export interface Toolchain {
  devkitPro: string;
  gcc: string;
  gxx: string;
  uam: string;
  elf2nro: string;
  nacptool: string;
  libnx: string;
}

export function toolchain(devkitPro = defaultDevkitPro()): Toolchain {
  const exe = process.platform === 'win32' ? '.exe' : '';
  const bin = path.join(devkitPro, 'devkitA64', 'bin');
  const tools = path.join(devkitPro, 'tools', 'bin');
  return {
    devkitPro,
    gcc: path.join(bin, `aarch64-none-elf-gcc${exe}`),
    gxx: path.join(bin, `aarch64-none-elf-g++${exe}`),
    uam: path.join(tools, `uam${exe}`),
    elf2nro: path.join(tools, `elf2nro${exe}`),
    nacptool: path.join(tools, `nacptool${exe}`),
    libnx: path.join(devkitPro, 'libnx'),
  };
}

/** Problems that stop a build before it starts. */
export function checkToolchain(t: Toolchain): string[] {
  const errors: string[] = [];
  for (const [name, p] of [['devkitA64 g++', t.gxx], ['uam', t.uam], ['elf2nro', t.elf2nro], ['nacptool', t.nacptool]] as const)
    if (!fs.existsSync(p)) errors.push(`${name} not found (${p}): install devkitPro's switch-dev group`);
  if (!fs.existsSync(path.join(t.libnx, 'lib', 'libdeko3d.a'))) errors.push(`deko3d not found in ${t.libnx}/lib: install devkitPro's deko3d package`);
  return errors;
}

export const ARCH_FLAGS = ['-march=armv8-a+crc+crypto', '-mtune=cortex-a57', '-mtp=soft', '-fPIE'];

export interface ShaderSource {
  /** GLSL file */
  file: string;
  stage: 'vert' | 'frag' | 'comp' | 'geom' | 'tess_ctrl' | 'tess_eval';
  /** C symbol: `<symbol>` bytes + `<symbol>_size` */
  symbol: string;
}

export interface BuildOptions {
  toolchain?: Toolchain;
  /** NXKit checkout (consumers that bundle this module must pass it: import.meta.url is then theirs) */
  kitRoot?: string;
  /** output name (<outDir>/<name>.nro) */
  name: string;
  outDir: string;
  /** object cache folder */
  objDir: string;
  /** app sources (NXKit's own sources are added unless `noKitSources`) */
  sources: string[];
  /** sources compiled with flags of their own after the common ones (third-party libraries: -std=gnu17, -I, -D...) */
  sourceGroups?: { sources: string[]; flags: string[] }[];
  noKitSources?: boolean;
  includeDirs?: string[];
  defines?: string[];
  /** extra compile flags (both C and C++) */
  cflags?: string[];
  cxxflags?: string[];
  /** extra link inputs / flags (archives, -l...) placed before libnx */
  linkLibs?: string[];
  /** C++ exceptions (default off) */
  exceptions?: boolean;
  optimize?: string;
  /** shaders embedded as byte arrays (NXKit's own are always added) */
  shaders?: ShaderSource[];
  romfsDir?: string;
  title?: string;
  author?: string;
  version?: string;
  /** 256 x 256 JPEG */
  icon?: string;
  jobs?: number;
  log?: (line: string) => void;
}

export interface BuildResult {
  nro: string;
  elf: string;
  compiled: number;
  cached: number;
}

function run(cmd: string, args: string[], cwd?: string): Promise<{ code: number; out: string }> {
  return new Promise((resolve) => {
    const p = spawn(cmd, args, { cwd, windowsHide: true });
    let out = '';
    p.stdout.on('data', (d) => (out += d));
    p.stderr.on('data', (d) => (out += d));
    p.on('error', (e) => resolve({ code: -1, out: String(e) }));
    p.on('close', (code) => resolve({ code: code ?? -1, out }));
  });
}

/** true when the object is missing or older than its source / any header in its .d file */
function stale(obj: string, dep: string, src: string): boolean {
  if (!fs.existsSync(obj) || !fs.existsSync(dep)) return true;
  const t = fs.statSync(obj).mtimeMs;
  if (fs.statSync(src).mtimeMs > t) return true;
  const text = fs.readFileSync(dep, 'utf8').replace(/\\\r?\n/g, ' ');
  // the target ends at ": " (Windows paths have drive colons)
  const sep = text.search(/:\s/);
  const files = text.slice(sep + 1).trim().split(/(?<!\\)\s+/).map((f) => f.replace(/\\ /g, ' ')).filter(Boolean);
  for (const f of files) {
    try {
      if (fs.statSync(f).mtimeMs > t) return true;
    } catch {
      return true;
    }
  }
  return false;
}

async function pool<T>(items: T[], jobs: number, fn: (x: T) => Promise<void>): Promise<void> {
  let i = 0;
  const workers = Array.from({ length: Math.max(1, Math.min(jobs, items.length)) }, async () => {
    while (i < items.length) await fn(items[i++]);
  });
  await Promise.all(workers);
}

/**
 * uam bakes Mesa's default uniform block (state variables) into each program's constbuf 1 and nothing fills it at run
 * time: a fragment shader using dFdy / interpolateAtOffset gets the window y-transform vec4 there as zeros, and Mesa
 * multiplies the y derivative / offset by its x (dFdy returned 0). When that block is exactly one vec4 of zeros
 * (programs whose GLSL declares no default-block uniforms), its x becomes -1: derivatives and offsets along y follow
 * GL's convention (y up), like the WebGL programs the shaders come from. DKSH layout: header (magic, header size,
 * control size, code size, programs offset, count), program headers (type, entry, gprs, constbuf1 offset in the code
 * section, constbuf1 size, ...); the code section follows the control section.
 */
export function patchWposTransform(dksh: Buffer): Buffer {
  if (dksh.length < 24 || dksh.toString('latin1', 0, 4) !== 'DKSH') return dksh;
  const controlSize = dksh.readUInt32LE(8), programs = dksh.readUInt32LE(16), count = dksh.readUInt32LE(20);
  for (let i = 0; i < count; i++) {
    const p = programs + i * 64;
    if (p + 20 > controlSize) break;
    const off = dksh.readUInt32LE(p + 12), size = dksh.readUInt32LE(p + 16);
    const at = controlSize + off;
    if (size !== 16 || at + 16 > dksh.length) continue;
    let zero = true;
    for (let k = 0; k < 16; k++) if (dksh[at + k]) zero = false;
    if (zero) dksh.writeFloatLE(-1, at);
  }
  return dksh;
}

/** Compiles one GLSL file with uam, cached in cacheDir by content: the .dksh bytes (patchWposTransform), or uam's output on failure. */
export async function uamCompile(t: Toolchain, file: string, stage: ShaderSource['stage'], cacheDir: string, name = 'shader'): Promise<{ bytes?: Buffer; error?: string }> {
  fs.mkdirSync(cacheDir, { recursive: true });
  const glsl = fs.readFileSync(file);
  const key = crypto.createHash('sha1').update(glsl).update(stage).digest('hex').slice(0, 16);
  const out = path.join(cacheDir, `${name}-${key}.dksh`);
  if (!fs.existsSync(out)) {
    const r = await run(t.uam, ['-s', stage, '-o', out, file]);
    if (r.code !== 0 || !fs.existsSync(out)) return { error: r.out.trim() || `uam exited with ${r.code}` };
  }
  return { bytes: patchWposTransform(fs.readFileSync(out)) };
}

/** Compiles shaders with uam (cached by content) and writes one C source embedding them. */
async function compileShaders(t: Toolchain, shaders: ShaderSource[], objDir: string): Promise<string> {
  const dir = path.join(objDir, 'shaders');
  let c = '// generated by NXKit tools/native.ts: shaders compiled by uam\n#include <stdint.h>\n';
  for (const s of shaders) {
    const r = await uamCompile(t, s.file, s.stage, dir, s.symbol);
    if (!r.bytes) throw new Error(`uam failed for ${s.file}:\n${r.error}`);
    const bytes = r.bytes;
    c += `extern const uint8_t ${s.symbol}[] __attribute__((aligned(256))) = {${Array.from(bytes).join(',')}};\n`;
    c += `extern const uint32_t ${s.symbol}_size = ${bytes.length};\n`;
  }
  const file = path.join(objDir, 'nxk_shaders.cpp');
  const prev = fs.existsSync(file) ? fs.readFileSync(file, 'utf8') : '';
  if (prev !== c) fs.writeFileSync(file, c);
  return file;
}

export async function buildNro(o: BuildOptions): Promise<BuildResult> {
  const t = o.toolchain ?? toolchain();
  const log = o.log ?? (() => {});
  const errors = checkToolchain(t);
  if (errors.length) throw new Error(errors.join('\n'));
  const kit = nxkitPaths(o.kitRoot);
  fs.mkdirSync(o.objDir, { recursive: true });
  fs.mkdirSync(o.outDir, { recursive: true });

  // every <name>_vsh.glsl / <name>_fsh.glsl of the kit → nxk_shader_<name>_vsh / _fsh
  const kitShaders: ShaderSource[] = fs
    .readdirSync(kit.shaders)
    .filter((f) => /_(vsh|fsh)\.glsl$/.test(f))
    .sort()
    .map((f) => ({ file: path.join(kit.shaders, f), stage: f.endsWith('_vsh.glsl') ? 'vert' : 'frag', symbol: `nxk_shader_${f.slice(0, -5)}` }));
  const shaderSrc = await compileShaders(t, [...kitShaders, ...(o.shaders ?? [])], o.objDir);
  const sources: { src: string; flags: string[] }[] = [
    ...[...(o.noKitSources ? [] : kit.sources), ...o.sources, shaderSrc].map((src) => ({ src, flags: [] as string[] })),
    ...(o.sourceGroups ?? []).flatMap((g) => g.sources.map((src) => ({ src, flags: g.flags }))),
  ];

  const common = [
    ...ARCH_FLAGS, '-g', '-Wall', o.optimize ?? '-O2', '-ffunction-sections', '-fdata-sections', '-D__SWITCH__',
    ...(o.defines ?? []).map((d) => `-D${d}`),
    ...[kit.include, ...(o.includeDirs ?? []), path.join(t.libnx, 'include'), path.join(t.devkitPro, 'portlibs', 'switch', 'include')].map((d) => `-I${d}`),
    ...(o.cflags ?? []),
  ];
  const cxx = ['-std=gnu++17', '-fno-rtti', o.exceptions ? '-fexceptions' : '-fno-exceptions', ...(o.cxxflags ?? [])];
  const flagsKey = crypto.createHash('sha1').update(JSON.stringify([common, cxx])).digest('hex').slice(0, 10);

  let compiled = 0, cached = 0;
  const objects: string[] = [];
  const failures: string[] = [];
  const jobs = o.jobs ?? Math.max(1, os.cpus().length);
  await pool(sources, jobs, async ({ src, flags }) => {
    const isC = src.endsWith('.c');
    const base = `${path.basename(src).replace(/\.[^.]+$/, '')}-${crypto.createHash('sha1').update(path.resolve(src) + flagsKey + flags.join(' ')).digest('hex').slice(0, 12)}`;
    const obj = path.join(o.objDir, `${base}.o`);
    const dep = path.join(o.objDir, `${base}.d`);
    objects.push(obj);
    if (!stale(obj, dep, src)) {
      cached++;
      return;
    }
    const args = [...common, ...(isC ? ['-std=gnu11'] : cxx), ...flags, '-MMD', '-MF', dep, '-c', src, '-o', obj];
    const r = await run(isC ? t.gcc : t.gxx, args);
    if (r.code !== 0) {
      failures.push(`${src}:\n${r.out}`);
      return;
    }
    if (r.out.trim()) log(r.out.trim());
    compiled++;
  });
  if (failures.length) throw new Error(`compile failed:\n${failures.join('\n')}`);

  const elf = path.join(o.outDir, `${o.name}.elf`);
  const link = [
    `-specs=${path.join(t.libnx, 'switch.specs')}`, ...ARCH_FLAGS, '-g', '-Wl,--gc-sections', `-Wl,-Map,${path.join(o.objDir, `${o.name}.map`)}`,
    ...objects.sort(), ...(o.linkLibs ?? []), `-L${path.join(t.libnx, 'lib')}`, `-L${path.join(t.devkitPro, 'portlibs', 'switch', 'lib')}`, '-ldeko3d', '-lnx', '-lm', '-o', elf,
  ];
  const lr = await run(t.gxx, link);
  if (lr.code !== 0) throw new Error(`link failed:\n${lr.out}`);

  const nacp = path.join(o.objDir, `${o.name}.nacp`);
  const nr = await run(t.nacptool, ['--create', o.title ?? o.name, o.author ?? 'Unspecified Author', o.version ?? '1.0.0', nacp]);
  if (nr.code !== 0) throw new Error(`nacptool failed:\n${nr.out}`);
  const nro = path.join(o.outDir, `${o.name}.nro`);
  const args = [elf, nro, `--nacp=${nacp}`, `--icon=${o.icon ?? path.join(t.libnx, 'default_icon.jpg')}`];
  if (o.romfsDir) args.push(`--romfsdir=${o.romfsDir}`);
  const er = await run(t.elf2nro, args);
  if (er.code !== 0) throw new Error(`elf2nro failed:\n${er.out}`);
  return { nro, elf, compiled, cached };
}

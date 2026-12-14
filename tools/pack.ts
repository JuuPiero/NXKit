/**
 * Packed files of NXKit builds: "NXZ0", u32 unpacked size, raw DEFLATE stream — unpacked on the console by
 * `nxk::platform::readPackedFile` (native/include/nxk/inflate.h), which also accepts files stored as they are.
 */
import zlib from 'node:zlib';

/** `data` packed, or `data` itself when packing saves less than `minSaving` (fraction of the size). */
export function packFile(data: Buffer, minSaving = 0.03, level = 9): Buffer {
  if (data.length < 64) return data;
  const z = zlib.deflateRawSync(data, { level });
  if (z.length + 8 > data.length * (1 - minSaving)) return data;
  const head = Buffer.alloc(8);
  head.write('NXZ0', 0, 'latin1');
  head.writeUInt32LE(data.length, 4);
  return Buffer.concat([head, z]);
}

export function isPacked(data: Buffer): boolean {
  return data.length >= 8 && data.toString('latin1', 0, 4) === 'NXZ0';
}

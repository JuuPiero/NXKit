// NXKit - DEFLATE decoder (RFC 1951) and the packed-file container of NXKit builds.
// The Switch portlibs have no zlib: this is a small table-driven decoder (no allocation, no globals but
// the fixed tables built once).
//
// Packed files (tools/pack.ts `packFile`): "NXZ0", u32 unpacked size, raw DEFLATE stream. Files the
// build didn't pack (packing saved too little) are stored as they are: readPackedFile accepts both.
#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>

namespace nxk {

// Decodes a raw DEFLATE stream into dst (exactly dstLen bytes expected). false = corrupt data, input
// overrun or output overflow. `written` (optional) = bytes produced.
bool inflate(const uint8_t* src, size_t srcLen, uint8_t* dst, size_t dstLen, size_t* written = nullptr);
// zlib stream (2-byte header, Adler-32 not checked): PNG IDAT data.
bool inflateZlib(const uint8_t* src, size_t srcLen, uint8_t* dst, size_t dstLen, size_t* written = nullptr);

namespace platform {
// readFile + unpacking of "NXZ0" files; other files are returned as read.
bool readPackedFile(const char* path, std::vector<uint8_t>& out);
}  // namespace platform

}  // namespace nxk

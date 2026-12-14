// NXKit - DEFLATE decoder (RFC 1951): 10-bit lookup tables for the Huffman codes (longer codes are
// decoded bit by bit, canonical-code style), 64-bit bit buffer, back references copied with memcpy /
// memset where they don't overlap themselves.
#include "nxk/inflate.h"

#include <cstring>

#include "nxk/platform.h"

namespace nxk {
namespace {

constexpr int kFast = 10;
constexpr int kMaxBits = 15;

struct Bits {
    const uint8_t* p;
    const uint8_t* end;
    uint64_t buf = 0;
    int cnt = 0;
    int over = 0;  // zero bytes appended past the input (lookahead), see `overrun`

    Bits(const uint8_t* s, size_t n) : p(s), end(s + n) {}
    inline void refill() {
        while (cnt <= 56) {
            uint64_t b = 0;
            if (p < end) b = *p++;
            else over++;
            buf |= b << cnt;
            cnt += 8;
        }
    }
    inline void drop(int n) {
        buf >>= n;
        cnt -= n;
    }
    inline uint32_t get(int n) {
        if (cnt < n) refill();
        uint32_t v = (uint32_t)(buf & ((1ull << n) - 1));
        drop(n);
        return v;
    }
    // bits taken beyond the end of the input
    bool overrun() const { return over * 8 > cnt; }
};

struct Huff {
    uint16_t fast[1 << kFast];  // (length << 9) | symbol, 0 = longer code
    uint16_t count[kMaxBits + 1];
    uint16_t symbol[288];
};

bool build(Huff& h, const uint8_t* lens, int n) {
    memset(h.count, 0, sizeof h.count);
    for (int i = 0; i < n; i++) h.count[lens[i]]++;
    h.count[0] = 0;
    int left = 1;
    for (int len = 1; len <= kMaxBits; len++) {
        left = (left << 1) - h.count[len];
        if (left < 0) return false;  // over-subscribed (incomplete codes are allowed: one distance code)
    }
    uint16_t offs[kMaxBits + 2];
    offs[1] = 0;
    for (int len = 1; len < kMaxBits; len++) offs[len + 1] = offs[len] + h.count[len];
    for (int s = 0; s < n; s++)
        if (lens[s]) h.symbol[offs[lens[s]]++] = (uint16_t)s;
    memset(h.fast, 0, sizeof h.fast);
    int code = 0, idx = 0;
    for (int len = 1; len <= kMaxBits; len++) {
        for (int k = 0; k < h.count[len]; k++, code++) {
            int sym = h.symbol[idx++];
            if (len > kFast) continue;
            int rev = 0;  // codes are stored most significant bit first
            for (int b = 0; b < len; b++) rev |= ((code >> b) & 1) << (len - 1 - b);
            for (int j = rev; j < (1 << kFast); j += 1 << len) h.fast[j] = (uint16_t)((len << 9) | sym);
        }
        code <<= 1;
    }
    return true;
}

inline int decode(Bits& b, const Huff& h) {
    if (b.cnt < kMaxBits) b.refill();
    uint32_t e = h.fast[b.buf & ((1u << kFast) - 1)];
    if (e) {
        b.drop((int)(e >> 9));
        return (int)(e & 511);
    }
    int code = 0, first = 0, index = 0;
    for (int len = 1; len <= kMaxBits; len++) {
        code |= (int)(b.buf & 1);
        b.drop(1);
        int count = h.count[len];
        if (code - count < first) return h.symbol[index + (code - first)];
        index += count;
        first = (first + count) << 1;
        code <<= 1;
    }
    return -1;
}

const uint16_t kLenBase[29] = {3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131, 163, 195, 227, 258};
const uint8_t kLenExtra[29] = {0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0};
const uint16_t kDistBase[30] = {1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577};
const uint8_t kDistExtra[30] = {0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13, 13};

struct Fixed {
    Huff lit, dist;
    Fixed() {
        uint8_t l[288];
        int i = 0;
        for (; i < 144; i++) l[i] = 8;
        for (; i < 256; i++) l[i] = 9;
        for (; i < 280; i++) l[i] = 7;
        for (; i < 288; i++) l[i] = 8;
        build(lit, l, 288);
        uint8_t d[30];
        memset(d, 5, sizeof d);
        build(dist, d, 30);
    }
};

bool codes(Bits& b, const Huff& lit, const Huff& dist, uint8_t* dst, size_t dstLen, size_t& pos) {
    for (;;) {
        int sym = decode(b, lit);
        if (sym < 256) {
            if (sym < 0 || pos >= dstLen) return false;
            dst[pos++] = (uint8_t)sym;
        } else if (sym == 256) {
            return true;
        } else {
            sym -= 257;
            if (sym >= 29) return false;
            size_t len = kLenBase[sym] + b.get(kLenExtra[sym]);
            int ds = decode(b, dist);
            if (ds < 0 || ds >= 30) return false;
            size_t d = kDistBase[ds] + b.get(kDistExtra[ds]);
            if (d > pos || len > dstLen - pos) return false;
            uint8_t* o = dst + pos;
            const uint8_t* s = o - d;
            if (d >= len) memcpy(o, s, len);
            else if (d == 1) memset(o, s[0], len);
            else
                for (size_t i = 0; i < len; i++) o[i] = s[i];
            pos += len;
        }
        if (b.over > 16) return false;  // ran far past the input: corrupt stream
    }
}

bool stored(Bits& b, uint8_t* dst, size_t dstLen, size_t& pos) {
    b.drop(b.cnt & 7);
    uint32_t len = b.get(16), nlen = b.get(16);
    if ((len ^ 0xffff) != nlen || len > dstLen - pos) return false;
    if (b.over && (int)len > b.cnt / 8 - b.over) return false;
    while (len && b.cnt >= 8) {  // bytes already in the bit buffer
        dst[pos++] = (uint8_t)b.buf;
        b.drop(8);
        len--;
    }
    if (len) {
        if ((size_t)(b.end - b.p) < len) return false;
        memcpy(dst + pos, b.p, len);
        b.p += len;
        pos += len;
    }
    return true;
}

bool dynamic(Bits& b, uint8_t* dst, size_t dstLen, size_t& pos) {
    int nlen = (int)b.get(5) + 257, ndist = (int)b.get(5) + 1, ncode = (int)b.get(4) + 4;
    if (nlen > 286 || ndist > 30) return false;
    static const uint8_t kOrder[19] = {16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15};
    uint8_t lens[320] = {0};
    for (int i = 0; i < ncode; i++) lens[kOrder[i]] = (uint8_t)b.get(3);
    Huff lc, lit, dist;
    if (!build(lc, lens, 19)) return false;
    int idx = 0;
    while (idx < nlen + ndist) {
        int sym = decode(b, lc);
        if (sym < 0) return false;
        if (sym < 16) {
            lens[idx++] = (uint8_t)sym;
            continue;
        }
        uint8_t v = 0;
        int rep;
        if (sym == 16) {
            if (idx == 0) return false;
            v = lens[idx - 1];
            rep = 3 + (int)b.get(2);
        } else if (sym == 17) {
            rep = 3 + (int)b.get(3);
        } else {
            rep = 11 + (int)b.get(7);
        }
        if (idx + rep > nlen + ndist) return false;
        while (rep--) lens[idx++] = v;
    }
    if (lens[256] == 0) return false;
    if (!build(lit, lens, nlen) || !build(dist, lens + nlen, ndist)) return false;
    return codes(b, lit, dist, dst, dstLen, pos);
}

}  // namespace

bool inflate(const uint8_t* src, size_t srcLen, uint8_t* dst, size_t dstLen, size_t* written) {
    static const Fixed fixed;
    Bits b(src, srcLen);
    size_t pos = 0;
    uint32_t last;
    do {
        last = b.get(1);
        uint32_t type = b.get(2);
        bool ok = type == 0   ? stored(b, dst, dstLen, pos)
                  : type == 1 ? codes(b, fixed.lit, fixed.dist, dst, dstLen, pos)
                  : type == 2 ? dynamic(b, dst, dstLen, pos)
                              : false;
        if (!ok || b.overrun()) return false;
    } while (!last);
    if (written) *written = pos;
    return written || pos == dstLen;
}

bool inflateZlib(const uint8_t* src, size_t srcLen, uint8_t* dst, size_t dstLen, size_t* written) {
    if (srcLen < 2 || (src[0] & 15) != 8 || ((src[0] << 8) | src[1]) % 31 != 0 || (src[1] & 32)) return false;
    return inflate(src + 2, srcLen - 2, dst, dstLen, written);
}

namespace platform {

bool readPackedFile(const char* path, std::vector<uint8_t>& out) {
    std::vector<uint8_t> raw;
    if (!readFile(path, raw)) return false;
    if (raw.size() < 8 || memcmp(raw.data(), "NXZ0", 4) != 0) {
        out.swap(raw);
        return true;
    }
    uint32_t n;
    memcpy(&n, raw.data() + 4, 4);
    out.resize(n);
    if (!inflate(raw.data() + 8, raw.size() - 8, out.data(), n)) {
        logf("corrupt packed file %s", path);
        out.clear();
        return false;
    }
    return true;
}

}  // namespace platform
}  // namespace nxk

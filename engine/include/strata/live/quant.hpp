// include/strata/live/quant.hpp - numbers into the block formats the engine computes with, for weights that are changed
// while the model runs (docs/LIVE_WEIGHTS.md).  artifact/dequant.hpp is the way back.
//
// The scales are found by a search with least squares, written for this file from the format descriptions alone.  Speed
// matters little here: a change touches a few rows, not a model.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::live {

/// fp32 to fp16, to the nearest and halves to the even one, without the F16C instructions
inline uint16_t to_f16(float x) {
    uint32_t u;
    std::memcpy(&u, &x, 4);
    const uint16_t sign = (uint16_t) ((u >> 16) & 0x8000);
    const int e = (int) ((u >> 23) & 255);
    uint32_t m = u & 0x7fffff;
    if (e == 255) return (uint16_t) (sign | 0x7c00 | (m ? 0x200 : 0));
    int he = e - 112;
    if (he >= 31) return (uint16_t) (sign | 0x7c00);
    int drop = 13;
    if (he <= 0) {   // below the smallest normal number: the leading one becomes a stored bit
        if (he < -10) return sign;
        m |= 0x800000;
        drop = 14 - he;
        he = 0;
    }
    uint32_t h = ((uint32_t) he << 10) + (m >> drop);
    const uint32_t rest = m & ((1u << drop) - 1), half = 1u << (drop - 1);
    if (rest > half || (rest == half && (h & 1))) ++h;   // may carry into the exponent, which is right
    return (uint16_t) (sign | h);
}

inline float from_f16(uint16_t h) {
    const int e = (h >> 10) & 31, m = h & 1023;
    const float v = e == 31 ? (m ? NAN : INFINITY) : e ? std::ldexp((float) (1024 + m), e - 25) : std::ldexp((float) m, -24);
    return (h & 0x8000) ? -v : v;
}

inline float whole(float x, float lo, float hi) { return std::max(lo, std::min(hi, std::nearbyint(x))); }

/// The scale s for which s * q, q whole from -top to top - 1, comes nearest to n numbers (0 when all of them are 0)
inline float scale_for(const float* x, int n, int top) {
    float most = 0;
    for (int i = 0; i < n; ++i) if (std::fabs(x[i]) > std::fabs(most)) most = x[i];
    if (most == 0) return 0;
    double best = -1;
    float s = 0;
    for (int k = -9; k <= 9; ++k) {
        const float inv = -((float) top + 0.1f * (float) k) / most;   // the largest number becomes about -top
        double xq = 0, qq = 0;
        for (int i = 0; i < n; ++i) { const double q = whole(x[i] * inv, (float) -top, (float) (top - 1)); xq += x[i] * q; qq += q * q; }
        if (qq > 0 && xq * xq / qq > best) { best = xq * xq / qq; s = (float) (xq / qq); }
    }
    return s;
}

/// Scale and minimum for which s * q - m, q whole from 0 to top and m >= 0, comes nearest to n numbers
inline void scale_and_min_for(const float* x, int n, int top, float& s, float& m) {
    float lo = 0, hi = x[0];
    for (int i = 0; i < n; ++i) { lo = std::min(lo, x[i]); hi = std::max(hi, x[i]); }
    s = 0; m = -lo;
    if (hi <= lo) return;
    double best = -1;
    for (int k = -6; k <= 14; ++k) {
        float ts = (hi - lo) / ((float) top + 0.1f * (float) k), tm = -lo;
        for (int round = 0; round < 2; ++round) {   // whole numbers for this scale, then the best scale and minimum for them
            double sq = 0, sqq = 0, sx = 0, sxq = 0;
            for (int i = 0; i < n; ++i) {
                const double q = whole((x[i] + tm) / ts, 0, (float) top);
                sq += q; sqq += q * q; sx += x[i]; sxq += x[i] * q;
            }
            const double det = n * sqq - sq * sq;
            if (det <= 0) break;
            double a = (n * sxq - sx * sq) / det, c = (sx - a * sq) / n;
            if (c > 0) { c = 0; a = sqq > 0 ? sxq / sqq : 0; }
            if (a <= 0) break;
            ts = (float) a; tm = (float) -c;
        }
        double err = 0;
        for (int i = 0; i < n; ++i) { const double d = ts * whole((x[i] + tm) / ts, 0, (float) top) - tm - x[i]; err += d * d; }
        if (best < 0 || err < best) { best = err; s = ts; m = tm; }
    }
}

/// 32 numbers, a fp16 scale and whole numbers up to 127 (Q8_0)
inline bool q8_0_block(const float* x, uint8_t* out) {
    float most = 0;
    for (int i = 0; i < 32; ++i) most = std::max(most, std::fabs(x[i]));
    const uint16_t h = to_f16(most / 127.f);
    const float d = from_f16(h);
    std::memset(out, 0, 34);
    if (!std::isfinite(d)) return false;
    std::memcpy(out, &h, 2);
    if (d > 0) for (int i = 0; i < 32; ++i) out[2 + i] = (uint8_t) (int8_t) whole(x[i] / d, -127, 127);
    return true;
}

/// 32 numbers, a fp16 scale and whole numbers of 4 bits (Q4_0) or 5 bits, the fifth ones apart (Q5_0)
inline bool q45_0_block(const float* x, uint8_t* out, bool five) {
    const int top = five ? 16 : 8;
    const uint16_t h = to_f16(scale_for(x, 32, top));
    const float d = from_f16(h);
    uint8_t* const low = out + (five ? 6 : 2);
    std::memset(out, 0, five ? 22 : 18);
    if (!std::isfinite(d)) return false;
    std::memcpy(out, &h, 2);
    uint32_t fifth = 0;
    for (int i = 0; i < 32; ++i) {
        const uint32_t q = (uint32_t) (top + (d != 0 ? (int) whole(x[i] / d, (float) -top, (float) (top - 1)) : 0));
        low[i & 15] |= (uint8_t) ((q & 15) << (i < 16 ? 0 : 4));
        fifth |= (q >> 4) << i;
    }
    if (five) std::memcpy(out + 2, &fifth, 4);
    return true;
}

/// 256 numbers in eight groups of 32, each with a scale and a minimum of 6 bits (Q4_K, Q5_K)
inline bool q45_K_block(const float* x, uint8_t* out, bool five) {
    const int top = five ? 31 : 15;
    float s[8], m[8], most_s = 0, most_m = 0;
    for (int g = 0; g < 8; ++g) {
        scale_and_min_for(x + 32 * g, 32, top, s[g], m[g]);
        most_s = std::max(most_s, s[g]);
        most_m = std::max(most_m, m[g]);
    }
    std::memset(out, 0, five ? 176 : 144);
    const uint16_t hs = to_f16(most_s / 63.f), hm = to_f16(most_m / 63.f);
    const float ds = from_f16(hs), dm = from_f16(hm);
    if (!std::isfinite(ds) || !std::isfinite(dm)) return false;
    std::memcpy(out, &hs, 2);
    std::memcpy(out + 2, &hm, 2);
    uint8_t* const sc = out + 4;
    uint8_t* const high = out + 16;
    uint8_t* const low = out + (five ? 48 : 16);
    for (int g = 0; g < 8; ++g) {
        const int ks = ds > 0 ? (int) whole(s[g] / ds, 0, 63) : 0, km = dm > 0 ? (int) whole(m[g] / dm, 0, 63) : 0;
        if (g < 4) { sc[g] |= (uint8_t) ks; sc[g + 4] |= (uint8_t) km; }
        else {
            sc[g + 4] |= (uint8_t) ((ks & 15) | (km & 15) << 4);
            sc[g - 4] |= (uint8_t) ((ks >> 4) << 6);
            sc[g] |= (uint8_t) ((km >> 4) << 6);
        }
        const float gs = ds * (float) ks, gm = dm * (float) km;
        for (int i = 0; i < 32; ++i) {
            const int q = gs > 0 ? (int) whole((x[32 * g + i] + gm) / gs, 0, (float) top) : 0;
            low[32 * (g / 2) + i] |= (uint8_t) ((q & 15) << (g & 1 ? 4 : 0));
            if (five) high[i] |= (uint8_t) ((q >> 4) << g);
        }
    }
    return true;
}

/// 256 numbers in sixteen groups of 16, each with a whole number up to 127 as its scale (Q6_K)
inline bool q6_K_block(const float* x, uint8_t* out) {
    float s[16], most = 0;
    for (int g = 0; g < 16; ++g) { s[g] = scale_for(x + 16 * g, 16, 32); most = std::max(most, std::fabs(s[g])); }
    std::memset(out, 0, 210);
    const uint16_t h = to_f16(most / 127.f);
    const float d = from_f16(h);
    if (!std::isfinite(d)) return false;
    std::memcpy(out + 208, &h, 2);
    uint8_t L[256];
    for (int g = 0; g < 16; ++g) {
        const int k = d > 0 ? (int) whole(s[g] / d, -128, 127) : 0;
        out[192 + g] = (uint8_t) (int8_t) k;
        for (int i = 0; i < 16; ++i) L[16 * g + i] = (uint8_t) (32 + (k ? (int) whole(x[16 * g + i] / (d * (float) k), -32, 31) : 0));
    }
    for (int half = 0; half < 2; ++half)
        for (int i = 0; i < 32; ++i) {
            const uint8_t *a = L + 128 * half + i, *b = a + 32, *c = a + 64, *e = a + 96;
            out[64 * half + i] = (uint8_t) ((*a & 15) | (*c & 15) << 4);
            out[64 * half + 32 + i] = (uint8_t) ((*b & 15) | (*e & 15) << 4);
            out[128 + 32 * half + i] = (uint8_t) (*a >> 4 | (*b >> 4) << 2 | (*c >> 4) << 4 | (*e >> 4) << 6);
        }
    return true;
}

/// The numbers and the bytes of one block of a GGUF type that can be written here; false: the type cannot
inline bool writable(uint32_t type, int& numbers, int& bytes) {
    switch (type) {
        case 0:  numbers = 1;   bytes = 4;   return true;   // F32
        case 1:  numbers = 1;   bytes = 2;   return true;   // F16
        case 30: numbers = 1;   bytes = 2;   return true;   // BF16
        case 2:  numbers = 32;  bytes = 18;  return true;   // Q4_0
        case 6:  numbers = 32;  bytes = 22;  return true;   // Q5_0
        case 8:  numbers = 32;  bytes = 34;  return true;   // Q8_0
        case 12: numbers = 256; bytes = 144; return true;   // Q4_K
        case 13: numbers = 256; bytes = 176; return true;   // Q5_K
        case 14: numbers = 256; bytes = 210; return true;   // Q6_K
        default: return false;
    }
}

/// n numbers (whole blocks) as `type`; false: a number it cannot hold, or a type that is not written here
inline bool encode(uint32_t type, const float* x, int64_t n, uint8_t* out) {
    int per = 0, bytes = 0;
    if (!writable(type, per, bytes) || n % per) return false;
    bool ok = true;
    for (int64_t b = 0; b < n / per; ++b, x += per, out += bytes) {
        for (int i = 0; i < per; ++i) if (!std::isfinite(x[i])) return false;
        switch (type) {
            case 0: std::memcpy(out, x, 4); break;
            case 1: { const uint16_t h = to_f16(*x); ok = ok && (h & 0x7c00) != 0x7c00; std::memcpy(out, &h, 2); break; }
            case 30: {   // to the nearest, halves to the even one
                uint32_t u;
                std::memcpy(&u, x, 4);
                const uint16_t h = (uint16_t) ((u + 0x7fff + ((u >> 16) & 1)) >> 16);
                ok = ok && (h & 0x7f80) != 0x7f80;
                std::memcpy(out, &h, 2);
                break;
            }
            case 2: ok = q45_0_block(x, out, false) && ok; break;
            case 6: ok = q45_0_block(x, out, true) && ok; break;
            case 8: ok = q8_0_block(x, out) && ok; break;
            case 12: ok = q45_K_block(x, out, false) && ok; break;
            case 13: ok = q45_K_block(x, out, true) && ok; break;
            default: ok = q6_K_block(x, out) && ok;
        }
    }
    return ok;
}

/// x times n numbers that are stored as `type`: a block's scales times x, its whole numbers as they are, which is nearer than
/// finding a form for the products anew.  False: the type has no scales (or one became too large).
inline bool scaled(uint32_t type, const uint8_t* raw, int64_t n, double x, uint8_t* out) {
    size_t numbers = 0, bytes = 0, at[2] = {0, 0};   // where the scales are
    int scales = 1;
    switch (type) {
        case 2:  numbers = 32;  bytes = 18;  break;                             // Q4_0
        case 6:  numbers = 32;  bytes = 22;  break;                             // Q5_0
        case 8:  numbers = 32;  bytes = 34;  break;                             // Q8_0
        case 12: numbers = 256; bytes = 144; scales = 2; at[1] = 2; break;      // Q4_K
        case 13: numbers = 256; bytes = 176; scales = 2; at[1] = 2; break;      // Q5_K
        case 14: numbers = 256; bytes = 210; at[0] = 208; break;                // Q6_K
        default: return false;
    }
    std::memcpy(out, raw, (size_t) n / numbers * bytes);
    for (size_t b = 0; b < (size_t) n / numbers; ++b)
        for (int i = 0; i < scales; ++i) {
            uint16_t h;
            std::memcpy(&h, out + b * bytes + at[i], 2);
            h = to_f16((float) (from_f16(h) * x));
            if ((h & 0x7c00) == 0x7c00) return false;
            std::memcpy(out + b * bytes + at[i], &h, 2);
        }
    return true;
}

}  // namespace strata::live

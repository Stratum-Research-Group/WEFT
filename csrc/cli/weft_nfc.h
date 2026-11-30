// Unicode NFC normalisation (canonical decomposition + reordering + composition, Hangul algorithmic).
// Tables come from scripts/gen_unicode_tables.py (Python's Unicode version). Verified against unicodedata.normalize.
#pragma once
#include <algorithm>
#include <string>
#include <vector>
#include "weft_unicode_tables.h"

namespace weft_tok {

inline int nfc_ccc(uint32_t c) {
    int lo = 0, hi = kCccCount - 1;
    while (lo <= hi) { int m = (lo + hi) / 2; if (c < kCcc[m][0]) hi = m - 1; else if (c > kCcc[m][0]) lo = m + 1; else return (int)kCcc[m][1]; }
    return 0;
}
inline void nfc_decompose(uint32_t c, std::vector<uint32_t>& out) {
    if (c >= 0xAC00 && c <= 0xD7A3) {  // Hangul syllable
        uint32_t s = c - 0xAC00; out.push_back(0x1100 + s / 588); out.push_back(0x1161 + (s % 588) / 28);
        if (s % 28) out.push_back(0x11A7 + s % 28); return; }
    int lo = 0, hi = kDecompCount - 1;
    while (lo <= hi) { int m = (lo + hi) / 2;
        if (c < kDecomp[m][0]) hi = m - 1; else if (c > kDecomp[m][0]) lo = m + 1;
        else { for (uint32_t k = 0; k < kDecomp[m][2]; ++k) nfc_decompose(kDecompFlat[kDecomp[m][1] + k], out); return; } }
    out.push_back(c);
}
inline int64_t nfc_compose_pair(uint32_t a, uint32_t b) {
    if (a >= 0x1100 && a < 0x1113 && b >= 0x1161 && b < 0x1176) return 0xAC00 + ((a - 0x1100) * 21 + (b - 0x1161)) * 28;
    if (a >= 0xAC00 && a <= 0xD7A3 && (a - 0xAC00) % 28 == 0 && b > 0x11A7 && b < 0x11C3) return a + (b - 0x11A7);
    int lo = 0, hi = kCompCount - 1;
    while (lo <= hi) { int m = (lo + hi) / 2;
        if (a < kComp[m][0] || (a == kComp[m][0] && b < kComp[m][1])) hi = m - 1;
        else if (a > kComp[m][0] || b > kComp[m][1]) lo = m + 1; else return kComp[m][2]; }
    return -1;
}
// cps in, NFC cps out
inline std::vector<uint32_t> nfc(const std::vector<uint32_t>& in) {
    std::vector<uint32_t> d; for (uint32_t c : in) nfc_decompose(c, d);
    for (size_t i = 0; i < d.size();) {  // canonical ordering: stable sort each run of non-starters by ccc
        if (nfc_ccc(d[i]) == 0) { ++i; continue; }
        size_t j = i; while (j < d.size() && nfc_ccc(d[j]) != 0) ++j;
        std::stable_sort(d.begin() + i, d.begin() + j, [](uint32_t x, uint32_t y) { return nfc_ccc(x) < nfc_ccc(y); }); i = j; }
    std::vector<uint32_t> out; long starter = -1; int last = 0;
    for (uint32_t c : d) {
        int cc = nfc_ccc(c);
        if (starter >= 0 && (last < cc || last == 0)) {
            int64_t p = nfc_compose_pair(out[starter], c);
            if (p >= 0) { out[starter] = (uint32_t)p; continue; }
        }
        if (cc == 0) { starter = (long)out.size(); last = 0; } else last = cc;
        out.push_back(c);
    }
    return out;
}
}  // namespace weft_tok

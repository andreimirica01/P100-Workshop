// grid_byte_range: the precondition of sm60-exact-signs.  Every byte of the four codebooks that mode 8's DotG signs
// must be in 1..127 so that (g ^ m) + b negates a byte without a carry into the next one.  Also checks the identity
// itself, exhaustively per byte and on every grid word x every sign nibble, against the old two-dp4a form.
//   g++-13 -O2 -I <tree>/third_party/ggml grid_byte_range.cpp -o grid_byte_range && ./grid_byte_range
#include <cstdint>
#include <cstdio>
#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
static int dp4a(uint32_t a, uint32_t b, int c) { for (int i = 0; i < 4; ++i) c += (int8_t) (a >> 8 * i) * (int8_t) (b >> 8 * i); return c; }
static uint32_t nib_bits(uint32_t n) { return ((n & 0xFu) * 0x204081u) & 0x01010101u; }
template<class T> static int check(const char* name, const T* g, int n) {
    int lo = 255, hi = 0, bad = 0;
    for (int i = 0; i < n; ++i)
        for (unsigned k = 0; k < sizeof(T); ++k) { const int b = (int) ((g[i] >> 8 * k) & 255); lo = b < lo ? b : lo; hi = b > hi ? b : hi; }
    const uint32_t us[] = {0x7f7f7f7fu, 0x80808080u, 0x01ff807fu, 0x12345678u, 0xdeadbeefu, 0x00000000u, 0xffffffffu, 0x817e0180u};
    for (int i = 0; i < n; ++i)
        for (unsigned h = 0; h < sizeof(T) / 4; ++h) {
            const uint32_t w = (uint32_t) (g[i] >> 32 * h * (sizeof(T) / 8));
            for (uint32_t s = 0; s < 16; ++s) {
                const uint32_t b = nib_bits(s), m = (b << 8) - b;
                for (uint32_t u : us) {
                    const int o = dp4a(w ^ m, u, 0) - dp4a(m, u, 0), nw = dp4a((w ^ m) + b, u, 0);
                    int ref = 0;
                    for (int k = 0; k < 4; ++k) ref += ((s >> k) & 1 ? -1 : 1) * (int) ((w >> 8 * k) & 255) * (int8_t) (u >> 8 * k);
                    bad += o != nw || nw != ref;
                }
            }
        }
    std::printf("%-12s words %4d  bytes %d..%d  identity mismatches %d  %s\n", name, n, lo, hi, bad, lo >= 1 && hi <= 127 && !bad ? "OK" : "FAIL");
    return !(lo >= 1 && hi <= 127 && !bad);
}
int main() {
    int f = 0;
    f += check("iq2xxs_grid", iq2xxs_grid, 256);
    f += check("iq2s_grid", iq2s_grid, 1024);
    f += check("iq3xxs_grid", iq3xxs_grid, 256);
    f += check("iq3s_grid", iq3s_grid, 512);
    return f;
}

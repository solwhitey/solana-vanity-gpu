// =============================================================================
// vanity.cu — CUDA port of Solana vanity address generator
//
// Ed25519 fixed-base scalar multiplication using 10-limb radix-2^25.5
// field arithmetic (mod p = 2^255 - 19), ported from ref10.
// =============================================================================

// =============================================================================
// Section 1: Type Definitions
// =============================================================================

// Field element: 10 signed 32-bit limbs, radix-2^25.5 (alternating 26/25 bits).
// Limb i occupies ceil/floor bits: limb 0 = 26 bits, limb 1 = 25, limb 2 = 26, ...
// Values are NOT necessarily reduced to [0,p); intermediate results can be negative
// or exceed p. Final reduction happens in fe_tobytes.
struct fe { int v[10]; };

struct ge_p2    { fe X; fe Y; fe Z; };
struct ge_p3    { fe X; fe Y; fe Z; fe T; };
struct ge_p1p1  { fe X; fe Y; fe Z; fe T; };
struct ge_precomp { fe yplusx; fe yminusx; fe xy2d; };
struct ge_cached { fe YplusX; fe YminusX; fe Z; fe T2d; };

// =============================================================================
// Section 2: Result / Parameter Structs
// =============================================================================

struct VanityResult {
    unsigned char seed[32];
    char  pubkey_b58[45]; // 44 chars + null
    unsigned int  found;          // 1 if match found
};

struct KernelParams {
    unsigned int num_prefixes;     // number of prefix entries (0 = prefix-less suffix-only search)
    unsigned int suffix_len;
    unsigned int attempts_per_thread;
    unsigned int profile_mode;     // 0=full, 1=sha512 only, 2=+scalarmult, 3=+tobytes, 4=+base58
    unsigned int merged_reject_len; // merged byte-range pre-filter (union of all prefixes), 0=disabled
};

// Per-prefix entry packed into the prefixes buffer (36 bytes each, naturally aligned)
struct PrefixEntry {
    unsigned int len;              // prefix string length
    unsigned int reject_len;       // per-prefix byte-range filter length (0=disabled)
    unsigned char reject_min[8];   // per-prefix byte-range min
    unsigned char reject_max[8];   // per-prefix byte-range max
    char chars[12];                // prefix string (null-terminated, max 11 chars)
};

// =============================================================================
// Section 3: Field Arithmetic — 10-limb radix-2^25.5 (mod p = 2^255 - 19)
// =============================================================================

// fe_0: h = 0
__device__ void fe_0(fe &h) {
    for (int i = 0; i < 10; ++i) h.v[i] = 0;
}

// fe_1: h = 1
__device__ void fe_1(fe &h) {
    h.v[0] = 1;
    for (int i = 1; i < 10; ++i) h.v[i] = 0;
}

// fe_copy: h = f
__device__ void fe_copy(fe &h, const fe &f) {
    for (int i = 0; i < 10; ++i) h.v[i] = f.v[i];
}

// fe_add: h = f + g
__device__ void fe_add(fe &h, const fe &f, const fe &g) {
    for (int i = 0; i < 10; ++i) h.v[i] = f.v[i] + g.v[i];
}

// fe_sub: h = f - g
__device__ void fe_sub(fe &h, const fe &f, const fe &g) {
    for (int i = 0; i < 10; ++i) h.v[i] = f.v[i] - g.v[i];
}

// fe_neg: h = -f
__device__ void fe_neg(fe &h, const fe &f) {
    for (int i = 0; i < 10; ++i) h.v[i] = -f.v[i];
}

// fe_cmov: conditional move — h = f if b != 0, else h unchanged (constant-time)
__device__ void fe_cmov(fe &h, const fe &f, int b) {
    int mask = -b;
    for (int i = 0; i < 10; ++i) {
        h.v[i] ^= mask & (h.v[i] ^ f.v[i]);
    }
}

// fe_mul: h = f * g (mod p)
// Schoolbook multiplication with carry-free 64-bit accumulation.
// Uses the identity: 2^255 = 19 (mod p), so products at limbs >= 10 fold back.
// The "19*" prefactor on g1_19..g9_19 handles this folding.
__device__ void fe_mul(fe &h, const fe &f, const fe &g) {
    int f0 = f.v[0], f1 = f.v[1], f2 = f.v[2], f3 = f.v[3], f4 = f.v[4];
    int f5 = f.v[5], f6 = f.v[6], f7 = f.v[7], f8 = f.v[8], f9 = f.v[9];
    int g0 = g.v[0], g1 = g.v[1], g2 = g.v[2], g3 = g.v[3], g4 = g.v[4];
    int g5 = g.v[5], g6 = g.v[6], g7 = g.v[7], g8 = g.v[8], g9 = g.v[9];

    int g1_19 = 19 * g1;
    int g2_19 = 19 * g2;
    int g3_19 = 19 * g3;
    int g4_19 = 19 * g4;
    int g5_19 = 19 * g5;
    int g6_19 = 19 * g6;
    int g7_19 = 19 * g7;
    int g8_19 = 19 * g8;
    int g9_19 = 19 * g9;

    // Double odd-indexed f's for cross terms (ref10 optimization)
    int f1_2 = 2 * f1;
    int f3_2 = 2 * f3;
    int f5_2 = 2 * f5;
    int f7_2 = 2 * f7;
    int f9_2 = 2 * f9;

    long long h0 = (long long)f0*g0     + (long long)f1_2*g9_19 + (long long)f2*g8_19   + (long long)f3_2*g7_19 + (long long)f4*g6_19   + (long long)f5_2*g5_19 + (long long)f6*g4_19   + (long long)f7_2*g3_19 + (long long)f8*g2_19   + (long long)f9_2*g1_19;
    long long h1 = (long long)f0*g1     + (long long)f1*g0      + (long long)f2*g9_19   + (long long)f3*g8_19   + (long long)f4*g7_19   + (long long)f5*g6_19   + (long long)f6*g5_19   + (long long)f7*g4_19   + (long long)f8*g3_19   + (long long)f9*g2_19;
    long long h2 = (long long)f0*g2     + (long long)f1_2*g1    + (long long)f2*g0      + (long long)f3_2*g9_19 + (long long)f4*g8_19   + (long long)f5_2*g7_19 + (long long)f6*g6_19   + (long long)f7_2*g5_19 + (long long)f8*g4_19   + (long long)f9_2*g3_19;
    long long h3 = (long long)f0*g3     + (long long)f1*g2      + (long long)f2*g1      + (long long)f3*g0      + (long long)f4*g9_19   + (long long)f5*g8_19   + (long long)f6*g7_19   + (long long)f7*g6_19   + (long long)f8*g5_19   + (long long)f9*g4_19;
    long long h4 = (long long)f0*g4     + (long long)f1_2*g3    + (long long)f2*g2      + (long long)f3_2*g1    + (long long)f4*g0      + (long long)f5_2*g9_19 + (long long)f6*g8_19   + (long long)f7_2*g7_19 + (long long)f8*g6_19   + (long long)f9_2*g5_19;
    long long h5 = (long long)f0*g5     + (long long)f1*g4      + (long long)f2*g3      + (long long)f3*g2      + (long long)f4*g1      + (long long)f5*g0      + (long long)f6*g9_19   + (long long)f7*g8_19   + (long long)f8*g7_19   + (long long)f9*g6_19;
    long long h6 = (long long)f0*g6     + (long long)f1_2*g5    + (long long)f2*g4      + (long long)f3_2*g3    + (long long)f4*g2      + (long long)f5_2*g1    + (long long)f6*g0      + (long long)f7_2*g9_19 + (long long)f8*g8_19   + (long long)f9_2*g7_19;
    long long h7 = (long long)f0*g7     + (long long)f1*g6      + (long long)f2*g5      + (long long)f3*g4      + (long long)f4*g3      + (long long)f5*g2      + (long long)f6*g1      + (long long)f7*g0      + (long long)f8*g9_19   + (long long)f9*g8_19;
    long long h8 = (long long)f0*g8     + (long long)f1_2*g7    + (long long)f2*g6      + (long long)f3_2*g5    + (long long)f4*g4      + (long long)f5_2*g3    + (long long)f6*g2      + (long long)f7_2*g1    + (long long)f8*g0      + (long long)f9_2*g9_19;
    long long h9 = (long long)f0*g9     + (long long)f1*g8      + (long long)f2*g7      + (long long)f3*g6      + (long long)f4*g5      + (long long)f5*g4      + (long long)f6*g3      + (long long)f7*g2      + (long long)f8*g1      + (long long)f9*g0;

    // Carry chain: reduce each limb to its natural width (26 or 25 bits)
    long long carry;
    carry = (h0 + (1LL << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1LL << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1LL << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1LL << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1LL << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1LL << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1LL << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1LL << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1LL << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1LL << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1LL << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1LL << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    h.v[0] = (int)h0; h.v[1] = (int)h1; h.v[2] = (int)h2; h.v[3] = (int)h3; h.v[4] = (int)h4;
    h.v[5] = (int)h5; h.v[6] = (int)h6; h.v[7] = (int)h7; h.v[8] = (int)h8; h.v[9] = (int)h9;
}

// fe_sq: h = f^2 (mod p)
// Exploits f[i]*f[j] == f[j]*f[i] to halve cross-product count.
// ref10 uses pre-doubled coefficients; here we follow the same pattern.
__device__ void fe_sq(fe &h, const fe &f) {
    int f0 = f.v[0], f1 = f.v[1], f2 = f.v[2], f3 = f.v[3], f4 = f.v[4];
    int f5 = f.v[5], f6 = f.v[6], f7 = f.v[7], f8 = f.v[8], f9 = f.v[9];

    int f0_2 = 2 * f0;
    int f1_2 = 2 * f1;
    int f2_2 = 2 * f2;
    int f3_2 = 2 * f3;
    int f4_2 = 2 * f4;
    int f5_2 = 2 * f5;
    int f6_2 = 2 * f6;
    int f7_2 = 2 * f7;
    int f5_38 = 38 * f5;
    int f6_19 = 19 * f6;
    int f7_38 = 38 * f7;
    int f8_19 = 19 * f8;
    int f9_38 = 38 * f9;

    long long h0 = (long long)f0*f0     + (long long)f1_2*f9_38 + (long long)f2_2*f8_19 + (long long)f3_2*f7_38 + (long long)f4_2*f6_19 + (long long)f5*f5_38;
    long long h1 = (long long)f0_2*f1   + (long long)f2*f9_38   + (long long)f3_2*f8_19 + (long long)f4*f7_38   + (long long)f5_2*f6_19;
    long long h2 = (long long)f0_2*f2   + (long long)f1_2*f1    + (long long)f3_2*f9_38 + (long long)f4_2*f8_19 + (long long)f5_2*f7_38 + (long long)f6*f6_19;
    long long h3 = (long long)f0_2*f3   + (long long)f1_2*f2    + (long long)f4*f9_38   + (long long)f5_2*f8_19 + (long long)f6*f7_38;
    long long h4 = (long long)f0_2*f4   + (long long)f1_2*f3_2  + (long long)f2*f2      + (long long)f5_2*f9_38 + (long long)f6_2*f8_19 + (long long)f7*f7_38;
    long long h5 = (long long)f0_2*f5   + (long long)f1_2*f4    + (long long)f2_2*f3    + (long long)f6*f9_38   + (long long)f7_2*f8_19;
    long long h6 = (long long)f0_2*f6   + (long long)f1_2*f5_2  + (long long)f2_2*f4   + (long long)f3_2*f3    + (long long)f7_2*f9_38 + (long long)f8*f8_19;
    long long h7 = (long long)f0_2*f7   + (long long)f1_2*f6    + (long long)f2_2*f5   + (long long)f3_2*f4    + (long long)f8*f9_38;
    long long h8 = (long long)f0_2*f8   + (long long)f1_2*f7_2  + (long long)f2_2*f6   + (long long)f3_2*f5_2  + (long long)f4*f4      + (long long)f9*f9_38;
    long long h9 = (long long)f0_2*f9   + (long long)f1_2*f8    + (long long)f2_2*f7   + (long long)f3_2*f6    + (long long)f4_2*f5;

    // Same carry chain as fe_mul
    long long carry;
    carry = (h0 + (1LL << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1LL << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1LL << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1LL << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1LL << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1LL << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1LL << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1LL << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1LL << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1LL << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1LL << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1LL << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    h.v[0] = (int)h0; h.v[1] = (int)h1; h.v[2] = (int)h2; h.v[3] = (int)h3; h.v[4] = (int)h4;
    h.v[5] = (int)h5; h.v[6] = (int)h6; h.v[7] = (int)h7; h.v[8] = (int)h8; h.v[9] = (int)h9;
}

// fe_sq2: h = 2 * f^2 (mod p)
__device__ void fe_sq2(fe &h, const fe &f) {
    int f0 = f.v[0], f1 = f.v[1], f2 = f.v[2], f3 = f.v[3], f4 = f.v[4];
    int f5 = f.v[5], f6 = f.v[6], f7 = f.v[7], f8 = f.v[8], f9 = f.v[9];

    int f0_2 = 2 * f0;
    int f1_2 = 2 * f1;
    int f2_2 = 2 * f2;
    int f3_2 = 2 * f3;
    int f4_2 = 2 * f4;
    int f5_2 = 2 * f5;
    int f6_2 = 2 * f6;
    int f7_2 = 2 * f7;
    int f5_38 = 38 * f5;
    int f6_19 = 19 * f6;
    int f7_38 = 38 * f7;
    int f8_19 = 19 * f8;
    int f9_38 = 38 * f9;

    long long h0 = (long long)f0*f0     + (long long)f1_2*f9_38 + (long long)f2_2*f8_19 + (long long)f3_2*f7_38 + (long long)f4_2*f6_19 + (long long)f5*f5_38;
    long long h1 = (long long)f0_2*f1   + (long long)f2*f9_38   + (long long)f3_2*f8_19 + (long long)f4*f7_38   + (long long)f5_2*f6_19;
    long long h2 = (long long)f0_2*f2   + (long long)f1_2*f1    + (long long)f3_2*f9_38 + (long long)f4_2*f8_19 + (long long)f5_2*f7_38 + (long long)f6*f6_19;
    long long h3 = (long long)f0_2*f3   + (long long)f1_2*f2    + (long long)f4*f9_38   + (long long)f5_2*f8_19 + (long long)f6*f7_38;
    long long h4 = (long long)f0_2*f4   + (long long)f1_2*f3_2  + (long long)f2*f2      + (long long)f5_2*f9_38 + (long long)f6_2*f8_19 + (long long)f7*f7_38;
    long long h5 = (long long)f0_2*f5   + (long long)f1_2*f4    + (long long)f2_2*f3    + (long long)f6*f9_38   + (long long)f7_2*f8_19;
    long long h6 = (long long)f0_2*f6   + (long long)f1_2*f5_2  + (long long)f2_2*f4   + (long long)f3_2*f3    + (long long)f7_2*f9_38 + (long long)f8*f8_19;
    long long h7 = (long long)f0_2*f7   + (long long)f1_2*f6    + (long long)f2_2*f5   + (long long)f3_2*f4    + (long long)f8*f9_38;
    long long h8 = (long long)f0_2*f8   + (long long)f1_2*f7_2  + (long long)f2_2*f6   + (long long)f3_2*f5_2  + (long long)f4*f4      + (long long)f9*f9_38;
    long long h9 = (long long)f0_2*f9   + (long long)f1_2*f8    + (long long)f2_2*f7   + (long long)f3_2*f6    + (long long)f4_2*f5;

    // Double all accumulators
    h0 += h0; h1 += h1; h2 += h2; h3 += h3; h4 += h4;
    h5 += h5; h6 += h6; h7 += h7; h8 += h8; h9 += h9;

    // Same carry chain as fe_mul
    long long carry;
    carry = (h0 + (1LL << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1LL << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1LL << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1LL << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1LL << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1LL << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1LL << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1LL << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1LL << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1LL << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1LL << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1LL << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    h.v[0] = (int)h0; h.v[1] = (int)h1; h.v[2] = (int)h2; h.v[3] = (int)h3; h.v[4] = (int)h4;
    h.v[5] = (int)h5; h.v[6] = (int)h6; h.v[7] = (int)h7; h.v[8] = (int)h8; h.v[9] = (int)h9;
}

// fe_tobytes: canonicalize and serialize field element to 32 bytes (little-endian)
__device__ void fe_tobytes(unsigned char *s, const fe &h) {
    long long hh[10];
    for (int i = 0; i < 10; ++i) hh[i] = h.v[i];

    long long q = (19 * hh[9] + (1LL << 24)) >> 25;
    q = (hh[0] + q) >> 26;
    q = (hh[1] + q) >> 25;
    q = (hh[2] + q) >> 26;
    q = (hh[3] + q) >> 25;
    q = (hh[4] + q) >> 26;
    q = (hh[5] + q) >> 25;
    q = (hh[6] + q) >> 26;
    q = (hh[7] + q) >> 25;
    q = (hh[8] + q) >> 26;
    q = (hh[9] + q) >> 25;

    hh[0] += 19 * q;

    long long carry;
    carry = hh[0] >> 26; hh[1] += carry; hh[0] -= carry << 26;
    carry = hh[1] >> 25; hh[2] += carry; hh[1] -= carry << 25;
    carry = hh[2] >> 26; hh[3] += carry; hh[2] -= carry << 26;
    carry = hh[3] >> 25; hh[4] += carry; hh[3] -= carry << 25;
    carry = hh[4] >> 26; hh[5] += carry; hh[4] -= carry << 26;
    carry = hh[5] >> 25; hh[6] += carry; hh[5] -= carry << 25;
    carry = hh[6] >> 26; hh[7] += carry; hh[6] -= carry << 26;
    carry = hh[7] >> 25; hh[8] += carry; hh[7] -= carry << 25;
    carry = hh[8] >> 26; hh[9] += carry; hh[8] -= carry << 26;
    carry = hh[9] >> 25;                  hh[9] -= carry << 25;
    // carry is now 0 after full reduction

    s[0]  = (unsigned char)(hh[0] >> 0);
    s[1]  = (unsigned char)(hh[0] >> 8);
    s[2]  = (unsigned char)(hh[0] >> 16);
    s[3]  = (unsigned char)((hh[0] >> 24) | (hh[1] << 2));
    s[4]  = (unsigned char)(hh[1] >> 6);
    s[5]  = (unsigned char)(hh[1] >> 14);
    s[6]  = (unsigned char)((hh[1] >> 22) | (hh[2] << 3));
    s[7]  = (unsigned char)(hh[2] >> 5);
    s[8]  = (unsigned char)(hh[2] >> 13);
    s[9]  = (unsigned char)((hh[2] >> 21) | (hh[3] << 5));
    s[10] = (unsigned char)(hh[3] >> 3);
    s[11] = (unsigned char)(hh[3] >> 11);
    s[12] = (unsigned char)((hh[3] >> 19) | (hh[4] << 6));
    s[13] = (unsigned char)(hh[4] >> 2);
    s[14] = (unsigned char)(hh[4] >> 10);
    s[15] = (unsigned char)(hh[4] >> 18);
    s[16] = (unsigned char)(hh[5] >> 0);
    s[17] = (unsigned char)(hh[5] >> 8);
    s[18] = (unsigned char)(hh[5] >> 16);
    s[19] = (unsigned char)((hh[5] >> 24) | (hh[6] << 1));
    s[20] = (unsigned char)(hh[6] >> 7);
    s[21] = (unsigned char)(hh[6] >> 15);
    s[22] = (unsigned char)((hh[6] >> 23) | (hh[7] << 3));
    s[23] = (unsigned char)(hh[7] >> 5);
    s[24] = (unsigned char)(hh[7] >> 13);
    s[25] = (unsigned char)((hh[7] >> 21) | (hh[8] << 4));
    s[26] = (unsigned char)(hh[8] >> 4);
    s[27] = (unsigned char)(hh[8] >> 12);
    s[28] = (unsigned char)((hh[8] >> 20) | (hh[9] << 6));
    s[29] = (unsigned char)(hh[9] >> 2);
    s[30] = (unsigned char)(hh[9] >> 10);
    s[31] = (unsigned char)(hh[9] >> 18);
}

// fe_frombytes: deserialize 32 bytes (little-endian) to field element
// Ref10 bit-packing: 10 limbs of alternating 26/25 bits from 256-bit LE input.
__device__ void fe_frombytes(fe &h, const unsigned char *s) {
    // load_4 / load_3 inline helpers
    long long h0 = (long long)((unsigned int)s[0] | ((unsigned int)s[1] << 8) | ((unsigned int)s[2] << 16) | ((unsigned int)s[3] << 24));
    long long h1 = (long long)((unsigned int)s[4] | ((unsigned int)s[5] << 8) | ((unsigned int)s[6] << 16)) << 6;
    long long h2 = (long long)((unsigned int)s[7] | ((unsigned int)s[8] << 8) | ((unsigned int)s[9] << 16)) << 5;
    long long h3 = (long long)((unsigned int)s[10] | ((unsigned int)s[11] << 8) | ((unsigned int)s[12] << 16)) << 3;
    long long h4 = (long long)((unsigned int)s[13] | ((unsigned int)s[14] << 8) | ((unsigned int)s[15] << 16)) << 2;
    long long h5 = (long long)((unsigned int)s[16] | ((unsigned int)s[17] << 8) | ((unsigned int)s[18] << 16) | ((unsigned int)s[19] << 24));
    long long h6 = (long long)((unsigned int)s[20] | ((unsigned int)s[21] << 8) | ((unsigned int)s[22] << 16)) << 7;
    long long h7 = (long long)((unsigned int)s[23] | ((unsigned int)s[24] << 8) | ((unsigned int)s[25] << 16)) << 5;
    long long h8 = (long long)((unsigned int)s[26] | ((unsigned int)s[27] << 8) | ((unsigned int)s[28] << 16)) << 4;
    long long h9 = (long long)(((unsigned int)s[29] | ((unsigned int)s[30] << 8) | ((unsigned int)s[31] << 16)) & 0x7FFFFF) << 2;

    long long carry;
    carry = (h9 + (1LL << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h1 + (1LL << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h3 + (1LL << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h5 + (1LL << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h7 + (1LL << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h0 + (1LL << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h2 + (1LL << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h4 + (1LL << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h6 + (1LL << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h8 + (1LL << 25)) >> 26; h9 += carry; h8 -= carry << 26;

    h.v[0] = (int)h0; h.v[1] = (int)h1; h.v[2] = (int)h2; h.v[3] = (int)h3; h.v[4] = (int)h4;
    h.v[5] = (int)h5; h.v[6] = (int)h6; h.v[7] = (int)h7; h.v[8] = (int)h8; h.v[9] = (int)h9;
}

// fe_invert: out = z^(-1) mod p = z^(p-2) mod p
__device__ void fe_invert(fe &out, const fe &z) {
    fe t0, t1, t2, t3;
    int i;

    fe_sq(t0, z);           // t0 = z^2
    fe_sq(t1, t0);
    fe_sq(t1, t1);          // t1 = z^8
    fe_mul(t1, z, t1);      // t1 = z^9
    fe_mul(t0, t0, t1);     // t0 = z^11
    fe_sq(t2, t0);          // t2 = z^22
    fe_mul(t1, t1, t2);     // t1 = z^(2^4 - 1)
    fe_sq(t2, t1);
    for (i = 1; i < 5; ++i) { fe_sq(t2, t2); }
    fe_mul(t1, t2, t1);     // t1 = z^(2^9 - 1)
    fe_sq(t2, t1);
    for (i = 1; i < 10; ++i) { fe_sq(t2, t2); }
    fe_mul(t2, t2, t1);     // t2 = z^(2^19 - 1)
    fe_sq(t3, t2);
    for (i = 1; i < 20; ++i) { fe_sq(t3, t3); }
    fe_mul(t2, t3, t2);     // t2 = z^(2^39 - 1)
    fe_sq(t2, t2);
    for (i = 1; i < 10; ++i) { fe_sq(t2, t2); }
    fe_mul(t1, t2, t1);     // t1 = z^(2^49 - 1)
    fe_sq(t2, t1);
    for (i = 1; i < 50; ++i) { fe_sq(t2, t2); }
    fe_mul(t2, t2, t1);     // t2 = z^(2^99 - 1)
    fe_sq(t3, t2);
    for (i = 1; i < 100; ++i) { fe_sq(t3, t3); }
    fe_mul(t2, t3, t2);     // t2 = z^(2^199 - 1)
    fe_sq(t2, t2);
    for (i = 1; i < 50; ++i) { fe_sq(t2, t2); }
    fe_mul(t1, t2, t1);     // t1 = z^(2^249 - 1)
    fe_sq(t1, t1);
    for (i = 1; i < 5; ++i) { fe_sq(t1, t1); }
    fe_mul(out, t1, t0);    // out = z^(p-2)
}

// fe_pow22523: out = z^(2^252-3)
__device__ void fe_pow22523(fe &out, const fe &z) {
    fe t0, t1, t2;
    int i;

    fe_sq(t0, z);
    fe_sq(t1, t0); fe_sq(t1, t1);
    fe_mul(t1, z, t1);
    fe_mul(t0, t0, t1);
    fe_sq(t0, t0);
    fe_mul(t0, t1, t0);
    fe_sq(t1, t0);
    for (i = 1; i < 5; ++i) { fe_sq(t1, t1); }
    fe_mul(t0, t1, t0);
    fe_sq(t1, t0);
    for (i = 1; i < 10; ++i) { fe_sq(t1, t1); }
    fe_mul(t1, t1, t0);
    fe_sq(t2, t1);
    for (i = 1; i < 20; ++i) { fe_sq(t2, t2); }
    fe_mul(t1, t2, t1);
    fe_sq(t1, t1);
    for (i = 1; i < 10; ++i) { fe_sq(t1, t1); }
    fe_mul(t0, t1, t0);
    fe_sq(t1, t0);
    for (i = 1; i < 50; ++i) { fe_sq(t1, t1); }
    fe_mul(t1, t1, t0);
    fe_sq(t2, t1);
    for (i = 1; i < 100; ++i) { fe_sq(t2, t2); }
    fe_mul(t1, t2, t1);
    fe_sq(t1, t1);
    for (i = 1; i < 50; ++i) { fe_sq(t1, t1); }
    fe_mul(t0, t1, t0);
    fe_sq(t0, t0); fe_sq(t0, t0);
    fe_mul(out, t0, z);
}

// fe_isnegative: return 1 if f is odd
__device__ int fe_isnegative(const fe &f) {
    unsigned char s[32];
    fe_tobytes(s, f);
    return s[0] & 1;
}

// fe_isnonzero: return 1 if f != 0 mod p
__device__ int fe_isnonzero(const fe &f) {
    unsigned char s[32];
    fe_tobytes(s, f);
    unsigned char r = 0;
    for (int i = 0; i < 32; ++i) r |= s[i];
    return r != 0;
}

// =============================================================================
// Section 4: Constants
// =============================================================================

// d = -121665/121666 mod p, stored as 10-limb
__constant__ fe d_const = { {
    -10913610, 13857413, -15372611, 6949391, 114729,
    -8787816, -6275908, -3247719, -18696448, -12055116
} };

// 2*d mod p
__constant__ fe d2_const = { {
    -21827239, -5839606, -30745221, 13898782, 229458,
    15978800, -12551817, -6495438, 29715968, 9444199
} };

// =============================================================================
// Section 5: Group Element Operations
// =============================================================================

// ge_add: r = p + q (extended + cached -> completed)
__device__ void ge_add(ge_p1p1 &r, const ge_p3 &p, const ge_cached &q) {
    fe t0;
    fe_add(r.X, p.Y, p.X);
    fe_sub(r.Y, p.Y, p.X);
    fe_mul(r.Z, r.X, q.YplusX);
    fe_mul(r.Y, r.Y, q.YminusX);
    fe_mul(r.T, q.T2d, p.T);
    fe_mul(r.X, p.Z, q.Z);
    fe_add(t0, r.X, r.X);
    fe_sub(r.X, r.Z, r.Y);
    fe_add(r.Y, r.Z, r.Y);
    fe_add(r.Z, t0, r.T);
    fe_sub(r.T, t0, r.T);
}

// ge_sub: r = p - q
__device__ void ge_sub(ge_p1p1 &r, const ge_p3 &p, const ge_cached &q) {
    fe t0;
    fe_add(r.X, p.Y, p.X);
    fe_sub(r.Y, p.Y, p.X);
    fe_mul(r.Z, r.X, q.YminusX);
    fe_mul(r.Y, r.Y, q.YplusX);
    fe_mul(r.T, q.T2d, p.T);
    fe_mul(r.X, p.Z, q.Z);
    fe_add(t0, r.X, r.X);
    fe_sub(r.X, r.Z, r.Y);
    fe_add(r.Y, r.Z, r.Y);
    fe_sub(r.Z, t0, r.T);
    fe_add(r.T, t0, r.T);
}

// ge_madd: r = p + q (extended + precomp -> completed)
__device__ void ge_madd(ge_p1p1 &r, const ge_p3 &p, const ge_precomp &q) {
    fe t0;
    fe_add(r.X, p.Y, p.X);
    fe_sub(r.Y, p.Y, p.X);
    fe_mul(r.Z, r.X, q.yplusx);
    fe_mul(r.Y, r.Y, q.yminusx);
    fe_mul(r.T, q.xy2d, p.T);
    fe_add(t0, p.Z, p.Z);
    fe_sub(r.X, r.Z, r.Y);
    fe_add(r.Y, r.Z, r.Y);
    fe_add(r.Z, t0, r.T);
    fe_sub(r.T, t0, r.T);
}

// ge_msub: r = p - q (extended - precomp -> completed)
__device__ void ge_msub(ge_p1p1 &r, const ge_p3 &p, const ge_precomp &q) {
    fe t0;
    fe_add(r.X, p.Y, p.X);
    fe_sub(r.Y, p.Y, p.X);
    fe_mul(r.Z, r.X, q.yminusx);
    fe_mul(r.Y, r.Y, q.yplusx);
    fe_mul(r.T, q.xy2d, p.T);
    fe_add(t0, p.Z, p.Z);
    fe_sub(r.X, r.Z, r.Y);
    fe_add(r.Y, r.Z, r.Y);
    fe_sub(r.Z, t0, r.T);
    fe_add(r.T, t0, r.T);
}

// ge_p1p1_to_p2: completed -> projective
__device__ void ge_p1p1_to_p2(ge_p2 &r, const ge_p1p1 &p) {
    fe_mul(r.X, p.X, p.T);
    fe_mul(r.Y, p.Y, p.Z);
    fe_mul(r.Z, p.Z, p.T);
}

// ge_p1p1_to_p3: completed -> extended
__device__ void ge_p1p1_to_p3(ge_p3 &r, const ge_p1p1 &p) {
    fe_mul(r.X, p.X, p.T);
    fe_mul(r.Y, p.Y, p.Z);
    fe_mul(r.Z, p.Z, p.T);
    fe_mul(r.T, p.X, p.Y);
}

// ge_p2_0: set to identity
__device__ void ge_p2_0(ge_p2 &h) {
    fe_0(h.X);
    fe_1(h.Y);
    fe_1(h.Z);
}

// ge_p2_dbl: r = 2 * p
__device__ void ge_p2_dbl(ge_p1p1 &r, const ge_p2 &p) {
    fe t0;
    fe_sq(r.X, p.X);
    fe_sq(r.Z, p.Y);
    fe_sq2(r.T, p.Z);
    fe_add(r.Y, p.X, p.Y);
    fe_sq(t0, r.Y);
    fe_add(r.Y, r.Z, r.X);
    fe_sub(r.Z, r.Z, r.X);
    fe_sub(r.X, t0, r.Y);
    fe_sub(r.T, r.T, r.Z);
}

// ge_p3_0: set to identity
__device__ void ge_p3_0(ge_p3 &h) {
    fe_0(h.X);
    fe_1(h.Y);
    fe_1(h.Z);
    fe_0(h.T);
}

// ge_p3_dbl: r = 2 * p
__device__ void ge_p3_dbl(ge_p1p1 &r, const ge_p3 &p) {
    ge_p2 q;
    fe_copy(q.X, p.X);
    fe_copy(q.Y, p.Y);
    fe_copy(q.Z, p.Z);
    ge_p2_dbl(r, q);
}

// ge_p3_to_cached: extended -> cached
__device__ void ge_p3_to_cached(ge_cached &r, const ge_p3 &p) {
    fe_add(r.YplusX, p.Y, p.X);
    fe_sub(r.YminusX, p.Y, p.X);
    fe_copy(r.Z, p.Z);
    fe d2_local;
    for (int i = 0; i < 10; ++i) d2_local.v[i] = d2_const.v[i];
    fe_mul(r.T2d, p.T, d2_local);
}

// ge_p3_to_p2: extended -> projective
__device__ void ge_p3_to_p2(ge_p2 &r, const ge_p3 &p) {
    fe_copy(r.X, p.X);
    fe_copy(r.Y, p.Y);
    fe_copy(r.Z, p.Z);
}

// ge_p3_tobytes: extended -> 32 bytes
__device__ void ge_p3_tobytes(unsigned char *s, const ge_p3 &h) {
    fe recip, x, y;
    fe_invert(recip, h.Z);
    fe_mul(x, h.X, recip);
    fe_mul(y, h.Y, recip);
    fe_tobytes(s, y);
    s[31] ^= (unsigned char)(fe_isnegative(x) << 7);
}

// ge_p3_tobytes with pre-computed Z inverse (for batch inversion path)
__device__ void ge_p3_tobytes_zinv(unsigned char *s,
                               const fe &X,
                               const fe &Y,
                               const fe &zinv) {
    fe x, y;
    fe_mul(x, X, zinv);
    fe_mul(y, Y, zinv);
    fe_tobytes(s, y);
    s[31] ^= (unsigned char)(fe_isnegative(x) << 7);
}

// Montgomery's batch inversion
// BATCH_SIZE is set via -DBATCH_SIZE=N from build.rs (default 16).
#ifndef BATCH_SIZE
#define BATCH_SIZE 16
#endif

__device__ void batch_fe_invert(fe *zinv, const fe *z, unsigned int n) {
    fe cumul[BATCH_SIZE];
    fe_copy(cumul[0], z[0]);
    for (unsigned int i = 1; i < n; ++i) {
        fe_mul(cumul[i], cumul[i - 1], z[i]);
    }
    fe inv;
    fe_invert(inv, cumul[n - 1]);
    for (unsigned int i = n - 1; i > 0; --i) {
        fe_mul(zinv[i], cumul[i - 1], inv);
        fe tmp;
        fe_mul(tmp, inv, z[i]);
        fe_copy(inv, tmp);
    }
    fe_copy(zinv[0], inv);
}

// =============================================================================
// Section 6: Table Lookup + Scalar Multiplication (8-bit comb)
// =============================================================================
//
// 8-bit comb window: 255-bit scalar decomposed into 32 signed radix-256 digits.
// Two interleaved passes (odd/even) with 8 doublings between.
// Precomp table: 17 positions x 128 entries = 2176 entries.
// Table layout: precomp8[pos * 128 + (|digit| - 1)], digit in {-128..128}\{0}
// Each position corresponds to base point 2^(16*pos) * B.
//
// Cost: 33 point additions + 8 doublings (vs 43 + 6 with 6-bit comb)
// Net savings: 10 fewer additions for 2 extra doublings -> ~16% fewer EC ops

// Variable-time table lookup for 8-bit comb (128 entries per position)
__device__ void vt_select8(ge_precomp &t, const ge_precomp * __restrict__ table, int pos, short b) {
    bool bnegative = (b < 0);
    int babs = bnegative ? -(int)b : (int)b;

    if (babs == 0) {
        fe_1(t.yplusx);
        fe_1(t.yminusx);
        fe_0(t.xy2d);
        return;
    }

    const ge_precomp &entry = table[pos * 128 + (babs - 1)];
    for (int i = 0; i < 10; ++i) t.yplusx.v[i] = entry.yplusx.v[i];
    for (int i = 0; i < 10; ++i) t.yminusx.v[i] = entry.yminusx.v[i];
    for (int i = 0; i < 10; ++i) t.xy2d.v[i] = entry.xy2d.v[i];

    if (bnegative) {
        fe tmp;
        fe_copy(tmp, t.yplusx);
        fe_copy(t.yplusx, t.yminusx);
        fe_copy(t.yminusx, tmp);
        fe_neg(t.xy2d, t.xy2d);
    }
}

// ge_scalarmult_base: 8-bit comb, precomp table
// a = 32-byte clamped scalar (little-endian), table = 2176-entry precomp8
__device__ void ge_scalarmult_base(ge_p3 &h, const unsigned char *a, const ge_precomp * __restrict__ table) {
    // Extract 33 signed 8-bit digits from the 255-bit scalar.
    // Each digit is exactly one byte of the scalar (trivial extraction).
    // Digit 32 absorbs carry from signed conversion (always 0 or 1).
    //
    // Radix-256 signed digit conversion:
    //   e[i] in range -128..127, with carry propagation.
    short e[33];
    {
        for (int i = 0; i < 32; ++i) {
            e[i] = (short)a[i];
        }
        e[32] = 0;

        // Convert to signed representation: each digit in -128..127
        short carry = 0;
        for (int i = 0; i < 32; ++i) {
            e[i] += carry;
            carry = (short)((e[i] + 128) >> 8);
            e[i] -= carry << 8;
        }
        e[32] += carry;
    }

    ge_p1p1 r;
    ge_p2 s;
    ge_precomp t;

    ge_p3_0(h);

    // Pass 1: odd-indexed digits (1, 3, 5, ..., 31) -- 16 digits
    // Digit 2k+1 corresponds to position k in the precomp table
    for (int i = 1; i < 33; i += 2) {
        if (e[i] != 0) {
            vt_select8(t, table, i / 2, e[i]);
            ge_madd(r, h, t);
            ge_p1p1_to_p3(h, r);
        }
    }

    // 8 doublings (multiply accumulated sum by 2^8 = 256)
    ge_p3_dbl(r, h);
    ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s);
    ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s);
    ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s);
    ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s);
    ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s);
    ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s);
    ge_p1p1_to_p2(s, r);
    ge_p2_dbl(r, s);
    ge_p1p1_to_p3(h, r);

    // Pass 2: even-indexed digits (0, 2, 4, ..., 32) -- 17 digits
    // Digit 2k corresponds to position k in the precomp table
    for (int i = 0; i < 33; i += 2) {
        if (e[i] != 0) {
            vt_select8(t, table, i / 2, e[i]);
            ge_madd(r, h, t);
            ge_p1p1_to_p3(h, r);
        }
    }
}

// =============================================================================
// Section 7: SHA-512 (inlined 32-byte-input specialization)
// =============================================================================

__constant__ unsigned long long K_sha512[80] = {
    0x428a2f98d728ae22ULL, 0x7137449123ef65cdULL,
    0xb5c0fbcfec4d3b2fULL, 0xe9b5dba58189dbbcULL,
    0x3956c25bf348b538ULL, 0x59f111f1b605d019ULL,
    0x923f82a4af194f9bULL, 0xab1c5ed5da6d8118ULL,
    0xd807aa98a3030242ULL, 0x12835b0145706fbeULL,
    0x243185be4ee4b28cULL, 0x550c7dc3d5ffb4e2ULL,
    0x72be5d74f27b896fULL, 0x80deb1fe3b1696b1ULL,
    0x9bdc06a725c71235ULL, 0xc19bf174cf692694ULL,
    0xe49b69c19ef14ad2ULL, 0xefbe4786384f25e3ULL,
    0x0fc19dc68b8cd5b5ULL, 0x240ca1cc77ac9c65ULL,
    0x2de92c6f592b0275ULL, 0x4a7484aa6ea6e483ULL,
    0x5cb0a9dcbd41fbd4ULL, 0x76f988da831153b5ULL,
    0x983e5152ee66dfabULL, 0xa831c66d2db43210ULL,
    0xb00327c898fb213fULL, 0xbf597fc7beef0ee4ULL,
    0xc6e00bf33da88fc2ULL, 0xd5a79147930aa725ULL,
    0x06ca6351e003826fULL, 0x142929670a0e6e70ULL,
    0x27b70a8546d22ffcULL, 0x2e1b21385c26c926ULL,
    0x4d2c6dfc5ac42aedULL, 0x53380d139d95b3dfULL,
    0x650a73548baf63deULL, 0x766a0abb3c77b2a8ULL,
    0x81c2c92e47edaee6ULL, 0x92722c851482353bULL,
    0xa2bfe8a14cf10364ULL, 0xa81a664bbc423001ULL,
    0xc24b8b70d0f89791ULL, 0xc76c51a30654be30ULL,
    0xd192e819d6ef5218ULL, 0xd69906245565a910ULL,
    0xf40e35855771202aULL, 0x106aa07032bbd1b8ULL,
    0x19a4c116b8d2d0c8ULL, 0x1e376c085141ab53ULL,
    0x2748774cdf8eeb99ULL, 0x34b0bcb5e19b48a8ULL,
    0x391c0cb3c5c95a63ULL, 0x4ed8aa4ae3418acbULL,
    0x5b9cca4f7763e373ULL, 0x682e6ff3d6b2b8a3ULL,
    0x748f82ee5defb2fcULL, 0x78a5636f43172f60ULL,
    0x84c87814a1f0ab72ULL, 0x8cc702081a6439ecULL,
    0x90befffa23631e28ULL, 0xa4506cebde82bde9ULL,
    0xbef9a3f7b2c67915ULL, 0xc67178f2e372532bULL,
    0xca273eceea26619cULL, 0xd186b8c721c0c207ULL,
    0xeada7dd6cde0eb1eULL, 0xf57d4f7fee6ed178ULL,
    0x06f067aa72176fbaULL, 0x0a637dc5a2c898a6ULL,
    0x113f9804bef90daeULL, 0x1b710b35131c471bULL,
    0x28db77f523047d84ULL, 0x32caab7b40c72493ULL,
    0x3c9ebe0a15c9bebcULL, 0x431d67c49c100d4cULL,
    0x4cc5d4becb3e42b6ULL, 0x597f299cfc657e2aULL,
    0x5fcb6fab3ad6faecULL, 0x6c44198c4a475817ULL
};

#define ROR64c(x, y) \
    ( ((((x) & 0xFFFFFFFFFFFFFFFFULL) >> ((unsigned long long)(y) & 63ULL)) | \
      ((x) << ((unsigned long long)(64 - ((y) & 63ULL))))) & 0xFFFFFFFFFFFFFFFFULL )

#define STORE64H(x, y) \
    { (y)[0] = (unsigned char)(((x)>>56)&255); (y)[1] = (unsigned char)(((x)>>48)&255); \
      (y)[2] = (unsigned char)(((x)>>40)&255); (y)[3] = (unsigned char)(((x)>>32)&255); \
      (y)[4] = (unsigned char)(((x)>>24)&255); (y)[5] = (unsigned char)(((x)>>16)&255); \
      (y)[6] = (unsigned char)(((x)>>8)&255);  (y)[7] = (unsigned char)((x)&255); }

#define LOAD64H(x, y) \
    { x = (((unsigned long long)((y)[0] & 255))<<56)|(((unsigned long long)((y)[1] & 255))<<48) | \
          (((unsigned long long)((y)[2] & 255))<<40)|(((unsigned long long)((y)[3] & 255))<<32) | \
          (((unsigned long long)((y)[4] & 255))<<24)|(((unsigned long long)((y)[5] & 255))<<16) | \
          (((unsigned long long)((y)[6] & 255))<<8)|(((unsigned long long)((y)[7] & 255))); }

#define Ch(x,y,z)       (z ^ (x & (y ^ z)))
#define Maj(x,y,z)      (((x | y) & z) | (x & y))
#define Sigma0(x)       (ROR64c(x, 28) ^ ROR64c(x, 34) ^ ROR64c(x, 39))
#define Sigma1(x)       (ROR64c(x, 14) ^ ROR64c(x, 18) ^ ROR64c(x, 41))
#define Gamma0(x)       (ROR64c(x, 1) ^ ROR64c(x, 8) ^ (((x) & 0xFFFFFFFFFFFFFFFFULL) >> ((unsigned long long)7)))
#define Gamma1(x)       (ROR64c(x, 19) ^ ROR64c(x, 61) ^ (((x) & 0xFFFFFFFFFFFFFFFFULL) >> ((unsigned long long)6)))

__device__ void sha512_32bytes(unsigned char *out, const unsigned char *seed) {
    unsigned long long S[8], W[16], t0, t1;

    // Initialize hash state (SHA-512 IV)
    S[0] = 0x6a09e667f3bcc908ULL;
    S[1] = 0xbb67ae8584caa73bULL;
    S[2] = 0x3c6ef372fe94f82bULL;
    S[3] = 0xa54ff53a5f1d36f1ULL;
    S[4] = 0x510e527fade682d1ULL;
    S[5] = 0x9b05688c2b3e6c1fULL;
    S[6] = 0x1f83d9abfb41bd6bULL;
    S[7] = 0x5be0cd19137e2179ULL;

    // Load 32-byte seed directly into W[0..3] (big-endian).
    // No intermediate buf[128] needed — SHA-512 padding for 32-byte input
    // is entirely constant: 0x80 byte, zeros, and 64-bit bit-length = 256.
    LOAD64H(W[0],  seed);
    LOAD64H(W[1],  seed + 8);
    LOAD64H(W[2],  seed + 16);
    LOAD64H(W[3],  seed + 24);
    W[4]  = 0x8000000000000000ULL;  // padding bit
    W[5]  = 0; W[6]  = 0; W[7]  = 0; W[8]  = 0;
    W[9]  = 0; W[10] = 0; W[11] = 0; W[12] = 0;
    W[13] = 0; W[14] = 0;
    W[15] = 256ULL;  // bit length of 32-byte input

    // Round function — uses sliding window W[16] indexed by (i & 15)
    #define RND(a,b,c,d,e,f,g,hh,i) \
        t0 = hh + Sigma1(e) + Ch(e, f, g) + K_sha512[i] + W[(i) & 15]; \
        t1 = Sigma0(a) + Maj(a, b, c); \
        d += t0; \
        hh = t0 + t1;

    // Message schedule expansion (in-place sliding window)
    #define EXPAND(i) \
        W[(i) & 15] = Gamma1(W[((i) - 2) & 15]) + W[((i) - 7) & 15] + \
                       Gamma0(W[((i) - 15) & 15]) + W[((i) - 16) & 15];

    // Rounds 0-15: W[0..15] already populated
    for (int i = 0; i < 16; i += 8) {
        RND(S[0],S[1],S[2],S[3],S[4],S[5],S[6],S[7],i+0);
        RND(S[7],S[0],S[1],S[2],S[3],S[4],S[5],S[6],i+1);
        RND(S[6],S[7],S[0],S[1],S[2],S[3],S[4],S[5],i+2);
        RND(S[5],S[6],S[7],S[0],S[1],S[2],S[3],S[4],i+3);
        RND(S[4],S[5],S[6],S[7],S[0],S[1],S[2],S[3],i+4);
        RND(S[3],S[4],S[5],S[6],S[7],S[0],S[1],S[2],i+5);
        RND(S[2],S[3],S[4],S[5],S[6],S[7],S[0],S[1],i+6);
        RND(S[1],S[2],S[3],S[4],S[5],S[6],S[7],S[0],i+7);
    }

    // Rounds 16-79: expand W on the fly
    for (int i = 16; i < 80; i += 8) {
        EXPAND(i+0); RND(S[0],S[1],S[2],S[3],S[4],S[5],S[6],S[7],i+0);
        EXPAND(i+1); RND(S[7],S[0],S[1],S[2],S[3],S[4],S[5],S[6],i+1);
        EXPAND(i+2); RND(S[6],S[7],S[0],S[1],S[2],S[3],S[4],S[5],i+2);
        EXPAND(i+3); RND(S[5],S[6],S[7],S[0],S[1],S[2],S[3],S[4],i+3);
        EXPAND(i+4); RND(S[4],S[5],S[6],S[7],S[0],S[1],S[2],S[3],i+4);
        EXPAND(i+5); RND(S[3],S[4],S[5],S[6],S[7],S[0],S[1],S[2],i+5);
        EXPAND(i+6); RND(S[2],S[3],S[4],S[5],S[6],S[7],S[0],S[1],i+6);
        EXPAND(i+7); RND(S[1],S[2],S[3],S[4],S[5],S[6],S[7],S[0],i+7);
    }

    #undef RND
    #undef EXPAND

    // Add initial hash values
    S[0] += 0x6a09e667f3bcc908ULL;
    S[1] += 0xbb67ae8584caa73bULL;
    S[2] += 0x3c6ef372fe94f82bULL;
    S[3] += 0xa54ff53a5f1d36f1ULL;
    S[4] += 0x510e527fade682d1ULL;
    S[5] += 0x9b05688c2b3e6c1fULL;
    S[6] += 0x1f83d9abfb41bd6bULL;
    S[7] += 0x5be0cd19137e2179ULL;

    STORE64H(S[0], out);
    STORE64H(S[1], out + 8);
    STORE64H(S[2], out + 16);
    STORE64H(S[3], out + 24);
    STORE64H(S[4], out + 32);
    STORE64H(S[5], out + 40);
    STORE64H(S[6], out + 48);
    STORE64H(S[7], out + 56);
}

#undef ROR64c
#undef STORE64H
#undef LOAD64H
#undef Ch
#undef Maj
#undef Sigma0
#undef Sigma1
#undef Gamma0
#undef Gamma1

// =============================================================================
// Section 8: Base58 Encoder
// =============================================================================

__constant__ char b58digits_ordered[] = "123456789ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz";

__device__ __forceinline__ unsigned int fast_div58(unsigned int x) {
    return (x * 1130u) >> 16u;
}

__device__ __forceinline__ unsigned int fast_mod58(unsigned int x) {
    return x - fast_div58(x) * 58u;
}

__device__ bool b58enc(char *b58, unsigned int *b58sz, const unsigned char *data, unsigned int binsz) {
    const unsigned char *bin = data;
    unsigned int carry;
    unsigned int i, j, high, zcount = 0;
    unsigned int size;

    while (zcount < binsz && !bin[zcount])
        ++zcount;

    size = (binsz - zcount) * 138 / 100 + 1;

    unsigned char buf[45];
    for (i = 0; i < 45; ++i) buf[i] = 0;

    for (i = zcount, high = size - 1; i < binsz; ++i, high = j) {
        for (carry = bin[i], j = size - 1; (j > high) || carry; --j) {
            carry += 256u * buf[j];
            buf[j] = (unsigned char)fast_mod58(carry);
            carry = fast_div58(carry);
            if (!j) break;
        }
    }

    for (j = 0; j < size && !buf[j]; ++j);

    if (*b58sz <= zcount + size - j) {
        *b58sz = zcount + size - j + 1;
        return false;
    }

    if (zcount) {
        for (i = 0; i < zcount; ++i) b58[i] = '1';
    }
    for (i = zcount; j < size; ++i, ++j) {
        b58[i] = b58digits_ordered[buf[j]];
    }

    b58[i] = '\0';
    *b58sz = i + 1;
    return true;
}

// =============================================================================
// Section 9: Helpers
// =============================================================================

__device__ void seed_inc(unsigned char *seed) {
    for (int i = 0; i < 32; ++i) {
        if (seed[i] == 255) {
            seed[i] = 0;
        } else {
            seed[i] += 1;
            return;
        }
    }
}

// =============================================================================
// Section 10: Kernel Entry Point
// =============================================================================

extern "C" __global__ void __launch_bounds__(256, 2) vanity_search(
    unsigned char *seeds,
    const PrefixEntry *prefixes,
    const char *suffix,
    VanityResult *results,
    const KernelParams *params,
    const ge_precomp *base_table,         // 8-bit comb: 17 pos x 128 entries = 2176
    const ge_precomp *bi_table,           // unused, kept for buffer slot compatibility
    const unsigned char *merged_reject_min,
    const unsigned char *merged_reject_max,
    unsigned char *debug_pubkeys)         // optional: 32 bytes per thread for verify mode
{
    unsigned int gid = blockIdx.x * blockDim.x + threadIdx.x;

    // Read seed for this thread (32 bytes)
    unsigned char seed[32];
    for (int i = 0; i < 32; ++i) {
        seed[i] = seeds[gid * 32 + i];
    }

    results[gid].found = 0;

    unsigned char privatek[64];
    unsigned char publick[32];
    char key[45];

    unsigned int num_prefixes = params->num_prefixes;
    unsigned int suffix_len = params->suffix_len;
    unsigned int profile_mode = params->profile_mode;
    unsigned int merged_reject_len = params->merged_reject_len;

    // Batch inversion state
    fe batch_X[BATCH_SIZE];
    fe batch_Y[BATCH_SIZE];
    fe batch_Z[BATCH_SIZE];
    fe batch_zinv[BATCH_SIZE];
    unsigned char batch_seeds[BATCH_SIZE][32];

    bool found_match = false;
    unsigned int total_attempts = params->attempts_per_thread;

    for (unsigned int base = 0; base < total_attempts && !found_match; base += BATCH_SIZE) {
        unsigned int batch_count = min((unsigned int)BATCH_SIZE, total_attempts - base);

        // ---- Phase 1: SHA-512 + clamp + scalarmult ----
        for (unsigned int b = 0; b < batch_count; ++b) {
            for (int i = 0; i < 32; ++i) batch_seeds[b][i] = seed[i];

            sha512_32bytes(privatek, seed);

            if (profile_mode == 1) { seed_inc(seed); continue; }

            privatek[0]  &= 248;
            privatek[31] &= 63;
            privatek[31] |= 64;

            ge_p3 A;
            ge_scalarmult_base(A, privatek, base_table);

            if (profile_mode == 2) { seed_inc(seed); continue; }

            fe_copy(batch_X[b], A.X);
            fe_copy(batch_Y[b], A.Y);
            fe_copy(batch_Z[b], A.Z);

            seed_inc(seed);
        }

        if (profile_mode == 1 || profile_mode == 2) continue;

        // ---- Phase 2: batch invert Z ----
        batch_fe_invert(batch_zinv, batch_Z, batch_count);

        if (profile_mode == 3) continue;

        // ---- Phase 3: tobytes + pre-filter + Base58 + match ----
        for (unsigned int b = 0; b < batch_count && !found_match; ++b) {
            ge_p3_tobytes_zinv(publick, batch_X[b], batch_Y[b], batch_zinv[b]);

            // Write first pubkey to debug buffer (verify mode: profile_mode == 5)
            if (profile_mode == 5 && base == 0 && b == 0) {
                for (int i = 0; i < 32; ++i) {
                    debug_pubkeys[gid * 32 + i] = publick[i];
                }
            }

            // Merged byte-range pre-filter (union of all prefix ranges).
            // Rejects keys that can't possibly match ANY prefix, before the
            // expensive Base58 encode.
            if (merged_reject_len > 0) {
                bool ge_min = true;
                for (unsigned int i = 0; i < merged_reject_len; ++i) {
                    if (publick[i] < merged_reject_min[i]) { ge_min = false; break; }
                    if (publick[i] > merged_reject_min[i]) { break; }
                }
                if (!ge_min) continue;

                bool lt_max = true;
                for (unsigned int i = 0; i < merged_reject_len; ++i) {
                    if (publick[i] < merged_reject_max[i]) { break; }
                    if (publick[i] > merged_reject_max[i]) { lt_max = false; break; }
                }
                if (!lt_max) continue;
            }

            unsigned int keysize = 45;
            b58enc(key, &keysize, publick, 32);

            if (profile_mode == 4) continue;

            // Check all prefixes against this key
            bool matched = false;

            if (num_prefixes == 0) {
                // Suffix-only search (no prefix to check)
                matched = true;
            } else {
                for (unsigned int p = 0; p < num_prefixes && !matched; ++p) {
                    unsigned int plen = prefixes[p].len;
                    bool pmatch = true;
                    for (unsigned int j = 0; j < plen; ++j) {
                        if (prefixes[p].chars[j] != key[j]) {
                            pmatch = false;
                            break;
                        }
                    }
                    if (pmatch) matched = true;
                }
            }

            // Check suffix
            if (matched && suffix_len > 0) {
                unsigned int keylen = 0;
                while (keylen < 44 && key[keylen] != '\0') ++keylen;

                if (keylen < suffix_len) {
                    matched = false;
                } else {
                    for (unsigned int j = 0; j < suffix_len; ++j) {
                        if (suffix[j] != key[keylen - suffix_len + j]) {
                            matched = false;
                            break;
                        }
                    }
                }
            }

            if (matched) {
                results[gid].found = 1;
                for (int i = 0; i < 32; ++i) {
                    results[gid].seed[i] = batch_seeds[b][i];
                }
                for (int i = 0; i < 44 && key[i] != '\0'; ++i) {
                    results[gid].pubkey_b58[i] = key[i];
                }
                results[gid].pubkey_b58[44] = '\0';
                found_match = true;
            }
        }
    }

    // Write advanced seed back to buffer for next dispatch
    for (int i = 0; i < 32; ++i) {
        seeds[gid * 32 + i] = seed[i];
    }
}

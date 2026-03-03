// fe_arith.rs — Ref10 field + group arithmetic in Rust for precomp table generation.
// This is used at startup to compute the 5-bit comb precomputation table.

/// Field element: 10 signed 32-bit limbs, radix-2^25.5
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct Fe {
    pub v: [i32; 10],
}

/// Extended coordinates (X:Y:Z:T) with x=X/Z, y=Y/Z, T=X*Y/Z
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeP3 {
    pub x: Fe,
    pub y: Fe,
    pub z: Fe,
    pub t: Fe,
}

/// Completed coordinates
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeP1P1 {
    pub x: Fe,
    pub y: Fe,
    pub z: Fe,
    pub t: Fe,
}

/// Projective coordinates
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GeP2 {
    pub x: Fe,
    pub y: Fe,
    pub z: Fe,
}

/// Precomputed point (y+x, y-x, 2*d*x*y) for mixed addition
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct GePrecomp {
    pub yplusx: Fe,
    pub yminusx: Fe,
    pub xy2d: Fe,
}

#[cfg(test)]
pub const FE_ZERO: Fe = Fe { v: [0; 10] };
pub const FE_ONE: Fe = Fe {
    v: [1, 0, 0, 0, 0, 0, 0, 0, 0, 0],
};

const D: Fe = Fe {
    v: [
        -10913610, 13857413, -15372611, 6949391, 114729, -8787816, -6275908, -3247719, -18696448,
        -12055116,
    ],
};

const D2: Fe = Fe {
    v: [
        -21827239, -5839606, -30745221, 13898782, 229458, 15978800, -12551817, -6495438, 29715968,
        9444199,
    ],
};

/// Compute the base point from the known y-coordinate (4/5 mod p) at runtime
/// to avoid potential const initialization issues.
pub fn compute_base_point() -> GeP3 {
    // y = 4/5 mod p. In fe format, 4/5 mod p = 4 * inverse(5).
    let five = Fe { v: [5, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
    let four = Fe { v: [4, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
    let five_inv = fe_invert(&five);
    let y = fe_mul(&four, &five_inv);

    // x^2 = (y^2 - 1) / (d*y^2 + 1)
    let y2 = fe_sq(&y);
    let num = fe_sub(&y2, &FE_ONE);
    let dy2 = fe_mul(&D, &y2);
    let den = fe_add(&dy2, &FE_ONE);
    let den_inv = fe_invert(&den);
    let x2 = fe_mul(&num, &den_inv);

    // x = sqrt(x2) via x = x2^((p+3)/8) and correction
    let x = fe_pow22523_plus_sqrt(&x2);

    let t = fe_mul(&x, &y);

    GeP3 { x, y, z: FE_ONE, t }
}

/// Compute square root of u modulo p = 2^255-19.
/// Uses x = u^((p+3)/8) with correction if needed.
fn fe_pow22523_plus_sqrt(u: &Fe) -> Fe {
    // beta = u^((p+3)/8) = u^(2^252-2)
    // First compute u^(2^252-3) via fe_pow22523, then multiply by u
    let u_252_3 = fe_pow22523(u);
    let beta = fe_mul(&u_252_3, u);

    // Check if beta^2 == u
    let beta2 = fe_sq(&beta);
    let check = fe_sub(&beta2, u);
    let check_bytes = fe_tobytes_fn(&check);
    let is_zero = check_bytes.iter().all(|&b| b == 0);

    if is_zero {
        // beta is already the square root
        // Make sure it's the positive root (even)
        let bytes = fe_tobytes_fn(&beta);
        if bytes[0] & 1 != 0 {
            fe_neg(&beta)
        } else {
            beta
        }
    } else {
        // Multiply by sqrt(-1) = 2^((p-1)/4)
        let sqrt_m1 = Fe {
            v: [
                -32595792, -7943725, 9377950, 3500415, 12389472, -272473, -25146209, -2005654,
                326686, 11406482,
            ],
        };
        let result = fe_mul(&beta, &sqrt_m1);
        let bytes = fe_tobytes_fn(&result);
        if bytes[0] & 1 != 0 {
            fe_neg(&result)
        } else {
            result
        }
    }
}

fn fe_pow22523(z: &Fe) -> Fe {
    let t0 = fe_sq(z);
    let mut t1 = fe_sq(&t0); t1 = fe_sq(&t1);
    t1 = fe_mul(z, &t1);
    let t0 = fe_mul(&t0, &t1);
    let t0 = fe_sq(&t0);
    let t0 = fe_mul(&t1, &t0);
    t1 = fe_sq(&t0);
    for _ in 1..5 { t1 = fe_sq(&t1); }
    let t0 = fe_mul(&t1, &t0);
    t1 = fe_sq(&t0);
    for _ in 1..10 { t1 = fe_sq(&t1); }
    t1 = fe_mul(&t1, &t0);
    let mut t2 = fe_sq(&t1);
    for _ in 1..20 { t2 = fe_sq(&t2); }
    t1 = fe_mul(&t2, &t1);
    t1 = fe_sq(&t1);
    for _ in 1..10 { t1 = fe_sq(&t1); }
    let t0 = fe_mul(&t1, &t0);
    t1 = fe_sq(&t0);
    for _ in 1..50 { t1 = fe_sq(&t1); }
    t1 = fe_mul(&t1, &t0);
    t2 = fe_sq(&t1);
    for _ in 1..100 { t2 = fe_sq(&t2); }
    t1 = fe_mul(&t2, &t1);
    t1 = fe_sq(&t1);
    for _ in 1..50 { t1 = fe_sq(&t1); }
    let t0 = fe_mul(&t1, &t0);
    let t0 = fe_sq(&t0);
    let t0 = fe_sq(&t0);
    fe_mul(&t0, z)
}

fn fe_tobytes_fn(f: &Fe) -> [u8; 32] {
    let mut hh = [0i64; 10];
    for i in 0..10 { hh[i] = f.v[i] as i64; }

    let mut q = (19 * hh[9] + (1i64 << 24)) >> 25;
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

    let mut carry: i64;
    carry = hh[0] >> 26; hh[1] += carry; hh[0] -= carry << 26;
    carry = hh[1] >> 25; hh[2] += carry; hh[1] -= carry << 25;
    carry = hh[2] >> 26; hh[3] += carry; hh[2] -= carry << 26;
    carry = hh[3] >> 25; hh[4] += carry; hh[3] -= carry << 25;
    carry = hh[4] >> 26; hh[5] += carry; hh[4] -= carry << 26;
    carry = hh[5] >> 25; hh[6] += carry; hh[5] -= carry << 25;
    carry = hh[6] >> 26; hh[7] += carry; hh[6] -= carry << 26;
    carry = hh[7] >> 25; hh[8] += carry; hh[7] -= carry << 25;
    carry = hh[8] >> 26; hh[9] += carry; hh[8] -= carry << 26;
    hh[9] -= (hh[9] >> 25) << 25;

    let mut s = [0u8; 32];
    s[0]  = (hh[0] >> 0) as u8;
    s[1]  = (hh[0] >> 8) as u8;
    s[2]  = (hh[0] >> 16) as u8;
    s[3]  = ((hh[0] >> 24) | (hh[1] << 2)) as u8;
    s[4]  = (hh[1] >> 6) as u8;
    s[5]  = (hh[1] >> 14) as u8;
    s[6]  = ((hh[1] >> 22) | (hh[2] << 3)) as u8;
    s[7]  = (hh[2] >> 5) as u8;
    s[8]  = (hh[2] >> 13) as u8;
    s[9]  = ((hh[2] >> 21) | (hh[3] << 5)) as u8;
    s[10] = (hh[3] >> 3) as u8;
    s[11] = (hh[3] >> 11) as u8;
    s[12] = ((hh[3] >> 19) | (hh[4] << 6)) as u8;
    s[13] = (hh[4] >> 2) as u8;
    s[14] = (hh[4] >> 10) as u8;
    s[15] = (hh[4] >> 18) as u8;
    s[16] = (hh[5] >> 0) as u8;
    s[17] = (hh[5] >> 8) as u8;
    s[18] = (hh[5] >> 16) as u8;
    s[19] = ((hh[5] >> 24) | (hh[6] << 1)) as u8;
    s[20] = (hh[6] >> 7) as u8;
    s[21] = (hh[6] >> 15) as u8;
    s[22] = ((hh[6] >> 23) | (hh[7] << 3)) as u8;
    s[23] = (hh[7] >> 5) as u8;
    s[24] = (hh[7] >> 13) as u8;
    s[25] = ((hh[7] >> 21) | (hh[8] << 4)) as u8;
    s[26] = (hh[8] >> 4) as u8;
    s[27] = (hh[8] >> 12) as u8;
    s[28] = ((hh[8] >> 20) | (hh[9] << 6)) as u8;
    s[29] = (hh[9] >> 2) as u8;
    s[30] = (hh[9] >> 10) as u8;
    s[31] = (hh[9] >> 18) as u8;
    s
}

pub fn fe_add(f: &Fe, g: &Fe) -> Fe {
    let mut h = Fe { v: [0; 10] };
    for i in 0..10 {
        h.v[i] = f.v[i] + g.v[i];
    }
    h
}

pub fn fe_sub(f: &Fe, g: &Fe) -> Fe {
    let mut h = Fe { v: [0; 10] };
    for i in 0..10 {
        h.v[i] = f.v[i] - g.v[i];
    }
    h
}

pub fn fe_neg(f: &Fe) -> Fe {
    let mut h = Fe { v: [0; 10] };
    for i in 0..10 {
        h.v[i] = -f.v[i];
    }
    h
}

pub fn fe_mul(f: &Fe, g: &Fe) -> Fe {
    let f0 = f.v[0] as i64;
    let f1 = f.v[1] as i64;
    let f2 = f.v[2] as i64;
    let f3 = f.v[3] as i64;
    let f4 = f.v[4] as i64;
    let f5 = f.v[5] as i64;
    let f6 = f.v[6] as i64;
    let f7 = f.v[7] as i64;
    let f8 = f.v[8] as i64;
    let f9 = f.v[9] as i64;
    let g0 = g.v[0] as i64;
    let g1 = g.v[1] as i64;
    let g2 = g.v[2] as i64;
    let g3 = g.v[3] as i64;
    let g4 = g.v[4] as i64;
    let g5 = g.v[5] as i64;
    let g6 = g.v[6] as i64;
    let g7 = g.v[7] as i64;
    let g8 = g.v[8] as i64;
    let g9 = g.v[9] as i64;

    let g1_19 = 19 * g1;
    let g2_19 = 19 * g2;
    let g3_19 = 19 * g3;
    let g4_19 = 19 * g4;
    let g5_19 = 19 * g5;
    let g6_19 = 19 * g6;
    let g7_19 = 19 * g7;
    let g8_19 = 19 * g8;
    let g9_19 = 19 * g9;

    let f1_2 = 2 * f1;
    let f3_2 = 2 * f3;
    let f5_2 = 2 * f5;
    let f7_2 = 2 * f7;
    let f9_2 = 2 * f9;

    let mut h0 = f0 * g0 + f1_2 * g9_19 + f2 * g8_19 + f3_2 * g7_19 + f4 * g6_19 + f5_2 * g5_19 + f6 * g4_19 + f7_2 * g3_19 + f8 * g2_19 + f9_2 * g1_19;
    let mut h1 = f0 * g1 + f1 * g0 + f2 * g9_19 + f3 * g8_19 + f4 * g7_19 + f5 * g6_19 + f6 * g5_19 + f7 * g4_19 + f8 * g3_19 + f9 * g2_19;
    let mut h2 = f0 * g2 + f1_2 * g1 + f2 * g0 + f3_2 * g9_19 + f4 * g8_19 + f5_2 * g7_19 + f6 * g6_19 + f7_2 * g5_19 + f8 * g4_19 + f9_2 * g3_19;
    let mut h3 = f0 * g3 + f1 * g2 + f2 * g1 + f3 * g0 + f4 * g9_19 + f5 * g8_19 + f6 * g7_19 + f7 * g6_19 + f8 * g5_19 + f9 * g4_19;
    let mut h4 = f0 * g4 + f1_2 * g3 + f2 * g2 + f3_2 * g1 + f4 * g0 + f5_2 * g9_19 + f6 * g8_19 + f7_2 * g7_19 + f8 * g6_19 + f9_2 * g5_19;
    let mut h5 = f0 * g5 + f1 * g4 + f2 * g3 + f3 * g2 + f4 * g1 + f5 * g0 + f6 * g9_19 + f7 * g8_19 + f8 * g7_19 + f9 * g6_19;
    let mut h6 = f0 * g6 + f1_2 * g5 + f2 * g4 + f3_2 * g3 + f4 * g2 + f5_2 * g1 + f6 * g0 + f7_2 * g9_19 + f8 * g8_19 + f9_2 * g7_19;
    let mut h7 = f0 * g7 + f1 * g6 + f2 * g5 + f3 * g4 + f4 * g3 + f5 * g2 + f6 * g1 + f7 * g0 + f8 * g9_19 + f9 * g8_19;
    let mut h8 = f0 * g8 + f1_2 * g7 + f2 * g6 + f3_2 * g5 + f4 * g4 + f5_2 * g3 + f6 * g2 + f7_2 * g1 + f8 * g0 + f9_2 * g9_19;
    let mut h9 = f0 * g9 + f1 * g8 + f2 * g7 + f3 * g6 + f4 * g5 + f5 * g4 + f6 * g3 + f7 * g2 + f8 * g1 + f9 * g0;

    let mut carry: i64;
    carry = (h0 + (1 << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1 << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1 << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1 << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1 << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1 << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1 << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1 << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1 << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1 << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1 << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1 << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    Fe {
        v: [
            h0 as i32, h1 as i32, h2 as i32, h3 as i32, h4 as i32,
            h5 as i32, h6 as i32, h7 as i32, h8 as i32, h9 as i32,
        ],
    }
}

pub fn fe_sq(f: &Fe) -> Fe {
    let f0 = f.v[0] as i64;
    let f1 = f.v[1] as i64;
    let f2 = f.v[2] as i64;
    let f3 = f.v[3] as i64;
    let f4 = f.v[4] as i64;
    let f5 = f.v[5] as i64;
    let f6 = f.v[6] as i64;
    let f7 = f.v[7] as i64;
    let f8 = f.v[8] as i64;
    let f9 = f.v[9] as i64;

    let f0_2 = 2 * f0;
    let f1_2 = 2 * f1;
    let f2_2 = 2 * f2;
    let f3_2 = 2 * f3;
    let f4_2 = 2 * f4;
    let f5_2 = 2 * f5;
    let f6_2 = 2 * f6;
    let f7_2 = 2 * f7;
    let f5_38 = 38 * f5;
    let f6_19 = 19 * f6;
    let f7_38 = 38 * f7;
    let f8_19 = 19 * f8;
    let f9_38 = 38 * f9;

    let mut h0 = f0 * f0 + f1_2 * f9_38 + f2_2 * f8_19 + f3_2 * f7_38 + f4_2 * f6_19 + f5 * f5_38;
    let mut h1 = f0_2 * f1 + f2 * f9_38 + f3_2 * f8_19 + f4 * f7_38 + f5_2 * f6_19;
    let mut h2 = f0_2 * f2 + f1_2 * f1 + f3_2 * f9_38 + f4_2 * f8_19 + f5_2 * f7_38 + f6 * f6_19;
    let mut h3 = f0_2 * f3 + f1_2 * f2 + f4 * f9_38 + f5_2 * f8_19 + f6 * f7_38;
    let mut h4 = f0_2 * f4 + f1_2 * f3_2 + f2 * f2 + f5_2 * f9_38 + f6_2 * f8_19 + f7 * f7_38;
    let mut h5 = f0_2 * f5 + f1_2 * f4 + f2_2 * f3 + f6 * f9_38 + f7_2 * f8_19;
    let mut h6 = f0_2 * f6 + f1_2 * f5_2 + f2_2 * f4 + f3_2 * f3 + f7_2 * f9_38 + f8 * f8_19;
    let mut h7 = f0_2 * f7 + f1_2 * f6 + f2_2 * f5 + f3_2 * f4 + f8 * f9_38;
    let mut h8 = f0_2 * f8 + f1_2 * f7_2 + f2_2 * f6 + f3_2 * f5_2 + f4 * f4 + f9 * f9_38;
    let mut h9 = f0_2 * f9 + f1_2 * f8 + f2_2 * f7 + f3_2 * f6 + f4_2 * f5;

    let mut carry: i64;
    carry = (h0 + (1 << 25)) >> 26; h1 += carry; h0 -= carry << 26;
    carry = (h4 + (1 << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h1 + (1 << 24)) >> 25; h2 += carry; h1 -= carry << 25;
    carry = (h5 + (1 << 24)) >> 25; h6 += carry; h5 -= carry << 25;
    carry = (h2 + (1 << 25)) >> 26; h3 += carry; h2 -= carry << 26;
    carry = (h6 + (1 << 25)) >> 26; h7 += carry; h6 -= carry << 26;
    carry = (h3 + (1 << 24)) >> 25; h4 += carry; h3 -= carry << 25;
    carry = (h7 + (1 << 24)) >> 25; h8 += carry; h7 -= carry << 25;
    carry = (h4 + (1 << 25)) >> 26; h5 += carry; h4 -= carry << 26;
    carry = (h8 + (1 << 25)) >> 26; h9 += carry; h8 -= carry << 26;
    carry = (h9 + (1 << 24)) >> 25; h0 += carry * 19; h9 -= carry << 25;
    carry = (h0 + (1 << 25)) >> 26; h1 += carry; h0 -= carry << 26;

    Fe {
        v: [
            h0 as i32, h1 as i32, h2 as i32, h3 as i32, h4 as i32,
            h5 as i32, h6 as i32, h7 as i32, h8 as i32, h9 as i32,
        ],
    }
}

pub fn fe_invert(z: &Fe) -> Fe {
    let t0 = fe_sq(z);
    let mut t1 = fe_sq(&t0);
    t1 = fe_sq(&t1);
    t1 = fe_mul(z, &t1);
    let t0 = fe_mul(&t0, &t1);
    let mut t2 = fe_sq(&t0);
    t1 = fe_mul(&t1, &t2);
    t2 = fe_sq(&t1);
    for _ in 1..5 { t2 = fe_sq(&t2); }
    t1 = fe_mul(&t2, &t1);
    t2 = fe_sq(&t1);
    for _ in 1..10 { t2 = fe_sq(&t2); }
    t2 = fe_mul(&t2, &t1);
    let mut t3 = fe_sq(&t2);
    for _ in 1..20 { t3 = fe_sq(&t3); }
    t2 = fe_mul(&t3, &t2);
    t2 = fe_sq(&t2);
    for _ in 1..10 { t2 = fe_sq(&t2); }
    t1 = fe_mul(&t2, &t1);
    t2 = fe_sq(&t1);
    for _ in 1..50 { t2 = fe_sq(&t2); }
    t2 = fe_mul(&t2, &t1);
    t3 = fe_sq(&t2);
    for _ in 1..100 { t3 = fe_sq(&t3); }
    t2 = fe_mul(&t3, &t2);
    t2 = fe_sq(&t2);
    for _ in 1..50 { t2 = fe_sq(&t2); }
    t1 = fe_mul(&t2, &t1);
    t1 = fe_sq(&t1);
    for _ in 1..5 { t1 = fe_sq(&t1); }
    fe_mul(&t1, &t0)
}

// -- Group operations --

pub fn ge_p2_dbl(p: &GeP2) -> GeP1P1 {
    let xx = fe_sq(&p.x);
    let yy = fe_sq(&p.y);
    let mut b = fe_sq(&p.z);
    b = fe_add(&b, &b); // 2*Z^2
    let a = fe_add(&p.x, &p.y);
    let aa = fe_sq(&a);
    let y_out = fe_add(&yy, &xx);
    let z_out = fe_sub(&yy, &xx);
    let x_out = fe_sub(&aa, &y_out);
    let t_out = fe_sub(&b, &z_out);
    GeP1P1 { x: x_out, y: y_out, z: z_out, t: t_out }
}

pub fn ge_p3_dbl(p: &GeP3) -> GeP1P1 {
    let p2 = GeP2 { x: p.x, y: p.y, z: p.z };
    ge_p2_dbl(&p2)
}

pub fn ge_p1p1_to_p3(p: &GeP1P1) -> GeP3 {
    GeP3 {
        x: fe_mul(&p.x, &p.t),
        y: fe_mul(&p.y, &p.z),
        z: fe_mul(&p.z, &p.t),
        t: fe_mul(&p.x, &p.y),
    }
}

/// p + q (extended + cached -> completed)
pub fn ge_add_cached(p: &GeP3, q: &GeP3) -> GeP1P1 {
    // Convert q to cached form
    let q_yplus_x = fe_add(&q.y, &q.x);
    let q_yminus_x = fe_sub(&q.y, &q.x);
    let q_t2d = fe_mul(&q.t, &D2);

    let a = fe_add(&p.y, &p.x);
    let b = fe_sub(&p.y, &p.x);
    let c = fe_mul(&a, &q_yplus_x);
    let d = fe_mul(&b, &q_yminus_x);
    let e = fe_mul(&q_t2d, &p.t);
    let f = fe_mul(&p.z, &q.z);
    let ff = fe_add(&f, &f);

    GeP1P1 {
        x: fe_sub(&c, &d),
        y: fe_add(&c, &d),
        z: fe_add(&ff, &e),
        t: fe_sub(&ff, &e),
    }
}

/// Convert GeP3 to GePrecomp (affine: y+x, y-x, 2*d*x*y)
/// Requires the point to be in affine form (Z=1) or we need to divide.
pub fn ge_p3_to_precomp(p: &GeP3) -> GePrecomp {
    // Convert to affine first: x = X/Z, y = Y/Z
    let zinv = fe_invert(&p.z);
    let x = fe_mul(&p.x, &zinv);
    let y = fe_mul(&p.y, &zinv);
    let xy = fe_mul(&x, &y);
    GePrecomp {
        yplusx: fe_add(&y, &x),
        yminusx: fe_sub(&y, &x),
        xy2d: fe_mul(&xy, &D2),
    }
}

/// Double a GeP3 point and return as GeP3
pub fn ge_p3_double(p: &GeP3) -> GeP3 {
    ge_p1p1_to_p3(&ge_p3_dbl(p))
}

/// Add two GeP3 points
pub fn ge_p3_add(p: &GeP3, q: &GeP3) -> GeP3 {
    ge_p1p1_to_p3(&ge_add_cached(p, q))
}

/// Neutral element
#[cfg(test)]
pub fn ge_p3_identity() -> GeP3 {
    GeP3 {
        x: FE_ZERO,
        y: FE_ONE,
        z: FE_ONE,
        t: FE_ZERO,
    }
}

/// Generate the 5-bit comb precomp table.
///
/// For 5-bit signed digits with two interleaved passes:
/// - 255 bits / 5 = 51 digits
/// - Split into odd (26) and even (25) subsequences
/// - Each subsequence position has spacing of 10 bits (2^10 = 1024)
/// - Table: precomp5[pos][k] = (k+1) * 2^(10*pos) * B, pos=0..25, k=0..15
///
/// Returns 416 entries (26 positions × 16 multiples), laid out as pos*16+k.
#[cfg(test)]
pub fn generate_5bit_precomp_table() -> Vec<GePrecomp> {
    let mut table = Vec::with_capacity(26 * 16);

    // Compute base_pos[i] = 2^(10*i) * B for i=0..25
    let mut base_pos = Vec::with_capacity(26);

    // Start with B (computed from known y = 4/5 mod p)
    let mut p = compute_base_point();
    base_pos.push(p);

    // Each next position: multiply by 2^10 (10 doublings)
    for _ in 1..26 {
        for _ in 0..10 {
            p = ge_p3_double(&p);
        }
        base_pos.push(p);
    }

    // For each position, compute 1*P, 2*P, ..., 16*P and convert to precomp
    for pos in 0..26 {
        let base = base_pos[pos];
        let mut accum = base;
        for k in 0..16 {
            if k == 0 {
                table.push(ge_p3_to_precomp(&base));
            } else {
                accum = ge_p3_add(&accum, &base);
                table.push(ge_p3_to_precomp(&accum));
            }
        }
    }

    assert_eq!(table.len(), 416);
    table
}

/// ge_madd: r = p + q  where q is in precomp form (yplusx, yminusx, xy2d)
#[cfg(test)]
pub fn ge_madd_precomp(p: &GeP3, q: &GePrecomp) -> GeP3 {
    let a = fe_add(&p.y, &p.x);
    let b = fe_sub(&p.y, &p.x);
    let c = fe_mul(&a, &q.yplusx);
    let d = fe_mul(&b, &q.yminusx);
    let e = fe_mul(&q.xy2d, &p.t);
    let f = fe_add(&p.z, &p.z);
    let x_out = fe_sub(&c, &d);
    let y_out = fe_add(&c, &d);
    let z_out = fe_add(&f, &e);
    let t_out = fe_sub(&f, &e);
    let r = GeP1P1 { x: x_out, y: y_out, z: z_out, t: t_out };
    ge_p1p1_to_p3(&r)
}

/// Generate the 6-bit comb precomp table.
///
/// For 6-bit signed digits with two interleaved passes:
/// - 255 bits / 6 = 42.5 → 43 digits (digit 42 has 3 bits + carry)
/// - Split into odd (21) and even (22) subsequences
/// - Each subsequence position has spacing of 12 bits (2^12 = 4096)
/// - Table: precomp6[pos][k] = (k+1) * 2^(12*pos) * B, pos=0..21, k=0..31
///
/// Returns 704 entries (22 positions × 32 multiples), laid out as pos*32+k.
pub fn generate_6bit_precomp_table() -> Vec<GePrecomp> {
    let mut table = Vec::with_capacity(22 * 32);

    // Compute base_pos[i] = 2^(12*i) * B for i=0..21
    let mut base_pos = Vec::with_capacity(22);

    let mut p = compute_base_point();
    base_pos.push(p);

    // Each next position: multiply by 2^12 (12 doublings)
    for _ in 1..22 {
        for _ in 0..12 {
            p = ge_p3_double(&p);
        }
        base_pos.push(p);
    }

    // For each position, compute 1*P, 2*P, ..., 32*P and convert to precomp
    for pos in 0..22 {
        let base = base_pos[pos];
        let mut accum = base;
        for k in 0..32 {
            if k == 0 {
                table.push(ge_p3_to_precomp(&base));
            } else {
                accum = ge_p3_add(&accum, &base);
                table.push(ge_p3_to_precomp(&accum));
            }
        }
    }

    assert_eq!(table.len(), 704);
    table
}

/// Generate the 8-bit comb precomp table.
///
/// For 8-bit signed digits with two interleaved passes:
/// - 256 bits / 8 = 32 digits + 1 overflow = 33 total
/// - Split into odd (16) and even (17) subsequences
/// - Each subsequence position has spacing of 16 bits (2^16 = 65536)
/// - Table: precomp8[pos][k] = (k+1) * 2^(16*pos) * B, pos=0..16, k=0..127
///
/// Returns 2176 entries (17 positions × 128 multiples), laid out as pos*128+k.
pub fn generate_8bit_precomp_table() -> Vec<GePrecomp> {
    let num_positions = 17;
    let entries_per_pos = 128;
    let mut table = Vec::with_capacity(num_positions * entries_per_pos);

    // Compute base_pos[i] = 2^(16*i) * B for i=0..16
    let mut base_pos = Vec::with_capacity(num_positions);

    let mut p = compute_base_point();
    base_pos.push(p);

    // Each next position: multiply by 2^16 (16 doublings)
    for _ in 1..num_positions {
        for _ in 0..16 {
            p = ge_p3_double(&p);
        }
        base_pos.push(p);
    }

    // For each position, compute 1*P, 2*P, ..., 128*P and convert to precomp
    for pos in 0..num_positions {
        let base = base_pos[pos];
        let mut accum = base;
        for k in 0..entries_per_pos {
            if k == 0 {
                table.push(ge_p3_to_precomp(&base));
            } else {
                accum = ge_p3_add(&accum, &base);
                table.push(ge_p3_to_precomp(&accum));
            }
        }
    }

    assert_eq!(table.len(), num_positions * entries_per_pos);
    table
}

/// Convert our local GePrecomp to the backend::GePrecomp (same layout, just different modules)
pub fn to_gpu_precomp(p: &GePrecomp) -> crate::backend::GePrecomp {
    crate::backend::GePrecomp {
        yplusx: crate::backend::Fe { v: p.yplusx.v },
        yminusx: crate::backend::Fe { v: p.yminusx.v },
        xy2d: crate::backend::Fe { v: p.xy2d.v },
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_base_point_on_curve() {
        // Verify B is on the curve: -x^2 + y^2 = 1 + d*x^2*y^2
        let b = compute_base_point();
        let zinv = fe_invert(&b.z);
        let x = fe_mul(&b.x, &zinv);
        let y = fe_mul(&b.y, &zinv);
        let x2 = fe_sq(&x);
        let y2 = fe_sq(&y);
        let lhs = fe_sub(&y2, &x2); // y^2 - x^2
        let x2y2 = fe_mul(&x2, &y2);
        let dx2y2 = fe_mul(&D, &x2y2);
        let rhs = fe_add(&FE_ONE, &dx2y2); // 1 + d*x^2*y^2

        // Compare via tobytes
        let lhs_bytes = fe_tobytes(&lhs);
        let rhs_bytes = fe_tobytes(&rhs);
        assert_eq!(lhs_bytes, rhs_bytes, "Base point not on curve!");
    }

    fn fe_tobytes(f: &Fe) -> [u8; 32] {
        let mut hh = [0i64; 10];
        for i in 0..10 { hh[i] = f.v[i] as i64; }

        let mut q = (19 * hh[9] + (1i64 << 24)) >> 25;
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

        let mut carry: i64;
        carry = hh[0] >> 26; hh[1] += carry; hh[0] -= carry << 26;
        carry = hh[1] >> 25; hh[2] += carry; hh[1] -= carry << 25;
        carry = hh[2] >> 26; hh[3] += carry; hh[2] -= carry << 26;
        carry = hh[3] >> 25; hh[4] += carry; hh[3] -= carry << 25;
        carry = hh[4] >> 26; hh[5] += carry; hh[4] -= carry << 26;
        carry = hh[5] >> 25; hh[6] += carry; hh[5] -= carry << 25;
        carry = hh[6] >> 26; hh[7] += carry; hh[6] -= carry << 26;
        carry = hh[7] >> 25; hh[8] += carry; hh[7] -= carry << 25;
        carry = hh[8] >> 26; hh[9] += carry; hh[8] -= carry << 26;
        hh[9] -= (hh[9] >> 25) << 25;

        let mut s = [0u8; 32];
        s[0]  = (hh[0] >> 0) as u8;
        s[1]  = (hh[0] >> 8) as u8;
        s[2]  = (hh[0] >> 16) as u8;
        s[3]  = ((hh[0] >> 24) | (hh[1] << 2)) as u8;
        s[4]  = (hh[1] >> 6) as u8;
        s[5]  = (hh[1] >> 14) as u8;
        s[6]  = ((hh[1] >> 22) | (hh[2] << 3)) as u8;
        s[7]  = (hh[2] >> 5) as u8;
        s[8]  = (hh[2] >> 13) as u8;
        s[9]  = ((hh[2] >> 21) | (hh[3] << 5)) as u8;
        s[10] = (hh[3] >> 3) as u8;
        s[11] = (hh[3] >> 11) as u8;
        s[12] = ((hh[3] >> 19) | (hh[4] << 6)) as u8;
        s[13] = (hh[4] >> 2) as u8;
        s[14] = (hh[4] >> 10) as u8;
        s[15] = (hh[4] >> 18) as u8;
        s[16] = (hh[5] >> 0) as u8;
        s[17] = (hh[5] >> 8) as u8;
        s[18] = (hh[5] >> 16) as u8;
        s[19] = ((hh[5] >> 24) | (hh[6] << 1)) as u8;
        s[20] = (hh[6] >> 7) as u8;
        s[21] = (hh[6] >> 15) as u8;
        s[22] = ((hh[6] >> 23) | (hh[7] << 3)) as u8;
        s[23] = (hh[7] >> 5) as u8;
        s[24] = (hh[7] >> 13) as u8;
        s[25] = ((hh[7] >> 21) | (hh[8] << 4)) as u8;
        s[26] = (hh[8] >> 4) as u8;
        s[27] = (hh[8] >> 12) as u8;
        s[28] = ((hh[8] >> 20) | (hh[9] << 6)) as u8;
        s[29] = (hh[9] >> 2) as u8;
        s[30] = (hh[9] >> 10) as u8;
        s[31] = (hh[9] >> 18) as u8;
        s
    }

    #[test]
    fn test_table_generation() {
        let table = generate_5bit_precomp_table();
        assert_eq!(table.len(), 416);

        // Verify that table[0][0] is ge_precomp of B (1*B at position 0)
        let b = compute_base_point();
        let b_precomp = ge_p3_to_precomp(&b);
        let t0 = &table[0];
        assert_eq!(
            fe_tobytes_fn(&b_precomp.yplusx),
            fe_tobytes_fn(&t0.yplusx),
            "table[0][0].yplusx != precomp(B).yplusx"
        );
        assert_eq!(
            fe_tobytes_fn(&b_precomp.yminusx),
            fe_tobytes_fn(&t0.yminusx),
            "table[0][0].yminusx != precomp(B).yminusx"
        );

        // Verify table[0][1] = 2*B
        let b2 = ge_p3_double(&b);
        let b2_precomp = ge_p3_to_precomp(&b2);
        let t1 = &table[1];
        assert_eq!(
            fe_tobytes_fn(&b2_precomp.yplusx),
            fe_tobytes_fn(&t1.yplusx),
            "table[0][1].yplusx != precomp(2B).yplusx"
        );

        // Verify table[1][0] = 1 * 2^10 * B (position 1, multiple 1)
        let mut b1024 = compute_base_point();
        for _ in 0..10 { b1024 = ge_p3_double(&b1024); }
        let b1024_precomp = ge_p3_to_precomp(&b1024);
        let t16 = &table[16]; // pos=1, k=0 → index 16
        assert_eq!(
            fe_tobytes_fn(&b1024_precomp.yplusx),
            fe_tobytes_fn(&t16.yplusx),
            "table[1][0].yplusx != precomp(2^10*B).yplusx"
        );
    }

    #[test]
    fn test_2b_equals_b_plus_b() {
        let b = compute_base_point();
        let b2_add = ge_p3_add(&b, &b);
        let b2_dbl = ge_p3_double(&b);

        // Compare via serialization
        let bytes_add = ge_p3_tobytes(&b2_add);
        let bytes_dbl = ge_p3_tobytes(&b2_dbl);
        assert_eq!(bytes_add, bytes_dbl, "2B via add != 2B via double");
    }

    #[test]
    fn test_base_point_compressed() {
        // The known compressed base point of Ed25519
        let b = compute_base_point();
        let bytes = ge_p3_tobytes(&b);
        // y = 4/5 mod p serialized + sign bit
        let expected: [u8; 32] = [
            0x58, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
            0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66, 0x66,
        ];
        assert_eq!(bytes, expected, "Base point compressed encoding mismatch");
    }

    fn ge_p3_tobytes(p: &GeP3) -> [u8; 32] {
        let zinv = fe_invert(&p.z);
        let x = fe_mul(&p.x, &zinv);
        let y = fe_mul(&p.y, &zinv);
        let mut s = fe_tobytes_fn(&y);
        let x_bytes = fe_tobytes_fn(&x);
        s[31] ^= (x_bytes[0] & 1) << 7;
        s
    }

    /// Simulate the 5-bit comb scalar multiply in Rust, cross-check with ed25519-dalek
    #[test]
    fn test_5bit_comb_scalarmult() {
        use ed25519_dalek::SigningKey;

        let table = generate_5bit_precomp_table();

        // Test with a known seed
        let seed = [42u8; 32];
        let signing_key = SigningKey::from_bytes(&seed);
        let expected_pubkey = signing_key.verifying_key();

        // SHA-512 the seed (simulate what the GPU does)
        use sha2::Digest;
        let hash = sha2::Sha512::digest(&seed);
        let mut scalar = [0u8; 32];
        scalar.copy_from_slice(&hash[..32]);

        // Clamp
        scalar[0] &= 248;
        scalar[31] &= 63;
        scalar[31] |= 64;

        // 5-bit digit extraction (same as GPU code)
        // Use 52 digits to absorb carry from digit 50
        let mut e = [0i8; 52];
        for i in 0..51 {
            let bit_offset = i * 5;
            let byte_idx = bit_offset / 8;
            let bit_idx = bit_offset % 8;
            let mut val: u32 = scalar[byte_idx] as u32;
            if byte_idx + 1 < 32 { val |= (scalar[byte_idx + 1] as u32) << 8; }
            if byte_idx + 2 < 32 { val |= (scalar[byte_idx + 2] as u32) << 16; }
            e[i] = ((val >> bit_idx) & 0x1F) as i8;
        }
        // digit 51 is initially 0 (bits 255-259 are all zero)

        // Signed conversion
        let mut carry: i8 = 0;
        for i in 0..51 {
            e[i] += carry;
            carry = (e[i] + 16) >> 5;
            e[i] -= carry << 5;
        }
        e[51] += carry;

        // Do the 5-bit comb scalar multiply

        // Pass 1: odd digits (1, 3, 5, ..., 51) — 26 digits
        let mut h = ge_p3_identity();
        for i in (1..52).step_by(2) {
            if e[i] != 0 {
                let pos = i / 2;
                let bneg = e[i] < 0;
                let babs = if bneg { -e[i] } else { e[i] } as usize;
                let entry = &table[pos * 16 + (babs - 1)];

                let mut t = entry.clone();
                if bneg {
                    std::mem::swap(&mut t.yplusx, &mut t.yminusx);
                    t.xy2d = fe_neg(&t.xy2d);
                }
                h = ge_madd_precomp(&h, &t);
            }
        }

        // 5 doublings
        for _ in 0..5 {
            h = ge_p3_double(&h);
        }

        // Pass 2: even digits (0, 2, 4, ..., 50) — 26 digits
        for i in (0..52).step_by(2) {
            if e[i] != 0 {
                let pos = i / 2;
                let bneg = e[i] < 0;
                let babs = if bneg { -e[i] } else { e[i] } as usize;
                let entry = &table[pos * 16 + (babs - 1)];

                let mut t = entry.clone();
                if bneg {
                    std::mem::swap(&mut t.yplusx, &mut t.yminusx);
                    t.xy2d = fe_neg(&t.xy2d);
                }
                h = ge_madd_precomp(&h, &t);
            }
        }

        let result = ge_p3_tobytes(&h);
        assert_eq!(
            result,
            expected_pubkey.to_bytes(),
            "5-bit comb scalarmult doesn't match ed25519-dalek!\nGot:      {:?}\nExpected: {:?}",
            bs58::encode(&result).into_string(),
            bs58::encode(expected_pubkey.as_bytes()).into_string(),
        );
    }
}

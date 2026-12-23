// SPDX-License-Identifier: MIT
//! All 53 odd prime moduli p_i <= 251 for Ozaki-II CRT (`M1`).
//! Signed symmetric residues lie in [-M_i, M_i] subset INT8 (M_i <= 125).

/// All 53 odd primes <= 251 in strictly descending order for minimal modulus count s.
pub const ODD_PRIMES_53: [u16; 53] = [
    251, 241, 239, 233, 229, 227, 223, 211, 199, 197,
    193, 191, 181, 179, 173, 167, 163, 157, 151, 149,
    139, 137, 131, 127, 113, 109, 107, 103, 101, 97,
    89,  83,  79,  73,  71,  67,  61,  59,  53,  47,
    43,  41,  37,  31,  29,  23,  19,  17,  13,  11,
    7,   5,   3,
];

/// Extended Euclidean modular inverse a^{-1} mod p (p odd prime, 0 < a < p).
pub fn mod_inv_prime(a: u64, p: u16) -> u16 {
    let m = p as i64;
    let mut t = 0i64;
    let mut new_t = 1i64;
    let mut r = m;
    let mut new_r = (a as i64).rem_euclid(m);
    while new_r != 0 {
        let q = r / new_r;
        let tmp_t = t - q * new_t;
        t = new_t;
        new_t = tmp_t;
        let tmp_r = r - q * new_r;
        r = new_r;
        new_r = tmp_r;
    }
    debug_assert_eq!(r, 1, "prime modulus must be coprime to a");
    t.rem_euclid(m) as u16
}

/// Compute CRT inverse weights y_i = (M / p_i)^{-1} mod p_i without BigInt.
pub fn crt_inverse_weights(primes: &[u16]) -> Vec<u16> {
    let mut weights = Vec::with_capacity(primes.len());
    for (i, &pi) in primes.iter().enumerate() {
        let mut prod_mod = 1u64;
        for (j, &pj) in primes.iter().enumerate() {
            if i != j {
                prod_mod = (prod_mod * (pj as u64)) % (pi as u64);
            }
        }
        weights.push(mod_inv_prime(prod_mod, pi));
    }
    weights
}

/// Select minimal count s <= 53 such that log2(prod_{i=0..s} p_i) > required_bits.
pub fn select_prime_count(required_bits: f64) -> usize {
    let mut bits = 0.0f64;
    for (idx, &p) in ODD_PRIMES_53.iter().enumerate() {
        bits += (p as f64).log2();
        if bits >= required_bits {
            return idx + 1;
        }
    }
    ODD_PRIMES_53.len()
}

/// Exact double-double (hi, lo) representation of M * 2^{-128} using Dekker/FMA TwoProd.
pub fn modulus_product_over_2pow128(primes: &[u16]) -> (f64, f64) {
    let mut hi = (-128.0f64).exp2();
    let mut lo = 0.0f64;
    for &p in primes {
        let pf = p as f64;
        let prod_hi = hi * pf;
        let prod_err = hi.mul_add(pf, -prod_hi);
        let sum_lo = prod_err + lo * pf;
        let next_hi = prod_hi + sum_lo;
        let next_lo = (prod_hi - next_hi) + sum_lo;
        hi = next_hi;
        lo = next_lo;
    }
    (hi, lo)
}

/// Log2 of the product M = prod(primes).
pub fn log2_modulus_product(primes: &[u16]) -> f64 {
    primes.iter().map(|&p| (p as f64).log2()).sum()
}

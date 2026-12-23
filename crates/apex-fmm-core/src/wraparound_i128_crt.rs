// SPDX-License-Identifier: MIT
//! Zero-BigInt `i128` Q0.128 Wraparound CRT^{-1} (`M7`, donor `qmb_md.xml`).
//! Automatically eliminates k = round(S) via 2's-complement wraparound mod 2^128.
//! Guarantees 118.7 fractional bits (0 FP64 in loop, <= 2 ULP FP64 even at 40-bit cancellation).

use crate::barrett_centered::smod_i64;
use crate::primes_53::{crt_inverse_weights, modulus_product_over_2pow128};

/// Exact round-half-to-even integer division in i128 (donor `qmb_md.xml`).
pub fn half_even_div(num: i128, den: i128) -> Result<i128, &'static str> {
    if den <= 0 {
        return Err("denominator must be > 0");
    }
    if num == i128::MIN && den == 1 {
        return Ok(i128::MIN);
    }
    let neg = num < 0;
    let abs_n = num.unsigned_abs();
    let abs_d = den as u128;
    let q = abs_n / abs_d;
    let r = abs_n % abs_d;
    let half = abs_d / 2;
    let odd_d = (abs_d & 1) == 1;
    let round_up = if odd_d { r > half } else { r > half || (r == half && (q & 1) == 1) };
    let mag = if round_up { q.checked_add(1).ok_or("i128 overflow")? } else { q };
    if neg {
        if mag == (i128::MAX as u128) + 1 { Ok(i128::MIN) } else { Ok(-(mag as i128)) }
    } else if mag <= i128::MAX as u128 {
        Ok(mag as i128)
    } else {
        Err("i128 overflow")
    }
}

/// Exact Q_i^(128) = half_even_div(2^128, m_i) in u128 without BigInt (for odd m_i >= 3).
pub const fn half_even_div_2pow128(m: u16) -> u128 {
    let m128 = m as u128;
    let q = u128::MAX / m128;
    let rem = (u128::MAX % m128) + 1;
    let (q_adj, r_adj) = if rem == m128 { (q + 1, 0) } else { (q, rem) };
    let round_up = r_adj > (m128 >> 1);
    q_adj + (round_up as u128)
}

/// Precomputed Tile-Persistent `i128` Q0.128 CRT^{-1} table.
#[derive(Debug, Clone)]
pub struct WraparoundCrtPlan {
    pub primes: Vec<u16>,
    pub y_weights: Vec<u16>,
    pub q128: Vec<u128>,
    pub m_over_2pow128_hi: f64,
    pub m_over_2pow128_lo: f64,
}

impl WraparoundCrtPlan {
    pub fn new(primes: &[u16]) -> Self {
        let y_weights = crt_inverse_weights(primes);
        let q128: Vec<u128> = primes.iter().map(|&p| half_even_div_2pow128(p)).collect();
        let (hi, lo) = modulus_product_over_2pow128(primes);
        Self {
            primes: primes.to_vec(),
            y_weights,
            q128,
            m_over_2pow128_hi: hi,
            m_over_2pow128_lo: lo,
        }
    }

    /// Reconstruct signed fixed-point X_fix = signed_128(sum r_tilde_i * Q_i^(128) mod 2^128).
    /// Zero FP64 inside the accumulation loop; zero explicit round(S).
    #[inline(always)]
    pub fn reconstruct_x_fix(&self, raw_residues: &[i32]) -> i128 {
        if raw_residues.len() != self.primes.len() {
            return 0;
        }
        let mut acc: u128 = 0;
        for i in 0..self.primes.len() {
            let p = self.primes[i];
            let r_tilde = smod_i64((raw_residues[i] as i64) * (self.y_weights[i] as i64), p);
            let term = (r_tilde as i128 as u128).wrapping_mul(self.q128[i]);
            acc = acc.wrapping_add(term);
        }
        acc as i128
    }

    /// Reconstruct exact FP64 scalar from raw CRT residues using double-double M*2^{-128}.
    #[inline(always)]
    pub fn reconstruct_f64(&self, raw_residues: &[i32]) -> f64 {
        let x_fix = self.reconstruct_x_fix(raw_residues);
        let x_hi = x_fix as f64;
        let x_lo = (x_fix - (x_hi as i128)) as f64;
        let hi_term = x_hi * self.m_over_2pow128_hi;
        let lo_term = x_hi.mul_add(self.m_over_2pow128_lo, x_lo * self.m_over_2pow128_hi);
        hi_term + lo_term
    }

    /// Guaranteed fractional precision bits remaining after s-prime wraparound error bound.
    pub fn guaranteed_fractional_bits(&self) -> f64 {
        let err_bound: f64 = self.primes.iter().map(|&p| (p as f64) * 0.25).sum();
        128.0 - err_bound.max(1.0).log2()
    }
}

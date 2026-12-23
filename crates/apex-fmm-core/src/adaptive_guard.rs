// SPDX-License-Identifier: MIT
//! Lightweight Iterative Precision Governance Guards: `HysteresisGate` & 36-byte `Ep3Guard`.

/// Dual-threshold hysteresis controller (`tau_exit = 0.7 * tau_enter`) with cooldown ticks.
#[derive(Debug, Clone, Copy)]
pub struct HysteresisGate {
    pub tau_enter: f64,
    pub tau_exit: f64,
    pub cooldown: u32,
    pub active: bool,
    wait: u32,
}

impl HysteresisGate {
    pub fn new(tau_enter: f64, cooldown: u32) -> Self {
        let te = tau_enter.max(0.0);
        Self { tau_enter: te, tau_exit: 0.7 * te, cooldown, active: false, wait: 0 }
    }

    /// Observe `metric` and return whether the elevated-precision regime is active.
    pub fn update(&mut self, metric: f64) -> bool {
        if !metric.is_finite() { return self.active; }
        if self.active {
            if metric <= self.tau_exit {
                self.active = false;
                self.wait = self.cooldown;
            }
        } else if self.wait > 0 {
            self.wait -= 1;
        } else if metric >= self.tau_enter {
            self.active = true;
        }
        self.active
    }
}

/// Exact 36-byte stack-allocated oscillation & stall bailout detector (`A-B-A-B` or flatline).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Ep3Guard {
    hist_bits: [[u32; 2]; 4],
    len: u8,
    head: u8,
    trips: u16,
}

const _: () = assert!(std::mem::size_of::<Ep3Guard>() == 36);

impl Ep3Guard {
    pub const fn new() -> Self {
        Self { hist_bits: [[0; 2]; 4], len: 0, head: 0, trips: 0 }
    }

    pub fn trips(&self) -> u16 { self.trips }

    #[inline]
    fn get_hist(&self, idx: usize) -> f64 {
        let [lo, hi] = self.hist_bits[idx];
        f64::from_bits((lo as u64) | ((hi as u64) << 32))
    }

    /// Record one metric sample; returns `true` iff 4-point oscillation or stall is detected.
    pub fn observe(&mut self, metric: f64) -> bool {
        if !metric.is_finite() {
            self.trips = self.trips.saturating_add(1);
            return true;
        }
        let bits = metric.to_bits();
        self.hist_bits[self.head as usize] = [bits as u32, (bits >> 32) as u32];
        self.head = (self.head + 1) & 3;
        if self.len < 4 {
            self.len += 1;
            return false;
        }
        let h = |off: usize| self.get_hist(((self.head as usize) + off) & 3);
        let (d0, d1, d2) = (h(1) - h(0), h(2) - h(1), h(3) - h(2));
        let oscillating = (d0 * d1 < 0.0) && (d1 * d2 < 0.0);
        let stalled = d0.abs() < 1e-12 && d1.abs() < 1e-12 && d2.abs() < 1e-12;
        if oscillating || stalled {
            self.trips = self.trips.saturating_add(1);
            true
        } else {
            false
        }
    }
}

impl Default for Ep3Guard {
    fn default() -> Self { Self::new() }
}

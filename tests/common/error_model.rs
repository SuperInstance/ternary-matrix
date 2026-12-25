//! A random error model for stored trits, and what it predicts for a
//! matrix-vector product. Shared by `tests/robustness.rs` and
//! `examples/robustness.rs`.
//!
//! This is a model of independent random errors. It is not a certification of
//! any hardware, and it says nothing about errors an adversary chooses or
//! errors that cluster in a row, column or bank.
//!
//! # Setup
//!
//! `A` has independent entries, uniform on {-1, 0, +1}. `x` is a fixed ternary
//! vector with `k` non-zeros and entry sum `s`. Each entry of `A` is damaged
//! independently with probability `p`, giving `A'`. Compare `y = Ax` with
//! `y' = A'x`. Each output of `y` has mean square `2k/3`.
//!
//! One output of the error `e = y' - y` is a sum of independent terms
//! `d_j x_j`, where `d_j` is the change in one entry, so
//! `E[e^2] = sum Var(d_j x_j) + (sum E[d_j x_j])^2`.
//!
//! | damage | change `d` | `E[d]` | `E[d^2]` | `E[e^2]` | `E[e^2] / E[y^2]` |
//! |---|---|---|---|---|---|
//! | flip `a -> -a` | `-2a` | 0 | `8p/3` | `8pk/3` | `4p` |
//! | zero `a -> 0` | `-a` | 0 | `2p/3` | `2pk/3` | `p` |
//! | stuck `a -> +1` | `1 - a` | `p` | `5p/3` | `(5p/3 - p^2)k + p^2 s^2` | about `5p/2` |
//!
//! The correlation between `y'` and `y`, over the draw of `A`, is `1 - 2p` for
//! flips, `sqrt(1 - p)` for zeroing, and for stuck-at-+1
//! `(1 - p) / sqrt(1 + p/2 - 3p^2/2 + 3 p^2 s^2 / (2k))`.
//!
//! Stuck-at-+1 also shifts every output by `p * s` on average. The errors of
//! different outputs then share a sign, so they do not average out.

use ternary_matrix::{BitPlanes, Trit};

#[derive(Clone, Copy, Debug)]
pub enum Damage {
    Flip,
    Zero,
    StuckPlus,
}

pub const ALL: [Damage; 3] = [Damage::Flip, Damage::Zero, Damage::StuckPlus];

/// Damage each entry with probability `p`. `uniform` returns values in [0, 1).
pub fn corrupt(
    a: &BitPlanes,
    damage: Damage,
    p: f64,
    mut uniform: impl FnMut() -> f64,
) -> BitPlanes {
    let mut out = a.clone();
    for r in 0..a.rows() {
        for c in 0..a.cols() {
            if uniform() < p {
                let new: Trit = match damage {
                    Damage::Flip => -a.get(r, c),
                    Damage::Zero => 0,
                    Damage::StuckPlus => 1,
                };
                out.set(r, c, new);
            }
        }
    }
    out
}

/// Predicted `(E[e^2] / E[y^2], correlation)` for the given `x`.
pub fn predict(damage: Damage, p: f64, x: &[Trit]) -> (f64, f64) {
    let k = x.iter().filter(|&&v| v != 0).count() as f64;
    let s: f64 = x.iter().map(|&v| f64::from(v)).sum();
    match damage {
        Damage::Flip => (4.0 * p, 1.0 - 2.0 * p),
        Damage::Zero => (p, (1.0 - p).sqrt()),
        Damage::StuckPlus => {
            let extra = p * p * (s * s / k - 1.0);
            let error = 2.5 * p + 1.5 * extra;
            let damaged = 1.0 + 0.5 * p + 1.5 * extra;
            (error, (1.0 - p) / damaged.sqrt())
        }
    }
}

/// Measured `(sum e^2 / sum y^2, correlation)`.
pub fn measure(y: &[i32], damaged: &[i32]) -> (f64, f64) {
    let (mut yy, mut dd, mut yd, mut ee) = (0.0, 0.0, 0.0, 0.0);
    for (&y, &d) in y.iter().zip(damaged) {
        let (y, d) = (f64::from(y), f64::from(d));
        yy += y * y;
        dd += d * d;
        yd += y * d;
        ee += (d - y) * (d - y);
    }
    (ee / yy, yd / (yy * dd).sqrt())
}

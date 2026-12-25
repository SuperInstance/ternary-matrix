//! Small seeded generator and reference code shared by the tests.
#![allow(dead_code)]

use ternary_matrix::{TernaryMatrix, Trit};

/// xorshift64*: deterministic, no dependency.
pub struct Rng(u64);

impl Rng {
    pub fn new(seed: u64) -> Self {
        Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1)
    }

    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 >> 12;
        self.0 ^= self.0 << 25;
        self.0 ^= self.0 >> 27;
        self.0.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    pub fn below(&mut self, n: u64) -> u64 {
        self.next_u64() % n
    }

    /// Uniform in [0, 1).
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }

    /// Uniform over {-1, 0, +1}.
    pub fn trit(&mut self) -> Trit {
        self.below(3) as Trit - 1
    }

    pub fn rows(&mut self, rows: usize, cols: usize) -> Vec<Vec<Trit>> {
        (0..rows)
            .map(|_| (0..cols).map(|_| self.trit()).collect())
            .collect()
    }
}

/// A matrix of the given shape. `from_slice` cannot express 0xN, so use `zeros` and `set`.
pub fn matrix(rows: usize, cols: usize, mut f: impl FnMut() -> Trit) -> TernaryMatrix {
    let mut m = TernaryMatrix::zeros(rows, cols);
    for r in 0..rows {
        for c in 0..cols {
            m.set(r, c, f());
        }
    }
    m
}

/// Plain i8 loops: the reference every kernel must match.
pub fn naive_multiply(a: &TernaryMatrix, b: &TernaryMatrix) -> Vec<i32> {
    let (av, bv) = (a.to_vec(), b.to_vec());
    let mut out = vec![0i32; a.rows() * b.cols()];
    for i in 0..a.rows() {
        for k in 0..a.cols() {
            for j in 0..b.cols() {
                out[i * b.cols() + j] += i32::from(av[i][k]) * i32::from(bv[k][j]);
            }
        }
    }
    out
}

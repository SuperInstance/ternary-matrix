#![deny(unsafe_code)]

//! Matrix operations optimized for ternary values ({-1, 0, +1}).
//!
//! Uses compact storage: 2 bits per trit. Supports matrix multiplication,
//! transpose, determinant, inverse over GF(3), trace, and eigenvalue estimation.
//! [`BitPlanes`] is a second layout, two bit planes, for fast products.

mod bitplanes;
#[allow(unsafe_code)]
mod simd;

pub use bitplanes::{BitPlanes, BitPlanesError};
pub use simd::Kernel;

/// A trit value.
pub type Trit = i8;

pub const NEG: Trit = -1;
pub const ZERO: Trit = 0;
pub const POS: Trit = 1;

/// Trit stored as 2 bits: -1 -> 0b00, 0 -> 0b01, +1 -> 0b10
fn trit_to_bits(t: Trit) -> u8 {
    match t {
        -1 => 0b00,
        0 => 0b01,
        1 => 0b10,
        _ => 0b01,
    }
}

#[inline]
fn bits_to_trit(b: u8) -> Trit {
    match b & 0b11 {
        0b00 => NEG,
        0b01 => ZERO,
        0b10 => POS,
        _ => ZERO,
    }
}

/// Compact ternary matrix: 2 bits per element, 4 elements per byte.
#[derive(Clone, Debug)]
pub struct TernaryMatrix {
    rows: usize,
    cols: usize,
    /// Packed storage: each byte holds 4 trits (2 bits each).
    /// Element (r, c) is at byte index (r*cols + c) / 4, bits ((r*cols + c) % 4) * 2.
    data: Vec<u8>,
}

impl TernaryMatrix {
    /// Create a zero matrix of given dimensions.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let total = rows * cols;
        let bytes = total.div_ceil(4);
        // Initialize with all zeros (trit 0 = bits 01)
        let mut data = vec![0u8; bytes];
        for i in 0..total {
            let byte_idx = i / 4;
            let bit_offset = (i % 4) * 2;
            data[byte_idx] |= trit_to_bits(ZERO) << bit_offset;
        }
        Self { rows, cols, data }
    }

    /// Create matrix from a 2D slice of trits.
    pub fn from_slice(data: &[Vec<Trit>]) -> Self {
        if data.is_empty() {
            return Self::zeros(0, 0);
        }
        let rows = data.len();
        let cols = data[0].len();
        let mut m = Self::zeros(rows, cols);
        for (r, row) in data.iter().enumerate() {
            for (c, &v) in row.iter().enumerate() {
                m.set(r, c, v);
            }
        }
        m
    }

    /// Create an identity matrix of size n.
    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, POS);
        }
        m
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Get element at (r, c).
    #[inline]
    pub fn get(&self, r: usize, c: usize) -> Trit {
        let idx = r * self.cols + c;
        let byte_idx = idx / 4;
        let bit_offset = (idx % 4) * 2;
        bits_to_trit((self.data[byte_idx] >> bit_offset) & 0b11)
    }

    /// Set element at (r, c).
    pub fn set(&mut self, r: usize, c: usize, value: Trit) {
        let idx = r * self.cols + c;
        let byte_idx = idx / 4;
        let bit_offset = (idx % 4) * 2;
        self.data[byte_idx] &= !(0b11 << bit_offset); // clear
        self.data[byte_idx] |= trit_to_bits(value) << bit_offset; // set
    }

    /// Convert to a 2D vector of trits.
    pub fn to_vec(&self) -> Vec<Vec<Trit>> {
        (0..self.rows)
            .map(|r| (0..self.cols).map(|c| self.get(r, c)).collect())
            .collect()
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> TernaryMatrix {
        let mut result = TernaryMatrix::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                result.set(c, r, self.get(r, c));
            }
        }
        result
    }

    /// Matrix multiplication, each entry clamped to `{-1, 0, +1}`.
    /// Returns None if dimensions don't match.
    pub fn multiply(&self, other: &TernaryMatrix) -> Option<TernaryMatrix> {
        let full = BitPlanes::from(self).multiply_full(&BitPlanes::from(other))?;
        let mut result = TernaryMatrix::zeros(self.rows, other.cols);
        for r in 0..self.rows {
            for c in 0..other.cols {
                result.set(r, c, full[r * other.cols + c].clamp(-1, 1) as Trit);
            }
        }
        Some(result)
    }

    /// Matrix multiplication returning full integer values (not clamped to ternary).
    pub fn multiply_full(&self, other: &TernaryMatrix) -> Option<Vec<Vec<i32>>> {
        let full = BitPlanes::from(self).multiply_full(&BitPlanes::from(other))?;
        let n = other.cols;
        Some(
            (0..self.rows)
                .map(|r| full[r * n..(r + 1) * n].to_vec())
                .collect(),
        )
    }

    /// Compute the trace (sum of diagonal).
    pub fn trace(&self) -> i32 {
        let n = self.rows.min(self.cols);
        (0..n).map(|i| self.get(i, i) as i32).sum()
    }

    /// Determinant. Returns 0 for a non-square matrix and 1 for a 0x0 one.
    ///
    /// Uses [`determinant_checked`](Self::determinant_checked), O(n^3).
    ///
    /// # Panics
    /// If the determinant does not fit in `i32`, or the elimination overflows
    /// `i128`. A wrong number is never returned. Versions up to 0.1.0 wrapped
    /// on overflow in release builds, but their O(n!) recursion could not
    /// finish on a matrix large enough for that. Call `determinant_checked` to
    /// avoid the panic.
    pub fn determinant(&self) -> i32 {
        if !self.is_square() {
            return 0;
        }
        self.determinant_checked()
            .and_then(|d| i32::try_from(d).ok())
            .expect("determinant does not fit in i32; use determinant_checked")
    }

    /// Exact determinant by fraction-free (Bareiss) elimination in `i128`.
    ///
    /// Returns `None` for a non-square matrix, or if an intermediate value
    /// overflows `i128`. Every intermediate value is a minor or a difference of
    /// products of two minors, so Hadamard's bound shows that sizes up to
    /// 27x27 always return `Some`. Larger ones often do when sparse. `None`
    /// does not prove that the determinant itself is too big.
    pub fn determinant_checked(&self) -> Option<i128> {
        if !self.is_square() {
            return None;
        }
        let n = self.rows;
        if n == 0 {
            return Some(1);
        }
        let mut a: Vec<Vec<i128>> = (0..n)
            .map(|r| (0..n).map(|c| i128::from(self.get(r, c))).collect())
            .collect();
        let mut sign = 1;
        let mut previous = 1;
        for k in 0..n - 1 {
            if a[k][k] == 0 {
                match (k + 1..n).find(|&r| a[r][k] != 0) {
                    Some(r) => a.swap(k, r),
                    None => return Some(0),
                }
                sign = -sign;
            }
            let (top, below) = a.split_at_mut(k + 1);
            let pivot_row = &top[k];
            let pivot = pivot_row[k];
            for row in below {
                let factor = row[k];
                for (cell, &p) in row[k + 1..].iter_mut().zip(&pivot_row[k + 1..]) {
                    let cross = cell
                        .checked_mul(pivot)?
                        .checked_sub(factor.checked_mul(p)?)?;
                    // Bareiss: this division is always exact.
                    *cell = cross / previous;
                }
            }
            previous = pivot;
        }
        a[n - 1][n - 1].checked_mul(sign)
    }

    /// Check if square.
    pub fn is_square(&self) -> bool {
        self.rows == self.cols
    }

    /// Count non-zero elements.
    pub fn count_nonzero(&self) -> usize {
        let mut count = 0;
        for r in 0..self.rows {
            for c in 0..self.cols {
                if self.get(r, c) != ZERO {
                    count += 1;
                }
            }
        }
        count
    }

    /// Frobenius inner product with another matrix.
    pub fn frobenius_inner(&self, other: &TernaryMatrix) -> i32 {
        if self.rows != other.rows || self.cols != other.cols {
            return 0;
        }
        let mut sum = 0i32;
        for r in 0..self.rows {
            for c in 0..self.cols {
                sum += self.get(r, c) as i32 * other.get(r, c) as i32;
            }
        }
        sum
    }

    /// Scale by a constant (clamped to ternary).
    pub fn scale(&self, factor: i32) -> TernaryMatrix {
        let mut result = TernaryMatrix::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = (self.get(r, c) as i32 * factor).clamp(-1, 1);
                result.set(r, c, v as Trit);
            }
        }
        result
    }

    /// Element-wise addition (clamped to ternary).
    pub fn add(&self, other: &TernaryMatrix) -> Option<TernaryMatrix> {
        if self.rows != other.rows || self.cols != other.cols {
            return None;
        }
        let mut result = TernaryMatrix::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = (self.get(r, c) as i32 + other.get(r, c) as i32).clamp(-1, 1);
                result.set(r, c, v as Trit);
            }
        }
        Some(result)
    }

    /// Element-wise subtraction (clamped to ternary).
    pub fn subtract(&self, other: &TernaryMatrix) -> Option<TernaryMatrix> {
        if self.rows != other.rows || self.cols != other.cols {
            return None;
        }
        let mut result = TernaryMatrix::zeros(self.rows, self.cols);
        for r in 0..self.rows {
            for c in 0..self.cols {
                let v = (self.get(r, c) as i32 - other.get(r, c) as i32).clamp(-1, 1);
                result.set(r, c, v as Trit);
            }
        }
        Some(result)
    }

    /// Compute inverse over GF(3) for square matrices.
    /// Returns None if the matrix is singular.
    /// In GF(3): values are {0, 1, 2} mapping to {-1→2, 0→0, 1→1}.
    pub fn inverse_gf3(&self) -> Option<TernaryMatrix> {
        if !self.is_square() || self.rows == 0 {
            return None;
        }
        let n = self.rows;
        // Augmented matrix [A | I]
        let mut aug = vec![vec![0i32; 2 * n]; n];
        for (r, row) in aug.iter_mut().enumerate() {
            for (c, cell) in row.iter_mut().take(n).enumerate() {
                *cell = trit_to_gf3(self.get(r, c));
            }
            row[r + n] = 1;
        }

        // Gauss-Jordan elimination over GF(3)
        for col in 0..n {
            // Find pivot
            let pivot_row = (col..n).find(|&r| aug[r][col] != 0)?;
            // Swap rows
            aug.swap(col, pivot_row);
            // Scale pivot row so pivot = 1
            let pivot_val = aug[col][col];
            let inv = gf3_inverse(pivot_val)?;
            for cell in &mut aug[col] {
                *cell = (*cell * inv) % 3;
            }
            let pivot = aug[col].clone();
            // Eliminate column
            for (r, row) in aug.iter_mut().enumerate() {
                if r != col && row[col] != 0 {
                    let factor = row[col];
                    for (cell, &p) in row.iter_mut().zip(&pivot) {
                        *cell = (*cell - factor * p + 9) % 3;
                    }
                }
            }
        }

        // Extract inverse
        let mut result = TernaryMatrix::zeros(n, n);
        for (r, row) in aug.iter().enumerate() {
            for (c, &v) in row[n..].iter().enumerate() {
                result.set(r, c, gf3_to_trit(v));
            }
        }
        Some(result)
    }

    /// Estimate the dominant eigenvalue by power iteration.
    /// Returns (eigenvalue, eigenvector) as f64 values.
    ///
    /// Uses the leading `min(rows, cols)` square block. Starts from the uniform
    /// vector, runs `iterations` steps, and returns the Rayleigh quotient of the
    /// final vector. It does not check convergence: the result is only an
    /// estimate, and `M v - lambda v` should be checked if it matters.
    ///
    /// It converges to the eigenvalue of largest absolute value, of either
    /// sign, when there is exactly one such value and the uniform vector has a
    /// component along its eigenvector. Otherwise:
    ///
    /// * **The start vector misses it.** `[[1,-1],[-1,1]]` has eigenvalues 2
    ///   and 0; the result is 0.
    /// * **Equal size, opposite sign.** `[[1,0],[0,-1]]` flips forever and
    ///   gives 0, which is not an eigenvalue. (`[[0,1],[1,0]]` gives 1 only
    ///   because the start vector is already an eigenvector.)
    /// * **Complex pair.** `[[0,-1],[1,0]]` rotates forever and gives 0.
    /// * **Nilpotent.** The vector becomes zero; the result is 0 with a zero
    ///   vector, which is not an eigenvector.
    /// * **Repeated value without enough eigenvectors.** `[[1,1],[0,1]]`
    ///   converges only as `1/iterations`.
    pub fn dominant_eigenvalue(&self, iterations: usize) -> (f64, Vec<f64>) {
        let n = self.rows.min(self.cols);
        if n == 0 {
            return (0.0, vec![]);
        }
        // Start with uniform vector
        let mut v = vec![1.0f64; n];
        let norm = (n as f64).sqrt();
        for x in &mut v {
            *x /= norm;
        }

        for _ in 0..iterations {
            let mut w = vec![0.0f64; n];
            for (i, wi) in w.iter_mut().enumerate() {
                for (j, &vj) in v.iter().enumerate() {
                    *wi += self.get(i, j) as f64 * vj;
                }
            }
            let norm_w: f64 = w.iter().map(|x| x * x).sum::<f64>().sqrt();
            if norm_w > 1e-12 {
                for x in &mut w {
                    *x /= norm_w;
                }
            }
            v = w;
        }
        // Rayleigh quotient
        let mut mv = vec![0.0f64; n];
        for (i, mi) in mv.iter_mut().enumerate() {
            for (j, &vj) in v.iter().enumerate() {
                *mi += self.get(i, j) as f64 * vj;
            }
        }
        let lambda: f64 = v.iter().zip(mv.iter()).map(|(a, b)| a * b).sum();
        (lambda, v)
    }
}

/// Convert trit to GF(3) element: -1 -> 2, 0 -> 0, +1 -> 1.
fn trit_to_gf3(t: Trit) -> i32 {
    match t {
        -1 => 2,
        0 => 0,
        1 => 1,
        _ => 0,
    }
}

/// Convert GF(3) element to trit: 0 -> 0, 1 -> +1, 2 -> -1.
fn gf3_to_trit(v: i32) -> Trit {
    match v % 3 {
        0 => ZERO,
        1 => POS,
        2 => NEG,
        _ => ZERO,
    }
}

/// Multiplicative inverse in GF(3): 1 -> 1, 2 -> 2, 0 -> None.
fn gf3_inverse(v: i32) -> Option<i32> {
    match v % 3 {
        1 => Some(1),
        2 => Some(2),
        _ => None,
    }
}

/// Compiles and runs the code in the README.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct ReadmeDoctests;

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_zeros_matrix() {
        let m = TernaryMatrix::zeros(3, 4);
        assert_eq!(m.rows(), 3);
        assert_eq!(m.cols(), 4);
        for r in 0..3 {
            for c in 0..4 {
                assert_eq!(m.get(r, c), ZERO);
            }
        }
    }

    #[test]
    fn test_identity() {
        let m = TernaryMatrix::identity(3);
        for r in 0..3 {
            for c in 0..3 {
                if r == c {
                    assert_eq!(m.get(r, c), POS);
                } else {
                    assert_eq!(m.get(r, c), ZERO);
                }
            }
        }
    }

    #[test]
    fn test_from_slice() {
        let data = vec![vec![1, 0, -1], vec![-1, 1, 0]];
        let m = TernaryMatrix::from_slice(&data);
        assert_eq!(m.get(0, 0), POS);
        assert_eq!(m.get(0, 1), ZERO);
        assert_eq!(m.get(0, 2), NEG);
        assert_eq!(m.get(1, 0), NEG);
        assert_eq!(m.get(1, 1), POS);
    }

    #[test]
    fn test_set_and_get() {
        let mut m = TernaryMatrix::zeros(2, 2);
        m.set(0, 0, POS);
        m.set(0, 1, NEG);
        m.set(1, 0, ZERO);
        m.set(1, 1, POS);
        assert_eq!(m.get(0, 0), POS);
        assert_eq!(m.get(0, 1), NEG);
        assert_eq!(m.get(1, 0), ZERO);
        assert_eq!(m.get(1, 1), POS);
    }

    #[test]
    fn test_transpose() {
        let data = vec![vec![1, 0], vec![-1, 1], vec![0, -1]];
        let m = TernaryMatrix::from_slice(&data);
        let t = m.transpose();
        assert_eq!(t.rows(), 2);
        assert_eq!(t.cols(), 3);
        assert_eq!(t.get(0, 0), POS);
        assert_eq!(t.get(1, 0), ZERO);
        assert_eq!(t.get(0, 1), NEG);
        assert_eq!(t.get(1, 1), POS);
    }

    #[test]
    fn test_multiply_identity() {
        let a = TernaryMatrix::from_slice(&[vec![1, -1], vec![0, 1]]);
        let i = TernaryMatrix::identity(2);
        let result = a.multiply(&i).unwrap();
        assert_eq!(result.get(0, 0), POS);
        assert_eq!(result.get(0, 1), NEG);
        assert_eq!(result.get(1, 0), ZERO);
        assert_eq!(result.get(1, 1), POS);
    }

    #[test]
    fn test_multiply_incompatible() {
        let a = TernaryMatrix::zeros(2, 3);
        let b = TernaryMatrix::zeros(2, 2);
        assert!(a.multiply(&b).is_none());
    }

    #[test]
    fn test_multiply_full() {
        let a = TernaryMatrix::from_slice(&[vec![1, 1], vec![1, 1]]);
        let b = TernaryMatrix::from_slice(&[vec![1, 0], vec![0, 1]]);
        let result = a.multiply_full(&b).unwrap();
        assert_eq!(result[0][0], 1);
        assert_eq!(result[0][1], 1);
    }

    #[test]
    fn test_trace() {
        let m = TernaryMatrix::from_slice(&[vec![1, 0, -1], vec![0, 1, 0], vec![-1, 0, 1]]);
        assert_eq!(m.trace(), 3);
    }

    #[test]
    fn test_determinant_2x2() {
        let m = TernaryMatrix::from_slice(&[vec![1, 0], vec![0, 1]]);
        assert_eq!(m.determinant(), 1);
    }

    #[test]
    fn test_determinant_3x3() {
        let m = TernaryMatrix::from_slice(&[vec![1, 0, 0], vec![0, 1, 0], vec![0, 0, 1]]);
        assert_eq!(m.determinant(), 1);
    }

    #[test]
    fn test_determinant_singular() {
        let m = TernaryMatrix::from_slice(&[vec![1, 1], vec![1, 1]]);
        assert_eq!(m.determinant(), 0);
    }

    #[test]
    fn test_count_nonzero() {
        let m = TernaryMatrix::from_slice(&[vec![1, 0, -1], vec![0, 0, 0]]);
        assert_eq!(m.count_nonzero(), 2);
    }

    #[test]
    fn test_frobenius_inner() {
        let a = TernaryMatrix::from_slice(&[vec![1, 0], vec![-1, 1]]);
        let b = TernaryMatrix::from_slice(&[vec![1, 0], vec![-1, 1]]);
        // 1*1 + 0*0 + (-1)*(-1) + 1*1 = 3
        assert_eq!(a.frobenius_inner(&b), 3);
    }

    #[test]
    fn test_add() {
        let a = TernaryMatrix::from_slice(&[vec![1, 0], vec![0, -1]]);
        let b = TernaryMatrix::from_slice(&[vec![0, 1], vec![1, 0]]);
        let c = a.add(&b).unwrap();
        assert_eq!(c.get(0, 0), POS); // 1+0 = 1
        assert_eq!(c.get(0, 1), POS); // 0+1 = 1
        assert_eq!(c.get(1, 0), POS); // 0+1 = 1
                                      // -1+0 = -1
        assert_eq!(c.get(1, 1), NEG);
    }

    #[test]
    fn test_subtract() {
        let a = TernaryMatrix::from_slice(&[vec![1, 0]]);
        let b = TernaryMatrix::from_slice(&[vec![0, 1]]);
        let c = a.subtract(&b).unwrap();
        assert_eq!(c.get(0, 0), POS); // 1-0 = 1
        assert_eq!(c.get(0, 1), NEG); // 0-1 = -1
    }

    #[test]
    fn test_scale() {
        let m = TernaryMatrix::from_slice(&[vec![1, 0, -1]]);
        let s = m.scale(-1);
        assert_eq!(s.get(0, 0), NEG);
        assert_eq!(s.get(0, 1), ZERO);
        assert_eq!(s.get(0, 2), POS);
    }

    #[test]
    fn test_inverse_gf3_identity() {
        let i = TernaryMatrix::identity(2);
        let inv = i.inverse_gf3().unwrap();
        // Inverse of identity is identity
        assert_eq!(inv.get(0, 0), POS);
        assert_eq!(inv.get(1, 1), POS);
        assert_eq!(inv.get(0, 1), ZERO);
    }

    #[test]
    fn test_inverse_gf3_singular() {
        let m = TernaryMatrix::from_slice(&[vec![1, 1], vec![1, 1]]);
        assert!(m.inverse_gf3().is_none());
    }

    #[test]
    fn test_inverse_gf3_roundtrip() {
        // A matrix invertible over GF(3)
        let m = TernaryMatrix::from_slice(&[vec![1, 0], vec![0, 1]]);
        let inv = m.inverse_gf3().unwrap();
        let product = m.multiply(&inv).unwrap();
        // Should be identity
        assert_eq!(product.get(0, 0), POS);
        assert_eq!(product.get(0, 1), ZERO);
        assert_eq!(product.get(1, 0), ZERO);
        assert_eq!(product.get(1, 1), POS);
    }

    #[test]
    fn test_dominant_eigenvalue() {
        let m = TernaryMatrix::identity(2);
        let (lambda, v) = m.dominant_eigenvalue(100);
        assert!(
            (lambda - 1.0).abs() < 0.1,
            "eigenvalue should be ~1.0, got {}",
            lambda
        );
        assert_eq!(v.len(), 2);
    }

    #[test]
    fn test_to_vec_roundtrip() {
        let data = vec![vec![1, 0, -1], vec![-1, 1, 0]];
        let m = TernaryMatrix::from_slice(&data);
        let out = m.to_vec();
        assert_eq!(out, data);
    }

    #[test]
    fn test_compact_storage_efficiency() {
        let m = TernaryMatrix::zeros(4, 4); // 16 elements = 4 bytes
        assert_eq!(m.data.len(), 4);
    }
}

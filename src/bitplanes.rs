//! Ternary matrices as two bit planes.

use crate::simd::{self, Kernel};
use crate::{TernaryMatrix, Trit, NEG, POS, ZERO};

/// A ternary matrix held as two bit planes: one marks the `+1` entries, one
/// the `-1` entries.
///
/// Each row is padded to whole 64-bit words; column `c` is bit `c % 64` of
/// word `c / 64`. Two invariants always hold: no bit is set in both planes,
/// and the padding bits past the last column are zero.
///
/// The dot product of two rows `(p, m)` and `(q, w)` is
/// `popcount((p & q) | (m & w)) - popcount((p & w) | (m & q))`, so 64
/// multiply-adds take a few word operations.
///
/// Integer results are `i32`, which is exact while the inner dimension is at
/// most `i32::MAX`.
///
/// ```
/// use ternary_matrix::{BitPlanes, TernaryMatrix};
///
/// let m = TernaryMatrix::from_slice(&[vec![1, 0, -1], vec![1, 1, 1]]);
/// let p = BitPlanes::from(&m);
/// assert_eq!(p.mul_vec(&[1, 1, -1]), Some(vec![2, 1]));
/// assert_eq!(p.multiply_full(&p.transpose()), Some(vec![2, 0, 0, 3]));
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BitPlanes {
    rows: usize,
    cols: usize,
    words: usize,
    plus: Vec<u64>,
    minus: Vec<u64>,
}

/// Why [`BitPlanes::from_words`] refused its input.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitPlanesError {
    /// A plane does not hold exactly `rows * cols.div_ceil(64)` words.
    Length,
    /// Some bit is set in both planes.
    Overlap,
    /// Some bit is set past the last column of a row.
    Padding,
}

impl std::fmt::Display for BitPlanesError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Length => "plane length does not match the dimensions",
            Self::Overlap => "a bit is set in both the plus and minus planes",
            Self::Padding => "a bit is set past the last column",
        })
    }
}

impl std::error::Error for BitPlanesError {}

impl BitPlanes {
    /// A zero matrix.
    ///
    /// # Panics
    /// If the number of words overflows `usize`.
    pub fn zeros(rows: usize, cols: usize) -> Self {
        let words = cols.div_ceil(64);
        let len = rows.checked_mul(words).expect("BitPlanes size overflow");
        Self {
            rows,
            cols,
            words,
            plus: vec![0; len],
            minus: vec![0; len],
        }
    }

    /// Build from row-major planes, checking the invariants.
    // `as_chunks` needs a constant size, and `words` is not one.
    #[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
    pub fn from_words(
        rows: usize,
        cols: usize,
        plus: Vec<u64>,
        minus: Vec<u64>,
    ) -> Result<Self, BitPlanesError> {
        let words = cols.div_ceil(64);
        let len = rows.checked_mul(words).ok_or(BitPlanesError::Length)?;
        if plus.len() != len || minus.len() != len {
            return Err(BitPlanesError::Length);
        }
        if plus.iter().zip(&minus).any(|(p, m)| p & m != 0) {
            return Err(BitPlanesError::Overlap);
        }
        let tail = cols % 64;
        if tail != 0 {
            let padding = !0u64 << tail;
            let last = |plane: &[u64]| {
                plane
                    .chunks_exact(words)
                    .any(|row| row[words - 1] & padding != 0)
            };
            if last(&plus) || last(&minus) {
                return Err(BitPlanesError::Padding);
            }
        }
        Ok(Self {
            rows,
            cols,
            words,
            plus,
            minus,
        })
    }

    /// Number of rows.
    pub fn rows(&self) -> usize {
        self.rows
    }

    /// Number of columns.
    pub fn cols(&self) -> usize {
        self.cols
    }

    /// Number of 64-bit words in each row of each plane.
    pub fn words_per_row(&self) -> usize {
        self.words
    }

    /// The `+1` plane of row `r`.
    pub fn plus_row(&self, r: usize) -> &[u64] {
        assert!(r < self.rows, "row {r} out of bounds");
        &self.plus[r * self.words..(r + 1) * self.words]
    }

    /// The `-1` plane of row `r`.
    pub fn minus_row(&self, r: usize) -> &[u64] {
        assert!(r < self.rows, "row {r} out of bounds");
        &self.minus[r * self.words..(r + 1) * self.words]
    }

    fn locate(&self, r: usize, c: usize) -> (usize, u64) {
        assert!(r < self.rows && c < self.cols, "({r}, {c}) out of bounds");
        (r * self.words + c / 64, 1u64 << (c % 64))
    }

    /// Element at `(r, c)`.
    ///
    /// # Panics
    /// If `r` or `c` is out of bounds.
    pub fn get(&self, r: usize, c: usize) -> Trit {
        let (i, bit) = self.locate(r, c);
        if self.plus[i] & bit != 0 {
            POS
        } else if self.minus[i] & bit != 0 {
            NEG
        } else {
            ZERO
        }
    }

    /// Set the element at `(r, c)`. Values other than `+1` and `-1` store zero.
    ///
    /// # Panics
    /// If `r` or `c` is out of bounds.
    pub fn set(&mut self, r: usize, c: usize, value: Trit) {
        let (i, bit) = self.locate(r, c);
        self.plus[i] &= !bit;
        self.minus[i] &= !bit;
        match value {
            POS => self.plus[i] |= bit,
            NEG => self.minus[i] |= bit,
            _ => {}
        }
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for (from, to) in [(&self.plus, &mut out.plus), (&self.minus, &mut out.minus)] {
            for (i, &word) in from.iter().enumerate() {
                let (r, base) = (i / self.words, (i % self.words) * 64);
                let mut left = word;
                while left != 0 {
                    let c = base + left.trailing_zeros() as usize;
                    to[c * out.words + r / 64] |= 1 << (r % 64);
                    left &= left - 1;
                }
            }
        }
        out
    }

    /// Full integer product, row-major, `self.rows() * other.cols()` long.
    /// `None` if `self.cols() != other.rows()`.
    pub fn multiply_full(&self, other: &Self) -> Option<Vec<i32>> {
        self.multiply_full_with(other, Kernel::detect())
    }

    /// [`multiply_full`](Self::multiply_full) on a chosen kernel. Also `None`
    /// if this machine cannot run it.
    pub fn multiply_full_with(&self, other: &Self, kernel: Kernel) -> Option<Vec<i32>> {
        if self.cols != other.rows || !kernel.is_available() {
            return None;
        }
        let columns = other.transpose();
        let len = self
            .rows
            .checked_mul(other.cols)
            .expect("product size overflow");
        let mut out = vec![0i32; len];
        simd::pairs(kernel, self.view(), columns.view(), &mut out);
        Some(out)
    }

    /// Matrix-vector product. `None` if `v.len() != self.cols()`.
    /// Entries of `v` other than `+1` and `-1` count as zero.
    pub fn mul_vec(&self, v: &[Trit]) -> Option<Vec<i32>> {
        self.mul_vec_with(v, Kernel::detect())
    }

    /// [`mul_vec`](Self::mul_vec) on a chosen kernel. Also `None` if this
    /// machine cannot run it.
    pub fn mul_vec_with(&self, v: &[Trit], kernel: Kernel) -> Option<Vec<i32>> {
        if v.len() != self.cols || !kernel.is_available() {
            return None;
        }
        let mut row = Self::zeros(1, v.len());
        for (c, &x) in v.iter().enumerate() {
            row.set(0, c, x);
        }
        let mut out = vec![0i32; self.rows];
        simd::pairs(kernel, self.view(), row.view(), &mut out);
        Some(out)
    }

    /// Number of non-zero entries.
    pub fn count_nonzero(&self) -> usize {
        self.count_nonzero_with(Kernel::detect())
    }

    /// [`count_nonzero`](Self::count_nonzero) on a chosen kernel.
    ///
    /// # Panics
    /// If this machine cannot run the kernel.
    pub fn count_nonzero_with(&self, kernel: Kernel) -> usize {
        // A matrix dotted with itself counts its non-zero entries.
        simd::dot(kernel, (&self.plus, &self.minus), (&self.plus, &self.minus)) as usize
    }

    /// Sum of the element-wise products. `None` if the shapes differ.
    pub fn frobenius_inner(&self, other: &Self) -> Option<i64> {
        self.frobenius_inner_with(other, Kernel::detect())
    }

    /// [`frobenius_inner`](Self::frobenius_inner) on a chosen kernel. Also
    /// `None` if this machine cannot run it.
    pub fn frobenius_inner_with(&self, other: &Self, kernel: Kernel) -> Option<i64> {
        if self.rows != other.rows || self.cols != other.cols || !kernel.is_available() {
            return None;
        }
        Some(simd::dot(
            kernel,
            (&self.plus, &self.minus),
            (&other.plus, &other.minus),
        ))
    }

    fn view(&self) -> simd::Rows<'_> {
        simd::Rows {
            count: self.rows,
            words: self.words,
            plus: &self.plus,
            minus: &self.minus,
        }
    }
}

impl From<&TernaryMatrix> for BitPlanes {
    fn from(m: &TernaryMatrix) -> Self {
        let mut out = Self::zeros(m.rows, m.cols);
        for r in 0..m.rows {
            for w in 0..out.words {
                let first = r * m.cols + w * 64;
                let n = (m.cols - w * 64).min(64);
                // Each trit is two bits: 00 is -1, 01 is 0, 10 is +1.
                let mut low = 0u64;
                let mut high = 0u64;
                for half in 0..n.div_ceil(32) {
                    let codes = load_bits(&m.data, 2 * (first + 32 * half));
                    low |= even_bits(codes) << (32 * half);
                    high |= even_bits(codes >> 1) << (32 * half);
                }
                let valid = !0u64 >> (64 - n);
                out.plus[r * out.words + w] = high & valid;
                out.minus[r * out.words + w] = !(low | high) & valid;
            }
        }
        out
    }
}

/// 64 bits of `data` starting at bit `at`, little-endian, zero past the end.
#[inline]
fn load_bits(data: &[u8], at: usize) -> u64 {
    let from = at / 8;
    let mut buf = [0u8; 16];
    match data.get(from..from + 16) {
        Some(chunk) => buf.copy_from_slice(chunk),
        None => buf[..data.len() - from].copy_from_slice(&data[from..]),
    }
    (u128::from_le_bytes(buf) >> (at % 8)) as u64
}

/// Gather bits 0, 2, 4, ... 62 of `x` into the low 32 bits.
#[inline]
fn even_bits(mut x: u64) -> u64 {
    x &= 0x5555_5555_5555_5555;
    x = (x | (x >> 1)) & 0x3333_3333_3333_3333;
    x = (x | (x >> 2)) & 0x0F0F_0F0F_0F0F_0F0F;
    x = (x | (x >> 4)) & 0x00FF_00FF_00FF_00FF;
    x = (x | (x >> 8)) & 0x0000_FFFF_0000_FFFF;
    (x | (x >> 16)) & 0x0000_0000_FFFF_FFFF
}

impl From<&BitPlanes> for TernaryMatrix {
    fn from(p: &BitPlanes) -> Self {
        let mut m = TernaryMatrix::zeros(p.rows, p.cols);
        for r in 0..p.rows {
            for c in 0..p.cols {
                m.set(r, c, p.get(r, c));
            }
        }
        m
    }
}

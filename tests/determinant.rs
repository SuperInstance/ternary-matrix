mod common;

use common::{matrix, Rng};
use ternary_matrix::TernaryMatrix;

/// The recursion that `determinant` used up to 0.1.0, on plain vectors.
fn cofactor(m: &[Vec<i32>]) -> i32 {
    match m.len() {
        0 => 1,
        1 => m[0][0],
        n => (0..n)
            .map(|j| {
                let sub: Vec<Vec<i32>> = m[1..]
                    .iter()
                    .map(|row| {
                        let mut row = row.clone();
                        row.remove(j);
                        row
                    })
                    .collect();
                let sign = if j % 2 == 0 { 1 } else { -1 };
                sign * m[0][j] * cofactor(&sub)
            })
            .sum(),
    }
}

fn assert_matches_cofactor(m: &TernaryMatrix) {
    let v: Vec<Vec<i32>> = m
        .to_vec()
        .iter()
        .map(|r| r.iter().map(|&x| i32::from(x)).collect())
        .collect();
    let want = cofactor(&v);
    assert_eq!(m.determinant(), want, "{v:?}");
    assert_eq!(m.determinant_checked(), Some(i128::from(want)), "{v:?}");
}

#[test]
fn all_3x3() {
    for code in 0..3u32.pow(9) {
        let mut c = code;
        let m = matrix(3, 3, || {
            let t = (c % 3) as i8 - 1;
            c /= 3;
            t
        });
        assert_matches_cofactor(&m);
    }
}

#[test]
fn random_up_to_8x8() {
    let mut rng = Rng::new(10);
    for n in 0..=8 {
        for _ in 0..60 {
            assert_matches_cofactor(&matrix(n, n, || rng.trit()));
        }
        // Sparse matrices force the zero-pivot and row-swap paths.
        for _ in 0..60 {
            assert_matches_cofactor(&matrix(n, n, || {
                if rng.below(3) == 0 {
                    rng.trit()
                } else {
                    0
                }
            }));
        }
    }
}

#[test]
fn large_matrices_finish() {
    assert_eq!(TernaryMatrix::identity(200).determinant(), 1);
    assert_eq!(
        TernaryMatrix::zeros(100, 100).determinant_checked(),
        Some(0)
    );
}

#[test]
fn non_square() {
    let m = TernaryMatrix::zeros(2, 3);
    assert_eq!(m.determinant(), 0);
    assert_eq!(m.determinant_checked(), None);
}

/// Sylvester-Hadamard matrix of order 2^k; |det| = n^(n/2), the largest possible.
fn hadamard(k: u32) -> TernaryMatrix {
    let n = 1usize << k;
    let mut i = 0;
    matrix(n, n, || {
        let (r, c) = (i / n, i % n);
        i += 1;
        if (r & c).count_ones() % 2 == 0 {
            1
        } else {
            -1
        }
    })
}

#[test]
fn past_i32_is_still_exact_in_i128() {
    let d = hadamard(4).determinant_checked().unwrap();
    assert_eq!(d.unsigned_abs(), 1u128 << 32);
}

#[test]
#[should_panic(expected = "does not fit in i32")]
fn determinant_panics_past_i32() {
    hadamard(4).determinant();
}

#[test]
fn checked_returns_none_past_i128() {
    // |det| = 64^32 = 2^192.
    assert_eq!(hadamard(6).determinant_checked(), None);
}

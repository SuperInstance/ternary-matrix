//! What `dominant_eigenvalue` does and does not do. These tests pin behaviour
//! that 0.1.0 already had; the limits are described in the method's docs.

mod common;

use ternary_matrix::TernaryMatrix;

fn run(rows: &[Vec<i8>], iterations: usize) -> (f64, Vec<f64>) {
    TernaryMatrix::from_slice(rows).dominant_eigenvalue(iterations)
}

fn residual(rows: &[Vec<i8>], lambda: f64, v: &[f64]) -> f64 {
    rows.iter()
        .zip(v)
        .map(|(row, &vi)| {
            let mv: f64 = row.iter().zip(v).map(|(&a, &x)| f64::from(a) * x).sum();
            (mv - lambda * vi).powi(2)
        })
        .sum::<f64>()
        .sqrt()
}

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() < 1e-9
}

#[test]
fn swap_matrix_start_vector_is_already_an_eigenvector() {
    // Eigenvalues +1 and -1 have equal size. The uniform start picks +1.
    for it in [0, 1, 100, 101] {
        let (l, v) = run(&[vec![0, 1], vec![1, 0]], it);
        assert!(close(l, 1.0) && close(v[0], v[1]), "{it}: {l} {v:?}");
    }
}

#[test]
fn negative_dominant_value() {
    let m = vec![vec![-1, -1], vec![-1, 0]];
    let (l, v) = run(&m, 100);
    assert!(close(l, -(1.0 + 5f64.sqrt()) / 2.0), "{l}");
    assert!(residual(&m, l, &v) < 1e-9);
}

#[test]
fn nilpotent_matrix_gives_zero_and_a_zero_vector() {
    let (l, v) = run(&[vec![0, 1], vec![0, 0]], 100);
    assert_eq!(l, 0.0);
    assert_eq!(v, vec![0.0, 0.0]); // not an eigenvector
}

#[test]
fn equal_and_opposite_values_oscillate() {
    // Eigenvalues +1 and -1. The vector flips forever; 0 is not an eigenvalue.
    let m = vec![vec![1, 0], vec![0, -1]];
    for it in [100, 101] {
        let (l, v) = run(&m, it);
        assert!(l.abs() < 1e-9, "{l}");
        assert!(residual(&m, l, &v) > 0.9);
    }
}

#[test]
fn complex_pair_does_not_converge() {
    // A quarter turn has eigenvalues +i and -i.
    let m = vec![vec![0, -1], vec![1, 0]];
    let (l, v) = run(&m, 100);
    assert!(l.abs() < 1e-9);
    assert!(residual(&m, l, &v) > 0.9);
}

#[test]
fn start_vector_can_miss_the_dominant_value() {
    // Eigenvalues 2 and 0, but the uniform start lies in the null space.
    let (l, _) = run(&[vec![1, -1], vec![-1, 1]], 100);
    assert_eq!(l, 0.0);
    // Eigenvalues 2, 2 and -1: the uniform start is the eigenvector for -1.
    let m = vec![vec![1, -1, -1], vec![-1, 1, -1], vec![-1, -1, 1]];
    let (l, v) = run(&m, 1);
    assert!(close(l, -1.0), "{l}");
    assert!(residual(&m, l, &v) < 1e-9);
}

#[test]
fn repeated_value_without_full_eigenvectors_is_slow() {
    // [[1,1],[0,1]] has eigenvalue 1 only; the error falls like 1/iterations.
    let m = vec![vec![1, 1], vec![0, 1]];
    let (l, _) = run(&m, 100);
    assert!((l - 1.0).abs() > 1e-3 && (l - 1.0).abs() < 2e-2, "{l}");
}

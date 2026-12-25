//! The random error model of `common/error_model.rs` against its own theory.

mod common;
#[path = "common/error_model.rs"]
mod error_model;

use common::{matrix, Rng};
use error_model::{corrupt, measure, predict, Damage, ALL};
use ternary_matrix::{BitPlanes, Trit};

fn setup(seed: u64, rows: usize, cols: usize) -> (Rng, BitPlanes, Vec<Trit>) {
    let mut rng = Rng::new(seed);
    let a = BitPlanes::from(&matrix(rows, cols, || rng.trit()));
    let x = (0..cols).map(|_| rng.trit()).collect();
    (rng, a, x)
}

#[test]
fn measured_error_matches_prediction() {
    let (mut rng, a, x) = setup(20, 4096, 512);
    let y = a.mul_vec(&x).unwrap();
    for damage in ALL {
        for p in [0.01, 0.05, 0.2, 0.5] {
            let bad = corrupt(&a, damage, p, || rng.unit());
            let (error, corr) = measure(&y, &bad.mul_vec(&x).unwrap());
            let (want_error, want_corr) = predict(damage, p, &x);
            assert!(
                (error / want_error - 1.0).abs() < 0.08,
                "{damage:?} p={p}: error {error:.4}, predicted {want_error:.4}"
            );
            assert!(
                (corr - want_corr).abs() < 0.03,
                "{damage:?} p={p}: corr {corr:.4}, predicted {want_corr:.4}"
            );
        }
    }
}

#[test]
fn extremes() {
    let (mut rng, a, x) = setup(21, 50, 130);
    let y = a.mul_vec(&x).unwrap();
    let s: i32 = x.iter().map(|&v| i32::from(v)).sum();
    let mut run = |damage, p| corrupt(&a, damage, p, || rng.unit()).mul_vec(&x).unwrap();
    for damage in ALL {
        assert_eq!(run(damage, 0.0), y);
    }
    assert_eq!(
        run(Damage::Flip, 1.0),
        y.iter().map(|v| -v).collect::<Vec<_>>()
    );
    assert_eq!(run(Damage::Zero, 1.0), vec![0; 50]);
    assert_eq!(run(Damage::StuckPlus, 1.0), vec![s; 50]);
}

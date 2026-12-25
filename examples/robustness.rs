//! `cargo run --release --example robustness`
//!
//! Damages a share `p` of the entries of a random ternary matrix and reports how
//! far a matrix-vector product moves. The model and its derivation are in
//! `tests/common/error_model.rs`. It is a random error model, not a
//! certification.

#[path = "../tests/common/mod.rs"]
mod common;
#[path = "../tests/common/error_model.rs"]
mod error_model;

use common::{matrix, Rng};
use error_model::{corrupt, measure, predict, ALL};
use ternary_matrix::{BitPlanes, Trit};

fn main() {
    let (rows, cols) = (4096, 1024);
    let mut rng = Rng::new(7);
    let a = BitPlanes::from(&matrix(rows, cols, || rng.trit()));
    let x: Vec<Trit> = (0..cols).map(|_| rng.trit()).collect();
    let y = a.mul_vec(&x).expect("shapes match");

    println!("A is {rows}x{cols}. Error is |y' - y| / |y| (root mean square).");
    println!("| damage | p | error | predicted | correlation | predicted |");
    println!("|---|---:|---:|---:|---:|---:|");
    for damage in ALL {
        for p in [0.001, 0.01, 0.05, 0.1, 0.25, 0.5] {
            let bad = corrupt(&a, damage, p, || rng.unit());
            let (error, corr) = measure(&y, &bad.mul_vec(&x).expect("shapes match"));
            let (want_error, want_corr) = predict(damage, p, &x);
            println!(
                "| {damage:?} | {p} | {:.3} | {:.3} | {corr:.3} | {want_corr:.3} |",
                error.sqrt(),
                want_error.sqrt()
            );
        }
    }
}

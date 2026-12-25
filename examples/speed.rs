//! `cargo run --release --example speed`
//!
//! Times a square `n x n` product, median of several runs.
//! - byte loop: what `multiply_full` did up to 0.1.0, one `get` per trit.
//! - i8 loops: plain loops over unpacked `Vec<i8>`, B already transposed.
//! - portable / avx2: pack both operands into `BitPlanes`, then multiply.

use std::hint::black_box;
use std::time::{Duration, Instant};
use ternary_matrix::{BitPlanes, Kernel, TernaryMatrix};

fn random(n: usize, state: &mut u64) -> TernaryMatrix {
    let mut m = TernaryMatrix::zeros(n, n);
    for r in 0..n {
        for c in 0..n {
            *state ^= *state << 13;
            *state ^= *state >> 7;
            *state ^= *state << 17;
            m.set(r, c, (*state % 3) as i8 - 1);
        }
    }
    m
}

fn byte_loop(a: &TernaryMatrix, b: &TernaryMatrix) -> Vec<Vec<i32>> {
    let mut result = vec![vec![0i32; b.cols()]; a.rows()];
    for (r, row) in result.iter_mut().enumerate() {
        for (c, out) in row.iter_mut().enumerate() {
            let mut sum = 0i32;
            for k in 0..a.cols() {
                sum += a.get(r, k) as i32 * b.get(k, c) as i32;
            }
            *out = sum;
        }
    }
    result
}

/// `bt` is B transposed, so every entry is one contiguous dot product.
fn i8_loops(a: &[i8], bt: &[i8], n: usize) -> Vec<i32> {
    let mut out = vec![0i32; n * n];
    for (a_row, out_row) in a.chunks_exact(n).zip(out.chunks_exact_mut(n)) {
        for (b_col, o) in bt.chunks_exact(n).zip(out_row) {
            *o = a_row
                .iter()
                .zip(b_col)
                .map(|(&x, &y)| i32::from(x * y))
                .sum();
        }
    }
    out
}

fn packed(a: &TernaryMatrix, b: &TernaryMatrix, kernel: Kernel) -> Vec<i32> {
    BitPlanes::from(a)
        .multiply_full_with(&BitPlanes::from(b), kernel)
        .expect("shapes match and the kernel is available")
}

/// Median seconds per call over up to 7 batches of at least 50 ms each.
/// A call slower than 2 s is timed once.
fn time<T>(mut f: impl FnMut() -> T) -> f64 {
    let mut batches = Vec::new();
    while batches.len() < 7 {
        let (start, mut calls) = (Instant::now(), 0u32);
        while calls == 0 || start.elapsed() < Duration::from_millis(50) {
            black_box(f());
            calls += 1;
        }
        let per_call = start.elapsed().as_secs_f64() / f64::from(calls);
        batches.push(per_call);
        if per_call > 2.0 {
            break;
        }
    }
    batches.sort_by(f64::total_cmp);
    batches[batches.len() / 2]
}

fn show(seconds: f64) -> String {
    if seconds >= 1.0 {
        format!("{seconds:.2} s")
    } else if seconds >= 1e-3 {
        format!("{:.2} ms", seconds * 1e3)
    } else {
        format!("{:.2} us", seconds * 1e6)
    }
}

fn main() {
    let wide: Vec<Kernel> = Kernel::available().into_iter().skip(1).collect();
    print!("| n | byte loop | i8 loops | portable |");
    for k in &wide {
        print!(" {k:?} | portable / {k:?} |");
    }
    println!();
    println!("|{}", "---:|".repeat(4 + 2 * wide.len()));

    let mut state = 0x2545_F491_4F6C_DD1D;
    for n in [4, 8, 16, 64, 512, 2048] {
        let (a, b) = (random(n, &mut state), random(n, &mut state));
        let (av, bv) = (a.to_vec().concat(), b.transpose().to_vec().concat());
        let want = i8_loops(&av, &bv, n);
        for k in Kernel::available() {
            assert_eq!(packed(&a, &b, k), want, "{k:?} disagrees at n = {n}");
        }
        let old = time(|| byte_loop(black_box(&a), black_box(&b)));
        let plain = time(|| i8_loops(black_box(&av), black_box(&bv), n));
        let portable = time(|| packed(black_box(&a), black_box(&b), Kernel::Portable));
        print!(
            "| {n} | {} | {} | {} |",
            show(old),
            show(plain),
            show(portable)
        );
        for &k in &wide {
            let t = time(|| packed(black_box(&a), black_box(&b), k));
            print!(" {} | {:.2}x |", show(t), portable / t);
        }
        println!();
    }
}

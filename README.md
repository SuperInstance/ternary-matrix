# ternary-matrix

Compact ternary matrix operations — 2-bit packed storage for `{-1, 0, +1}` values with multiplication, transpose, determinant, GF(3) inverse, and eigenvalue estimation.

## Install

```sh
cargo add ternary-matrix
```

or in Cargo.toml:

```toml
[dependencies]
ternary-matrix = "0.2.1"
```

Latest release: **0.2.1** — [docs.rs](https://docs.rs/ternary-matrix) · [source](https://github.com/SuperInstance/ternary-matrix) · [CHANGELOG](CHANGELOG.md)

## Version history

| Version | Released | What changed |
|---|---|---|
| 0.2.1 | 2026-12-25 | Released 2026-12-25. |
| 0.2.0 | 2026-12-25 | `BitPlanes`: two-bit-plane layout with `multiply_full`, `mul_vec`, `transpose`, `count_nonzero` and `frobenius_inner`. `Kernel`: portable, A |
| 0.1.0 | 2026-06-11 | First version. |


## Why This Exists

Ternary matrices arise in quantized neural networks, ternary logic circuits, coding theory, and combinatorics. A naive matrix storing each value as a byte wastes 75% of memory on a three-valued alphabet. This crate packs 4 trits per byte (2 bits each), cutting memory usage by 4× while providing a full suite of linear algebra operations including matrix arithmetic over GF(3).

## Core Concepts

- **2-bit Packing** — Each trit stored as 2 bits: `00` = −1, `01` = 0, `10` = +1
- **TernaryMatrix** — Row-major packed matrix with get/set, arithmetic, and linear algebra
- **Ternary Multiplication** — Products clamped to `{-1, 0, +1}` or returned as full integers
- **GF(3) Inverse** — Matrix inversion over the Galois field GF(3) via Gauss-Jordan elimination
- **Power Iteration** — Dominant eigenvalue and eigenvector estimation

## Quick Start

```toml
# Cargo.toml
[dependencies]
ternary-matrix = "0.2"
```

```rust
use ternary_matrix::*;

// Create from data
let m = TernaryMatrix::from_slice(&vec![
    vec![ 1,  0, -1],
    vec![-1,  1,  0],
    vec![ 0, -1,  1],
]);

// Dimensions and access
assert_eq!(m.rows(), 3);
assert_eq!(m.get(0, 0), POS);
assert_eq!(m.get(1, 2), ZERO);

// Transpose
let t = m.transpose();
assert_eq!(t.get(0, 1), NEG);

// Matrix multiplication (ternary-clamped)
let a = TernaryMatrix::from_slice(&vec![vec![1, -1], vec![0, 1]]);
let i = TernaryMatrix::identity(2);
let product = a.multiply(&i).unwrap();

// Full integer multiplication (unclamped)
let full = a.multiply_full(&i).unwrap();

// Trace and determinant
let det = m.determinant();
let trace = m.trace();
println!("det={}, trace={}", det, trace);

// Inverse over GF(3)
let inv = m.inverse_gf3();
if let Some(inv) = inv {
    let check = m.multiply(&inv).unwrap();
    println!("A × A⁻¹ = I: {}", check.get(0, 0) == POS);
}

// Dominant eigenvalue
let (lambda, eigvec) = m.dominant_eigenvalue(100);
println!("Dominant eigenvalue: {:.4}", lambda);

// Arithmetic
let sum = a.add(&i).unwrap();
let diff = a.subtract(&i).unwrap();
let scaled = a.scale(-1);
```

## Bit planes

`BitPlanes` stores a matrix as two bit sets, one for the `+1` entries and one for the `-1` entries. Rows are padded to 64-bit words. A dot product is then a few word operations per 64 entries:

```text
popcount((p & q) | (m & w)) - popcount((p & w) | (m & q))
```

`multiply` and `multiply_full` use it inside. You can also keep the planes and skip the packing step:

```rust
use ternary_matrix::*;

let m = TernaryMatrix::from_slice(&[vec![1, 0, -1], vec![1, 1, 1]]);
let p = BitPlanes::from(&m);
assert_eq!(p.mul_vec(&[1, 1, -1]), Some(vec![2, 1]));
assert_eq!(p.count_nonzero(), 5);
let gram: Vec<i32> = p.multiply_full(&p.transpose()).unwrap(); // row-major
assert_eq!(gram, vec![2, 0, 0, 3]);
```

The popcount runs on AVX2 when the CPU has it (checked at run time), on NEON on AArch64, and in plain Rust elsewhere. `Kernel::Portable` with the `*_with` methods forces the plain path.

## Speed

`cargo run --release --example speed`, square `n x n` product, one core of a shared 2.1 GHz Xeon VM, rustc 1.97, default x86-64 build. Portable and AVX2 include packing both operands.

Median of six runs. Other jobs were compiling on the same two cores, so treat single figures as rough.

| n | byte loop | i8 loops | portable | AVX2 | portable / AVX2, median (range) |
|---:|---:|---:|---:|---:|---:|
| 4 | 0.47 us | 0.17 us | 0.78 us | 0.77 us | 1.1x (0.8 to 1.4) |
| 8 | 2.30 us | 0.50 us | 1.73 us | 1.58 us | 1.2x (0.7 to 1.4) |
| 16 | 14.40 us | 2.02 us | 4.15 us | 3.57 us | 1.3x (0.9 to 1.6) |
| 64 | 830.50 us | 99.05 us | 51.45 us | 33.95 us | 1.4x (1.2 to 1.8) |
| 512 | 431.5 ms | 50.7 ms | 7.0 ms | 4.2 ms | 1.9x (1.1 to 2.2) |
| 2048 | 30.9 s | 2.6 s | 394.0 ms | 150.5 ms | 2.6x (2.3 to 3.3) |

- "byte loop" is how `multiply_full` worked up to 0.1.0.
- "i8 loops" is a plain loop over unpacked bytes, with no packing and 4x the memory of this crate.
- Small matrices lose. At 4x4 to 16x16 the plain i8 loops are faster than either bit-plane path, because packing and allocation cost more than the product. At 4x4 both bit-plane paths are also slower than the old byte loop (0.8 us against 0.5 us), so `multiply_full` got slower there.
- The aim of AVX2 being 2x faster than portable was met at 2048 only. At 512 the median is just under 2x and single runs went from 1.1x to 2.2x. At 64 and below it is well under.
- The portable build has no `popcnt` instruction. With `-C target-cpu=native` the portable path would be faster and the AVX2 gain smaller. That was not measured.
- NEON was not timed.

## Damaged trits

`cargo run --release --example robustness` damages each entry of a random ternary matrix with probability `p`, then compares `A'x` with `Ax`. For uniform random entries the root mean square error, relative to the true output, is:

| damage | predicted | at p = 0.01 | at p = 0.1 |
|---|---|---:|---:|
| flip the sign | `2 sqrt(p)` | 20% | 63% |
| set to zero | `sqrt(p)` | 10% | 32% |
| stuck at +1 | about `sqrt(5p/2)` | 16% | 50% |

The tests check the measured values against these. The derivation is in `tests/common/error_model.rs`. This is a model of independent random errors. It is not a certification of any hardware, and clustered or chosen errors can do worse.

## API Overview

| Method | Description |
|---|---|
| `zeros` / `identity` / `from_slice` | Constructors |
| `get` / `set` | Element access |
| `transpose` | Matrix transpose |
| `multiply` / `multiply_full` | Ternary-clamped / full-integer multiplication |
| `add` / `subtract` / `scale` | Element-wise arithmetic (clamped) |
| `trace` / `determinant` | Linear algebra fundamentals |
| `inverse_gf3` | Inversion over GF(3) |
| `dominant_eigenvalue` | Power iteration eigenvalue estimation |
| `determinant_checked` | Exact determinant as `Option<i128>` |
| `frobenius_inner` | Frobenius inner product |
| `BitPlanes` | Two-plane layout: fast product, matrix-vector, transpose, counts |
| `count_nonzero` | Sparsity metric |
| `to_vec` | Convert back to `Vec<Vec<i8>>` |

## How It Works

**Storage**: In `TernaryMatrix` each element occupies 2 bits within a byte. Element `(r, c)` is at byte index `(r × cols + c) / 4`, bit offset `((r × cols + c) % 4) × 2`. This gives 4× compression vs. byte-per-element storage.

**GF(3) Arithmetic**: Values are mapped to GF(3): −1 → 2, 0 → 0, +1 → 1. Inversion uses augmented matrix Gauss-Jordan elimination with modular arithmetic. Only invertible matrices (non-zero determinant mod 3) succeed.

**Eigenvalue Estimation**: Power iteration repeatedly multiplies the matrix by a vector and normalizes. The Rayleigh quotient gives the eigenvalue. It usually converges on the dominant one, but not always (see below).

**Determinant**: Fraction-free (Bareiss) elimination in `i128`. Exact, O(n³).

## Use Cases

1. **Ternary neural network layers** — Store and compute with quantized weight matrices efficiently
2. **Coding theory** — Work with ternary codes and their generator/parity-check matrices over GF(3)
3. **Game theory** — Represent and analyze payoff matrices with ternary outcomes
4. **Combinatorial optimization** — Compact storage for large-scale ternary constraint matrices

## Known Limitations

- **Determinant range**: `determinant()` returns `i32` and panics if the value does not fit. `determinant_checked()` returns `None` if the elimination overflows `i128`. That cannot happen up to 27×27, and can for larger dense matrices.

- **GF(3) inverse is not optimised**: `inverse_gf3()` uses augmented-matrix Gauss-Jordan elimination, O(n³), on unpacked `i32` values. It reduces mod 3 at every step, so it does not overflow.

- **Power iteration is only an estimate**: `dominant_eigenvalue()` aims at the eigenvalue of largest absolute value. It can return a smaller one (`[[1,-1],[-1,1]]` gives 0, not 2), or a number that is no eigenvalue at all when two values tie in size or form a complex pair. Nilpotent matrices give a zero vector. It does not report failure.

- **2-bit encoding wastes the `11` pattern**: The encoding maps −1→`00`, 0→`01`, +1→`10`, leaving `11` unused. Any corruption that produces `11` silently decodes to `Zero` via `bits_to_trit()`'s catch-all arm, masking data errors instead of detecting them.

- **`multiply()` clamps results without warning**: `multiply()` clamps each element to {-1, 0, +1} after computing the integer product, silently discarding magnitude information. Two very different matrices can produce the same ternary product. Use `multiply_full()` when you need actual integer results.

- **No sparse matrix support**: Cost does not drop much with sparsity. For large ternary matrices (which are often mostly zeros), this wastes computation. No CSR/CSC format is available.

## Ecosystem

Part of the **SuperInstance** ternary computing crate family:

- `ternary-compression-v2` — Multi-algorithm ternary compression
- `ternary-hash` — Hashing and fingerprinting for ternary data
- `ternary-pca` — Principal component analysis on ternary values
- `ternary-ga` — Genetic algorithms with ternary genomes
- `ternary-reservoir` — Echo state networks with ternary nodes
- `ternary-evolution-advanced` — Advanced evolutionary optimization
- `ternary-geometry` — Geometric algorithms in ternary space
- `ternary-causality` — Causal inference for ternary systems
- `ternary-consensus` — Distributed consensus for ternary agents

## License

MIT

## See Also
- **ternary-ring** — related
- **ternary-tensor** — related
- **ternary-tuple** — related
- **ternary-pca** — related
- **ternary-projection** — related
- **ternary-network** — related


# Changelog

## [0.2.1] - 2026-12-25

### Documentation

- README: install instructions, the latest version, and a version history.

## 0.2.0

### Added
- `BitPlanes`: two-bit-plane layout with `multiply_full`, `mul_vec`, `transpose`, `count_nonzero` and `frobenius_inner`.
- `Kernel`: portable, AVX2 (run-time detection) and NEON popcount paths.
- `TernaryMatrix::determinant_checked() -> Option<i128>`.
- Examples `speed` and `robustness`.

### Changed
- `multiply` and `multiply_full` use `BitPlanes`. Signatures and results are unchanged.
- `determinant` uses Bareiss elimination, O(n^3) instead of O(n!). It panics if the result does not fit in `i32`; before, release builds would have wrapped, on sizes too large to ever finish.
- The crate attribute is now `deny(unsafe_code)` instead of `forbid`. Unsafe code is confined to the SIMD module.

### Documented
- When `dominant_eigenvalue` does not converge. Its behaviour is unchanged.
- Removed a wrong claim that `inverse_gf3` overflows past about 50x50.

## 0.1.0

- First version.

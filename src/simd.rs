//! The dot-product kernels. All `unsafe` code in the crate is in this module.

/// Which code path computes the popcounts.
///
/// [`Kernel::detect`] picks the fastest one this machine can run. The
/// `*_with` methods on [`BitPlanes`](crate::BitPlanes) take one explicitly,
/// which is how tests and benchmarks force the portable path.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub enum Kernel {
    /// Plain Rust, `u64::count_ones`. Runs everywhere.
    Portable,
    /// x86-64 with AVX2 and POPCNT, detected at run time.
    Avx2,
    /// AArch64 with NEON.
    Neon,
}

impl Kernel {
    /// True if this machine can run the kernel.
    pub fn is_available(self) -> bool {
        match self {
            Kernel::Portable => true,
            #[cfg(target_arch = "x86_64")]
            Kernel::Avx2 => {
                std::arch::is_x86_feature_detected!("avx2")
                    && std::arch::is_x86_feature_detected!("popcnt")
            }
            #[cfg(target_arch = "aarch64")]
            Kernel::Neon => std::arch::is_aarch64_feature_detected!("neon"),
            _ => false,
        }
    }

    /// The fastest available kernel.
    pub fn detect() -> Self {
        [Kernel::Avx2, Kernel::Neon]
            .into_iter()
            .find(|k| k.is_available())
            .unwrap_or(Kernel::Portable)
    }

    /// Every kernel this machine can run, `Portable` first.
    pub fn available() -> Vec<Self> {
        [Kernel::Portable, Kernel::Avx2, Kernel::Neon]
            .into_iter()
            .filter(|k| k.is_available())
            .collect()
    }
}

/// Borrowed row-major planes: `count` rows of `words` words.
#[derive(Clone, Copy)]
pub(crate) struct Rows<'a> {
    pub count: usize,
    pub words: usize,
    pub plus: &'a [u64],
    pub minus: &'a [u64],
}

impl<'a> Rows<'a> {
    #[inline(always)]
    fn row(self, i: usize) -> Planes<'a> {
        let range = i * self.words..(i + 1) * self.words;
        (&self.plus[range.clone()], &self.minus[range])
    }
}

/// The plus and minus words of one vector.
pub(crate) type Planes<'a> = (&'a [u64], &'a [u64]);

/// `out[i * b.count + j]` = row `i` of `a` dotted with row `j` of `b`.
///
/// # Panics
/// If the kernel is unavailable or the shapes do not fit.
pub(crate) fn pairs(kernel: Kernel, a: Rows<'_>, b: Rows<'_>, out: &mut [i32]) {
    assert!(kernel.is_available(), "{kernel:?} is not available here");
    assert_eq!(a.words, b.words);
    assert_eq!(out.len(), a.count * b.count);
    match kernel {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `is_available` was asserted above, so AVX2 and POPCNT exist.
        Kernel::Avx2 => unsafe { pairs_avx2(a, b, out) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `is_available` was asserted above, so NEON exists.
        Kernel::Neon => unsafe { pairs_neon(a, b, out) },
        _ => pairs_with(a, b, out, dot_portable),
    }
}

/// Dot product of two vectors of equal length.
///
/// # Panics
/// If the kernel is unavailable or the lengths differ.
pub(crate) fn dot(kernel: Kernel, a: Planes<'_>, b: Planes<'_>) -> i64 {
    assert!(kernel.is_available(), "{kernel:?} is not available here");
    let n = a.0.len();
    assert!(a.1.len() == n && b.0.len() == n && b.1.len() == n);
    match kernel {
        #[cfg(target_arch = "x86_64")]
        // SAFETY: `is_available` was asserted above, so AVX2 and POPCNT exist.
        Kernel::Avx2 => unsafe { dot_avx2(a, b) },
        #[cfg(target_arch = "aarch64")]
        // SAFETY: `is_available` was asserted above, so NEON exists.
        Kernel::Neon => unsafe { dot_neon(a, b) },
        _ => dot_portable(a, b),
    }
}

#[inline(always)]
fn pairs_with(
    a: Rows<'_>,
    b: Rows<'_>,
    out: &mut [i32],
    dot: impl Fn(Planes<'_>, Planes<'_>) -> i64,
) {
    if b.count == 0 {
        return;
    }
    for (i, line) in out.chunks_exact_mut(b.count).enumerate() {
        let row = a.row(i);
        for (j, cell) in line.iter_mut().enumerate() {
            *cell = dot(row, b.row(j)) as i32;
        }
    }
}

/// +1 where the signs agree, -1 where they differ.
#[inline(always)]
fn dot_portable((ap, am): Planes<'_>, (bp, bm): Planes<'_>) -> i64 {
    let mut sum = 0i64;
    for (((&p, &m), &q), &w) in ap.iter().zip(am).zip(bp).zip(bm) {
        sum += i64::from(((p & q) | (m & w)).count_ones());
        sum -= i64::from(((p & w) | (m & q)).count_ones());
    }
    sum
}

/// # Safety
/// The CPU must support AVX2 and POPCNT.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn pairs_avx2(a: Rows<'_>, b: Rows<'_>, out: &mut [i32]) {
    // SAFETY: this function has the features `dot_avx2` needs.
    pairs_with(a, b, out, |x, y| unsafe { dot_avx2(x, y) });
}

/// Popcount by nibble lookup (W. Mula), four words at a time.
///
/// # Safety
/// The CPU must support AVX2 and POPCNT.
// `as_chunks` needs Rust 1.88; `chunks_exact` keeps older compilers working.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
#[cfg(target_arch = "x86_64")]
#[inline]
#[target_feature(enable = "avx2,popcnt")]
unsafe fn dot_avx2((ap, am): Planes<'_>, (bp, bm): Planes<'_>) -> i64 {
    use std::arch::x86_64::*;

    let table = _mm256_setr_epi8(
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4, //
        0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4,
    );
    let low = _mm256_set1_epi8(0x0f);
    let eight = _mm256_set1_epi8(8);
    let count_bytes = |v: __m256i| {
        let lo = _mm256_shuffle_epi8(table, _mm256_and_si256(v, low));
        let hi = _mm256_shuffle_epi8(table, _mm256_and_si256(_mm256_srli_epi16(v, 4), low));
        _mm256_add_epi8(lo, hi)
    };
    // SAFETY: `chunk` has exactly four u64, which is 32 readable bytes, and
    // `loadu` has no alignment requirement.
    let load = |chunk: &[u64]| unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };

    let mut total = _mm256_setzero_si256();
    let mut blocks = 0i64;
    for (((p, m), q), w) in ap
        .chunks_exact(4)
        .zip(am.chunks_exact(4))
        .zip(bp.chunks_exact(4))
        .zip(bm.chunks_exact(4))
    {
        let (p, m, q, w) = (load(p), load(m), load(q), load(w));
        let same = _mm256_or_si256(_mm256_and_si256(p, q), _mm256_and_si256(m, w));
        let differ = _mm256_or_si256(_mm256_and_si256(p, w), _mm256_and_si256(m, q));
        // Each byte is count(same) + 8 - count(differ), in 0..=16.
        let biased = _mm256_add_epi8(
            count_bytes(same),
            _mm256_sub_epi8(eight, count_bytes(differ)),
        );
        total = _mm256_add_epi64(total, _mm256_sad_epu8(biased, _mm256_setzero_si256()));
        blocks += 1;
    }
    let mut lanes = [0i64; 4];
    // SAFETY: `lanes` is 32 writable bytes and `storeu` needs no alignment.
    unsafe { _mm256_storeu_si256(lanes.as_mut_ptr().cast(), total) };
    // Remove the bias: 8 for each of the 32 bytes in every block.
    let wide = lanes.iter().sum::<i64>() - blocks * 8 * 32;

    let done = ap.len() / 4 * 4;
    wide + dot_portable((&ap[done..], &am[done..]), (&bp[done..], &bm[done..]))
}

/// # Safety
/// The CPU must support NEON.
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn pairs_neon(a: Rows<'_>, b: Rows<'_>, out: &mut [i32]) {
    // SAFETY: this function has the feature `dot_neon` needs.
    pairs_with(a, b, out, |x, y| unsafe { dot_neon(x, y) });
}

/// Popcount with `vcntq_u8`, two words at a time.
///
/// # Safety
/// The CPU must support NEON.
// `as_chunks` needs Rust 1.88; `chunks_exact` keeps older compilers working.
#[allow(unknown_lints, clippy::chunks_exact_to_as_chunks)]
#[cfg(target_arch = "aarch64")]
#[inline]
#[target_feature(enable = "neon")]
unsafe fn dot_neon((ap, am): Planes<'_>, (bp, bm): Planes<'_>) -> i64 {
    use std::arch::aarch64::*;

    // SAFETY: `chunk` has exactly two u64, which is what `vld1q_u64` reads.
    let load = |chunk: &[u64]| unsafe { vld1q_u64(chunk.as_ptr()) };

    let mut sum = 0i64;
    for (((p, m), q), w) in ap
        .chunks_exact(2)
        .zip(am.chunks_exact(2))
        .zip(bp.chunks_exact(2))
        .zip(bm.chunks_exact(2))
    {
        let (p, m, q, w) = (load(p), load(m), load(q), load(w));
        let same = vorrq_u64(vandq_u64(p, q), vandq_u64(m, w));
        let differ = vorrq_u64(vandq_u64(p, w), vandq_u64(m, q));
        sum += i64::from(vaddlvq_u8(vcntq_u8(vreinterpretq_u8_u64(same))));
        sum -= i64::from(vaddlvq_u8(vcntq_u8(vreinterpretq_u8_u64(differ))));
    }

    let done = ap.len() / 2 * 2;
    sum + dot_portable((&ap[done..], &am[done..]), (&bp[done..], &bm[done..]))
}

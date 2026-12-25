mod common;

use common::{matrix, naive_multiply, Rng};
use ternary_matrix::{BitPlanes, BitPlanesError, Kernel, TernaryMatrix, Trit};

/// Check every operation of every kernel on this machine against plain loops.
fn check(a: &TernaryMatrix, b: &TernaryMatrix, c: &TernaryMatrix, v: &[Trit]) {
    let (pa, pb, pc) = (BitPlanes::from(a), BitPlanes::from(b), BitPlanes::from(c));
    let shape = (a.rows(), a.cols(), b.cols());
    let want = naive_multiply(a, b);
    let want_v: Vec<i32> = a
        .to_vec()
        .iter()
        .map(|row| {
            row.iter()
                .zip(v)
                .map(|(&x, &y)| i32::from(x) * i32::from(y))
                .sum()
        })
        .collect();
    let cells: Vec<Vec<Trit>> = a.to_vec();
    let nonzero = cells.iter().flatten().filter(|&&x| x != 0).count();
    let inner: i64 = cells
        .iter()
        .flatten()
        .zip(c.to_vec().iter().flatten())
        .map(|(&x, &y)| i64::from(x) * i64::from(y))
        .sum();

    for k in Kernel::available() {
        assert_eq!(
            pa.multiply_full_with(&pb, k).unwrap(),
            want,
            "{k:?} {shape:?}"
        );
        assert_eq!(pa.mul_vec_with(v, k).unwrap(), want_v, "{k:?} {shape:?}");
        assert_eq!(pa.count_nonzero_with(k), nonzero, "{k:?} {shape:?}");
        assert_eq!(
            pa.frobenius_inner_with(&pc, k),
            Some(inner),
            "{k:?} {shape:?}"
        );
    }
    assert_eq!(pa.multiply_full(&pb).unwrap(), want);
    assert_eq!(pa.mul_vec(v).unwrap(), want_v);
    assert_eq!(pa.count_nonzero(), nonzero);
    assert_eq!(pa.frobenius_inner(&pc), Some(inner));
    assert_eq!(i64::from(a.frobenius_inner(c)), inner);

    // The TernaryMatrix front end gives the same answers.
    let full = a.multiply_full(b).unwrap();
    assert_eq!(full.len(), a.rows());
    assert!(full.iter().all(|row| row.len() == b.cols()));
    assert_eq!(full.concat(), want);
    let clamped = a.multiply(b).unwrap();
    assert_eq!((clamped.rows(), clamped.cols()), (a.rows(), b.cols()));
    let want_clamped: Vec<Trit> = want.iter().map(|&x| x.clamp(-1, 1) as Trit).collect();
    assert_eq!(clamped.to_vec().concat(), want_clamped);

    // Transpose and round trip.
    let t = pa.transpose();
    assert_eq!(TernaryMatrix::from(&t).to_vec(), a.transpose().to_vec());
    assert_eq!(t.transpose(), pa);
    assert_eq!(TernaryMatrix::from(&pa).to_vec(), a.to_vec());
}

fn check_random(rng: &mut Rng, m: usize, k: usize, n: usize) {
    let a = matrix(m, k, || rng.trit());
    let b = matrix(k, n, || rng.trit());
    let c = matrix(m, k, || rng.trit());
    let v: Vec<Trit> = (0..k).map(|_| rng.trit()).collect();
    check(&a, &b, &c, &v);
}

#[test]
fn random_sizes_up_to_200() {
    let mut rng = Rng::new(1);
    for _ in 0..60 {
        let (m, k, n) = (rng.below(201), rng.below(201), rng.below(201));
        check_random(&mut rng, m as usize, k as usize, n as usize);
    }
}

#[test]
fn word_and_register_boundaries() {
    let mut rng = Rng::new(2);
    for k in [
        0, 1, 63, 64, 65, 127, 128, 129, 191, 192, 193, 255, 256, 257, 320, 513,
    ] {
        check_random(&mut rng, 3, k, 5);
    }
}

#[test]
fn one_by_n_and_n_by_one() {
    let mut rng = Rng::new(3);
    for n in [0, 1, 2, 63, 64, 65, 199, 200] {
        check_random(&mut rng, 1, n, 1);
        check_random(&mut rng, n, 1, n);
        check_random(&mut rng, 1, 1, n);
        check_random(&mut rng, n, n, 1);
    }
}

#[test]
fn all_plus_all_minus_all_zero() {
    for (m, k, n) in [(1, 1, 1), (5, 64, 3), (4, 65, 70), (3, 200, 2)] {
        for x in [-1, 0, 1] {
            for y in [-1, 0, 1] {
                let a = matrix(m, k, || x);
                let b = matrix(k, n, || y);
                check(&a, &b, &a, &vec![y; k]);
            }
        }
    }
}

#[test]
fn portable_is_always_available_and_listed_first() {
    let all = Kernel::available();
    assert_eq!(all[0], Kernel::Portable);
    assert!(all.iter().all(|k| k.is_available()));
    assert!(all.contains(&Kernel::detect()));
    #[cfg(target_arch = "x86_64")]
    if std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("popcnt")
    {
        assert_eq!(Kernel::detect(), Kernel::Avx2);
    }
    #[cfg(target_arch = "aarch64")]
    assert_eq!(Kernel::detect(), Kernel::Neon);
}

#[test]
fn unavailable_kernel_is_refused() {
    let p = BitPlanes::zeros(2, 2);
    for k in [Kernel::Portable, Kernel::Avx2, Kernel::Neon] {
        assert_eq!(p.multiply_full_with(&p, k).is_some(), k.is_available());
    }
}

#[test]
fn mismatched_shapes() {
    let a = BitPlanes::zeros(2, 3);
    let b = BitPlanes::zeros(2, 2);
    assert_eq!(a.multiply_full(&b), None);
    assert_eq!(a.mul_vec(&[0, 0]), None);
    assert_eq!(a.frobenius_inner(&b), None);
}

#[test]
fn get_set_and_planes() {
    let mut p = BitPlanes::zeros(2, 70);
    assert_eq!(p.words_per_row(), 2);
    p.set(1, 69, 1);
    p.set(1, 0, -1);
    assert_eq!(p.plus_row(1), &[0, 1 << 5]);
    assert_eq!(p.minus_row(1), &[1, 0]);
    // Overwriting clears the other plane.
    p.set(1, 0, 1);
    assert_eq!((p.get(1, 0), p.minus_row(1)[0]), (1, 0));
    // Values outside {-1, 0, +1} are stored as zero, as TernaryMatrix::set does.
    p.set(1, 0, 7);
    assert_eq!(p.get(1, 0), 0);
}

#[test]
#[should_panic(expected = "out of bounds")]
fn get_past_the_last_column_panics() {
    BitPlanes::zeros(2, 3).get(0, 3);
}

#[test]
fn from_words_enforces_the_invariants() {
    let ok = BitPlanes::from_words(1, 3, vec![0b001], vec![0b100]).unwrap();
    assert_eq!(TernaryMatrix::from(&ok).to_vec(), vec![vec![1, 0, -1]]);
    assert_eq!(
        BitPlanes::from_words(1, 3, vec![0b011], vec![0b010]),
        Err(BitPlanesError::Overlap)
    );
    assert_eq!(
        BitPlanes::from_words(1, 3, vec![0b1000], vec![0]),
        Err(BitPlanesError::Padding)
    );
    assert_eq!(
        BitPlanes::from_words(1, 3, vec![0], vec![0b1000]),
        Err(BitPlanesError::Padding)
    );
    assert_eq!(
        BitPlanes::from_words(1, 65, vec![0], vec![0, 0]),
        Err(BitPlanesError::Length)
    );
    assert_eq!(
        BitPlanes::from_words(usize::MAX, 129, vec![], vec![]),
        Err(BitPlanesError::Length)
    );
}

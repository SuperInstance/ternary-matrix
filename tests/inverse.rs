mod common;

use common::{matrix, Rng};

/// The README used to say this overflows past about 50x50. It reduces mod 3
/// after every step, so it does not.
#[test]
fn inverse_gf3_of_a_200x200_matrix() {
    let n = 200;
    let mut rng = Rng::new(30);
    let mut i = 0;
    // Unit upper triangular: always invertible.
    let a = matrix(n, n, || {
        let (r, c) = (i / n, i % n);
        i += 1;
        match r.cmp(&c) {
            std::cmp::Ordering::Less => rng.trit(),
            std::cmp::Ordering::Equal => 1,
            std::cmp::Ordering::Greater => 0,
        }
    });
    let inverse = a.inverse_gf3().unwrap();
    for (r, row) in a.multiply_full(&inverse).unwrap().iter().enumerate() {
        for (c, &v) in row.iter().enumerate() {
            assert_eq!(v.rem_euclid(3), i32::from(r == c), "({r}, {c})");
        }
    }
}

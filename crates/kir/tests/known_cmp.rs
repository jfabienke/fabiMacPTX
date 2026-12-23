use kir::ir::Cmp;

// Observation controls from AGX launch facts and CDNA general lowering.
fn launch(kind: Cmp, signed: bool, a: u64, b: u64) -> Option<bool> {
    let order = if signed {
        (a as i32).cmp(&(b as i32))
    } else {
        a.cmp(&b)
    };
    Some(match kind {
        Cmp::Eq => order.is_eq(),
        Cmp::Ne => order.is_ne(),
        Cmp::Lt => order.is_lt(),
        Cmp::Ge => order.is_ge(),
        Cmp::Gt => order.is_gt(),
        Cmp::Le => order.is_le(),
        _ => return None,
    })
}
fn general(kind: Cmp, signed: bool, a: u64, b: u64) -> Option<bool> {
    let key = |v: u64| (v as u32) ^ if signed { 1 << 31 } else { 0 };
    let (a, b) = (key(a), key(b));
    let value = match kind {
        Cmp::Eq => a == b,
        Cmp::Ne => a != b,
        Cmp::Lt => a < b,
        Cmp::Le => a <= b,
        Cmp::Ge => a >= b,
        Cmp::Gt => a > b,
        _ => return None,
    };

    Some(value)
}

#[test]
fn known_i32_matches_both_backends() {
    let boundaries = [
        0,
        1,
        2,
        0x7fff_fffe,
        0x7fff_ffff,
        0x8000_0000,
        0x8000_0001,
        u32::MAX - 1,
        u32::MAX,
    ];
    let mut state = 0x7abc_7821u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state
    };
    let pairs = boundaries
        .into_iter()
        .flat_map(|x| boundaries.map(|y| (x, y)))
        .chain((0..4096).map(|_| (next(), next())));
    for (a, b) in pairs {
        for signed in [true, false] {
            for op in [
                Cmp::Eq,
                Cmp::Ne,
                Cmp::Lt,
                Cmp::Le,
                Cmp::Gt,
                Cmp::Ge,
                Cmp::Equ,
                Cmp::Neu,
                Cmp::Ltu,
                Cmp::Leu,
                Cmp::Gtu,
                Cmp::Geu,
                Cmp::Num,
                Cmp::Nan,
            ] {
                let fact = op.eval_i32(signed, a, b);
                assert_eq!(fact, launch(op, signed, a.into(), b.into()));
                assert_eq!(fact, general(op, signed, a.into(), b.into()));
            }
        }
    }
}

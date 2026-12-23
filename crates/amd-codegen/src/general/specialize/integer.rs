// SPDX-License-Identifier: MIT OR Apache-2.0
//! Multiword integer operations over pairs of 32-bit VGPRs.
use super::{Alu, Cell, Cmp, Data, Kind, Reg, Result, State};

impl State<'_> {
    pub(super) fn pair_words(&mut self, lanes: &[usize], input: &[Cell]) -> Result<[Reg; 2]> {
        Ok([
            self.word(lanes, input, false)?,
            self.word(lanes, input, true)?,
        ])
    }
    pub(super) fn pair_cmp(
        &mut self,
        kind: Cmp,
        signed: bool,
        [x, xh]: [Reg; 2],
        [y, yh]: [Reg; 2],
    ) -> Result<Reg> {
        let eq = self.cmp(Cmp::Eq, xh, yh);
        let low = self.cmp(kind, x, y);
        Ok(match kind {
            Cmp::Eq => self.alu(Alu::And, eq, low),
            Cmp::Ne => {
                let hi = self.cmp(Cmp::Ne, xh, yh);
                self.alu(Alu::Or, hi, low)
            }
            Cmp::Lt | Cmp::Gt | Cmp::Le | Cmp::Ge => {
                let hi = self.b.push(Kind::Compare(kind, signed), &[xh, yh]);
                self.select(eq, low, hi)
            }
            _ => return Err("unsupported integer comparison".into()),
        })
    }

    // Parallel bit counts. For leading zero count, fill all bits below
    // the most significant set bit and count the complement.
    pub(super) fn bit_count(&mut self, op: Alu, mut x: Reg, signed: bool) -> Reg {
        let zero = self.imm(0);
        let ones = self.imm(u32::MAX);
        if signed && matches!(op, Alu::Bfind | Alu::BfindShift) {
            let negative = self.b.push(Kind::Compare(Cmp::Lt, true), &[x, zero]);
            let mask = self.alu(Alu::Sub, zero, negative);
            x = self.alu(Alu::Xor, x, mask);
        }
        let original = x;
        if op != Alu::Popc {
            for n in [1, 2, 4, 8, 16] {
                let shift = self.imm(n);
                let high = self.alu(Alu::Shr, x, shift);
                x = self.alu(Alu::Or, x, high);
            }
            x = self.alu(Alu::Xor, x, ones);
        }
        for (n, m) in [
            (1, 0x55555555),
            (2, 0x33333333),
            (4, 0x0f0f0f0f),
            (8, 0x00ff00ff),
            (16, 0xffff),
        ] {
            let shift = self.imm(n);
            let mask = self.imm(m);
            let high = self.alu(Alu::Shr, x, shift);
            let high = self.alu(Alu::And, high, mask);
            let low = self.alu(Alu::And, x, mask);
            x = self.alu(Alu::Add, low, high);
        }
        match op {
            Alu::Bfind => {
                let last = self.imm(31);
                self.alu(Alu::Sub, last, x)
            }
            Alu::BfindShift => {
                let empty = self.cmp(Cmp::Eq, original, zero);
                self.select(empty, ones, x)
            }
            _ => x,
        }
    }

    pub(super) fn shift_word(
        &mut self,
        op: Alu,
        x: Reg,
        count: Reg,
        signed: bool,
        bits: u32,
    ) -> Reg {
        let arithmetic = op == Alu::Shr && signed;
        let x = if bits == 32 {
            x
        } else {
            self.extend(x, bits, arithmetic)
        };
        // Hardware shifts use the low five bits. KIR saturates the count.
        let limit = self.imm(bits);
        let valid = self.cmp(Cmp::Lt, count, limit);
        let zero = self.imm(0);
        let (shifted, fill) = if arithmetic {
            let sign = self.imm(0x80000000);
            let bias = self.alu(Alu::Xor, x, sign);
            let value = self.alu(Alu::Shr, bias, count);
            let delta = self.alu(Alu::Shr, sign, count);
            let neg = self.b.push(Kind::Compare(Cmp::Lt, true), &[x, zero]);
            let ones = self.imm(u32::MAX);
            (
                self.alu(Alu::Sub, value, delta),
                self.select(neg, ones, zero),
            )
        } else {
            (self.alu(op, x, count), zero)
        };
        let r = self.select(valid, shifted, fill);
        if bits == 32 {
            r
        } else {
            self.extend(r, bits, false)
        }
    }

    pub(super) fn shift_pair(&mut self, op: Alu, [lo, hi]: [Reg; 2], n: u64, signed: bool) -> Cell {
        let zero = self.imm(0);
        if n == 0 {
            return Data(lo, Some(hi));
        }
        let arithmetic = signed && op == Alu::Shr;
        let fill = if arithmetic {
            let neg = self.b.push(Kind::Compare(Cmp::Lt, true), &[hi, zero]);
            let ones = self.imm(u32::MAX);
            self.select(neg, ones, zero)
        } else {
            zero
        };
        if n >= 64 {
            return Data(fill, Some(fill));
        }
        let short = self.imm((n % 32) as u32);
        if n >= 32 {
            return if op == Alu::Shl {
                Data(zero, Some(self.alu(op, lo, short)))
            } else {
                Data(self.shift_word(op, hi, short, arithmetic, 32), Some(fill))
            };
        }
        let other = self.imm(32 - n as u32);
        let mut a = self.alu(op, lo, short);
        let mut b = if arithmetic {
            self.shift_word(op, hi, short, true, 32)
        } else {
            self.alu(op, hi, short)
        };
        if op == Alu::Shl {
            let carry = self.alu(Alu::Shr, lo, other);
            b = self.alu(Alu::Or, b, carry);
        } else {
            let carry = self.alu(Alu::Shl, hi, other);
            a = self.alu(Alu::Or, a, carry);
        }
        Data(a, Some(b))
    }
    pub(super) fn reverse(&mut self, mut x: Reg) -> Reg {
        for (n, mask) in [
            (1, 0x55555555),
            (2, 0x33333333),
            (4, 0x0f0f0f0f),
            (8, 0x00ff00ff),
            (16, 0xffff),
        ] {
            let m = self.imm(mask);
            let bits = self.imm(n);
            let a = self.alu(Alu::And, x, m);
            let a = self.alu(Alu::Shl, a, bits);
            let b = self.alu(Alu::Shr, x, bits);
            let b = self.alu(Alu::And, b, m);
            x = self.alu(Alu::Or, a, b);
        }
        x
    }
    pub(super) fn insert_field(
        &mut self,
        lanes: &[usize],
        args: &[Vec<Cell>],
        wide: bool,
    ) -> Result<Cell> {
        let constant = |col: &[Cell]| -> Result<u32> {
            if col.iter().any(|&v| v != col[0]) {
                return Err("requires uniform bitfield controls".into());
            }
            Ok(col[0].number()? as u32 & 255)
        };
        let start = constant(&args[2])?;
        let n = constant(&args[3])?.min(64);
        let mask = (u64::MAX.checked_shr(64 - n).unwrap_or(0))
            .checked_shl(start)
            .unwrap_or(0);
        let mut shifted = [0; 2];
        if wide {
            let pair = self.pair_words(lanes, &args[0])?;
            let Data(lo, Some(hi)) = self.shift_pair(Alu::Shl, pair, start.into(), false) else {
                return Err("invalid shift".into());
            };
            shifted = [lo, hi];
        } else {
            let x = self.word(lanes, &args[0], false)?;
            let shift = self.imm(start.min(31));
            shifted[0] = self.alu(Alu::Shl, x, shift);
        }
        for (j, reg) in shifted
            .iter_mut()
            .enumerate()
            .take(if wide { 2 } else { 1 })
        {
            let base = self.word(lanes, &args[1], j == 1)?;
            let field = (mask >> (j * 32)) as u32;
            let m = self.imm(field);
            let complement = self.imm(!field);
            let inserted = self.alu(Alu::And, *reg, m);
            let kept = self.alu(Alu::And, base, complement);
            *reg = self.alu(Alu::Or, inserted, kept);
        }
        Ok(Data(shifted[0], wide.then_some(shifted[1])))
    }
}

impl State<'_> {
    // Restoring division without an extra carry word. Compare the shifted
    // remainder so a large divisor cannot wrap and spuriously match.
    pub(super) fn div_rem(&mut self, op: Alu, x: Reg, y: Reg, signed: bool) -> Reg {
        let zero = self.imm(0);
        let ones = self.imm(u32::MAX);
        let mut magnitude = |x: Reg| {
            if !signed {
                return (x, zero);
            }
            let neg = self.b.push(Kind::Compare(Cmp::Lt, true), &[x, zero]);
            let abs = self.alu(Alu::Sub, zero, x);
            (self.select(neg, abs, x), neg)
        };
        let (mut rem, neg_x) = magnitude(x);
        let (divisor, neg_y) = magnitude(y);
        let mut quotient = zero;
        for i in (0..32).rev() {
            let shift = self.imm(i);
            let r = self.alu(Alu::Shr, rem, shift);
            let take = self.cmp(Cmp::Ge, r, divisor);
            let scaled = self.alu(Alu::Shl, divisor, shift);
            let diff = self.alu(Alu::Sub, rem, scaled);
            rem = self.select(take, diff, rem);
            if op == Alu::Div {
                let bit = self.alu(Alu::Shl, take, shift);
                quotient = self.alu(Alu::Or, quotient, bit);
            }
        }
        let mut result = if op == Alu::Div { quotient } else { rem };
        if signed {
            let negative = if op == Alu::Div {
                self.alu(Alu::Xor, neg_x, neg_y)
            } else {
                neg_x
            };
            let neg = self.alu(Alu::Sub, zero, result);
            result = self.select(negative, neg, result);
        }
        let by_zero = self.cmp(Cmp::Eq, divisor, zero);
        self.select(by_zero, ones, result)
    }
}

impl State<'_> {
    // Split each input at bit 16. Add each cross product to at most
    // one halfword of carry, so no intermediate loses an overflow bit.
    pub(super) fn mul_high(&mut self, x: Reg, y: Reg, signed: bool) -> Reg {
        let mask = self.imm(65535);
        let half = self.imm(16);
        let a = self.alu(Alu::And, x, mask);
        let b = self.alu(Alu::Shr, x, half);
        let c = self.alu(Alu::And, y, mask);
        let d = self.alu(Alu::Shr, y, half);
        let ac = self.alu(Alu::Mul, a, c);
        let carry = self.alu(Alu::Shr, ac, half);
        let bc = self.alu(Alu::Mul, b, c);
        let t = self.alu(Alu::Add, bc, carry);
        let low = self.alu(Alu::And, t, mask);
        let high = self.alu(Alu::Shr, t, half);
        let ad = self.alu(Alu::Mul, a, d);
        let cross = self.alu(Alu::Add, ad, low);
        let carry = self.alu(Alu::Shr, cross, half);
        let bd = self.alu(Alu::Mul, b, d);
        let sum = self.alu(Alu::Add, bd, high);
        let mut r = self.alu(Alu::Add, sum, carry);
        if signed {
            let zero = self.imm(0);
            for (p, q) in [(x, y), (y, x)] {
                let neg = self.b.push(Kind::Compare(Cmp::Lt, true), &[p, zero]);
                let delta = self.select(neg, q, zero);
                r = self.alu(Alu::Sub, r, delta);
            }
        }
        r
    }
}

impl State<'_> {
    // Compare the divisor with a shifted remainder first. This handles
    // shifted divisors that exceed 64 bits without losing their carry.
    pub(super) fn div_rem_pair(&mut self, op: Alu, mut r: [Reg; 2], d: [Reg; 2]) -> Result<Cell> {
        let zero = self.imm(0);
        let mut q = [zero; 2];
        for i in (0..64).rev() {
            let Data(lo, Some(hi)) = self.shift_pair(Alu::Shr, r, i, false) else {
                return Err("invalid quotient pair".into());
            };
            let take = self.pair_cmp(Cmp::Ge, false, [lo, hi], d)?;
            let Data(dl, Some(dh)) = self.shift_pair(Alu::Shl, d, i, false) else {
                return Err("invalid divisor pair".into());
            };
            let borrow = self.cmp(Cmp::Lt, r[0], dl);
            let l = self.alu(Alu::Sub, r[0], dl);
            let h = self.alu(Alu::Sub, r[1], dh);
            let h = self.alu(Alu::Sub, h, borrow);
            r = [self.select(take, l, r[0]), self.select(take, h, r[1])];
            if op == Alu::Div {
                let j = i as usize / 32;
                let shift = self.imm((i % 32) as u32);
                let bit = self.alu(Alu::Shl, take, shift);
                q[j] = self.alu(Alu::Or, q[j], bit);
            }
        }
        if op == Alu::Rem {
            let by_zero = self.pair_cmp(Cmp::Eq, false, d, [zero; 2])?;
            let all = self.imm(u32::MAX);
            q = [
                self.select(by_zero, all, r[0]),
                self.select(by_zero, all, r[1]),
            ];
        }
        Ok(Data(q[0], Some(q[1])))
    }
}

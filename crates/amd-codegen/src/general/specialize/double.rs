// SPDX-License-Identifier: MIT OR Apache-2.0
//! Exact binary64 square root and division for the straight-line compiler. Two-word
//! integer operations preserve gradual underflow and round only once.
use super::{Alu, Cell, Cmp, Data, Kind, Reg, Result, State};
type Pair = [Reg; 2];

impl State<'_> {
    fn choose_pair(&mut self, flag: Reg, a: Pair, b: Pair) -> Pair {
        [self.select(flag, a[0], b[0]), self.select(flag, a[1], b[1])]
    }
    fn shift_magnitude(&mut self, op: Alu, x: Pair, n: u64) -> Result<Pair> {
        match self.shift_pair(op, x, n, false) {
            Data(lo, Some(hi)) => Ok([lo, hi]),
            _ => Err("invalid binary64 shift".into()),
        }
    }

    // Normalize finite nonzero magnitudes to a 53-bit integer and a
    // biased signed exponent. Zero and non-finite results are fixed up later.
    fn normalize_double(&mut self, [lo, hi]: Pair) -> Result<(Pair, Reg)> {
        let zero = self.imm(0);
        let one = self.imm(1);
        let shift = self.imm(20);
        let exp = self.alu(Alu::Shr, hi, shift);
        let normal = self.cmp(Cmp::Ne, exp, zero);
        let mut exponent = self.select(normal, exp, one);
        let mask = self.imm(0xfffff);
        let frac = self.alu(Alu::And, hi, mask);
        let leading = self.alu(Alu::Shl, normal, shift);
        let mut value = [lo, self.alu(Alu::Or, frac, leading)];
        for n in [32, 16, 8, 4, 2, 1] {
            let threshold = 1u64 << (53 - n);
            let low = self.imm(threshold as u32);
            let high = self.imm((threshold >> 32) as u32);
            let small = self.pair_cmp(Cmp::Lt, false, value, [low, high])?;
            let shifted = self.shift_magnitude(Alu::Shl, value, n)?;
            value = self.choose_pair(small, shifted, value);
            let delta = self.imm(n as u32);
            let amount = self.select(small, delta, zero);
            exponent = self.alu(Alu::Sub, exponent, amount);
        }
        Ok((value, exponent))
    }

    // V_SQRT_F64 is an estimate on MI350X (even sqrt(64) can return
    // 0x4020000004000000). Extract one root bit per two radicand bits.
    // The normalized radicand has at most 106 bits, but only the upper
    // 54 can be nonzero. The running remainder fits in two words.
    pub(super) fn sqrt_f64(&mut self, x: Pair) -> Result<Cell> {
        let zero = self.imm(0);
        let one = self.imm(1);
        let sign = self.imm(1 << 31);
        let abs = self.imm(0x7fff_ffff);
        let mag = [x[0], self.alu(Alu::And, x[1], abs)];
        let (sig, biased) = self.normalize_double(mag)?;
        let bias = self.imm(1023);
        let exp = self.alu(Alu::Add, biased, bias);
        let odd = self.alu(Alu::And, exp, one);
        let exp = self.alu(Alu::Shr, exp, one);
        let doubled = self.shift_magnitude(Alu::Shl, sig, 1)?;
        let digits = self.choose_pair(odd, doubled, sig);
        let mut digits = self.shift_magnitude(Alu::Shl, digits, 10)?;
        let mut root = [zero, zero];
        let mut rem = root;
        let shift = self.imm(30);
        for bit in 0..53 {
            rem = self.shift_magnitude(Alu::Shl, rem, 2)?;
            if bit < 27 {
                let next = self.alu(Alu::Shr, digits[1], shift);
                rem[0] = self.alu(Alu::Or, rem[0], next);
                digits = self.shift_magnitude(Alu::Shl, digits, 2)?;
            }
            // (2r+1)^2 - (2r)^2 = 4r+1. A negative trial remainder
            // sets bit 63 because both unsigned operands are below 2^56.
            let mut trial = self.shift_magnitude(Alu::Shl, root, 2)?;
            trial[0] = self.alu(Alu::Or, trial[0], one);
            let low = self.alu(Alu::Sub, rem[0], trial[0]);
            let borrow = self.cmp(Cmp::Lt, rem[0], trial[0]);
            let high = self.alu(Alu::Sub, rem[1], trial[1]);
            let high = self.alu(Alu::Sub, high, borrow);
            let take = self.cmp(Cmp::Lt, high, sign);
            rem = self.choose_pair(take, [low, high], rem);
            root = self.shift_magnitude(Alu::Shl, root, 1)?;
            root[0] = self.alu(Alu::Or, root[0], take);
        }
        // Round up iff remainder > r. An integer radicand cannot be
        // exactly (r + 1/2)^2. Include the implicit leading bit below.
        let up = self.pair_cmp(Cmp::Gt, false, rem, root)?;
        let low = self.alu(Alu::Add, root[0], up);
        let carry = self.cmp(Cmp::Lt, low, root[0]);
        let high = self.alu(Alu::Add, root[1], carry);
        let shift = self.imm(20);
        let field = self.alu(Alu::Sub, exp, one);
        let field = self.alu(Alu::Shl, field, shift);
        let high = self.alu(Alu::Add, field, high);
        let inf = [zero, self.imm(0x7ff00000)];
        let infinite = self.pair_cmp(Cmp::Eq, false, x, inf)?;
        let value = self.choose_pair(infinite, inf, [low, high]);
        let invalid = self.pair_cmp(Cmp::Gt, false, x, inf)?;
        let nan = [zero, self.imm(0x7ff80000)];
        let value = self.choose_pair(invalid, nan, value);
        let is_zero = self.pair_cmp(Cmp::Eq, false, mag, [zero, zero])?;
        let [lo, hi] = self.choose_pair(is_zero, x, value);
        Ok(Data(lo, Some(hi)))
    }

    pub(super) fn div_f64(&mut self, x: Pair, y: Pair) -> Result<Cell> {
        self.rounded_div_f64(x, y, 0)
    }
    pub(super) fn rounded_div_f64(&mut self, x: Pair, y: Pair, mode: u8) -> Result<Cell> {
        let zero = self.imm(0);
        let one = self.imm(1);
        let abs = self.imm(0x7fff_ffff);
        let sign_bit = self.imm(1 << 31);
        let signs = self.alu(Alu::Xor, x[1], y[1]);
        let sign = self.alu(Alu::And, signs, sign_bit);
        let a = [x[0], self.alu(Alu::And, x[1], abs)];
        let b = [y[0], self.alu(Alu::And, y[1], abs)];
        let (num, ea) = self.normalize_double(a)?;
        let (den, eb) = self.normalize_double(b)?;
        let small = self.pair_cmp(Cmp::Lt, false, num, den)?;
        let twice = self.shift_magnitude(Alu::Shl, num, 1)?;
        let mut rem = self.choose_pair(small, twice, num);
        let diff = self.alu(Alu::Sub, ea, eb);
        let bias = self.imm(1023);
        let exp = self.alu(Alu::Add, diff, bias);
        let exp = self.alu(Alu::Sub, exp, small);

        // Restoring division. At the start of each iteration rem < 2*den.
        // The high sign bit of the trial difference detects a borrow.
        let mut q = [zero; 2];
        for bit in (0..54).rev() {
            let low = self.alu(Alu::Sub, rem[0], den[0]);
            let borrow = self.cmp(Cmp::Lt, rem[0], den[0]);
            let high = self.alu(Alu::Sub, rem[1], den[1]);
            let high = self.alu(Alu::Sub, high, borrow);
            let take = self.cmp(Cmp::Lt, high, sign_bit);
            rem = self.choose_pair(take, [low, high], rem);
            rem = self.shift_magnitude(Alu::Shl, rem, 1)?;
            let pos = self.imm((bit % 32) as u32);
            let digit = self.alu(Alu::Shl, take, pos);
            q[bit / 32] = self.alu(Alu::Or, q[bit / 32], digit);
        }
        // q has one guard bit. Accumulate all discarded bits into sticky,
        // including the exact remainder and any subnormal alignment shift.
        let mut lost = self.alu(Alu::Or, rem[0], rem[1]);
        let tiny = self.b.push(Kind::Compare(Cmp::Lt, true), &[exp, one]);
        let delta = self.alu(Alu::Sub, one, exp);
        let shift = self.select(tiny, delta, zero);
        for n in [32, 16, 8, 4, 2, 1] {
            let step = self.imm(n);
            let active = self.alu(Alu::And, shift, step);
            let mask = self.imm(((1u64 << n) - 1) as u32);
            let drop = self.alu(Alu::And, q[0], mask);
            let drop = self.select(active, drop, zero);
            lost = self.alu(Alu::Or, lost, drop);
            let right = self.shift_magnitude(Alu::Shr, q, n.into())?;
            q = self.choose_pair(active, right, q);
        }
        let guard = self.alu(Alu::And, q[0], one);
        let [lo, hi] = self.shift_magnitude(Alu::Shr, q, 1)?;
        let odd = self.alu(Alu::And, lo, one);
        let sticky = self.cmp(Cmp::Ne, lost, zero);
        let up = self.alu(Alu::Or, odd, sticky);
        let away = if mode == 0 {
            zero
        } else {
            self.cmp(if mode == 1 { Cmp::Eq } else { Cmp::Ne }, sign, zero)
        };
        let inc = if mode == 0 {
            self.alu(Alu::And, guard, up)
        } else {
            let discarded = self.alu(Alu::Or, guard, sticky);
            self.alu(Alu::And, discarded, away)
        };
        let rounded = self.alu(Alu::Add, lo, inc);
        let carry = self.cmp(Cmp::Lt, rounded, lo);
        let hi = self.alu(Alu::Add, hi, carry);
        // Add exp-1 because the implicit bit is still present. A carry
        // out of the significand promotes the exponent automatically.
        let field = self.alu(Alu::Sub, exp, one);
        let field = self.select(tiny, zero, field);
        let bits = self.imm(20);
        let field = self.alu(Alu::Shl, field, bits);
        let high = self.alu(Alu::Add, hi, field);
        let limit = self.imm(53);
        let under = self.cmp(Cmp::Gt, shift, limit);
        let max_exp = self.imm(2046);
        let over = self.b.push(Kind::Compare(Cmp::Gt, true), &[exp, max_exp]);
        let inf = [zero, self.imm(0x7ff00000)];
        let z = [zero, zero];
        let value = self.choose_pair(under, [away, zero], [rounded, high]);
        let overflow = if mode == 0 {
            inf
        } else {
            let max = [self.imm(u32::MAX), self.imm(0x7fefffff)];
            self.choose_pair(away, inf, max)
        };
        let value = self.choose_pair(over, overflow, value);
        let ai = self.pair_cmp(Cmp::Eq, false, a, inf)?;
        let bi = self.pair_cmp(Cmp::Eq, false, b, inf)?;
        let az = self.pair_cmp(Cmp::Eq, false, a, z)?;
        let bz = self.pair_cmp(Cmp::Eq, false, b, z)?;
        let empty = self.alu(Alu::Or, az, bi);
        let infinite = self.alu(Alu::Or, bz, ai);
        let value = self.choose_pair(empty, z, value);
        let [lo, hi] = self.choose_pair(infinite, inf, value);
        let hi = self.alu(Alu::Or, hi, sign);
        let an = self.pair_cmp(Cmp::Gt, false, a, inf)?;
        let bn = self.pair_cmp(Cmp::Gt, false, b, inf)?;
        let nan = self.alu(Alu::Or, an, bn);
        let undefined = self.alu(Alu::And, empty, infinite);
        let invalid = self.alu(Alu::Or, nan, undefined);
        let canonical = self.imm(0x7ff80000);
        let [lo, hi] = self.choose_pair(invalid, [zero, canonical], [lo, hi]);
        Ok(Data(lo, Some(hi)))
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Binary64 arithmetic expanded into pairs of G13 integer registers.
//! Keep guard, round and sticky bits through alignment and cancellation.
use super::{Emitter, I, Reg, Result, W, Words, ZERO, unsupported};
use kir::ir::{Alu, Cmp, Rounding};

impl Emitter {
    /// Release scratch values between phases of a single KIR instruction.
    pub(super) fn keep(&mut self, saved: u128, live: &[Reg]) {
        self.occupied = live.iter().fold(saved, |mask, r| mask | (1u128 << r.index));
    }

    fn shift_const(&mut self, x: &[Reg], left: bool, n: u32) -> Result<Words> {
        let count = self.imm(n)?;
        let other = self.imm(32 - n)?;
        if left {
            let lo = self.word(W::Shl, x[0], count)?;
            let hi = self.word(W::Shl, x[1], count)?;
            let carry = self.word(W::Shr, x[0], other)?;
            Ok(vec![lo, self.word(W::Or, hi, carry)?])
        } else {
            let lo = self.word(W::Shr, x[0], count)?;
            let hi = self.word(W::Shr, x[1], count)?;
            let carry = self.word(W::Shl, x[1], other)?;
            Ok(vec![self.word(W::Or, lo, carry)?, hi])
        }
    }

    // Subnormals use the same exponent as the least normal, without its hidden one.
    fn unpack(&mut self, x: &[Reg]) -> Result<(Reg, Words)> {
        let n = self.imm(20)?;
        let exponent = self.word(W::Shr, x[1], n)?;
        let one = self.imm(1)?;
        let hidden = self.imm(1 << 20)?;
        let leading = self.select(exponent, hidden, ZERO)?;
        let mask = self.imm((1 << 20) - 1)?;
        let fraction = self.word(W::And, x[1], mask)?;
        let hi = self.word(W::Or, leading, fraction)?;
        Ok((
            self.word(W::MaxU, exponent, one)?,
            self.shift_const(&[x[0], hi], true, 3)?,
        ))
    }

    fn align_right(&mut self, x: &[Reg], gap: Reg) -> Result<Words> {
        let y = self.wide_shift(false, false, x, gap)?;
        let restored = self.wide_shift(true, false, &y, gap)?;
        let lost_lo = self.word(W::Ne, restored[0], x[0])?;
        let lost_hi = self.word(W::Ne, restored[1], x[1])?;
        let sticky = self.word(W::Or, lost_lo, lost_hi)?;
        Ok(vec![self.word(W::Or, y[0], sticky)?, y[1]])
    }

    fn normalize(&mut self, x: Words, exp: Reg) -> Result<(Words, Reg)> {
        let saved = self.occupied;
        let n = self.imm(24)?;
        let carry = self.word(W::Shr, x[1], n)?;
        let one = self.imm(1)?;
        let sticky = self.word(W::And, x[0], one)?;
        let mut half = self.shift_const(&x, false, 1)?;
        half[0] = self.word(W::Or, half[0], sticky)?;
        let x = self.choose_pair(carry, &half, &x)?;
        let exp = self.add(exp, carry)?;
        self.keep(saved, &[x[0], x[1], exp]);
        // Leading bit belongs at bit 55. Stop at effective exponent 1.
        let zeros = self.bit_count(Alu::Clz, &x, 64)?;
        let eight = self.imm(8)?;
        let distance = self.sub(zeros, eight)?;
        let one = self.imm(1)?;
        let available = self.sub(exp, one)?;
        let shift = self.word(W::MinU, available, distance)?;
        self.keep(saved, &[x[0], x[1], exp, shift]);
        let normalized = self.wide_shift(true, false, &x, shift)?;
        Ok((normalized, self.sub(exp, shift)?))
    }

    fn round_double(&mut self, x: Words, exp: Reg) -> Result<Words> {
        self.round_magnitude(x, exp, ZERO, Rounding::Rne)
    }

    fn round_magnitude(&mut self, x: Words, exp: Reg, sign: Reg, round: Rounding) -> Result<Words> {
        // Adding three plus the retained LSB rounds a half-way case to even.
        let one = self.imm(1)?;
        // For directed rounding, adding seven increments the retained
        // magnitude exactly when any guard, round or sticky bit is set.
        let away = match round {
            Rounding::Rm => sign,
            Rounding::Rp => self.word(W::Eq, sign, ZERO)?,
            _ => ZERO,
        };
        let bias = if round == Rounding::Rne {
            let n = self.imm(3)?;
            let low = self.word(W::Shr, x[0], n)?;
            let odd = self.word(W::And, low, one)?;
            self.add(n, odd)?
        } else {
            let seven = self.imm(7)?;
            self.select(away, seven, ZERO)?
        };
        let biased = self.wide(Alu::Add, &[x, vec![bias, ZERO]])?;
        let rounded = self.shift_const(&biased, false, 3)?;
        // Adding the hidden bit back into the exponent handles both a
        // rounding carry and the transition from subnormal to normal.
        let adjusted = self.sub(exp, one)?;
        let shift = self.imm(20)?;
        let exponent = self.word(W::Shl, adjusted, shift)?;
        let high = self.add(exponent, rounded[1])?;
        let inf = self.imm(0x7ff00000)?;
        let overflow = self.word(W::Uge, high, inf)?;
        if round != Rounding::Rne {
            let last = self.imm(0x7fef_ffff)?;
            let all = self.imm(u32::MAX)?;
            let limit = self.choose_pair(away, &[ZERO, inf], &[all, last])?;
            return self.choose_pair(overflow, &limit, &[rounded[0], high]);
        }
        self.choose_pair(overflow, &[ZERO, inf], &[rounded[0], high])
    }

    // Map negative magnitudes to their two's complement for signed
    // comparison. Min/max additionally need -0 to precede +0.
    fn double_key(&mut self, x: &[Reg], distinguish_zero: bool) -> Result<(Words, Reg)> {
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, x[1], mask)?;
        let sign = self.word(W::Xor, x[1], abs)?;
        let inf = self.imm(0x7ff00000)?;
        let mag = vec![x[0], abs];
        let nan = self.compare_wide(Cmp::Gt, false, &mag, &[ZERO, inf])?;
        let neg = self.wide(
            if distinguish_zero { Alu::Not } else { Alu::Neg },
            std::slice::from_ref(&mag),
        )?;
        Ok((self.choose_pair(sign, &neg, &mag)?, nan))
    }

    pub(super) fn compare_double(&mut self, kind: Cmp, a: &[Reg], b: &[Reg]) -> Result<Reg> {
        let (x, nx) = self.double_key(a, false)?;
        let (y, ny) = self.double_key(b, false)?;
        let nan = self.word(W::Or, nx, ny)?;
        let cmp = match kind {
            Cmp::Eq | Cmp::Equ => Cmp::Eq,
            Cmp::Ne | Cmp::Neu => Cmp::Ne,
            Cmp::Lt | Cmp::Ltu => Cmp::Lt,
            Cmp::Le | Cmp::Leu => Cmp::Le,
            Cmp::Gt | Cmp::Gtu => Cmp::Gt,
            Cmp::Ge | Cmp::Geu => Cmp::Ge,
            Cmp::Num => return self.word(W::Eq, nan, ZERO),
            Cmp::Nan => return Ok(nan),
        };
        let result = self.compare_wide(cmp, true, &x, &y)?;
        if cmp == kind {
            self.select(nan, ZERO, result)
        } else {
            self.word(W::Or, nan, result)
        }
    }

    pub(super) fn directed_double(
        &mut self,
        kind: Alu,
        args: &[Words],
        round: Rounding,
    ) -> Result<Words> {
        match kind {
            Alu::Add | Alu::Sub => {
                self.add_magnitudes(&args[0], &args[1], kind == Alu::Sub, false, round)
            }
            Alu::Mul => self.multiply_double(&args[0], &args[1], None, round),
            Alu::Div => self.divide_double(&args[0], &args[1], round),
            _ => Err(unsupported("unsupported directed binary64 operation")),
        }
    }

    pub(super) fn double(&mut self, kind: Alu, args: &[Words]) -> Result<Words> {
        let saved = self.occupied;
        let sign_bit = self.imm(1 << 31)?;
        let mask = self.imm(0x7fff_ffff)?;
        let a = &args[0];
        let abs_a = self.word(W::And, a[1], mask)?;
        match kind {
            Alu::Neg => return Ok(vec![a[0], self.word(W::Xor, a[1], sign_bit)?]),
            Alu::Abs => return Ok(vec![a[0], abs_a]),
            Alu::Div => return self.divide_double(a, &args[1], Rounding::Rne),
            Alu::Sqrt => return self.sqrt_double(a),
            Alu::Rsqrt => {
                let root = self.sqrt_double(a)?;
                self.keep(saved, &root);
                let one = self.imm(0x3ff00000)?;
                return self.divide_double(&[ZERO, one], &root, Rounding::Rne);
            }
            Alu::Mul | Alu::Fma => {
                return self.multiply_double(a, &args[1], args.get(2), Rounding::Rne);
            }
            Alu::Min | Alu::Max | Alu::MinNan | Alu::MaxNan => {
                let b = &args[1];
                let (x, nx) = self.double_key(a, true)?;
                let (y, ny) = self.double_key(b, true)?;
                let min = matches!(kind, Alu::Min | Alu::MinNan);
                let take = self.compare_wide(if min { Cmp::Lt } else { Cmp::Gt }, true, &x, &y)?;
                let take = self.select(nx, ZERO, take)?;
                let take = self.word(W::Or, ny, take)?;
                let val = self.choose_pair(take, a, b)?;
                let propagate = matches!(kind, Alu::MinNan | Alu::MaxNan);
                let nan = self.word(if propagate { W::Or } else { W::And }, nx, ny)?;
                let qnan = self.imm(0x7ff8_0000)?;
                return self.choose_pair(nan, &[ZERO, qnan], &val);
            }
            Alu::Add | Alu::Sub => (),
            _ => return Err(unsupported(format!("region f64 {kind:?}"))),
        }
        self.occupied = saved;
        self.add_magnitudes(a, &args[1], kind == Alu::Sub, false, Rounding::Rne)
    }

    /// The product of two finite binary32 values is exactly representable
    /// in binary64. Keep the aligned sum's sticky bit until binary32 rounding.
    pub(super) fn fma_down(&mut self, a: Reg, b: Reg, c: Reg) -> Result<Reg> {
        let saved = self.occupied;
        let x = self.widen_single(a)?;
        self.keep(saved, &x);
        let y = self.widen_single(b)?;
        self.keep(saved, &[x[0], x[1], y[0], y[1]]);
        let product = self.multiply_double(&x, &y, None, Rounding::Rne)?;
        self.keep(saved, &product);
        let addend = self.widen_single(c)?;
        self.keep(saved, &[product[0], product[1], addend[0], addend[1]]);
        Ok(self.add_magnitudes(&product, &addend, false, true, Rounding::Rm)?[0])
    }

    pub(super) fn flush_double(&mut self, x: &[Reg]) -> Result<Words> {
        let mask = self.imm(0x7ff00000)?;
        let exponent = self.word(W::And, x[1], mask)?;
        let bit = self.imm(1 << 31)?;
        let sign = self.word(W::And, x[1], bit)?;
        self.choose_pair(exponent, x, &[ZERO, sign])
    }

    fn add_magnitudes(
        &mut self,
        a: &[Reg],
        b: &[Reg],
        negate: bool,
        down: bool,
        round: Rounding,
    ) -> Result<Words> {
        let saved = self.occupied;
        let sign_bit = self.imm(1 << 31)?;
        let mask = self.imm(0x7fff_ffff)?;
        let abs_a = self.word(W::And, a[1], mask)?;
        let bh = if negate {
            self.word(W::Xor, b[1], sign_bit)?
        } else {
            b[1]
        };
        let abs_b = self.word(W::And, bh, mask)?;
        let ax = [a[0], abs_a];
        let bx = [b[0], abs_b];
        let ge = self.compare_wide(Cmp::Ge, false, &ax, &bx)?;
        let x = self.choose_pair(ge, &ax, &bx)?;
        let y = self.choose_pair(ge, &bx, &ax)?;
        let larger = self.select(ge, a[1], bh)?;
        let sign = self.word(W::And, larger, sign_bit)?;
        let diff = self.word(W::Xor, a[1], bh)?;
        let subtract = self.word(W::And, diff, sign_bit)?;
        // With sorted magnitudes any NaN is first. Opposite infinities
        // also produce the canonical quiet NaN.
        let inf = self.imm(0x7ff00000)?;
        let nan = self.compare_wide(Cmp::Gt, false, &x, &[ZERO, inf])?;
        let both_inf = self.word(W::Eq, y[1], inf)?;
        let invalid = self.select(subtract, both_inf, ZERO)?;
        let nan = self.word(W::Or, nan, invalid)?;
        let special = self.word(W::Uge, x[1], inf)?;
        self.keep(
            saved,
            &[sign, subtract, nan, special, x[0], x[1], y[0], y[1]],
        );
        let (exp, x) = self.unpack(&x)?;
        let (small, y) = self.unpack(&y)?;
        let gap = self.sub(exp, small)?;
        self.keep(
            saved,
            &[
                sign, subtract, nan, special, exp, x[0], x[1], y[0], y[1], gap,
            ],
        );
        let y = self.align_right(&y, gap)?;
        self.keep(
            saved,
            &[sign, subtract, nan, special, exp, x[0], x[1], y[0], y[1]],
        );
        let sum = self.wide(Alu::Add, &[x.clone(), y.clone()])?;
        let diff = self.wide(Alu::Sub, &[x, y])?;
        let mag = self.choose_pair(subtract, &diff, &sum)?;
        let nonzero = self.word(W::Or, mag[0], mag[1])?;
        let cancel = if round == Rounding::Rm {
            self.imm(1 << 31)?
        } else {
            ZERO
        };
        let zero_sign = self.select(subtract, cancel, sign)?;
        let sign = self.select(nonzero, sign, zero_sign)?;
        // Exact cancellation has no leading bit to normalize.
        let one = self.imm(1)?;
        let exp = self.select(nonzero, exp, one)?;
        self.keep(saved, &[sign, nan, special, exp, mag[0], mag[1]]);
        let (mag, exp) = self.normalize(mag, exp)?;
        self.keep(saved, &[sign, nan, special, exp, mag[0], mag[1]]);
        if down {
            let bias = self.imm(896)?;
            let exponent = self.sub(exp, bias)?;
            let one = self.imm(1)?;
            let effective = self.word(W::MaxS, one, exponent)?;
            let extra = self.sub(effective, exponent)?;
            let n = self.imm(31)?;
            let shift = self.add(extra, n)?;
            let shifted = self.align_right(&mag, shift)?;
            let lost = self.word(W::And, shifted[0], one)?;
            let increment = self.select(sign, lost, ZERO)?;
            let upper = self.word(W::Shr, shifted[0], one)?;
            let retained = self.add(upper, increment)?;
            let adjusted = self.sub(effective, one)?;
            let n = self.imm(23)?;
            let field = self.word(W::Shl, adjusted, n)?;
            let packed = self.add(field, retained)?;
            let max = self.imm(0x7f7fffff)?;
            let inf = self.imm(0x7f800000)?;
            let overflow = self.select(sign, inf, max)?;
            let limit = self.imm(255)?;
            let large = self.word(W::Uge, effective, limit)?;
            let finite = self.select(large, overflow, packed)?;
            let raw = self.select(special, inf, finite)?;
            let signed = self.word(W::Or, raw, sign)?;
            let qnan = self.imm(0x7fc00000)?;
            return Ok(vec![self.select(nan, qnan, signed)?]);
        }
        let result = self.round_magnitude(mag, exp, sign, round)?;
        let inf = self.imm(0x7ff00000)?;
        let high = self.select(special, inf, result[1])?;
        let signed = self.word(W::Or, high, sign)?;
        let qnan = self.imm(0x7ff80000)?;
        Ok(vec![
            self.select(special, ZERO, result[0])?,
            self.select(nan, qnan, signed)?,
        ])
    }
}

impl Emitter {
    /// Normalize a magnitude, including subnormals, with the leading one
    /// at bit 55. The caller handles signed zero and exceptional values.
    fn normal_double(&mut self, x: &[Reg]) -> Result<(Reg, Words)> {
        let saved = self.occupied;
        let (exp, sig) = self.unpack(x)?;
        self.keep(saved, &[exp, sig[0], sig[1]]);
        let zeros = self.bit_count(Alu::Clz, &sig, 64)?;
        let eight = self.imm(8)?;
        let count = self.sub(zeros, eight)?;
        self.keep(saved, &[exp, sig[0], sig[1], count]);
        let sig = self.wide_shift(true, false, &sig, count)?;
        let exp = self.sub(exp, count)?;
        self.keep(saved, &[exp, sig[0], sig[1]]);
        Ok((exp, sig))
    }

    pub(super) fn wide_to_float(&mut self, x: &[Reg], signed: bool, single: bool) -> Result<Words> {
        let saved = self.occupied;
        let (mag, sign) = if signed {
            let bit = self.imm(1 << 31)?;
            let sign = self.word(W::And, x[1], bit)?;
            let neg = self.wide(Alu::Sub, &[vec![ZERO, ZERO], x.to_vec()])?;
            (self.choose_pair(sign, &neg, x)?, sign)
        } else {
            (x.to_vec(), ZERO)
        };
        self.keep(saved, &[sign, mag[0], mag[1]]);
        let zeros = self.bit_count(Alu::Clz, &mag, 64)?;
        self.keep(saved, &[sign, mag[0], mag[1], zeros]);
        let top = self.imm(if single { 127 + 63 } else { 1023 + 63 })?;
        let exp = self.sub(top, zeros)?;
        let sig = self.wide_shift(true, false, &mag, zeros)?;
        let nonzero = self.word(W::Or, mag[0], mag[1])?;
        self.keep(saved, &[sign, sig[0], sig[1], exp, nonzero]);
        // Round directly at the destination precision, avoiding
        // double rounding for integers near a binary32 midpoint.
        let shift = self.imm(if single { 38 } else { 8 })?;
        let sig = self.align_right(&sig, shift)?;
        if single {
            self.keep(saved, &[sign, sig[0], exp, nonzero]);
            let raw = self.round_single(exp, sig[0])?;
            let signed = self.word(W::Or, raw, sign)?;
            return Ok(vec![self.select(nonzero, signed, ZERO)?]);
        }
        self.keep(saved, &[sign, sig[0], sig[1], exp, nonzero]);
        let raw = self.round_double(sig, exp)?;
        let hi = self.word(W::Or, sign, raw[1])?;
        Ok(vec![raw[0], self.select(nonzero, hi, ZERO)?])
    }

    pub(super) fn truncate_signed_double(&mut self, x: &[Reg]) -> Result<Words> {
        let saved = self.occupied;
        let abs = self.extend(x[1], 31, false)?;
        let mag = self.truncate_unsigned(&[x[0], abs], 64)?;
        self.keep(saved, &mag);
        let neg = self.word(W::Slt, x[1], ZERO)?;
        let bit = self.imm(1 << 31)?;
        let overflow = self.word(W::Uge, mag[1], bit)?;
        let min = vec![ZERO, bit];
        let max = vec![self.imm(u32::MAX)?, self.imm(i32::MAX as u32)?];
        let limit = self.choose_pair(neg, &min, &max)?;
        let inverse = self.wide(Alu::Sub, &[vec![ZERO, ZERO], mag.clone()])?;
        let signed = self.choose_pair(neg, &inverse, &mag)?;
        self.choose_pair(overflow, &limit, &signed)
    }

    /// Keep incoming integral values intact. For smaller magnitudes,
    /// round the significand at the unit bit, then clear the low bits.
    pub(super) fn round_integral_double(&mut self, x: &[Reg], nearest: bool) -> Result<Words> {
        let saved = self.occupied;
        let abs = self.extend(x[1], 31, false)?;
        let sign = self.word(W::Xor, x[1], abs)?;
        let shift = self.imm(20)?;
        let exp = self.word(W::Shr, abs, shift)?;
        let top = self.imm(1075)?;
        let gap = self.sub(top, exp)?;
        let mut input = vec![x[0], abs];
        if nearest {
            // Adding half a unit minus one, plus the retained LSB,
            // resolves exact ties to an even integer for |x| >= 1.
            let one = self.imm(1)?;
            let n = self.sub(gap, one)?;
            let half = self.wide_shift(true, false, &[one, ZERO], n)?;
            let high = self.wide_shift(false, false, &input, gap)?;
            let odd = self.word(W::And, high[0], one)?;
            let even = self.word(W::Xor, odd, one)?;
            let bias = self.wide(Alu::Sub, &[half, vec![even, ZERO]])?;
            input = self.wide(Alu::Add, &[input, bias])?;
        }
        self.keep(saved, &[abs, sign, exp, top, gap, input[0], input[1]]);
        let int = self.wide_shift(false, false, &input, gap)?;
        let rounded = self.wide_shift(true, false, &int, gap)?;
        let large = self.word(W::Uge, exp, top)?;
        let integral = self.choose_pair(large, &[x[0], abs], &rounded)?;
        self.keep(saved, &[abs, sign, integral[0], integral[1]]);
        let one = self.imm(0x3ff00000)?;
        let small = self.word(W::Ult, abs, one)?;
        let tiny = if nearest {
            let half = self.imm(0x3fe00000)?;
            let up = self.compare_wide(Cmp::Gt, false, &[x[0], abs], &[ZERO, half])?;
            self.select(up, one, ZERO)?
        } else {
            ZERO
        };
        let mag = self.choose_pair(small, &[ZERO, tiny], &integral)?;
        let high = self.word(W::Or, mag[1], sign)?;
        let inf = self.imm(0x7ff00000)?;
        let nan = self.compare_wide(Cmp::Gt, false, &[x[0], abs], &[ZERO, inf])?;
        let qnan = self.imm(0x7ff80000)?;
        self.choose_pair(nan, &[ZERO, qnan], &[mag[0], high])
    }

    pub(super) fn truncate_unsigned(&mut self, x: &[Reg], bits: u32) -> Result<Words> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, x[1], mask)?;
        let neg = self.word(W::Slt, x[1], ZERO)?;
        let inf = self.imm(0x7ff00000)?;
        let nan = self.compare_wide(Cmp::Gt, false, &[x[0], abs], &[ZERO, inf])?;
        let zero = self.word(W::Or, neg, nan)?;
        let (exp, sig) = self.unpack(&[x[0], abs])?;
        let top = self.imm(1023 + bits)?;
        let overflow = self.word(W::Uge, exp, top)?;
        // Move the hidden bit to bit 63 before shifting to the binary point.
        let mag = self.shift_const(&sig, true, 8)?;
        let point = self.imm(1023 + 63)?;
        let gap = self.sub(point, exp)?;
        self.keep(saved, &[zero, overflow, mag[0], mag[1], gap]);
        let result = self.wide_shift(false, false, &mag, gap)?;
        let limit = self.imm(u32::MAX)?;
        result
            .into_iter()
            .take((bits / 32) as usize)
            .map(|w| {
                let clamped = self.select(overflow, limit, w)?;
                self.select(zero, ZERO, clamped)
            })
            .collect()
    }

    pub(super) fn narrow_double(&mut self, x: &[Reg]) -> Result<Reg> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, x[1], mask)?;
        let sign = self.word(W::Xor, x[1], abs)?;
        let inf = self.imm(0x7ff00000)?;
        let nan = self.compare_wide(Cmp::Gt, false, &[x[0], abs], &[ZERO, inf])?;
        let (exp, sig) = self.normal_double(&[x[0], abs])?;
        self.keep(saved, &[exp, sig[0], sig[1], sign, nan]);
        let bias = self.imm(896)?;
        let exp = self.sub(exp, bias)?;
        let limit = self.imm(255)?;
        let exp = self.word(W::MinS, exp, limit)?;
        let shift = self.imm(30)?;
        let shifted = self.align_right(&sig, shift)?;
        self.keep(saved, &[sign, nan, exp, shifted[0]]);
        let raw = self.round_single(exp, shifted[0])?;
        let signed = self.word(W::Or, raw, sign)?;
        let qnan = self.imm(0x7fc0_0000)?;
        self.select(nan, qnan, signed)
    }

    /// Exact 53x53 product. Add each partial product at its word offset,
    /// propagating carries before releasing its scratch registers.
    fn product(&mut self, x: &[Reg], y: &[Reg]) -> Result<Words> {
        let mut acc = vec![ZERO; 4];
        let saved = self.occupied;
        for (i, &a) in x.iter().enumerate() {
            for (j, &b) in y.iter().enumerate() {
                let k = i + j;
                let lo = self.mad(a, b, ZERO)?;
                let hi = self.mul_high(a, b)?;
                let next = self.add(acc[k], lo)?;
                let carry = self.word(W::Ult, next, lo)?;
                acc[k] = next;
                let high = self.add(hi, carry)?;
                let next = self.add(acc[k + 1], high)?;
                let mut carry = self.word(W::Ult, next, high)?;
                acc[k + 1] = next;
                for word in &mut acc[k + 2..] {
                    let sum = self.add(*word, carry)?;
                    carry = self.word(W::Ult, sum, *word)?;
                    *word = sum;
                }
                self.keep(saved, &acc);
            }
        }
        Ok(acc)
    }

    fn multiply_double(
        &mut self,
        a: &[Reg],
        b: &[Reg],
        addend: Option<&Words>,
        round: Rounding,
    ) -> Result<Words> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let ax = self.word(W::And, a[1], mask)?;
        let bx = self.word(W::And, b[1], mask)?;
        let diff = self.word(W::Xor, a[1], b[1])?;
        let bit = self.imm(1 << 31)?;
        let sign = self.word(W::And, diff, bit)?;
        let inf = self.imm(0x7ff00000)?;
        let ia = self.word(W::Uge, ax, inf)?;
        let ib = self.word(W::Uge, bx, inf)?;
        let infinite = self.word(W::Or, ia, ib)?;
        let xz = self.word(W::Or, ax, a[0])?;
        let yz = self.word(W::Or, bx, b[0])?;
        let min = self.word(W::MinU, xz, yz)?;
        let zero = self.word(W::Eq, min, ZERO)?;
        let na = self.compare_wide(Cmp::Gt, false, &[a[0], ax], &[ZERO, inf])?;
        let nb = self.compare_wide(Cmp::Gt, false, &[b[0], bx], &[ZERO, inf])?;
        let nan = self.word(W::Or, na, nb)?;
        let invalid = self.word(W::And, infinite, zero)?;
        let nan = self.word(W::Or, invalid, nan)?;
        self.keep(saved, &[sign, infinite, zero, nan, ax, bx]);
        let (ex, x) = self.normal_double(&[a[0], ax])?;
        let (ey, y) = self.normal_double(&[b[0], bx])?;
        let bias = self.imm(1023)?;
        let sum = self.add(ex, ey)?;
        let exp = self.sub(sum, bias)?;
        let x = self.shift_const(&x, false, 3)?;
        let y = self.shift_const(&y, false, 3)?;
        self.keep(
            saved,
            &[sign, infinite, zero, nan, exp, x[0], x[1], y[0], y[1]],
        );
        let p = self.product(&x, &y)?;
        self.keep(
            saved,
            &[sign, infinite, zero, nan, exp, p[0], p[1], p[2], p[3]],
        );
        if let Some(c) = addend {
            // Reserve a single high word for special results. Only infinities
            // and canonical NaNs use this path, so their low word is zero.
            let mask = self.imm(0x7fff_ffff)?;
            let ch = self.word(W::And, c[1], mask)?;
            let cs = self.word(W::Xor, c[1], ch)?;
            let inf = self.imm(0x7ff00000)?;
            let ci = self.word(W::Uge, ch, inf)?;
            let cn = self.compare_wide(Cmp::Gt, false, &[c[0], ch], &[ZERO, inf])?;
            let subtract = self.word(W::Ne, sign, cs)?;
            let conflict = self.word(W::And, infinite, ci)?;
            let invalid = self.word(W::And, subtract, conflict)?;
            let nan = self.word(W::Or, nan, cn)?;
            let nan = self.word(W::Or, nan, invalid)?;
            let signed_inf = self.word(W::Or, sign, inf)?;
            let spec = self.select(ci, c[1], ZERO)?;
            let spec = self.select(infinite, signed_inf, spec)?;
            let qnan = self.imm(0x7ff80000)?;
            let spec = self.select(nan, qnan, spec)?;
            self.keep(
                saved,
                &[
                    spec, subtract, sign, cs, ch, zero, exp, p[0], p[1], p[2], p[3],
                ],
            );
            let (ce, cm) = self.normal_double(&[c[0], ch])?;
            let cz = self.word(W::Or, c[0], ch)?;
            // Put zero below every possible exponent, including a product
            // of two least subnormals.
            let floor = self.imm((-4096i32) as u32)?;
            let ce = self.select(cz, ce, floor)?;
            let exp = self.select(zero, floor, exp)?;
            self.keep(
                saved,
                &[
                    spec, subtract, sign, cs, ce, cm[0], cm[1], exp, p[0], p[1], p[2], p[3],
                ],
            );
            let mut prod = self.quad_shift(&p, 14, true)?;
            let top = self.imm(1 << 23)?;
            let high = self.word(W::Uge, prod[3], top)?;
            let twice = self.quad_shift(&prod, 1, true)?;
            prod = self.choose_quad(high, &prod, &twice)?;
            let pe = self.add(exp, high)?;
            self.keep(
                saved,
                &[
                    spec, subtract, sign, cs, ce, cm[0], cm[1], pe, prod[0], prod[1], prod[2],
                    prod[3],
                ],
            );
            let same = self.word(W::Eq, pe, ce)?;
            // A tie in the high words always favors the product because
            // the addend has no bits below the high pair.
            let ge = self.compare_wide(Cmp::Ge, false, &prod[2..], &cm)?;
            let greater = self.word(W::Sge, pe, ce)?;
            let first = self.select(same, ge, greater)?;
            let sign = self.select(first, sign, cs)?;
            let add = [ZERO, ZERO, cm[0], cm[1]];
            let x = self.choose_quad(first, &prod, &add)?;
            let y = self.choose_quad(first, &add, &prod)?;
            let exp = self.word(W::MaxS, pe, ce)?;
            let small = self.word(W::MinS, pe, ce)?;
            let gap = self.sub(exp, small)?;
            self.keep(
                saved,
                &[
                    spec, subtract, sign, exp, gap, x[0], x[1], x[2], x[3], y[0], y[1], y[2], y[3],
                ],
            );
            let sum = self.quad_accumulate(x, y, gap, subtract)?;
            self.keep(
                saved,
                &[spec, subtract, sign, exp, sum[0], sum[1], sum[2], sum[3]],
            );
            let (sig, exp) = self.quad_normalize(sum, exp)?;
            let nz = self.word(W::Or, sig[0], sig[1])?;
            let zero_sign = self.select(subtract, ZERO, sign)?;
            let sign = self.select(nz, sign, zero_sign)?;
            let one = self.imm(1)?;
            let exp = self.select(nz, exp, one)?;
            self.keep(saved, &[spec, sign, exp, sig[0], sig[1]]);
            let val = self.finish_double(sig, exp, sign, round)?;
            let high = self.word(W::Or, val[1], sign)?;
            return self.choose_pair(spec, &[ZERO, spec], &[val[0], high]);
        }
        // The leading product bit is at 104 or 105. Shift by 49,
        // keeping a sticky bit for the discarded lower words.
        let mut sig = self.shift_const(&p[1..3], false, 17)?;
        let n = self.imm(15)?;
        let top = self.word(W::Shl, p[3], n)?;
        sig[1] = self.word(W::Or, sig[1], top)?;
        let low = self.word(W::Shl, p[1], n)?;
        let lost = self.word(W::Or, low, p[0])?;
        let sticky = self.word(W::Ne, lost, ZERO)?;
        sig[0] = self.word(W::Or, sig[0], sticky)?;
        self.keep(saved, &[sign, infinite, zero, nan, exp, sig[0], sig[1]]);
        let raw = self.finish_double(sig, exp, sign, round)?;
        let zeros = [ZERO, ZERO];
        let val = self.choose_pair(zero, &zeros, &raw)?;
        let inf = self.imm(0x7ff00000)?;
        let val = self.choose_pair(infinite, &[ZERO, inf], &val)?;
        let high = self.word(W::Or, sign, val[1])?;
        let qnan = self.imm(0x7ff80000)?;
        self.choose_pair(nan, &[ZERO, qnan], &[val[0], high])
    }

    fn finish_double(&mut self, sig: Words, exp: Reg, sign: Reg, round: Rounding) -> Result<Words> {
        let saved = self.occupied;
        let (sig, exp) = self.normalize(sig, exp)?;
        self.keep(saved, &[exp, sig[0], sig[1]]);
        let one = self.imm(1)?;
        let normal = self.word(W::MaxS, one, exp)?;
        let gap = self.sub(normal, exp)?;
        let sig = self.align_right(&sig, gap)?;
        let max = self.imm(2047)?;
        let exp = self.word(W::MinU, max, normal)?;
        self.keep(saved, &[exp, sig[0], sig[1]]);
        self.round_magnitude(sig, exp, sign, round)
    }

    fn choose_quad(&mut self, test: Reg, x: &[Reg], y: &[Reg]) -> Result<Words> {
        (0..4).map(|i| self.select(test, x[i], y[i])).collect()
    }

    // Constant shifts for four little-endian words. A right shift jams all
    // lost bits into bit zero, including shifts by an entire significand.
    fn quad_shift(&mut self, x: &[Reg], n: u32, left: bool) -> Result<Words> {
        let mut y = vec![ZERO; 4];
        if n >= 32 {
            let k = (n / 32) as usize;
            if left {
                y[k..].copy_from_slice(&x[..4 - k]);
            } else {
                y[..4 - k].copy_from_slice(&x[k..]);
                let mut lost = x[0];
                for &word in &x[1..k] {
                    lost = self.word(W::Or, lost, word)?;
                }
                let sticky = self.word(W::Ne, lost, ZERO)?;
                y[0] = self.word(W::Or, y[0], sticky)?;
            }
        } else {
            let count = self.imm(n)?;
            let other = self.imm(32 - n)?;
            for i in 0..4 {
                y[i] = self.word(if left { W::Shl } else { W::Shr }, x[i], count)?;
                if left && i > 0 {
                    let bits = self.word(W::Shr, x[i - 1], other)?;
                    y[i] = self.word(W::Or, y[i], bits)?;
                } else if !left && i < 3 {
                    let bits = self.word(W::Shl, x[i + 1], other)?;
                    y[i] = self.word(W::Or, y[i], bits)?;
                }
            }
            if !left {
                let lost = self.word(W::Shl, x[0], other)?;
                let sticky = self.word(W::Ne, lost, ZERO)?;
                y[0] = self.word(W::Or, y[0], sticky)?;
            }
        }
        Ok(y)
    }

    fn quad_accumulate(
        &mut self,
        x: Words,
        mut y: Words,
        gap: Reg,
        subtract: Reg,
    ) -> Result<Words> {
        let limit = self.imm(128)?;
        let gap = self.word(W::MinU, limit, gap)?;
        let saved = self.occupied;
        for n in [128, 64, 32, 16, 8, 4, 2, 1] {
            let bit = self.imm(n)?;
            let test = self.word(W::And, gap, bit)?;
            let shifted = self.quad_shift(&y, n, false)?;
            y = self.choose_quad(test, &shifted, &y)?;
            self.keep(saved, &y);
        }
        let mask = self.sub(ZERO, subtract)?;
        let mut carry = subtract;
        let mut out = Vec::new();
        for (a, b) in x.into_iter().zip(y) {
            let b = self.word(W::Xor, b, mask)?;
            let pair = self.add(a, b)?;
            let c1 = self.word(W::Ult, pair, a)?;
            let sum = self.add(pair, carry)?;
            let c2 = self.word(W::Ult, sum, pair)?;
            carry = self.word(W::Or, c1, c2)?;
            out.push(sum);
        }
        Ok(out)
    }

    // Keep all 106 product bits through cancellation. Only after bringing
    // the leading bit back to bit 119 can we discard the low pair.
    fn quad_normalize(&mut self, mut x: Words, mut exp: Reg) -> Result<(Words, Reg)> {
        let saved = self.occupied;
        for n in [64, 32, 16, 8, 4, 2, 1] {
            let at = 120 - n;
            let idx = (at / 32) as usize;
            let shift = self.imm(at % 32)?;
            let mut above = self.word(W::Shr, x[idx], shift)?;
            for &w in &x[idx + 1..] {
                above = self.word(W::Or, above, w)?;
            }
            let shifted = self.quad_shift(&x, n, true)?;
            x = self.choose_quad(above, &x, &shifted)?;
            let count = self.imm(n)?;
            let adjusted = self.sub(exp, count)?;
            exp = self.select(above, exp, adjusted)?;
            self.keep(saved, &[x[0], x[1], x[2], x[3], exp]);
        }
        let lost = self.word(W::Or, x[0], x[1])?;
        let sticky = self.word(W::Ne, lost, ZERO)?;
        Ok((vec![self.word(W::Or, x[2], sticky)?, x[3]], exp))
    }
}

impl Emitter {
    pub(super) fn zero_pair(&mut self) -> Result<[Reg; 2]> {
        let pair = [self.temp()?, self.temp()?];
        for r in pair {
            self.set(r, 0);
        }
        Ok(pair)
    }

    pub(super) fn double_pair(&mut self, x: &[Reg], bit: Reg) -> Result<Words> {
        let mut y = self.shift_const(x, true, 1)?;
        y[0] = self.word(W::Or, y[0], bit)?;
        Ok(y)
    }

    /// The quotient has 53 significant bits, a guard bit and a round bit.
    /// A nonzero remainder supplies the sticky bit.
    fn divide_double(&mut self, a: &[Reg], b: &[Reg], round: Rounding) -> Result<Words> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let ax = self.word(W::And, a[1], mask)?;
        let bx = self.word(W::And, b[1], mask)?;
        let x = [a[0], ax];
        let y = [b[0], bx];
        let inf = self.imm(0x7ff00000)?;
        let xi = self.word(W::Uge, ax, inf)?;
        let yi = self.word(W::Uge, bx, inf)?;
        let xnz = self.word(W::Or, ax, a[0])?;
        let ynz = self.word(W::Or, bx, b[0])?;
        let xz = self.word(W::Eq, xnz, ZERO)?;
        let yz = self.word(W::Eq, ynz, ZERO)?;
        let infinite = self.word(W::Or, xi, yz)?;
        let zero = self.word(W::Or, yi, xz)?;
        let invalid = self.word(W::And, infinite, zero)?;
        let nx = self.compare_wide(Cmp::Gt, false, &x, &[ZERO, inf])?;
        let ny = self.compare_wide(Cmp::Gt, false, &y, &[ZERO, inf])?;
        let nan = self.word(W::Or, nx, ny)?;
        let nan = self.word(W::Or, nan, invalid)?;
        let sign_bit = self.imm(1 << 31)?;
        let mix = self.word(W::Xor, a[1], b[1])?;
        let sign = self.word(W::And, mix, sign_bit)?;
        self.keep(saved, &[ax, bx, sign, nan, zero, infinite]);
        let (ex, mx) = self.normal_double(&x)?;
        let (ey, my) = self.normal_double(&y)?;
        let small = self.compare_wide(Cmp::Lt, false, &mx, &my)?;
        let twice = self.shift_const(&mx, true, 1)?;
        let rem = self.choose_pair(small, &twice, &mx)?;
        let delta = self.sub(ex, ey)?;
        let bias = self.imm(1023)?;
        let exp = self.add(delta, bias)?;
        let exp = self.sub(exp, small)?;
        self.keep(
            saved,
            &[sign, nan, zero, infinite, exp, rem[0], rem[1], my[0], my[1]],
        );
        let q = self.zero_pair()?;
        let count = self.imm(55)?;
        let one = self.imm(1)?;
        self.emit(I::LoopHead);
        let ge = self.compare_wide(Cmp::Ge, false, &rem, &my)?;
        let diff = self.wide(Alu::Sub, &[rem.clone(), my])?;
        let residual = self.choose_pair(ge, &diff, &rem)?;
        let next = self.shift_const(&residual, true, 1)?;
        let quotient = self.double_pair(&q, ge)?;
        for i in 0..2 {
            self.mov(rem[i], next[i]);
            self.mov(q[i], quotient[i]);
        }
        let dec = self.sub(count, one)?;
        self.mov(count, dec);
        self.emit(I::Repeat { test: count });
        let tail = self.word(W::Or, rem[0], rem[1])?;
        let sticky = self.word(W::Ne, tail, ZERO)?;
        let sig = self.double_pair(&q, sticky)?;
        self.keep(saved, &[sign, nan, zero, infinite, exp, sig[0], sig[1]]);
        let raw = self.finish_double(sig, exp, sign, round)?;
        self.keep(saved, &[sign, nan, zero, infinite, raw[0], raw[1]]);
        let inf = self.imm(0x7ff00000)?;
        let qnan = self.imm(0x7ff80000)?;
        let val = self.choose_pair(infinite, &[ZERO, inf], &raw)?;
        let val = self.choose_pair(zero, &[ZERO, ZERO], &val)?;
        let high = self.word(W::Or, sign, val[1])?;
        self.choose_pair(nan, &[ZERO, qnan], &[val[0], high])
    }

    /// Digit-by-digit square root. Bring down two bits at a time and
    /// subtract 4*root+1 when the next binary digit is one.
    fn sqrt_double(&mut self, a: &[Reg]) -> Result<Words> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, a[1], mask)?;
        let (exp, sig) = self.normal_double(&[a[0], abs])?;
        let bias = self.imm(1023)?;
        let biased = self.add(exp, bias)?;
        let one = self.imm(1)?;
        let odd = self.word(W::And, biased, one)?;
        let exp = self.word(W::Shr, biased, one)?;
        let seven = self.imm(7)?;
        let shift = self.add(seven, odd)?;
        let src = self.wide_shift(true, false, &sig, shift)?;
        self.keep(saved, &[abs, exp, one, src[0], src[1]]);
        let root = self.zero_pair()?;
        let rem = self.zero_pair()?;
        let count = self.imm(56)?;
        let pos = self.imm(30)?;
        self.emit(I::LoopHead);
        let pair = self.word(W::Shr, src[1], pos)?;
        let src_next = self.shift_const(&src, true, 2)?;
        let mut value = self.shift_const(&rem, true, 2)?;
        value[0] = self.word(W::Or, value[0], pair)?;
        let mut trial = self.shift_const(&root, true, 2)?;
        trial[0] = self.word(W::Or, trial[0], one)?;
        let ge = self.compare_wide(Cmp::Ge, false, &value, &trial)?;
        let diff = self.wide(Alu::Sub, &[value.clone(), trial])?;
        let residual = self.choose_pair(ge, &diff, &value)?;
        let next = self.double_pair(&root, ge)?;
        for i in 0..2 {
            self.mov(src[i], src_next[i]);
            self.mov(rem[i], residual[i]);
            self.mov(root[i], next[i]);
        }
        let dec = self.sub(count, one)?;
        self.mov(count, dec);
        self.emit(I::Repeat { test: count });
        let lost = self.word(W::Or, rem[0], rem[1])?;
        let sticky = self.word(W::Ne, lost, ZERO)?;
        let low = self.word(W::Or, root[0], sticky)?;
        self.keep(saved, &[abs, exp, low, root[1]]);
        let val = self.round_double(vec![low, root[1]], exp)?;
        self.keep(saved, &[abs, val[0], val[1]]);
        let inf = self.imm(0x7ff00000)?;
        let invalid = self.compare_wide(Cmp::Gt, false, a, &[ZERO, inf])?;
        let special = self.word(W::Eq, abs, inf)?;
        let nonzero = self.word(W::Or, a[0], abs)?;
        let qnan = self.imm(0x7ff80000)?;
        let val = self.choose_pair(special, &[ZERO, inf], &val)?;
        let val = self.choose_pair(invalid, &[ZERO, qnan], &val)?;
        self.choose_pair(nonzero, &val, a)
    }
}

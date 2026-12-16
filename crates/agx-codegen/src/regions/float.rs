// SPDX-License-Identifier: MIT OR Apache-2.0
//! Floating-point conversions and predicates on IEEE bit representations.
use super::{Emitter, I, Reg, Result, W, Words, ZERO};
use kir::ir::{Alu, Cmp, Scalar};

impl Emitter {
    pub(super) fn integer_to_float(
        &mut self,
        src: Reg,
        width: u32,
        signed: bool,
        dst: Scalar,
    ) -> Result<Words> {
        let value = self.extend(src, width, signed)?;
        let (sign, mag) = if signed {
            let sign_bit = self.imm(1 << 31)?;
            let sign = self.word(W::And, value, sign_bit)?;
            let neg = self.sub(ZERO, value)?;
            (sign, self.select(sign, neg, value)?)
        } else {
            (ZERO, value)
        };
        let zeros = self.clz(mag)?;
        let norm = self.word(W::Shl, mag, zeros)?;
        // Leave the hidden bit in the mantissa. Adding the exponent field
        // folds it in and propagates a carry from rounding automatically.
        let (bias, frac) = if dst == Scalar::F32 {
            (127, 23)
        } else {
            (1023, 52)
        };
        let top = self.imm(bias + 30)?;
        let exp = self.sub(top, zeros)?;
        let shift = self.imm(frac % 32)?;
        let field = self.word(W::Shl, exp, shift)?;
        let count = self.imm(if dst == Scalar::F32 { 8 } else { 11 })?;
        let high = self.word(W::Shr, norm, count)?;
        let (lo, hi) = if dst == Scalar::F32 {
            let one = self.imm(1)?;
            let odd = self.word(W::And, high, one)?;
            let mask = self.imm(255)?;
            let tail = self.word(W::And, norm, mask)?;
            let biased = self.add(tail, odd)?;
            let half = self.imm(128)?;
            let round_up = self.word(W::Ult, half, biased)?;
            (None, self.add(high, round_up)?)
        } else {
            let n = self.imm(21)?;
            (Some(self.word(W::Shl, norm, n)?), high)
        };
        let abs = self.add(field, hi)?;
        let raw = self.word(W::Or, sign, abs)?;
        let result = self.select(value, raw, ZERO)?;
        Ok(lo.into_iter().chain([result]).collect())
    }

    pub(super) fn widen_single(&mut self, a: Reg) -> Result<Words> {
        let sign_bit = self.imm(1 << 31)?;
        let sign = self.word(W::And, a, sign_bit)?;
        let abs = self.word(W::Xor, a, sign)?;
        let n = self.imm(23)?;
        let exp = self.word(W::Shr, abs, n)?;
        let mask = self.imm(0x7f_ffff)?;
        let frac = self.word(W::And, a, mask)?;
        // Renormalize subnormals by moving their top bit to position 23.
        let zeros = self.clz(frac)?;
        let eight = self.imm(8)?;
        let distance = self.sub(zeros, eight)?;
        let shifted = self.word(W::Shl, frac, distance)?;
        let normalized = self.word(W::And, shifted, mask)?;
        let sig = self.select(exp, frac, normalized)?;
        let delta = self.imm(896)?;
        let normal = self.add(exp, delta)?;
        let first = self.imm(897)?;
        let tiny = self.sub(first, distance)?;
        let biased = self.select(exp, normal, tiny)?;
        let shift = self.imm(20)?;
        let field = self.word(W::Shl, biased, shift)?;
        let three = self.imm(3)?;
        let upper = self.word(W::Shr, sig, three)?;
        let value = self.word(W::Or, field, upper)?;
        let or_zero = self.select(abs, value, ZERO)?;
        let infinity = self.imm(0x7f80_0000)?;
        let special = self.word(W::Uge, abs, infinity)?;
        let nan = self.word(W::Ult, infinity, abs)?;
        let inf = self.imm(0x7ff00000)?;
        let hi = self.select(special, inf, or_zero)?;
        let hi = self.word(W::Or, hi, sign)?;
        let qnan = self.imm(0x7ff80000)?;
        let n = self.imm(29)?;
        let lo = self.word(W::Shl, sig, n)?;
        Ok(vec![
            self.select(special, ZERO, lo)?,
            self.select(nan, qnan, hi)?,
        ])
    }

    // Negative encodings decrease as the value increases. Negating the
    // magnitude gives a signed key with the same value for both zeros.
    fn float_key(&mut self, x: Reg, ftz: bool) -> Result<(Reg, Reg)> {
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, x, mask)?;
        let infinity = self.imm(0x7f80_0000)?;
        let nan = self.word(W::Ult, infinity, abs)?;
        let mag = if ftz {
            let normal = self.imm(1 << 23)?;
            let tiny = self.word(W::Ult, abs, normal)?;
            self.select(tiny, ZERO, abs)?
        } else {
            abs
        };
        let negative = self.word(W::Slt, x, ZERO)?;
        let neg = self.sub(ZERO, mag)?;
        Ok((self.select(negative, neg, mag)?, nan))
    }

    pub(super) fn compare_float(&mut self, kind: Cmp, ftz: bool, a: Reg, b: Reg) -> Result<Reg> {
        let (x, nx) = self.float_key(a, ftz)?;
        let (y, ny) = self.float_key(b, ftz)?;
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
        let result = self.compare(cmp, true, x, y)?;
        if cmp == kind {
            self.select(nan, ZERO, result)
        } else {
            self.word(W::Or, nan, result)
        }
    }

    pub(super) fn min_max_float(&mut self, kind: Alu, a: Reg, b: Reg) -> Result<Reg> {
        let (x, nx) = self.float_key(a, false)?;
        let (y, ny) = self.float_key(b, false)?;
        let min = matches!(kind, Alu::Min | Alu::MinNan);
        let choose_a = self.word(W::Slt, x, y)?;
        let unequal = if min {
            self.select(choose_a, a, b)?
        } else {
            self.select(choose_a, b, a)?
        };
        let equal = self.word(W::Eq, x, y)?;
        let tie = self.word(if min { W::Or } else { W::And }, a, b)?;
        let normal = self.select(equal, tie, unequal)?;
        let x_or_normal = self.select(ny, a, normal)?;
        let numeric = self.select(nx, b, x_or_normal)?;
        let propagate = matches!(kind, Alu::MinNan | Alu::MaxNan);
        let nan = self.word(if propagate { W::Or } else { W::And }, nx, ny)?;
        let qnan = self.imm(0x7fc0_0000)?;
        self.select(nan, qnan, numeric)
    }
}

impl Emitter {
    /// Split a nonnegative binary32 into its effective biased exponent and
    /// normalized 24-bit significand, including subnormal operands.
    fn normalize_single(&mut self, abs: Reg) -> Result<(Reg, Reg)> {
        let saved = self.occupied;
        let shift = self.imm(23)?;
        let exponent = self.word(W::Shr, abs, shift)?;
        let mask = self.imm(0x7f_ffff)?;
        let fraction = self.word(W::And, abs, mask)?;
        let hidden = self.imm(1 << 23)?;
        let normal = self.word(W::Or, hidden, fraction)?;
        let zeros = self.clz(fraction)?;
        let eight = self.imm(8)?;
        let distance = self.sub(zeros, eight)?;
        let tiny = self.word(W::Shl, fraction, distance)?;
        let one = self.imm(1)?;
        let low_exp = self.sub(one, distance)?;
        let exp = self.select(exponent, exponent, low_exp)?;
        let mag = self.select(exponent, normal, tiny)?;
        self.keep(saved, &[exp, mag]);
        Ok((exp, mag))
    }

    /// The low two bits are guard and sticky. Shift right with sticky
    /// before rounding so values near the normal boundary round just once.
    pub(super) fn round_single(&mut self, exp: Reg, sig: Reg) -> Result<Reg> {
        let one = self.imm(1)?;
        let normal = self.word(W::MaxS, exp, one)?;
        let distance = self.sub(normal, exp)?;
        let limit = self.imm(32)?;
        let shift = self.word(W::MinU, distance, limit)?;
        let shifted = self.word(W::Shr, sig, shift)?;
        let restored = self.word(W::Shl, shifted, shift)?;
        let lost = self.word(W::Ne, restored, sig)?;
        let value = self.word(W::Or, shifted, lost)?;
        let two = self.imm(2)?;
        let upper = self.word(W::Shr, value, two)?;
        let odd = self.word(W::And, upper, one)?;
        let bias = self.add(one, odd)?;
        let biased = self.add(value, bias)?;
        let rounded = self.word(W::Shr, biased, two)?;
        let adjusted = self.sub(normal, one)?;
        let shift = self.imm(23)?;
        let field = self.word(W::Shl, adjusted, shift)?;
        let raw = self.add(field, rounded)?;
        let inf = self.imm(0x7f80_0000)?;
        self.word(W::MinU, raw, inf)
    }

    /// Generate 24 significant bits plus a guard bit using restoring
    /// division. The remainder provides the sticky bit.
    pub(super) fn divide_single(&mut self, a: Reg, b: Reg) -> Result<Reg> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let x = self.word(W::And, a, mask)?;
        let y = self.word(W::And, b, mask)?;
        let (ex, mx) = self.normalize_single(x)?;
        let (ey, my) = self.normalize_single(y)?;
        let small = self.word(W::Ult, mx, my)?;
        let numerator = self.word(W::Shl, mx, small)?;
        let bias = self.imm(127)?;
        let delta = self.sub(ex, ey)?;
        let exponent = self.add(delta, bias)?;
        let exponent = self.sub(exponent, small)?;
        let rem = self.temp()?;
        self.mov(rem, numerator);
        let q = self.temp()?;
        self.set(q, 0);
        let negative = self.sub(ZERO, my)?;
        self.keep(saved, &[x, y, exponent, rem, q, my, negative]);
        let scratch = self.occupied;
        let count = self.imm(25)?;
        let one = self.imm(1)?;
        self.emit(I::LoopHead);
        {
            let ge = self.word(W::Uge, rem, my)?;
            let sub = self.add(rem, negative)?;
            let r = self.select(ge, sub, rem)?;
            let next = self.add(r, r)?;
            self.mov(rem, next);
            let doubled = self.add(q, q)?;
            let next = self.add(doubled, ge)?;
            self.mov(q, next);
            let dec = self.sub(count, one)?;
            self.mov(count, dec);
            self.emit(I::Repeat { test: count });
            self.occupied = scratch;
        }
        let sticky = self.word(W::Ne, rem, ZERO)?;
        let high = self.add(q, q)?;
        let sig = self.add(high, sticky)?;
        self.keep(saved, &[x, y, exponent, sig]);
        let normal = self.round_single(exponent, sig)?;
        self.keep(saved, &[x, y, normal]);
        let inf = self.imm(0x7f80_0000)?;
        let qnan = self.imm(0x7fc0_0000)?;
        let xi = self.word(W::Eq, x, inf)?;
        let yi = self.word(W::Eq, y, inf)?;
        let xz = self.word(W::Eq, x, ZERO)?;
        let yz = self.word(W::Eq, y, ZERO)?;
        let infinite = self.word(W::Or, xi, yz)?;
        let zero = self.word(W::Or, yi, xz)?;
        let invalid = self.word(W::And, infinite, zero)?;
        let max = self.word(W::MaxU, x, y)?;
        let nan = self.word(W::Ult, inf, max)?;
        let invalid = self.word(W::Or, nan, invalid)?;
        let abs = self.select(infinite, inf, normal)?;
        let abs = self.select(zero, ZERO, abs)?;
        let bit = self.imm(1 << 31)?;
        let sign = self.word(W::Xor, a, b)?;
        let sign = self.word(W::And, sign, bit)?;
        let signed = self.word(W::Or, sign, abs)?;
        self.select(invalid, qnan, signed)
    }

    pub(super) fn sqrt_single(&mut self, a: Reg) -> Result<Reg> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let x = self.word(W::And, a, mask)?;
        let (exp, sig) = self.normalize_single(x)?;
        let bias = self.imm(127)?;
        let biased = self.add(exp, bias)?;
        let one = self.imm(1)?;
        let odd = self.word(W::And, biased, one)?;
        let exp = self.word(W::Shr, biased, one)?;
        let mag = self.word(W::Shl, sig, odd)?;
        let root = self.temp()?;
        let rem = self.temp()?;
        self.set(root, 0);
        self.set(rem, 0);
        let two = self.imm(2)?;
        let negative = self.imm(u32::MAX)?;
        self.keep(saved, &[x, exp, mag, root, rem, one, two, negative]);
        // Consume two bits of (mag << 25) at a time. Extending r to
        // 2r+1 costs (2r+1)^2 - (2r)^2 = 4r+1 from the remainder.
        let scratch = self.occupied;
        // Position the leading bit at bit 31. Shifting in zeroes also
        // handles the last half pair and the fractional tail.
        let shift = self.imm(7)?;
        let source = self.word(W::Shl, mag, shift)?;
        let pos = self.imm(30)?;
        let count = self.imm(25)?;
        self.emit(I::LoopHead);
        {
            let next = self.word(W::Shl, rem, two)?;
            let pair = self.word(W::Shr, source, pos)?;
            let value = self.word(W::Or, next, pair)?;
            let rest = self.word(W::Shl, source, two)?;
            self.mov(source, rest);
            let trial = self.word(W::Shl, root, two)?;
            let trial = self.add(trial, one)?;
            let ge = self.word(W::Uge, value, trial)?;
            let sub = self.mad(negative, trial, value)?;
            let left = self.select(ge, sub, value)?;
            self.mov(rem, left);
            let twice = self.add(root, root)?;
            let next = self.add(twice, ge)?;
            self.mov(root, next);
            let dec = self.sub(count, one)?;
            self.mov(count, dec);
            self.emit(I::Repeat { test: count });
            self.occupied = scratch;
        }
        let sticky = self.word(W::Ne, rem, ZERO)?;
        let high = self.add(root, root)?;
        let sig = self.add(high, sticky)?;
        self.keep(saved, &[x, exp, sig]);
        let normal = self.round_single(exp, sig)?;
        let inf = self.imm(0x7f80_0000)?;
        let invalid = self.word(W::Ult, inf, a)?;
        let special = self.word(W::Eq, x, inf)?;
        let qnan = self.imm(0x7fc0_0000)?;
        let value = self.select(special, inf, normal)?;
        let result = self.select(invalid, qnan, value)?;
        self.select(x, result, a)
    }
}

impl Emitter {
    /// Round binary32 to a saturating integer. Retain the discarded tail
    /// for directed rounding, even for magnitudes smaller than 2^-32.
    pub(super) fn single_to_integer(
        &mut self,
        a: Reg,
        bits: u32,
        signed: bool,
        controls: kir::ir::Float,
    ) -> Result<Reg> {
        use kir::ir::Rounding as R;
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, a, mask)?;
        let neg = self.word(W::Slt, a, ZERO)?;
        let n = self.imm(23)?;
        let exp = self.word(W::Shr, abs, n)?;
        let mask = self.imm(0x7f_ffff)?;
        let frac = self.word(W::And, a, mask)?;
        let hidden = self.imm(1 << 23)?;
        let normal = self.word(W::Or, frac, hidden)?;
        let mant = self.select(exp, normal, if controls.ftz { ZERO } else { frac })?;
        let point = self.imm(150)?;
        let gap = self.sub(point, exp)?;
        let gap = self.word(W::MaxS, gap, ZERO)?;
        let max = self.imm(32)?;
        let gap = self.word(W::MinU, gap, max)?;
        let high = self.word(W::Shr, mant, gap)?;
        let restored = self.word(W::Shl, high, gap)?;
        let tail = self.sub(mant, restored)?;
        let one = self.imm(1)?;
        let up = match controls.round {
            R::Rz => ZERO,
            R::Rp | R::Rm => {
                let inc = if controls.round == R::Rm {
                    neg
                } else {
                    self.word(W::Eq, neg, ZERO)?
                };
                self.select(tail, inc, ZERO)?
            }
            R::Rne | R::Rna => {
                let pos = self.sub(gap, one)?;
                let half = self.word(W::Shl, one, pos)?;
                let tie = self.word(W::Eq, tail, half)?;
                let odd = if controls.round == R::Rne {
                    self.word(W::And, high, one)?
                } else {
                    one
                };
                let more = self.word(W::Ult, half, tail)?;
                let increment = self.select(tie, odd, more)?;
                self.select(gap, increment, ZERO)?
            }
        };
        let rounded = self.add(high, up)?;
        let shift = self.sub(exp, point)?;
        let large = self.word(W::Shl, mant, shift)?;
        let left = self.word(W::Uge, exp, point)?;
        let mag = self.select(left, large, rounded)?;
        self.keep(saved, &[abs, neg, exp, mag]);
        let top = self.imm(159)?;
        let overflow = self.word(W::Uge, exp, top)?;
        let max = if signed {
            let min = self.imm(1 << (bits - 1))?;
            let max = self.imm((1 << (bits - 1)) - 1)?;
            self.select(neg, min, max)?
        } else {
            self.imm(u32::MAX >> (32 - bits))?
        };
        let clamped = self.word(W::MinU, mag, max)?;
        let value = self.select(overflow, max, clamped)?;
        let negative = if signed { self.sub(ZERO, value)? } else { ZERO };
        let value = self.select(neg, negative, value)?;
        let inf = self.imm(0x7f80_0000)?;
        let nan = self.word(W::Ult, inf, abs)?;
        let value = self.select(nan, ZERO, value)?;
        let result = self.extend(value, bits, false)?;
        self.keep(saved, &[result]);
        Ok(result)
    }

    pub(super) fn round_integral(&mut self, a: Reg, controls: kir::ir::Float) -> Result<Reg> {
        let value = self.single_to_integer(a, 32, true, controls)?;
        let rounded = self.integer_to_float(value, 32, true, Scalar::F32)?[0];
        let sign_bit = self.imm(1 << 31)?;
        let sign = self.word(W::And, a, sign_bit)?;
        let mag = self.word(W::Xor, a, sign)?;
        let signed = self.word(W::Or, rounded, sign)?;
        let integral = self.imm(150 << 23)?;
        let large = self.word(W::Uge, mag, integral)?;
        let result = self.select(large, a, signed)?;
        let inf = self.imm(0x7f80_0000)?;
        let nan = self.word(W::Ult, inf, mag)?;
        let canonical = self.imm(0x7fc0_0000)?;
        self.select(nan, canonical, result)
    }
}

impl Emitter {
    pub(super) fn flush_single(&mut self, x: Reg) -> Result<Reg> {
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, x, mask)?;
        let sign = self.word(W::Xor, x, abs)?;
        let threshold = self.imm(0x0080_0000)?;
        let tiny = self.word(W::Ult, abs, threshold)?;
        self.select(tiny, sign, x)
    }
    pub(super) fn saturate_single(&mut self, x: Reg) -> Result<Reg> {
        // Negative encodings, negative zero and NaNs all map to +0.
        let inf = self.imm(0x7f80_0000)?;
        let invalid = self.word(W::Ult, inf, x)?;
        let one = self.imm(0x3f80_0000)?;
        let clamped = self.word(W::MinU, one, x)?;
        self.select(invalid, ZERO, clamped)
    }
}

impl Emitter {
    fn fmadd(&mut self, a: Reg, b: Reg, c: Reg) -> Result<Reg> {
        let dst = self.temp()?;
        self.emit(I::FFma { dst, a, b, c });
        Ok(dst)
    }

    /// Payne-Hanek reduction for binary32. Multiply the 24-bit significand
    /// by floor(2^192 * 2/pi) in little-endian limbs. Retain the quadrant
    /// and 62 fraction bits even when the input is near f32::MAX.
    fn quadrant(&mut self, abs: Reg) -> Result<(Reg, Reg, Reg)> {
        let saved = self.occupied;
        let hidden = self.imm(1 << 23)?;
        let mask = self.imm((1 << 23) - 1)?;
        let frac = self.word(W::And, abs, mask)?;
        let m = self.word(W::Or, frac, hidden)?;
        let mut product = Vec::new();
        let mut carry = ZERO;
        for limb in [
            0x3c439041, 0xdb629599, 0xf534ddc0, 0xfc2757d1, 0x4e441529, 0xa2f9836e,
        ] {
            let k = self.imm(limb)?;
            let low = self.mad(m, k, carry)?;
            let overflow = self.word(W::Ult, low, carry)?;
            let hi = self.mul_high(m, k)?;
            carry = self.add(hi, overflow)?;
            product.push(low);
            self.keep(saved, &product);
            self.occupied |= (1 << m.index) | (1 << carry.index);
        }
        product.push(carry);
        let shift = self.imm(23)?;
        let exp = self.word(W::Shr, abs, shift)?;
        // x = m * 2^(exp-150). Shift by 192 + 150 - 62 - exp.
        let bias = self.imm(280)?;
        let offset = self.sub(bias, exp)?;
        let five = self.imm(5)?;
        let word = self.word(W::Shr, offset, five)?;
        let mask = self.imm(31)?;
        let n = self.word(W::And, offset, mask)?;
        let width = self.imm(32)?;
        let rest = self.sub(width, n)?;
        let mut slice = [product[0], product[1], product[2]];
        let pinned = self.occupied;
        for j in 1..=4 {
            let idx = self.imm(j as u32)?;
            let test = self.word(W::Eq, word, idx)?;
            for i in 0..3 {
                slice[i] = self.select(test, product[j + i], slice[i])?;
            }
            self.keep(pinned, &slice);
        }
        self.keep(saved, &[slice[0], slice[1], slice[2], n, rest]);
        let mut pair = [ZERO; 2];
        for i in 0..2 {
            let lo = self.word(W::Shr, slice[i], n)?;
            let hi = self.word(W::Shl, slice[i + 1], rest)?;
            pair[i] = self.word(W::Or, lo, hi)?;
        }
        let half = self.imm(1 << 29)?;
        let rounded = self.add(pair[1], half)?;
        let shift = self.imm(30)?;
        let q = self.word(W::Shr, rounded, shift)?;
        let base = self.word(W::Shl, q, shift)?;
        pair[1] = self.sub(pair[1], base)?;
        self.keep(saved, &[pair[0], pair[1], q]);
        let fixed = self.wide_to_float(&pair, true, true)?[0];
        let scale = self.imm((std::f32::consts::FRAC_PI_2 / (1u64 << 62) as f32).to_bits())?;
        let r = self.fmadd(fixed, scale, ZERO)?;
        // For |x| <= pi, q is 0, 1 or 2. Subtracting the binary32
        // multiple of pi/2 is exact in this range. Carry the rounding
        // error of the low part into both polynomials.
        self.keep(saved, &[q, r]);
        let quarter = self.imm(std::f32::consts::FRAC_PI_4.to_bits())?;
        let small = self.word(W::Ult, abs, quarter)?;
        let q = self.select(small, ZERO, q)?;
        let pi = self.imm(std::f32::consts::PI.to_bits())?;
        let near = self.word(W::Uge, pi, abs)?;
        let two = self.imm(2)?;
        let twice = self.word(W::Eq, q, two)?;
        let half_pi = self.imm(std::f32::consts::FRAC_PI_2.to_bits())?;
        let high = self.select(twice, pi, half_pi)?;
        // A third term matters for inputs just above a multiple of pi/2.
        let correction = f64::from(std::f32::consts::FRAC_PI_2) - std::f64::consts::FRAC_PI_2;
        let low1 = self.imm((correction as f32).to_bits())?;
        let low2 = self.imm(((2. * correction) as f32).to_bits())?;
        let low = self.select(twice, low2, low1)?;
        let extra = (correction - f64::from(correction as f32)) as f32;
        let extra1 = self.imm(extra.to_bits())?;
        let extra2 = self.imm((2. * extra).to_bits())?;
        let extra = self.select(twice, extra2, extra1)?;
        let minus_one = self.imm((-1f32).to_bits())?;
        let one = self.imm(1f32.to_bits())?;
        let difference = self.fmadd(high, minus_one, abs)?;
        let corrected = self.fmadd(difference, one, low)?;
        let error = self.fmadd(corrected, minus_one, difference)?;
        let tail = self.fmadd(error, one, low)?;
        let tail = self.fmadd(tail, one, extra)?;
        let reduced = self.select(near, corrected, r)?;
        let tail = self.select(near, tail, ZERO)?;
        Ok((
            q,
            self.select(small, abs, reduced)?,
            self.select(small, ZERO, tail)?,
        ))
    }

    fn polynomial(&mut self, rr: Reg, coeffs: &[f32]) -> Result<Reg> {
        let saved = self.occupied;
        let mut p = self.imm(coeffs[0].to_bits())?;
        for &coeff in &coeffs[1..] {
            let c = self.imm(coeff.to_bits())?;
            p = self.fmadd(p, rr, c)?;
            self.keep(saved, &[p]);
        }
        Ok(p)
    }

    /// Range-reduce ex2.approx.f32 to [-1/2, 1/2]. The G13 exp2
    /// instruction can lose two ULPs before cancellation in a caller.
    /// This path uses explicit FMAs, independent of contraction policy.
    pub(super) fn polynomial_exp2(&mut self, x: Reg) -> Result<Reg> {
        let saved = self.occupied;
        let one = self.imm(1f32.to_bits())?;
        let minus_one = self.imm((-1f32).to_bits())?;
        // At this magnitude the spacing is one. The low bits of rounded
        // also encode the signed exponent modulo 512.
        let bias = self.imm(12582912f32.to_bits())?;
        let rounded = self.fmadd(x, one, bias)?;
        let neg_n = self.fmadd(rounded, minus_one, bias)?;
        let r = self.fmadd(x, one, neg_n)?;
        let shift = self.imm(23)?;
        let scale = self.word(W::Shl, rounded, shift)?;
        self.keep(saved, &[one, minus_one, r, scale]);

        // Compensate 1 + r*ln(2) before adding the remaining Taylor
        // terms. The first omitted term is below 2e-10 on this interval.
        let ln2 = std::f64::consts::LN_2;
        let hi = self.imm((ln2 as f32).to_bits())?;
        let lo = self.imm(((ln2 - f64::from(ln2 as f32)) as f32).to_bits())?;
        let linear = self.fmadd(r, hi, one)?;
        let rem = self.fmadd(linear, minus_one, one)?;
        let rem = self.fmadd(r, hi, rem)?;
        let rem = self.fmadd(r, lo, rem)?;
        self.keep(saved, &[one, r, scale, linear, rem]);
        let mut coeffs = [0f32; 8];
        let mut term = ln2;
        for (i, c) in coeffs.iter_mut().rev().enumerate() {
            term *= ln2 / (i + 2) as f64;
            *c = term as f32;
        }
        let p = self.polynomial(r, &coeffs)?;
        let square = self.fmadd(r, r, ZERO)?;
        let tail = self.fmadd(square, p, rem)?;
        let fraction = self.fmadd(tail, one, linear)?;
        let bits = self.add(fraction, scale)?;
        self.keep(saved, &[one, bits]);

        // Subnormal outputs need gradual underflow. Scale into units of
        // 2^-149 and round to an integer using the spacing above 2^23.
        let units = self.imm(149 << 23)?;
        let small = self.add(bits, units)?;
        let magic = self.imm(8388608f32.to_bits())?;
        let rounded = self.fmadd(small, one, magic)?;
        let cancel = self.imm(8388608f32.to_bits().wrapping_neg())?;
        let subnormal = self.add(rounded, cancel)?;
        let low = self.imm((-126f32).to_bits())?;
        let tiny = self.word(W::Ult, low, x)?;
        let result = self.select(tiny, subnormal, bits)?;
        self.keep(saved, &[result]);
        let min = self.imm((-150f32).to_bits())?;
        let underflow = self.word(W::Ult, min, x)?;
        let result = self.select(underflow, ZERO, result)?;
        let max = self.imm(128f32.to_bits() - 1)?;
        let overflow = self.word(W::Slt, max, x)?;
        let inf = self.imm(f32::INFINITY.to_bits())?;
        let result = self.select(overflow, inf, result)?;
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, x, mask)?;
        let nan = self.word(W::Ult, inf, abs)?;
        let qnan = self.imm(0x7fc0_0000)?;
        self.select(nan, qnan, result)
    }

    /// PTX sin.approx/cos.approx. Compensate the leading terms before
    /// rounding. An error in a rotation coefficient can be amplified by
    /// cancellation in the complex arithmetic that follows.
    pub(super) fn trig(&mut self, x: Reg, cos: bool) -> Result<Reg> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let abs = self.word(W::And, x, mask)?;
        let (q, r, tail) = self.quadrant(abs)?;
        self.keep(saved, &[abs, q, r, tail]);
        let one = self.imm(1f32.to_bits())?;
        let minus_one = self.imm((-1f32).to_bits())?;
        let minus_half = self.imm((-0.5f32).to_bits())?;
        let sign = self.imm(1 << 31)?;
        let neg_r = self.word(W::Xor, r, sign)?;
        let rr = self.fmadd(r, r, ZERO)?;
        let neg_err = self.fmadd(neg_r, r, rr)?;
        let cube = self.fmadd(rr, r, ZERO)?;
        let neg_cube = self.word(W::Xor, cube, sign)?;
        let err = self.fmadd(rr, r, neg_cube)?;
        let cube_err = self.fmadd(neg_r, neg_err, err)?;

        // sin(r) = r - r^3/6 + r^5 P(r^2). Recover the low bits lost
        // in the first FMA, including the rounding of -1/6 and r^3.
        let sixth = self.imm((-1f32 / 6.).to_bits())?;
        let low = (-1f64 / 6. - f64::from(-1f32 / 6.)) as f32;
        let low = self.imm(low.to_bits())?;
        let s_hi = self.fmadd(cube, sixth, r)?;
        let rest = self.fmadd(s_hi, minus_one, r)?;
        let rest = self.fmadd(cube, sixth, rest)?;
        let rest = self.fmadd(cube_err, sixth, rest)?;
        let p = self.polynomial(
            rr,
            &[
                1. / 6227020800.,
                -1. / 39916800.,
                1. / 362880.,
                -1. / 5040.,
                1. / 120.,
            ],
        )?;
        let p = self.fmadd(p, rr, low)?;
        let s_lo = self.fmadd(p, cube, rest)?;
        self.keep(
            saved,
            &[
                abs, q, tail, one, minus_one, minus_half, rr, neg_err, s_hi, s_lo,
            ],
        );

        // cos(r) = 1 - r^2/2 + r^4 Q(r^2). Include the residual of r^2.
        let c_hi = self.fmadd(rr, minus_half, one)?;
        let rest = self.fmadd(c_hi, minus_one, one)?;
        let rest = self.fmadd(rr, minus_half, rest)?;
        let half = self.imm(0.5f32.to_bits())?;
        let rest = self.fmadd(neg_err, half, rest)?;
        let p = self.polynomial(
            rr,
            &[
                1. / 479001600.,
                -1. / 3628800.,
                1. / 40320.,
                -1. / 720.,
                1. / 24.,
            ],
        )?;
        let p = self.fmadd(p, rr, ZERO)?;
        let c_lo = self.fmadd(p, rr, rest)?;

        // First-order correction from the reduced angle's low part.
        let s = self.fmadd(s_hi, one, s_lo)?;
        let neg_tail = self.fmadd(tail, minus_one, ZERO)?;
        let c_lo = self.fmadd(s, neg_tail, c_lo)?;
        let c = self.fmadd(c_hi, one, c_lo)?;
        let s_lo = self.fmadd(c, tail, s_lo)?;
        let s = self.fmadd(s_hi, one, s_lo)?;
        self.keep(saved, &[abs, q, s, c]);
        let one = self.imm(1)?;
        let q = if cos { self.add(q, one)? } else { q };
        let odd = self.word(W::And, q, one)?;
        let value = self.select(odd, c, s)?;
        let shift = self.imm(30)?;
        let bits = self.word(W::Shl, q, shift)?;
        let sign_bit = self.imm(1 << 31)?;
        let sign = self.word(W::And, bits, sign_bit)?;
        let sign = if cos {
            sign
        } else {
            let original = self.word(W::And, x, sign_bit)?;
            self.word(W::Xor, sign, original)?
        };
        let mut result = self.word(W::Xor, value, sign)?;
        if !cos {
            let normal = self.imm(f32::MIN_POSITIVE.to_bits())?;
            let subnormal = self.word(W::Ult, abs, normal)?;
            result = self.select(subnormal, x, result)?;
        }
        let infinity = self.imm(0x7f80_0000)?;
        let invalid = self.word(W::Uge, abs, infinity)?;
        let nan = self.imm(0x7fc0_0000)?;
        self.select(invalid, nan, result)
    }
}

impl Emitter {
    /// Round toward zero with gradual underflow. Align the smaller operand
    /// with two extra bits, jamming discarded bits before subtraction.
    pub(super) fn add_rz(&mut self, a: Reg, b: Reg) -> Result<Reg> {
        let saved = self.occupied;
        let mask = self.imm(0x7fff_ffff)?;
        let ax = self.word(W::And, a, mask)?;
        let bx = self.word(W::And, b, mask)?;
        let x = self.word(W::MaxU, ax, bx)?;
        let y = self.word(W::MinU, ax, bx)?;
        let swap = self.word(W::Ult, ax, bx)?;
        let larger = self.select(swap, b, a)?;
        let sign_bit = self.imm(1 << 31)?;
        let sign = self.word(W::And, larger, sign_bit)?;
        let diff = self.word(W::Xor, a, b)?;
        let subtract = self.word(W::And, diff, sign_bit)?;
        self.keep(saved, &[x, y, sign, subtract]);
        let (ex, mx) = self.normalize_single(x)?;
        let (ey, my) = self.normalize_single(y)?;
        let two = self.imm(2)?;
        let lhs = self.word(W::Shl, mx, two)?;
        let rhs = self.word(W::Shl, my, two)?;
        let gap = self.sub(ex, ey)?;
        let limit = self.imm(32)?;
        let n = self.word(W::MinU, gap, limit)?;
        let aligned = self.word(W::Shr, rhs, n)?;
        let restored = self.word(W::Shl, aligned, n)?;
        let lost = self.word(W::Ne, restored, rhs)?;
        let smaller = self.word(W::Or, aligned, lost)?;
        let sum = self.add(lhs, smaller)?;
        let delta = self.sub(lhs, smaller)?;
        let mag = self.select(subtract, delta, sum)?;
        self.keep(saved, &[x, y, sign, subtract, mag, ex]);
        let zeros = self.clz(mag)?;
        let five = self.imm(5)?;
        let shift = self.sub(zeros, five)?;
        let normalized = self.word(W::Shl, mag, shift)?;
        let exp = self.sub(ex, shift)?;
        let base = self.word(W::MaxS, exp, ZERO)?;
        let under = self.sub(base, exp)?;
        let three = self.imm(3)?;
        let n = self.add(under, three)?;
        let mant = self.word(W::Shr, normalized, n)?;
        let shift = self.imm(23)?;
        let field = self.word(W::Shl, base, shift)?;
        let packed = self.add(field, mant)?;
        let max = self.imm(0x7f7f_ffff)?;
        let finite = self.word(W::MinU, packed, max)?;
        let inf = self.imm(0x7f80_0000)?;
        let special = self.word(W::Uge, x, inf)?;
        let val = self.select(special, x, finite)?;
        let signed = self.word(W::Or, val, sign)?;
        let exact_zero = self.select(subtract, ZERO, sign)?;
        let result = self.select(mag, signed, exact_zero)?;
        let nan = self.word(W::Ult, inf, x)?;
        let both_inf = self.word(W::Eq, inf, y)?;
        let invalid = self.select(subtract, both_inf, ZERO)?;
        let invalid = self.word(W::Or, nan, invalid)?;
        let qnan = self.imm(0x7fc0_0000)?;
        self.select(invalid, qnan, result)
    }
}

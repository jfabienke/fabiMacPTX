// SPDX-License-Identifier: MIT OR Apache-2.0
use super::{Emitter, I, Reg, Result, W, Words, ZERO, unsupported};
use kir::ir::{Alu, Cmp, Scalar, Type};

impl Emitter {
    pub(super) fn extend(&mut self, r: Reg, bits: u32, signed: bool) -> Result<Reg> {
        if bits >= 32 {
            return Ok(r);
        }
        if !signed {
            let mask = self.imm((1 << bits) - 1)?;
            return self.word(W::And, r, mask);
        }
        let count = self.imm(32 - bits)?;
        let tmp = self.word(W::Shl, r, count)?;
        self.word(W::Asr, tmp, count)
    }

    pub(super) fn int_cast(
        &mut self,
        src: Scalar,
        dst: Scalar,
        signed: bool,
        value: &[Reg],
    ) -> Result<Words> {
        let lo = self.extend(
            value[0],
            src.bits().min(dst.bits()),
            signed && dst.bits() > src.bits(),
        )?;
        if dst.bits() < 64 {
            return Ok(vec![self.extend(lo, dst.bits(), false)?]);
        }
        let hi = if src.bits() == 64 {
            value[1]
        } else if signed {
            let n = self.imm(31)?;
            self.word(W::Asr, lo, n)?
        } else {
            ZERO
        };
        Ok(vec![lo, hi])
    }

    pub(super) fn high(&mut self, a: Reg, b: Reg, signed: bool) -> Result<Reg> {
        let high = self.mul_high(a, b)?;
        if !signed {
            return Ok(high);
        }
        // Two's-complement correction of the unsigned high product.
        let neg_a = self.word(W::Slt, a, ZERO)?;
        let neg_b = self.word(W::Slt, b, ZERO)?;
        let x = self.select(neg_a, b, ZERO)?;
        let y = self.select(neg_b, a, ZERO)?;
        let correction = self.add(x, y)?;
        self.sub(high, correction)
    }

    pub(super) fn divide(
        &mut self,
        kind: Alu,
        ty: Type,
        signed: bool,
        src: Reg,
        divisor: Reg,
        known: Option<u32>,
    ) -> Result<Reg> {
        let width = match ty {
            Type::Scalar(s) if s.is_int() && s.bits() <= 32 => s.bits(),
            _ => return Err(unsupported("unsupported division width")),
        };
        let rem = kind == Alu::Rem;
        if !signed
            && let Some(n) = known
            && n.is_power_of_two()
        {
            let operand = self.imm(if rem { n - 1 } else { n.trailing_zeros() })?;
            return self.word(if rem { W::And } else { W::Shr }, src, operand);
        }
        let (a, b, negative) = if signed {
            let x = self.extend(src, width, true)?;
            let y = self.extend(divisor, width, true)?;
            let nx = self.word(W::Slt, x, ZERO)?;
            let ny = self.word(W::Slt, y, ZERO)?;
            let ax = self.sub(ZERO, x)?;
            let ay = self.sub(ZERO, y)?;
            let sign = if rem { nx } else { self.word(W::Xor, nx, ny)? };
            (self.select(nx, ax, x)?, self.select(ny, ay, y)?, sign)
        } else {
            (src, divisor, ZERO)
        };
        // Restoring long division. At step n the partial remainder fits
        // in n bits, so the final shift also fits in one 32-bit register.
        let quotient = self.temp()?;
        let residue = self.temp()?;
        self.set(quotient, 0);
        self.set(residue, 0);
        let one = self.imm(1)?;
        let neg_b = self.sub(ZERO, b)?;
        let saved = self.occupied;
        let count = self.imm(width)?;
        self.emit(I::LoopHead);
        {
            let prev = self.sub(count, one)?;
            self.mov(count, prev);
            let bits = self.word(W::Shr, a, count)?;
            let next = self.word(W::And, bits, one)?;
            let doubled = self.add(residue, residue)?;
            let partial = self.add(doubled, next)?;
            let ge = self.word(W::Uge, partial, b)?;
            let diff = self.add(partial, neg_b)?;
            self.emit(I::Word {
                op: W::Select,
                dst: residue,
                a: ge,
                b: diff,
                c: partial,
            });
            if !rem {
                let twice = self.add(quotient, quotient)?;
                self.emit(I::IAdd {
                    dst: quotient,
                    a: crate::Src::Reg(twice),
                    b: crate::Src::Reg(ge),
                });
            }
            self.emit(I::Repeat { test: count });
            self.occupied = saved;
        }
        let mut result = if rem { residue } else { quotient };
        if signed {
            let negative_result = self.sub(ZERO, result)?;
            result = self.select(negative, negative_result, result)?;
        }
        // The KIR interpreter chooses all ones for division by zero and
        // zero for remainder by zero, including signed inputs.
        let fallback = if rem { ZERO } else { self.imm(u32::MAX)? };
        let result = self.select(b, result, fallback)?;
        self.extend(result, width, false)
    }

    /// One restoring step per dividend bit. At iteration n the partial
    /// dividend has at most n bits, so shifting the residue cannot overflow.
    pub(super) fn divide_wide(
        &mut self,
        kind: Alu,
        signed: bool,
        x: &[Reg],
        y: &[Reg],
    ) -> Result<Words> {
        let saved = self.occupied;
        let zero = vec![ZERO, ZERO];
        let rem = kind == Alu::Rem;
        let (a, b, negative) = if signed {
            let nx = self.word(W::Slt, x[1], ZERO)?;
            let ny = self.word(W::Slt, y[1], ZERO)?;
            let ax = self.wide(Alu::Sub, &[zero.clone(), x.to_vec()])?;
            let ay = self.wide(Alu::Sub, &[zero.clone(), y.to_vec()])?;
            let negative = if rem { nx } else { self.word(W::Xor, nx, ny)? };
            (
                self.choose_pair(nx, &ax, x)?,
                self.choose_pair(ny, &ay, y)?,
                negative,
            )
        } else {
            (x.to_vec(), y.to_vec(), ZERO)
        };
        self.keep(saved, &[a[0], a[1], b[0], b[1], negative]);
        let dividend = self.zero_pair()?;
        self.mov(dividend[0], a[0]);
        self.mov(dividend[1], a[1]);
        let residue = self.zero_pair()?;
        let count = self.imm(64)?;
        let one = self.imm(1)?;
        let shift = self.imm(31)?;
        self.emit(I::LoopHead);
        let bit = self.word(W::Shr, dividend[1], shift)?;
        let partial = self.double_pair(&residue, bit)?;
        let ge = self.compare_wide(Cmp::Ge, false, &partial, &b)?;
        let diff = self.wide(Alu::Sub, &[partial.clone(), b.clone()])?;
        let next = self.choose_pair(ge, &diff, &partial)?;
        let quotient = self.double_pair(&dividend, ge)?;
        for i in 0..2 {
            self.mov(residue[i], next[i]);
            self.mov(dividend[i], quotient[i]);
        }
        let dec = self.sub(count, one)?;
        self.mov(count, dec);
        self.emit(I::Repeat { test: count });
        let result = if rem { residue } else { dividend };
        self.keep(saved, &[result[0], result[1], negative]);
        let inverse = self.wide(Alu::Sub, &[zero, result.to_vec()])?;
        let value = self.choose_pair(negative, &inverse, &result)?;
        let nonzero = self.word(W::Or, y[0], y[1])?;
        let fallback = if rem { ZERO } else { self.imm(u32::MAX)? };
        self.choose_pair(nonzero, &value, &[fallback, fallback])
    }

    pub(super) fn compare_wide(
        &mut self,
        kind: Cmp,
        signed: bool,
        x: &[Reg],
        y: &[Reg],
    ) -> Result<Reg> {
        let hi_eq = self.word(W::Eq, x[1], y[1])?;
        let lo = self.compare(kind, false, x[0], y[0])?;
        let hi = self.compare(kind, signed, x[1], y[1])?;
        self.select(hi_eq, lo, hi)
    }

    pub(super) fn wide_shift(
        &mut self,
        left: bool,
        signed: bool,
        x: &[Reg],
        n: Reg,
    ) -> Result<Words> {
        let lo = x[0];
        let hi = x[1];
        let limit = self.imm(64)?;
        let half = self.imm(32)?;
        let n = self.word(W::MinU, n, limit)?;
        let small = self.word(W::Ult, n, half)?;
        let complement = self.sub(half, n)?;
        let residual = self.sub(n, half)?;
        if left {
            let lower = self.word(W::Shl, lo, n)?;
            let upper = self.word(W::Shl, hi, n)?;
            let carry = self.word(W::Shr, lo, complement)?;
            let combined = self.word(W::Or, upper, carry)?;
            let large = self.word(W::Shl, lo, residual)?;
            Ok(vec![lower, self.select(small, combined, large)?])
        } else {
            let op = if signed { W::Asr } else { W::Shr };
            let upper = self.word(op, hi, n)?;
            let lower = self.word(W::Shr, lo, n)?;
            let carry = self.word(W::Shl, hi, complement)?;
            let combined = self.word(W::Or, lower, carry)?;
            let large = self.word(op, hi, residual)?;
            Ok(vec![self.select(small, combined, large)?, upper])
        }
    }
}

impl Emitter {
    pub(super) fn choose_pair(&mut self, pred: Reg, x: &[Reg], y: &[Reg]) -> Result<Words> {
        Ok(vec![
            self.select(pred, x[0], y[0])?,
            self.select(pred, x[1], y[1])?,
        ])
    }

    pub(super) fn narrow(
        &mut self,
        kind: Alu,
        signed: bool,
        bits: u32,
        args: &[Words],
    ) -> Result<Words> {
        // Keep subword results zero-extended. Sign-extend operands only for
        // operations that can observe their high bits. Shift counts are u32.
        let mut widened = args.to_vec();
        if kind == Alu::Abs || signed && matches!(kind, Alu::Min | Alu::Max | Alu::Shr | Alu::MulHi)
        {
            let n = if kind == Alu::Shr { 1 } else { widened.len() };
            for x in &mut widened[..n] {
                x[0] = self.extend(x[0], bits, true)?;
            }
        }
        let value = match kind {
            Alu::MulHi => {
                let product = self.mad(widened[0][0], widened[1][0], ZERO)?;
                let shift = self.imm(bits)?;
                self.word(W::Shr, product, shift)?
            }
            Alu::Brev => {
                let rev = self.word(W::Reverse, args[0][0], args[0][0])?;
                let shift = self.imm(32 - bits)?;
                self.word(W::Shr, rev, shift)?
            }
            _ => self.alu(kind, signed, Type::I32, Some(Type::I32), &widened)?[0],
        };
        Ok(vec![self.extend(value, bits, false)?])
    }

    pub(super) fn clz(&mut self, mut x: Reg) -> Result<Reg> {
        // Smear the leading one through every lower bit, then count zeros.
        for n in [1, 2, 4, 8, 16] {
            let shift = self.imm(n)?;
            let y = self.word(W::Shr, x, shift)?;
            x = self.word(W::Or, x, y)?;
        }
        let inv = self.word(W::Not, x, x)?;
        self.word(W::Popcount, inv, inv)
    }

    pub(super) fn bit_count(&mut self, kind: Alu, x: &[Reg], bits: u32) -> Result<Reg> {
        if kind == Alu::Popc {
            let lo = self.word(W::Popcount, x[0], x[0])?;
            if bits <= 32 {
                return Ok(lo);
            }
            let hi = self.word(W::Popcount, x[1], x[1])?;
            return self.add(lo, hi);
        }
        let lo = self.clz(x[0])?;
        if bits < 32 {
            let extra = self.imm(32 - bits)?;
            return self.sub(lo, extra);
        }
        if bits == 32 {
            return Ok(lo);
        }
        let hi = self.clz(x[1])?;
        let half = self.imm(32)?;
        let total = self.add(lo, half)?;
        self.select(x[1], hi, total)
    }
}

impl Emitter {
    pub(super) fn find_bit(&mut self, kind: Alu, signed: bool, x: &[Reg]) -> Result<Reg> {
        let mut words = x.to_vec();
        if signed {
            let count = self.imm(31)?;
            let sign = self.word(W::Asr, x[x.len() - 1], count)?;
            for w in &mut words {
                *w = self.word(W::Xor, *w, sign)?;
            }
        }
        let bits = 32 * x.len() as u32;
        let zeros = self.bit_count(Alu::Clz, &words, bits)?;
        let top = self.imm(bits - 1)?;
        if kind == Alu::Bfind {
            return self.sub(top, zeros);
        }
        let missing = self.word(W::Ult, top, zeros)?;
        let none = self.imm(u32::MAX)?;
        self.select(missing, none, zeros)
    }

    pub(super) fn field(&mut self, kind: Alu, args: &[Words]) -> Result<Reg> {
        let (start, len) = if kind == Alu::Bfi {
            (args[2][0], args[3][0])
        } else {
            (args[0][0], args[1][0])
        };
        let (start, len) = if kind == Alu::BmskClamp {
            (start, len)
        } else {
            let mask = self.imm(if kind == Alu::Bfi { 255 } else { 31 })?;
            (
                self.word(W::And, start, mask)?,
                self.word(W::And, len, mask)?,
            )
        };
        let limit = self.imm(32)?;
        let start = self.word(W::MinU, start, limit)?;
        let len = self.word(W::MinU, len, limit)?;
        let all = self.imm(u32::MAX)?;
        let above = self.word(W::Shl, all, len)?;
        let ones = self.word(W::Not, above, above)?;
        let mask = self.word(W::Shl, ones, start)?;
        if kind != Alu::Bfi {
            return Ok(mask);
        }
        let shifted = self.word(W::Shl, args[0][0], start)?;
        let diff = self.word(W::Xor, shifted, args[1][0])?;
        let bits = self.word(W::And, diff, mask)?;
        self.word(W::Xor, args[1][0], bits)
    }
}

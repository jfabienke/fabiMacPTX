// SPDX-License-Identifier: MIT OR Apache-2.0
//! Register conversions for values produced by device loads.
use super::{Alu, Cell, Cmp, Data, Kind, Op, Reg, Result, Scalar, State, Type};
use amd_isa::UnaryOp as U;
use kir::ir::Rounding;

impl State<'_> {
    pub(super) fn extend(&mut self, x: Reg, bits: u32, signed: bool) -> Reg {
        let mask = self.imm(u32::MAX >> (32 - bits));
        let lo = self.alu(Alu::And, x, mask);
        if !signed {
            return lo;
        }
        let sign = self.imm(1 << (bits - 1));
        let biased = self.alu(Alu::Xor, lo, sign);
        self.alu(Alu::Sub, biased, sign)
    }
    fn unary(&mut self, op: U, src: Reg) -> Reg {
        self.b.push(Kind::Unary(op), &[src])
    }

    fn rounded(&mut self, x: Reg, round: Rounding) -> Result<Reg> {
        let op = match round {
            Rounding::Rne => U::Round,
            Rounding::Rm => U::Floor,
            Rounding::Rp => U::Ceil,
            Rounding::Rz => U::Trunc,
            Rounding::Rna => return Err("unsupported ties-away rounding".into()),
        };
        Ok(self.unary(op, x))
    }
    fn saturate(&mut self, x: Reg) -> Reg {
        // Negative (including -0) and NaN inputs compare above +infinity
        // when interpreted as unsigned integers.
        let inf = self.imm(f32::INFINITY.to_bits());
        let one = self.imm(1f32.to_bits());
        let zero = self.imm(0);
        let invalid = self.cmp(Cmp::Gt, x, inf);
        let large = self.cmp(Cmp::Gt, x, one);
        let clamped = self.select(large, one, x);
        self.select(invalid, zero, clamped)
    }
    pub(super) fn convert(
        &mut self,
        lanes: &[usize],
        input: &[Cell],
        op: &Op,
        source: Type,
        dest: Scalar,
    ) -> Result<Cell> {
        use Scalar::{F32, F64, I32, I64};
        let (
            Op::Convert {
                from_signed,
                to_signed,
                integral,
                float,
            },
            Type::Scalar(src),
        ) = (op, source)
        else {
            return Err("requires scalar conversion".into());
        };
        if src == F64 && !float.ftz && !float.sat {
            if *integral && dest == F64 {
                let op = match float.round {
                    Rounding::Rne => U::Round64,
                    Rounding::Rm => U::Floor64,
                    Rounding::Rz => U::Trunc64,
                    _ => return Err("unsupported FP64 rounding".into()),
                };
                let pair = self.pair_words(lanes, input)?;
                let x = self.b.push(Kind::Pair, &pair);
                let lo = self.unary(op, x);
                return Ok(Data(lo, Some(self.b.push(Kind::High, &[lo]))));
            }
            if !*integral && dest == I64 && *to_signed && float.round == Rounding::Rz {
                let pair = self.pair_words(lanes, input)?;
                let x = self.b.push(Kind::Pair, &pair);
                return self.truncate_i64(x, pair);
            }
        }
        if float.ftz || (float.sat && dest != F32) || (*integral && src != F32) {
            return Err("unsupported conversion controls".into());
        }
        let mut x = self.word(lanes, input, false)?;
        if *integral || (src == F32 && dest == I32 && float.round != Rounding::Rz) {
            x = self.rounded(x, float.round)?;
        }
        let src = if matches!(src, Scalar::I8 | Scalar::I16) {
            x = self.extend(x, src.bits(), *from_signed);
            I32
        } else {
            src
        };
        if src.is_int() && matches!(dest, Scalar::I8 | Scalar::I16) {
            let r = self.extend(x, dest.bits(), false);
            return Ok(Data(r, None));
        }
        let rne = float.round == Rounding::Rne;
        let y = match (src, dest) {
            (I32, F32) if rne => self.unary(
                if *from_signed {
                    U::I32ToF32
                } else {
                    U::U32ToF32
                },
                x,
            ),
            (I64, F64 | F32) if rne => {
                // Each half converts exactly. Power-of-two scaling is
                // exact as well, so only the final addition rounds.
                let hi = self.word(lanes, input, true)?;
                if dest == F32 {
                    // Above 2^52 keep the low discarded bits as a sticky bit.
                    // This leaves at most 53 significant bits for exact F64
                    // assembly without rounding across an F32 midpoint.
                    let threshold = self.imm(1 << 20);
                    let mut large = self.cmp(Cmp::Ge, hi, threshold);
                    if *from_signed {
                        let top = self.imm(0xfff0_0000);
                        let outside = self.cmp(Cmp::Lt, hi, top);
                        large = self.alu(Alu::And, large, outside);
                    }
                    let mask = self.imm(!4095);
                    let truncated = self.alu(Alu::And, x, mask);
                    let discarded = self.cmp(Cmp::Ne, truncated, x);
                    let count = self.imm(11);
                    let sticky = self.alu(Alu::Shl, discarded, count);
                    let adjusted = self.alu(Alu::Or, truncated, sticky);
                    x = self.select(large, adjusted, x);
                }
                let low = self.unary(U::U32ToF64, x);
                let high = self.unary(
                    if *from_signed {
                        U::I32ToF64
                    } else {
                        U::U32ToF64
                    },
                    hi,
                );
                let scale = 4294967296_f64.to_bits();
                let l = self.imm(scale as u32);
                let h = self.imm((scale >> 32) as u32);
                let factor = self.b.push(Kind::Pair, &[l, h]);
                let pair = self.b.push(Kind::Double(Alu::Fma), &[high, factor, low]);
                if dest == F32 {
                    self.unary(U::F64ToF32, pair)
                } else {
                    pair
                }
            }
            (I32, F64) => self.unary(
                if *from_signed {
                    U::I32ToF64
                } else {
                    U::U32ToF64
                },
                x,
            ),
            (F32, I64) if float.round == Rounding::Rz => {
                let wide = self.unary(U::F32ToF64, x);
                let high = self.b.push(Kind::High, &[wide]);
                if *to_signed {
                    return self.truncate_i64(wide, [wide, high]);
                }
                // Unsigned truncation has exact high and low words since
                // the source contains at most 24 significant bits.
                let zero = self.imm(0);
                let scale = self.imm((2f64.powi(-32).to_bits() >> 32) as u32);
                let inv = self.b.push(Kind::Pair, &[zero, scale]);
                let y = self.b.push(Kind::Double(Alu::Mul), &[wide, inv]);
                let hi = self.unary(U::F64ToU32, y);
                let top = self.unary(U::U32ToF64, hi);
                let scale = self.imm(((-2f64.powi(32)).to_bits() >> 32) as u32);
                let neg = self.b.push(Kind::Pair, &[zero, scale]);
                let rem = self.b.push(Kind::Double(Alu::Fma), &[top, neg, wide]);
                let lo = self.unary(U::F64ToU32, rem);
                return Ok(Data(lo, Some(hi)));
            }
            (F32, I32) => self.unary(if *to_signed { U::F32ToI32 } else { U::F32ToU32 }, x),
            (Scalar::F16, F32) => self.unary(U::F16ToF32, x),
            (F32, Scalar::F16) if rne => self.unary(U::F32ToF16, x),
            (F64, I32) if float.round == Rounding::Rz => {
                let hi = self.word(lanes, input, true)?;
                let pair = self.b.push(Kind::Pair, &[x, hi]);
                self.unary(if *to_signed { U::F64ToI32 } else { U::F64ToU32 }, pair)
            }
            (F32, F64) => self.unary(U::F32ToF64, x),
            (F64, F32) if rne => {
                let hi = self.word(lanes, input, true)?;
                let pair = self.b.push(Kind::Pair, &[x, hi]);
                self.unary(U::F64ToF32, pair)
            }
            (F32, F32) | (I32 | I64, I32) => x,
            (I32, I64) => {
                let z = self.imm(0);
                let high = if *from_signed {
                    let neg = self.b.push(Kind::Compare(Cmp::Lt, true), &[x, z]);
                    let ones = self.imm(u32::MAX);
                    self.select(neg, ones, z)
                } else {
                    z
                };
                return Ok(Data(x, Some(high)));
            }
            _ => return Err(format!("unsupported conversion {src:?} to {dest:?}")),
        };
        let hi = (dest == F64).then(|| self.b.push(Kind::High, &[y]));
        Ok(Data(if float.sat { self.saturate(y) } else { y }, hi))
    }
    // After truncation, floor division by 2^32 gives the signed high
    // word, including for negative integers. Its unsigned remainder fits
    // exactly in binary64. Clamp out-of-range values before returning.
    fn truncate_i64(&mut self, x: Reg, pair: [Reg; 2]) -> Result<Cell> {
        let int = self.unary(U::Trunc64, x);
        let zero = self.imm(0);
        let scale = self.imm((2f64.powi(-32).to_bits() >> 32) as u32);
        let inv = self.b.push(Kind::Pair, &[zero, scale]);
        let scaled = self.b.push(Kind::Double(Alu::Mul), &[int, inv]);
        let floor = self.unary(U::Floor64, scaled);
        let hi = self.unary(U::F64ToI32, floor);
        let factor = self.imm(((-2f64.powi(32)).to_bits() >> 32) as u32);
        let neg = self.b.push(Kind::Pair, &[zero, factor]);
        let rem = self.b.push(Kind::Double(Alu::Fma), &[floor, neg, int]);
        let lo = self.unary(U::F64ToU32, rem);
        let limit = self.imm((2f64.powi(63).to_bits() >> 32) as u32);
        let above = self.double_cmp(Cmp::Ge, pair, [zero, limit])?;
        let bits = self.imm(u32::MAX);
        let lo = self.select(above, bits, lo);
        let min = self.imm(((-2f64.powi(63)).to_bits() >> 32) as u32);
        let below = self.double_cmp(Cmp::Lt, pair, [zero, min])?;
        Ok(Data(self.select(below, zero, lo), Some(hi)))
    }
    pub(super) fn float_unary(&mut self, op: Alu, x: Reg) -> Result<Cell> {
        let reg = match op {
            Alu::Abs => {
                let mask = self.imm(0x7fff_ffff);
                self.alu(Alu::And, x, mask)
            }
            Alu::Sqrt => self.unary(U::Sqrt, x),
            Alu::Rsqrt => self.unary(U::Rsqrt, x),
            Alu::Lg2 => self.unary(U::Log2, x),
            Alu::Ex2 => self.unary(U::Exp2, x),
            _ => return Err("unsupported FP32 unary operation".into()),
        };
        Ok(Data(reg, None))
    }
}

impl State<'_> {
    // Map IEEE encodings to monotone unsigned keys. Min/max need distinct
    // signed zeros, whereas ordinary comparisons identify the two zeros.
    fn float_key(&mut self, x: Reg, merge_zero: bool) -> (Reg, Reg) {
        let max = self.imm(0x7fff_ffff);
        let sign = self.imm(0x8000_0000);
        let inf = self.imm(f32::INFINITY.to_bits());
        let abs = self.alu(Alu::And, x, max);
        let nan = self.cmp(Cmp::Gt, abs, inf);
        let negative = self.cmp(Cmp::Ge, x, sign);
        let positive = self.alu(Alu::Or, x, sign);
        let top = if merge_zero { sign } else { max };
        let neg_key = self.alu(Alu::Sub, top, abs);
        (self.select(negative, neg_key, positive), nan)
    }

    pub(super) fn float_minmax(&mut self, op: Alu, x: Reg, y: Reg) -> Reg {
        let (a, na) = self.float_key(x, false);
        let (b, nb) = self.float_key(y, false);
        let take = self.cmp(
            if matches!(op, Alu::Min | Alu::MinNan) {
                Cmp::Lt
            } else {
                Cmp::Gt
            },
            a,
            b,
        );
        let z = self.select(take, x, y);
        let qnan = self.imm(0x7fc0_0000);
        if matches!(op, Alu::MinNan | Alu::MaxNan) {
            let nan = self.alu(Alu::Or, na, nb);
            self.select(nan, qnan, z)
        } else {
            let z = self.select(nb, x, z);
            let other = self.select(nb, qnan, y);
            self.select(na, other, z)
        }
    }

    pub(super) fn float_cmp(&mut self, cmp: Cmp, x: Reg, y: Reg) -> Reg {
        let (a, na) = self.float_key(x, true);
        let (b, nb) = self.float_key(y, true);
        let nan = self.alu(Alu::Or, na, nb);
        let one = self.imm(1);
        let valid = self.alu(Alu::Xor, nan, one);
        let ord = match cmp {
            Cmp::Nan => return nan,
            Cmp::Num => return valid,
            Cmp::Equ => Cmp::Eq,
            Cmp::Neu => Cmp::Ne,
            Cmp::Ltu => Cmp::Lt,
            Cmp::Gtu => Cmp::Gt,
            Cmp::Geu => Cmp::Ge,
            Cmp::Leu => Cmp::Le,
            op => op,
        };
        let r = self.cmp(ord, a, b);
        if ord == cmp {
            self.alu(Alu::And, r, valid)
        } else {
            self.alu(Alu::Or, r, nan)
        }
    }
}

impl State<'_> {
    // FastTwoSum gives an exact residual for finite sums by adding
    // the larger magnitude first. If rounding went away from zero,
    // take the adjacent encoding toward zero, including overflow.
    pub(super) fn add_rz(&mut self, x: Reg, y: Reg) -> Reg {
        let abs = self.imm(0x7fff_ffff);
        let sign = self.imm(0x8000_0000);
        let inf = self.imm(f32::INFINITY.to_bits());
        let nan = self.imm(0x7fc0_0000);
        let zero = self.imm(0);
        let ax = self.alu(Alu::And, x, abs);
        let ay = self.alu(Alu::And, y, abs);
        let swap = self.cmp(Cmp::Lt, ax, ay);
        let a = self.select(swap, y, x);
        let b = self.select(swap, x, y);
        let sum = self.b.push(Kind::Binary(Alu::Add, true), &[a, b]);
        let neg_a = self.alu(Alu::Xor, a, sign);
        let delta = self.b.push(Kind::Binary(Alu::Add, true), &[sum, neg_a]);
        let neg_delta = self.alu(Alu::Xor, delta, sign);
        let error = self.b.push(Kind::Binary(Alu::Add, true), &[b, neg_delta]);
        let magnitude = self.alu(Alu::And, sum, abs);
        let diff = self.alu(Alu::Xor, sum, error);
        let opposite = self.cmp(Cmp::Ge, diff, sign);
        let error_abs = self.alu(Alu::And, error, abs);
        let nonzero = self.cmp(Cmp::Ne, error_abs, zero);
        let overshoot = self.alu(Alu::And, opposite, nonzero);
        let overflow = self.cmp(Cmp::Eq, magnitude, inf);
        let step = self.alu(Alu::Or, overflow, overshoot);
        let largest = self.select(swap, ay, ax);
        let finite = self.cmp(Cmp::Lt, largest, inf);
        let step = self.alu(Alu::And, step, finite);
        let truncated = self.alu(Alu::Sub, sum, step);
        let unordered = self.cmp(Cmp::Gt, magnitude, inf);
        self.select(unordered, nan, truncated)
    }

    // The binary32 product is exact in binary64. Subtract the rounded
    // fused answer from the larger term first so that even a tiny second
    // term can determine the sign of the residual.
    pub(super) fn fma_down(&mut self, a: Reg, b: Reg, c: Reg) -> Result<Reg> {
        let r = self.b.push(Kind::Fma, &[a, b, c]);
        let x = self.unary(U::F32ToF64, a);
        let y = self.unary(U::F32ToF64, b);
        let p = self.b.push(Kind::Double(Alu::Mul), &[x, y]);
        let z = self.unary(U::F32ToF64, c);
        let ph = self.b.push(Kind::High, &[p]);
        let zh = self.b.push(Kind::High, &[z]);
        let mask = self.imm(0x7fff_ffff);
        let pm = self.alu(Alu::And, ph, mask);
        let zm = self.alu(Alu::And, zh, mask);
        let swap = self.pair_cmp(Cmp::Lt, false, [p, pm], [z, zm])?;
        let mut choose = |a, b, ah, bh| {
            let l = self.select(swap, a, b);
            let h = self.select(swap, ah, bh);
            self.b.push(Kind::Pair, &[l, h])
        };
        let large = choose(z, p, zh, ph);
        let small = choose(p, z, ph, zh);
        let sign = self.imm(0x8000_0000);
        let neg = self.alu(Alu::Xor, r, sign);
        let minus_r = self.unary(U::F32ToF64, neg);
        let delta = self.b.push(Kind::Double(Alu::Add), &[large, minus_r]);
        let diff = self.b.push(Kind::Double(Alu::Add), &[delta, small]);
        let dh = self.b.push(Kind::High, &[diff]);
        let zero = self.imm(0);
        let below = self.double_cmp(Cmp::Lt, [diff, dh], [zero, zero])?;
        let negative = self.cmp(Cmp::Ge, r, sign);
        let up = self.alu(Alu::Add, r, below);
        let down = self.alu(Alu::Sub, r, below);
        let directed = self.select(negative, up, down);
        // Opposite signs cancel to negative zero for downward rounding.
        let exact = self.double_cmp(Cmp::Eq, [diff, dh], [zero, zero])?;
        let pos_zero = self.cmp(Cmp::Eq, r, zero);
        let exact_zero = self.alu(Alu::And, pos_zero, exact);
        let signs = self.alu(Alu::Or, ph, zh);
        let signed_zero = self.alu(Alu::And, signs, sign);
        let result = self.select(exact_zero, signed_zero, directed);
        let mag = self.alu(Alu::And, r, mask);
        let inf = self.imm(f32::INFINITY.to_bits());
        let nan = self.cmp(Cmp::Gt, mag, inf);
        let qnan = self.imm(0x7fc0_0000);
        Ok(self.select(nan, qnan, result))
    }

    // Half products are exact in binary32. Preserve the sticky bit of
    // the following sum with FastTwoSum and round-to-odd before narrowing.
    // This prevents double rounding when a tiny addend breaks a half tie.
    fn half_fma(&mut self, a: Reg, b: Reg, c: Reg) -> Reg {
        let product = self.b.push(Kind::Binary(Alu::Mul, true), &[a, b]);
        let abs = self.imm(0x7fff_ffff);
        let sign = self.imm(0x8000_0000);
        let p_mag = self.alu(Alu::And, product, abs);
        let c_mag = self.alu(Alu::And, c, abs);
        let swap = self.cmp(Cmp::Lt, p_mag, c_mag);
        let large = self.select(swap, c, product);
        let small = self.select(swap, product, c);
        let sum = self.b.push(Kind::Binary(Alu::Add, true), &[large, small]);
        let neg_large = self.alu(Alu::Xor, large, sign);
        let delta = self.b.push(Kind::Binary(Alu::Add, true), &[sum, neg_large]);
        let neg_delta = self.alu(Alu::Xor, delta, sign);
        let error = self
            .b
            .push(Kind::Binary(Alu::Add, true), &[small, neg_delta]);
        let mag = self.alu(Alu::And, error, abs);
        let zero = self.imm(0);
        let inf = self.imm(f32::INFINITY.to_bits());
        let present = self.cmp(Cmp::Ne, mag, zero);
        let finite = self.cmp(Cmp::Lt, mag, inf);
        let sticky = self.alu(Alu::And, present, finite);
        let one = self.imm(1);
        let odd = self.alu(Alu::And, sum, one);
        let even = self.alu(Alu::Xor, odd, one);
        let step = self.alu(Alu::And, sticky, even);
        let diff = self.alu(Alu::Xor, error, sum);
        let reduce = self.cmp(Cmp::Ge, diff, sign);
        let up = self.alu(Alu::Add, sum, step);
        let down = self.alu(Alu::Sub, sum, step);
        self.select(reduce, down, up)
    }

    pub(super) fn packed_half(
        &mut self,
        op: Alu,
        lanes: &[usize],
        args: &[Vec<Cell>],
    ) -> Result<Cell> {
        let mut words = [0; 3];
        for (reg, column) in words.iter_mut().zip(args) {
            *reg = self.word(lanes, column, false)?;
        }
        let shift = self.imm(16);
        let mut out = self.imm(0);
        for high in [false, true] {
            let mut values = [0; 3];
            for j in 0..args.len() {
                let x = if high {
                    self.alu(Alu::Shr, words[j], shift)
                } else {
                    words[j]
                };
                values[j] = self.unary(U::F16ToF32, x);
            }
            let acc = if op == Alu::Fma {
                self.half_fma(values[0], values[1], values[2])
            } else {
                self.b.push(Kind::Binary(op, true), &values[..2])
            };
            let half = self.unary(U::F32ToF16, acc);
            let aligned = if high {
                self.alu(Alu::Shl, half, shift)
            } else {
                self.extend(half, 16, false)
            };
            out = self.alu(Alu::Or, out, aligned);
        }
        Ok(Data(out, None))
    }

    // Flush subnormal arguments and results independently of the kernel's
    // denormal mode. Preserve the sign, including for negative subnormals.
    fn flush(&mut self, hi: Reg, double: bool) -> (Reg, Reg) {
        let mask = self.imm(0x7fff_ffff);
        let sign = self.imm(0x8000_0000);
        let min = self.imm(if double { 1 << 20 } else { 1 << 23 });
        let mag = self.alu(Alu::And, hi, mask);
        let signed_zero = self.alu(Alu::And, hi, sign);
        let tiny = self.cmp(Cmp::Lt, mag, min);
        (self.select(tiny, signed_zero, hi), tiny)
    }

    fn flush_pair(&mut self, [lo, hi]: [Reg; 2]) -> [Reg; 2] {
        let (hi, tiny) = self.flush(hi, true);
        let zero = self.imm(0);
        [self.select(tiny, zero, lo), hi]
    }

    pub(super) fn ftz_alu(
        &mut self,
        op: Alu,
        scalar: Scalar,
        lanes: &[usize],
        args: &[Vec<Cell>],
    ) -> Result<Cell> {
        if scalar == Scalar::F64 && op == Alu::Div {
            let x = self.pair_words(lanes, &args[0])?;
            let y = self.pair_words(lanes, &args[1])?;
            let a = self.flush_pair(x);
            let b = self.flush_pair(y);
            let Data(lo, Some(hi)) = self.div_f64(a, b)? else {
                return Err("expected double result".into());
            };
            let [lo, hi] = self.flush_pair([lo, hi]);
            return Ok(Data(lo, Some(hi)));
        }
        if scalar != Scalar::F32 {
            return Err("unsupported FTZ format".into());
        }
        let x = self.word(lanes, &args[0], false)?;
        let a = self.flush(x, false).0;
        let result = if op == Alu::Div {
            let y = self.word(lanes, &args[1], false)?;
            let b = self.flush(y, false).0;
            self.div_f32(a, b)
        } else {
            self.unary(U::Exp2, a)
        };
        Ok(Data(self.flush(result, false).0, None))
    }

    /// All finite binary32 quotients, including those that underflow or
    /// overflow at conversion, are within the normal binary64 range.
    /// Refine the estimate with one fused residual before rounding to f32.
    pub(super) fn div_f32(&mut self, x: Reg, y: Reg) -> Reg {
        let zero = self.imm(0);
        let sign_bit = self.imm(1 << 31);
        let mask = self.imm(0x7fff_ffff);
        let inf = self.imm(f32::INFINITY.to_bits());
        let nan = self.imm(0x7fc0_0000);
        let signs = self.alu(Alu::Xor, x, y);
        let sign = self.alu(Alu::And, signs, sign_bit);
        let a = self.alu(Alu::And, x, mask);
        let b = self.alu(Alu::And, y, mask);
        let neg_b = self.alu(Alu::Or, b, sign_bit);
        let numerator = self.unary(U::F32ToF64, a);
        let denominator = self.unary(U::F32ToF64, b);
        let negative = self.unary(U::F32ToF64, neg_b);
        let reciprocal = self.unary(U::RcpF64, denominator);
        let guess = self
            .b
            .push(Kind::Double(Alu::Mul), &[numerator, reciprocal]);
        let residual = self
            .b
            .push(Kind::Double(Alu::Fma), &[negative, guess, numerator]);
        let refined = self
            .b
            .push(Kind::Double(Alu::Fma), &[residual, reciprocal, guess]);
        let value = self.unary(U::F64ToF32, refined);
        let a_inf = self.cmp(Cmp::Eq, a, inf);
        let b_inf = self.cmp(Cmp::Eq, b, inf);
        let az = self.cmp(Cmp::Eq, a, zero);
        let bz = self.cmp(Cmp::Eq, b, zero);
        let infinite = self.alu(Alu::Or, a_inf, bz);
        let empty = self.alu(Alu::Or, az, b_inf);
        let finite = self.select(empty, zero, value);
        let magnitude = self.select(infinite, inf, finite);
        let signed = self.alu(Alu::Or, magnitude, sign);
        let an = self.cmp(Cmp::Gt, a, inf);
        let bn = self.cmp(Cmp::Gt, b, inf);
        let unordered = self.alu(Alu::Or, an, bn);
        let indeterminate = self.alu(Alu::And, infinite, empty);
        let invalid = self.alu(Alu::Or, unordered, indeterminate);
        self.select(invalid, nan, signed)
    }
}

impl State<'_> {
    // Normalize signed zeros, then reverse both words for negative values.
    // The pair is ordered lexicographically with the high word first.
    fn double_key(&mut self, [lo, hi]: [Reg; 2], merge_zero: bool) -> Result<([Reg; 2], Reg)> {
        let zero = self.imm(0);
        let all = self.imm(u32::MAX);
        let sign = self.imm(0x80000000);
        let mask = self.imm(0x7fffffff);
        let inf = self.imm(0x7ff00000);
        let mag = self.alu(Alu::And, hi, mask);
        let nan = self.pair_cmp(Cmp::Gt, false, [lo, mag], [zero, inf])?;
        let bits = self.alu(Alu::Or, lo, mag);
        let nonzero = self.cmp(Cmp::Ne, bits, zero);
        let high = if merge_zero {
            self.select(nonzero, hi, zero)
        } else {
            hi
        };
        let neg = self.cmp(Cmp::Ge, high, sign);
        let top = self.select(neg, all, sign);
        let low = self.select(neg, all, zero);
        Ok((
            [self.alu(Alu::Xor, lo, low), self.alu(Alu::Xor, high, top)],
            nan,
        ))
    }
    pub(super) fn double_minmax(&mut self, op: Alu, x: [Reg; 2], y: [Reg; 2]) -> Result<Cell> {
        let (a, na) = self.double_key(x, false)?;
        let (b, nb) = self.double_key(y, false)?;
        let order = if matches!(op, Alu::Min | Alu::MinNan) {
            Cmp::Lt
        } else {
            Cmp::Gt
        };
        let take = self.pair_cmp(order, false, a, b)?;
        let nan = if matches!(op, Alu::MinNan | Alu::MaxNan) {
            self.alu(Alu::Or, na, nb)
        } else {
            self.alu(Alu::And, na, nb)
        };
        let take = self.alu(Alu::Or, take, nb);
        let zero = self.imm(0);
        let take = self.select(na, zero, take);
        let qnan = self.imm(0x7ff80000);
        let lo = self.select(take, x[0], y[0]);
        let hi = self.select(take, x[1], y[1]);
        Ok(Data(
            self.select(nan, zero, lo),
            Some(self.select(nan, qnan, hi)),
        ))
    }
    pub(super) fn double_cmp(&mut self, cmp: Cmp, x: [Reg; 2], y: [Reg; 2]) -> Result<Reg> {
        let (a, na) = self.double_key(x, true)?;
        let (b, nb) = self.double_key(y, true)?;
        let nan = self.alu(Alu::Or, na, nb);
        let one = self.imm(1);
        let valid = self.alu(Alu::Xor, nan, one);
        let ord = match cmp {
            Cmp::Nan => return Ok(nan),
            Cmp::Num => return Ok(valid),
            Cmp::Equ => Cmp::Eq,
            Cmp::Neu => Cmp::Ne,
            Cmp::Ltu => Cmp::Lt,
            Cmp::Gtu => Cmp::Gt,
            Cmp::Geu => Cmp::Ge,
            Cmp::Leu => Cmp::Le,
            op => op,
        };
        let r = self.pair_cmp(ord, false, a, b)?;
        Ok(if ord == cmp {
            self.alu(Alu::And, r, valid)
        } else {
            self.alu(Alu::Or, r, nan)
        })
    }
}

impl State<'_> {
    fn fp64_const(&mut self, value: f64) -> Reg {
        let bits = value.to_bits();
        let lo = self.imm(bits as u32);
        let hi = self.imm((bits >> 32) as u32);
        self.b.push(Kind::Pair, &[lo, hi])
    }

    // Taylor expansion on the reduced interval [-pi/4, pi/4]. Use FMA
    // throughout and narrow only once, after choosing the quadrant.
    fn trig_poly(&mut self, square: Reg, odd: bool) -> Reg {
        let mut p = self.fp64_const(0.);
        for n in (0..=8).rev() {
            let power = 2 * n + usize::from(odd);
            let f = (1..=power).fold(1., |acc, k| acc * k as f64);
            let coeff = self.fp64_const(if n % 2 == 0 { 1. / f } else { -1. / f });
            p = self.b.push(Kind::Double(Alu::Fma), &[p, square, coeff]);
        }
        p
    }

    pub(super) fn trig(&mut self, lanes: &[usize], x: Reg, op: Alu) -> Result<Cell> {
        if self.spec.serial || self.spec.log.is_some() || self.spec.affine_grid {
            return Err("unsupported checked trigonometric schedule".into());
        }
        let sign = self.imm(1 << 31);
        let mag_bits = self.imm(0x7fff_ffff);
        let mag = self.alu(Alu::And, x, mag_bits);
        let bound = self.imm(1_048_576f32.to_bits());
        let inf = self.imm(f32::INFINITY.to_bits());
        let big = self.cmp(Cmp::Gt, mag, bound);
        let finite = self.cmp(Cmp::Lt, mag, inf);
        let mut failed = self.alu(Alu::And, big, finite);
        if let Some(active) = self.mem_predicate(lanes)? {
            failed = self.alu(Alu::And, failed, active);
        }
        self.fault = Some(if let Some(prev) = self.fault {
            self.alu(Alu::Or, prev, failed)
        } else {
            failed
        });

        let input = self.unary(U::F32ToF64, x);
        let scale = self.fp64_const(std::f64::consts::FRAC_2_PI);
        let turns = self.b.push(Kind::Double(Alu::Mul), &[input, scale]);
        let n = self.unary(U::Round64, turns);
        let q = self.unary(U::F64ToI32, n);
        let hi = self.fp64_const(-std::f64::consts::FRAC_PI_2);
        // Low part of pi/2 beyond the nearest binary64 value.
        let lo = self.fp64_const(-6.123_233_995_736_766e-17);
        let r = self.b.push(Kind::Double(Alu::Fma), &[n, hi, input]);
        let r = self.b.push(Kind::Double(Alu::Fma), &[n, lo, r]);
        let t = self.b.push(Kind::Double(Alu::Mul), &[r, r]);
        let p = self.trig_poly(t, true);
        let sine = self.b.push(Kind::Double(Alu::Mul), &[p, r]);
        let sine = self.unary(U::F64ToF32, sine);
        let cosine = self.trig_poly(t, false);
        let cosine = self.unary(U::F64ToF32, cosine);
        let one = self.imm(1);
        let q = if op == Alu::Cos {
            self.alu(Alu::Add, q, one)
        } else {
            q
        };
        let swap = self.alu(Alu::And, q, one);
        let v = self.select(swap, cosine, sine);
        let shift = self.imm(30);
        let bits = self.alu(Alu::Shl, q, shift);
        let flip = self.alu(Alu::And, bits, sign);
        let mut v = self.alu(Alu::Xor, v, flip);
        if op == Alu::Sin {
            let zero = self.imm(0);
            let is_zero = self.cmp(Cmp::Eq, mag, zero);
            v = self.select(is_zero, x, v);
        }
        let nan = self.imm(0x7fc0_0000);
        Ok(Data(self.select(finite, v, nan), None))
    }
}

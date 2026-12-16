//! Binary floating-point operations with explicit rounding and gradual underflow.

use std::cmp::Ordering;

use crate::ir::{Alu, Float, Rounding, Scalar};

#[derive(Clone, Copy)]
struct Format {
    frac: u32,
    exp: u32,
    bias: i32,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Underflow {
    Gradual,
    FlushBeforeRounding,
}

impl From<Scalar> for Format {
    fn from(ty: Scalar) -> Self {
        match ty {
            Scalar::F16 => Self {
                frac: 10,
                exp: 5,
                bias: 15,
            },
            Scalar::Bf16 => Self {
                frac: 7,
                exp: 8,
                bias: 127,
            },
            Scalar::F32 => Self {
                frac: 23,
                exp: 8,
                bias: 127,
            },
            Scalar::F64 => Self {
                frac: 52,
                exp: 11,
                bias: 1023,
            },
            _ => unreachable!("floating-point operation requires a float type"),
        }
    }
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Class {
    Finite,
    Inf,
    Nan,
}

#[derive(Clone, Copy)]
struct Number {
    negative: bool,
    class: Class,
    sig: u128,
    exp: i32,
}

impl Number {
    fn finite(negative: bool, sig: u128, exp: i32) -> Self {
        Self {
            negative,
            class: Class::Finite,
            sig,
            exp,
        }
    }

    fn zero(self) -> bool {
        self.class == Class::Finite && self.sig == 0
    }

    fn negate(mut self) -> Self {
        self.negative = !self.negative;
        self
    }
}

impl Format {
    fn sign(self) -> u64 {
        1 << (self.exp + self.frac)
    }

    fn exp_mask(self) -> u64 {
        ((1 << self.exp) - 1) << self.frac
    }

    fn infinity(self, negative: bool) -> u64 {
        self.exp_mask() | if negative { self.sign() } else { 0 }
    }

    fn nan(self) -> u64 {
        self.exp_mask() | (1 << (self.frac - 1))
    }

    fn one(self) -> u64 {
        (self.bias as u64) << self.frac
    }

    fn flush(self, raw: u64) -> u64 {
        if raw & self.exp_mask() == 0 {
            raw & self.sign()
        } else {
            raw
        }
    }

    fn decode(self, raw: u64) -> Number {
        let exponent = ((raw & self.exp_mask()) >> self.frac) as i32;
        let fraction = u128::from(raw & ((1 << self.frac) - 1));
        let negative = raw & self.sign() != 0;
        if raw & self.exp_mask() == self.exp_mask() {
            let class = if fraction == 0 {
                Class::Inf
            } else {
                Class::Nan
            };
            return Number {
                negative,
                class,
                sig: 0,
                exp: 0,
            };
        }
        let hidden = if exponent == 0 { 0 } else { 1 << self.frac };
        Number::finite(
            negative,
            hidden | fraction,
            exponent.max(1) - self.bias - self.frac as i32,
        )
    }

    fn pack(
        self,
        negative: bool,
        magnitude: &Magnitude,
        exp: i32,
        mode: Rounding,
        underflow: Underflow,
    ) -> u64 {
        let sign = if negative { self.sign() } else { 0 };
        let bits = magnitude.bits();
        if bits == 0 {
            return sign;
        }

        let min_exp = 1 - self.bias;
        let top_bit_exp = exp + bits as i32 - 1;
        if underflow == Underflow::FlushBeforeRounding && top_bit_exp < min_exp {
            return sign;
        }
        let mut top = top_bit_exp.max(min_exp);
        let shift = top - self.frac as i32 - exp;
        let mut fraction = magnitude.round(shift, mode, negative);
        let implicit = 1 << self.frac;
        if fraction >= implicit << 1 {
            fraction >>= 1;
            top += 1;
        }
        let overflow = match mode {
            Rounding::Rne | Rounding::Rna => true,
            Rounding::Rz => false,
            Rounding::Rp => !negative,
            Rounding::Rm => negative,
        };
        if top > self.bias {
            return sign | (self.exp_mask() - u64::from(!overflow));
        }
        let exponent = if fraction < implicit {
            0
        } else {
            (top + self.bias) as u64
        };
        sign | (exponent << self.frac) | (fraction as u64 & (implicit as u64 - 1))
    }

    fn encode(self, value: Number, mode: Rounding) -> u64 {
        self.encode_with_underflow(value, mode, Underflow::Gradual)
    }

    fn encode_with_underflow(self, value: Number, mode: Rounding, underflow: Underflow) -> u64 {
        match value.class {
            Class::Inf => self.infinity(value.negative),
            Class::Nan => self.nan(),
            Class::Finite => self.pack(
                value.negative,
                &Magnitude::shifted(value.sig, 0),
                value.exp,
                mode,
                underflow,
            ),
        }
    }

    fn saturate(self, raw: u64) -> u64 {
        let value = self.decode(raw);
        if value.negative || value.class == Class::Nan {
            0
        } else {
            raw.min(self.one())
        }
    }
}

// Exact significands in little-endian limbs. Alignment for a binary64 FMA is
// the widest operation here, even when the addend nearly cancels the product.
struct Magnitude(Vec<u64>);

impl Magnitude {
    fn shifted(sig: u128, shift: u32) -> Self {
        if sig == 0 {
            return Self(Vec::new());
        }
        let mut limbs = vec![0; (shift / 64) as usize];
        let bit = shift % 64;
        let low = sig as u64;
        let high = (sig >> 64) as u64;
        limbs.push(low << bit);
        limbs.push((high << bit) | if bit == 0 { 0 } else { low >> (64 - bit) });
        if bit != 0 {
            limbs.push(high >> (64 - bit));
        }
        Self::trim(limbs)
    }

    fn trim(mut words: Vec<u64>) -> Self {
        words.truncate(
            words
                .iter()
                .rposition(|word| *word != 0)
                .map_or(0, |i| i + 1),
        );
        Self(words)
    }

    fn bits(&self) -> u32 {
        self.0
            .last()
            .map_or(0, |last| (self.0.len() * 64) as u32 - last.leading_zeros())
    }

    fn cmp(&self, other: &Self) -> Ordering {
        self.0
            .len()
            .cmp(&other.0.len())
            .then_with(|| self.0.iter().rev().cmp(other.0.iter().rev()))
    }

    fn add(&self, other: &Self) -> Self {
        let len = self.0.len().max(other.0.len());
        let mut words = Vec::with_capacity(len + 1);
        let mut carry = 0;
        for index in 0..len {
            let sum = u128::from(self.word(index)) + u128::from(other.word(index)) + carry;
            words.push(sum as u64);
            carry = sum >> 64;
        }
        if carry != 0 {
            words.push(carry as u64);
        }
        Self(words)
    }

    fn subtract(&self, smaller: &Self) -> Self {
        let mut borrow = false;
        let words = self
            .0
            .iter()
            .enumerate()
            .map(|(index, a)| {
                let (diff, first) = a.overflowing_sub(smaller.word(index));
                let (diff, second) = diff.overflowing_sub(u64::from(borrow));
                borrow = first || second;
                diff
            })
            .collect();
        Self::trim(words)
    }

    fn word(&self, index: usize) -> u64 {
        self.0.get(index).copied().unwrap_or(0)
    }

    fn bit(&self, bit: u32) -> bool {
        self.word((bit / 64) as usize) & (1 << (bit % 64)) != 0
    }

    fn below(&self, bits: u32) -> bool {
        let index = (bits / 64) as usize;
        self.0.iter().take(index).any(|word| *word != 0)
            || self.word(index) & ((1 << (bits % 64)) - 1) != 0
    }

    fn shifted_word(&self, shift: u32) -> u64 {
        let word = (shift / 64) as usize;
        let bit = shift % 64;
        let lo = self.word(word) >> bit;
        if bit == 0 {
            lo
        } else {
            lo | (self.word(word + 1) << (64 - bit))
        }
    }

    fn round(&self, shift: i32, mode: Rounding, negative: bool) -> u128 {
        if shift <= 0 {
            let bits = u128::from(self.word(0)) | (u128::from(self.word(1)) << 64);
            return bits << shift.unsigned_abs();
        }
        let shift = shift as u32;
        let kept = u128::from(self.shifted_word(shift))
            | (u128::from(self.shifted_word(shift + 64)) << 64);
        let half = self.bit(shift - 1);
        let sticky = self.below(shift - 1);
        let increment = match mode {
            Rounding::Rne => half && (sticky || kept & 1 != 0),
            Rounding::Rna => half,
            Rounding::Rz => false,
            Rounding::Rp => !negative && (half || sticky),
            Rounding::Rm => negative && (half || sticky),
        };
        kept + u128::from(increment)
    }
}

fn add(format: Format, a: Number, b: Number, mode: Rounding, underflow: Underflow) -> u64 {
    if a.class == Class::Nan || b.class == Class::Nan {
        return format.nan();
    }
    if a.class == Class::Inf || b.class == Class::Inf {
        return if a.class == b.class && a.negative != b.negative {
            format.nan()
        } else {
            format.infinity(if a.class == Class::Inf {
                a.negative
            } else {
                b.negative
            })
        };
    }

    let exp = a.exp.min(b.exp);
    let lhs = Magnitude::shifted(a.sig, (a.exp - exp) as u32);
    let rhs = Magnitude::shifted(b.sig, (b.exp - exp) as u32);
    let (negative, exact) = if a.negative == b.negative {
        (a.negative, lhs.add(&rhs))
    } else {
        match lhs.cmp(&rhs) {
            Ordering::Greater => (a.negative, lhs.subtract(&rhs)),
            Ordering::Less => (b.negative, rhs.subtract(&lhs)),
            Ordering::Equal => (mode == Rounding::Rm, Magnitude(Vec::new())),
        }
    };
    format.pack(negative, &exact, exp, mode, underflow)
}

fn multiply(a: Number, b: Number) -> Number {
    let negative = a.negative != b.negative;
    let class = match (a.class, b.class) {
        (Class::Nan, _) | (_, Class::Nan) => Class::Nan,
        (Class::Inf, _) | (_, Class::Inf) if a.zero() || b.zero() => Class::Nan,
        (Class::Inf, _) | (_, Class::Inf) => Class::Inf,
        _ => Class::Finite,
    };
    Number {
        negative,
        class,
        sig: a.sig * b.sig,
        exp: a.exp + b.exp,
    }
}

fn divide(format: Format, a: Number, b: Number, mode: Rounding) -> u64 {
    let negative = a.negative != b.negative;
    if a.class == Class::Nan
        || b.class == Class::Nan
        || a.class == Class::Inf && b.class == Class::Inf
        || a.zero() && b.zero()
    {
        return format.nan();
    }
    if a.class == Class::Inf || b.zero() {
        return format.infinity(negative);
    }
    if a.zero() || b.class == Class::Inf {
        return if negative { format.sign() } else { 0 };
    }
    let shift = 64 + a.sig.leading_zeros() - b.sig.leading_zeros();
    let dividend = a.sig << shift;
    let quotient = (dividend / b.sig) | u128::from(!dividend.is_multiple_of(b.sig));
    format.encode(
        Number::finite(negative, quotient, a.exp - b.exp - shift as i32),
        mode,
    )
}

fn sqrt(format: Format, value: Number, mode: Rounding) -> u64 {
    if value.zero() {
        return format.encode(value, mode);
    }
    if value.negative || value.class == Class::Nan {
        return format.nan();
    }
    if value.class == Class::Inf {
        return format.infinity(false);
    }
    let shift = (value.sig.leading_zeros() & !1) - ((value.exp & 1) as u32);
    let radicand = value.sig << shift;
    let root = radicand.isqrt();
    let sticky = u128::from(root * root != radicand);
    format.encode(
        Number::finite(false, root | sticky, (value.exp - shift as i32) / 2),
        mode,
    )
}

pub(crate) fn compare(ty: Scalar, mut a: u64, mut b: u64, ftz: bool) -> Option<Ordering> {
    let format = Format::from(ty);
    if ftz {
        a = format.flush(a);
        b = format.flush(b);
    }
    let lhs = format.decode(a);
    let rhs = format.decode(b);
    if lhs.class == Class::Nan || rhs.class == Class::Nan {
        None
    } else if lhs.zero() && rhs.zero() {
        Some(Ordering::Equal)
    } else if lhs.negative != rhs.negative {
        Some(if lhs.negative {
            Ordering::Less
        } else {
            Ordering::Greater
        })
    } else {
        Some(if lhs.negative { b.cmp(&a) } else { a.cmp(&b) })
    }
}

pub(crate) fn arithmetic(ty: Scalar, kind: Alu, args: &[u64], controls: Float) -> u64 {
    let format = Format::from(ty);
    let raw = |index| {
        let bits = args.get(index).copied().unwrap_or(0);
        if controls.ftz {
            format.flush(bits)
        } else {
            bits
        }
    };
    let a = format.decode(raw(0));
    let b = format.decode(raw(1));
    let mode = controls.round;
    let result = match kind {
        Alu::Add => add(format, a, b, mode, Underflow::Gradual),
        Alu::Sub => add(format, a, b.negate(), mode, Underflow::Gradual),
        Alu::Mul => format.encode(multiply(a, b), mode),
        Alu::Fma => add(
            format,
            multiply(a, b),
            format.decode(raw(2)),
            mode,
            Underflow::Gradual,
        ),
        Alu::Div => divide(format, a, b, mode),
        Alu::Sqrt => sqrt(format, a, mode),
        Alu::Neg => raw(0) ^ format.sign(),
        Alu::Abs => raw(0) & !format.sign(),
        Alu::CopySign => (raw(0) & format.sign()) | (raw(1) & !format.sign()),
        Alu::Min | Alu::Max | Alu::MinNan | Alu::MaxNan => {
            let min = matches!(kind, Alu::Min | Alu::MinNan);
            let propagate_nan = matches!(kind, Alu::MinNan | Alu::MaxNan);
            if propagate_nan && (a.class == Class::Nan || b.class == Class::Nan) {
                format.nan()
            } else if a.class == Class::Nan {
                if b.class == Class::Nan {
                    format.nan()
                } else {
                    raw(1)
                }
            } else if b.class == Class::Nan {
                raw(0)
            } else if a.zero() && b.zero() {
                if min {
                    raw(0) | raw(1)
                } else {
                    raw(0) & raw(1)
                }
            } else if compare(ty, raw(0), raw(1), false) == Some(Ordering::Less) {
                if min { raw(0) } else { raw(1) }
            } else if min {
                raw(1)
            } else {
                raw(0)
            }
        }
        Alu::Ex2 | Alu::Rsqrt | Alu::Lg2 | Alu::Sin | Alu::Cos | Alu::Tanh => {
            // Evaluate in f64 and round once to the PTX result format.
            let input = f64::from_bits(Format::from(Scalar::F64).encode(a, Rounding::Rne));
            let result = match kind {
                Alu::Ex2 => input.exp2(),
                Alu::Rsqrt => input.sqrt().recip(),
                Alu::Lg2 => input.log2(),
                Alu::Sin => input.sin(),
                Alu::Cos => input.cos(),
                Alu::Tanh => input.tanh(),
                _ => unreachable!("verified approximate operation"),
            };
            format.encode(Format::from(Scalar::F64).decode(result.to_bits()), mode)
        }
        _ => unreachable!("verified floating-point operation"),
    };
    let result = if controls.sat {
        format.saturate(result)
    } else {
        result
    };
    if controls.ftz {
        format.flush(result)
    } else {
        result
    }
}

pub(crate) fn g13_arithmetic(ty: Scalar, kind: Alu, args: &[u64], controls: Float) -> u64 {
    if controls.round != Rounding::Rne || !matches!(kind, Alu::Add | Alu::Sub | Alu::Mul | Alu::Fma)
    {
        return arithmetic(ty, kind, args, controls);
    }
    let underflow = match ty {
        Scalar::F32 => Underflow::FlushBeforeRounding,
        Scalar::F16 if !controls.ftz => Underflow::Gradual,
        _ => return arithmetic(ty, kind, args, controls),
    };
    let format = Format::from(ty);
    let input = |index: usize| {
        let bits = args[index];
        format.decode(if ty == Scalar::F32 {
            format.flush(bits)
        } else {
            bits
        })
    };
    let a = input(0);
    let b = input(1);
    let sum = |lhs, rhs| add(format, lhs, rhs, Rounding::Rne, underflow);
    let result = match kind {
        Alu::Add => sum(a, b),
        Alu::Sub => sum(a, b.negate()),
        // AGXG13X opcode 0x1a preserves the sign of a zero FP32 product.
        // Half products use this same FP32 opcode after widening.
        Alu::Mul => format.encode_with_underflow(multiply(a, b), Rounding::Rne, underflow),
        Alu::Fma => sum(multiply(a, b), input(2)),
        _ => unreachable!("checked native floating-point operation"),
    };
    if controls.sat {
        format.saturate(result)
    } else {
        result
    }
}

pub(crate) fn mask(bits: u32) -> u64 {
    u64::MAX >> (64 - bits)
}

pub(crate) fn signed(raw: u64, bits: u32) -> i64 {
    ((raw << (64 - bits)) as i64) >> (64 - bits)
}

fn integer(raw: u64, ty: Scalar, signed_input: bool) -> Number {
    let negative = signed_input && signed(raw, ty.bits()) < 0;
    let magnitude = if negative {
        raw.wrapping_neg() & mask(ty.bits())
    } else {
        raw
    };
    Number::finite(negative, u128::from(magnitude), 0)
}

fn int_result(
    negative: bool,
    magnitude: u128,
    dest: Scalar,
    signed_output: bool,
    clamp: bool,
) -> u64 {
    let bits = dest.bits();
    let result = if !clamp {
        magnitude as u64
    } else if signed_output {
        magnitude.min((1 << (bits - 1)) - u128::from(!negative)) as u64
    } else if negative {
        0
    } else {
        magnitude.min(u128::from(mask(bits))) as u64
    };
    (if negative {
        result.wrapping_neg()
    } else {
        result
    }) & mask(bits)
}

pub(crate) fn convert(
    raw: u64,
    src: Scalar,
    dst: Scalar,
    from_signed: bool,
    to_signed: bool,
    integral: bool,
    controls: Float,
) -> u64 {
    let mut value = if src.is_float() {
        let format = Format::from(src);
        format.decode(if controls.ftz && src == Scalar::F32 {
            format.flush(raw)
        } else {
            raw
        })
    } else {
        integer(raw, src, from_signed)
    };
    let mode = controls.round;
    if integral && value.class == Class::Finite && value.exp < 0 {
        value.sig = Magnitude::shifted(value.sig, 0).round(-value.exp, mode, value.negative);
        value.exp = 0;
    }
    if dst.is_float() {
        let format = Format::from(dst);
        let bits = format.encode(value, mode);
        let bits = if controls.sat {
            format.saturate(bits)
        } else {
            bits
        };
        return if controls.ftz && dst == Scalar::F32 {
            format.flush(bits)
        } else {
            bits
        };
    }
    let magnitude = match value.class {
        Class::Nan => 0,
        Class::Inf => u128::MAX,
        Class::Finite if value.exp < 0 => {
            Magnitude::shifted(value.sig, 0).round(-value.exp, mode, value.negative)
        }
        Class::Finite if value.sig == 0 => 0,
        Class::Finite if value.exp as u32 >= value.sig.leading_zeros() => u128::MAX,
        Class::Finite => value.sig << value.exp,
    };
    int_result(
        value.negative,
        magnitude,
        dst,
        to_signed,
        src.is_float() || controls.sat,
    )
}

pub(crate) fn tf32(raw: u64, round: Rounding) -> u64 {
    let source = Format::from(Scalar::F32).decode(raw);
    let tf32 = Format {
        frac: 10,
        exp: 8,
        bias: 127,
    };
    tf32.encode(source, round) << 13
}

pub(crate) fn widen_e4m3(raw: u8) -> u64 {
    let negative = raw & 128 != 0;
    let exponent = i32::from((raw >> 3) & 15);
    let fraction = u128::from(raw & 7);
    let half = Format::from(Scalar::F16);
    if exponent == 15 && fraction == 7 {
        return half.nan();
    }
    let sig = if exponent == 0 {
        fraction
    } else {
        fraction | 8
    };
    half.encode(
        Number::finite(negative, sig, exponent.max(1) - 10),
        Rounding::Rne,
    )
}

pub(crate) fn narrow_e4m3(raw: u64) -> u8 {
    let src = Format::from(Scalar::F32).decode(raw);
    let sign = u8::from(src.negative) << 7;
    match src.class {
        Class::Nan => return 0x7f,
        Class::Inf => return sign | 0x7e,
        Class::Finite if src.zero() => return sign,
        Class::Finite => {}
    }
    let magnitude = Magnitude::shifted(src.sig, 0);
    let mut top = (src.exp + magnitude.bits() as i32 - 1).max(-6);
    let mut fraction = magnitude.round(top - 3 - src.exp, Rounding::Rne, src.negative);
    if fraction >= 16 {
        fraction >>= 1;
        top += 1;
    }
    if top > 8 {
        return sign | 0x7e;
    }
    let exponent = if fraction < 8 { 0 } else { (top + 7) as u8 };
    sign | ((exponent << 3) | (fraction as u8 & 7)).min(0x7e)
}

const E5M2: Format = Format {
    frac: 2,
    exp: 5,
    bias: 15,
};

pub(crate) fn widen_e5m2(raw: u8) -> u64 {
    let source = E5M2.decode(u64::from(raw));
    Format::from(Scalar::F16).encode(source, Rounding::Rne)
}

pub(crate) fn narrow_e5m2(raw: u64) -> u8 {
    let source = Format::from(Scalar::F32).decode(raw);
    let result = E5M2.encode(source, Rounding::Rne) as u8;
    if source.class == Class::Nan {
        result
    } else {
        const MAX_FINITE: u8 = 0x7b;
        (result & 0x80) | (result & 0x7f).min(MAX_FINITE)
    }
}

#[cfg(test)]
mod tests {
    use super::g13_arithmetic;
    use crate::ir::{Alu, Float, Scalar};

    fn single(kind: Alu, inputs: &[u64]) -> u64 {
        g13_arithmetic(Scalar::F32, kind, inputs, Float::default())
    }

    fn half(kind: Alu, inputs: &[u64]) -> u64 {
        g13_arithmetic(Scalar::F16, kind, inputs, Float::default())
    }

    #[test]
    fn g13_single_flushes_subnormal_inputs_and_outputs() {
        assert_eq!(single(Alu::Add, &[0x0080_0000, 0x807f_ffff]), 0x0080_0000);
        assert_eq!(single(Alu::Add, &[0x8080_0001, 0x0080_0000]), 0x8000_0000);
        assert_eq!(
            single(Alu::Fma, &[0x3f80_0000, 0x0000_0001, 0x0080_0000]),
            0x0080_0000
        );
        assert_eq!(
            single(Alu::Fma, &[0x3f80_0000, 0x0080_0000, 0x0000_0001]),
            0x0080_0000
        );

        // The exact product is halfway between the largest subnormal and the smallest normal.
        // Gradual underflow rounds it to the smallest normal. G13 flushes it before rounding.
        assert_eq!(single(Alu::Mul, &[0x8080_0000, 0x3f7f_ffff]), 0x8000_0000);
    }

    #[test]
    fn g13_half_preserves_subnormals() {
        assert_eq!(half(Alu::Add, &[0x0400, 0x83ff]), 0x0001);
        assert_eq!(half(Alu::Mul, &[0x8400, 0x3800]), 0x8200);
        assert_eq!(half(Alu::Fma, &[0x0001, 0x3c00, 0x0001]), 0x0002);
        assert_eq!(half(Alu::Mul, &[0x8001, 0x3800]), 0x8000);
        assert_eq!(half(Alu::Mul, &[0x0003, 0x3800]), 0x0002);
    }

    #[test]
    fn g13_rounds_ties_to_even_after_fusing() {
        assert_eq!(single(Alu::Add, &[0x3f80_0000, 0x3380_0000]), 0x3f80_0000);
        assert_eq!(single(Alu::Add, &[0x3f80_0001, 0x3380_0000]), 0x3f80_0002);
        assert_eq!(single(Alu::Mul, &[0x3f80_0001, 0x3fc0_0000]), 0x3fc0_0002);

        // A tiny normal addend moves the exact product below the midpoint.
        assert_eq!(
            single(Alu::Fma, &[0x3f80_0001, 0x3fc0_0000, 0x8080_0000]),
            0x3fc0_0001
        );
        assert_eq!(half(Alu::Fma, &[0x3c01, 0x3bfe, 0xbc00]), 0x8010);
    }

    #[test]
    fn g13_canonicalizes_nans_and_handles_infinities() {
        assert_eq!(single(Alu::Add, &[0xff80_0001, 0x3f80_0000]), 0x7fc0_0000);
        assert_eq!(single(Alu::Add, &[0x7f80_0000, 0xff80_0000]), 0x7fc0_0000);
        assert_eq!(single(Alu::Mul, &[0x7f80_0000, 0x0000_0001]), 0x7fc0_0000);
        assert_eq!(single(Alu::Mul, &[0xff7f_ffff, 0x4000_0000]), 0xff80_0000);
        assert_eq!(half(Alu::Fma, &[0x7c00, 0x3c00, 0xfc00]), 0x7e00);
        assert_eq!(half(Alu::Fma, &[0x7c00, 0xbc00, 0xbc00]), 0xfc00);
    }

    #[test]
    fn g13_single_multiply_preserves_zero_sign_in_either_operand() {
        for zero in [0, 0x8000_0000, 1, 0x8000_0001] {
            for factor in [0x3f80_0000, 0xbf80_0000] {
                let sign = (zero ^ factor) & 0x8000_0000;
                assert_eq!(single(Alu::Mul, &[zero, factor]), sign);
                assert_eq!(single(Alu::Mul, &[factor, zero]), sign);
            }
        }
    }

    #[test]
    fn g13_signed_zero_follows_fused_addition() {
        assert_eq!(single(Alu::Fma, &[0x8000_0000, 0x3f80_0000, 0]), 0);
        assert_eq!(single(Alu::Add, &[0x8000_0000, 0x8000_0000]), 0x8000_0000);
        assert_eq!(single(Alu::Sub, &[0x8000_0000, 0]), 0x8000_0000);
        assert_eq!(
            single(Alu::Fma, &[0x8000_0000, 0x3f80_0000, 0x8000_0000]),
            0x8000_0000
        );
        assert_eq!(
            single(Alu::Fma, &[0x3f80_0000, 0x3f80_0000, 0xbf80_0000]),
            0
        );
        assert_eq!(half(Alu::Mul, &[0x8000, 0x3c00]), 0x8000);
    }

    #[test]
    fn g13_saturation_clamps_exceptions_and_signed_zero() {
        let saturated = |kind, inputs: &[u64]| {
            g13_arithmetic(
                Scalar::F32,
                kind,
                inputs,
                Float {
                    sat: true,
                    ..Float::default()
                },
            )
        };
        assert_eq!(saturated(Alu::Mul, &[0x7f80_0000, 0]), 0);
        assert_eq!(
            saturated(Alu::Add, &[0x7f80_0000, 0x3f80_0000]),
            0x3f80_0000
        );
        assert_eq!(saturated(Alu::Add, &[0x8000_0000, 0x8000_0000]), 0);
    }
}

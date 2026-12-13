// SPDX-License-Identifier: MIT OR Apache-2.0
//! IEEE binary16 and packed half pairs. All finite half inputs and exact
//! products fit in the normal binary32 range, including half subnormals.
use super::{Emitter, I, Reg, Result, W, Words, ZERO, unsupported};
use kir::ir::Alu;

impl Emitter {
    pub(super) fn widen_half(&mut self, x: Reg) -> Result<Reg> {
        let saved = self.occupied;
        let abs = self.extend(x, 15, false)?;
        let bit = self.imm(0x8000)?;
        let sign = self.word(W::And, x, bit)?;
        let n = self.imm(16)?;
        let sign = self.word(W::Shl, sign, n)?;
        let n = self.imm(13)?;
        let shifted = self.word(W::Shl, abs, n)?;
        let bias = self.imm(112 << 23)?;
        let normal = self.add(shifted, bias)?;
        // Subnormal: subtract one from 1 + fraction * 2^-23 and halve.
        let one = self.imm(1f32.to_bits())?;
        let fraction = self.word(W::Or, one, abs)?;
        let neg_one = self.imm((-1f32).to_bits())?;
        let tiny = self.temp()?;
        self.emit(I::FAdd {
            dst: tiny,
            a: fraction,
            b: neg_one,
        });
        let half = self.imm(0.5f32.to_bits())?;
        let sub = self.temp()?;
        self.emit(I::FMul {
            dst: sub,
            a: tiny,
            b: half,
        });
        let hidden = self.imm(1024)?;
        let small = self.word(W::Ult, abs, hidden)?;
        let finite = self.select(small, sub, normal)?;
        let inf = self.imm(0x7c00)?;
        let special = self.word(W::Uge, abs, inf)?;
        let nan = self.word(W::Ult, inf, abs)?;
        let infinity = self.imm(0x7f80_0000)?;
        let mag = self.select(special, infinity, finite)?;
        let signed = self.word(W::Or, mag, sign)?;
        let qnan = self.imm(0x7fc0_0000)?;
        let value = self.select(nan, qnan, signed)?;
        self.keep(saved, &[value]);
        Ok(value)
    }

    pub(super) fn narrow_half(&mut self, x: Reg) -> Result<Reg> {
        let saved = self.occupied;
        let n = self.imm(16)?;
        let hi = self.word(W::Shr, x, n)?;
        let mask = self.imm(0x8000)?;
        let sign = self.word(W::And, hi, mask)?;
        let mag = self.extend(x, 31, false)?;
        let n = self.imm(23)?;
        let exp = self.word(W::Shr, mag, n)?;
        let fraction = self.extend(x, 23, false)?;
        let hidden = self.imm(1 << 23)?;
        let sig = self.word(W::Or, fraction, hidden)?;
        let min = self.imm(113)?;
        let effective = self.word(W::MaxU, min, exp)?;
        let gap = self.sub(effective, exp)?;
        let n = self.imm(13)?;
        let shift = self.add(gap, n)?;
        let cap = self.imm(25)?;
        let shift = self.word(W::MinU, shift, cap)?;
        let one = self.imm(1)?;
        let retained = self.word(W::Shr, sig, shift)?;
        let odd = self.word(W::And, retained, one)?;
        let rest = self.sub(shift, one)?;
        let halfway = self.word(W::Shl, one, rest)?;
        let bias = self.sub(halfway, one)?;
        let biased = self.add(sig, bias)?;
        let biased = self.add(biased, odd)?;
        let rounded = self.word(W::Shr, biased, shift)?;
        // Addition carries the hidden bit into the biased exponent.
        let field = self.sub(effective, min)?;
        let n = self.imm(10)?;
        let field = self.word(W::Shl, field, n)?;
        let raw = self.add(field, rounded)?;
        let inf = self.imm(0x7c00)?;
        let finite = self.word(W::MinU, raw, inf)?;
        let signed = self.word(W::Or, sign, finite)?;
        let infinity = self.imm(0x7f80_0000)?;
        let nan = self.word(W::Ult, infinity, mag)?;
        let qnan = self.imm(0x7e00)?;
        let value = self.select(nan, qnan, signed)?;
        self.keep(saved, &[value]);
        Ok(value)
    }

    fn half_sum(&mut self, a: Reg, b: Reg) -> Result<Reg> {
        let sum = self.temp()?;
        self.emit(I::FAdd { dst: sum, a, b });
        // FastTwoSum recovers the rounding residual. Produce an odd low
        // bit on inexact results so a subsequent tie at half precision
        // rounds in the correct direction, including for a fused product.
        let ax = self.extend(a, 31, false)?;
        let bx = self.extend(b, 31, false)?;
        let swap = self.word(W::Ult, ax, bx)?;
        let big = self.select(swap, b, a)?;
        let small = self.select(swap, a, b)?;
        let sign = self.imm(1 << 31)?;
        let neg = self.word(W::Xor, big, sign)?;
        let z = self.temp()?;
        self.emit(I::FAdd {
            dst: z,
            a: sum,
            b: neg,
        });
        let neg = self.word(W::Xor, z, sign)?;
        let error = self.temp()?;
        self.emit(I::FAdd {
            dst: error,
            a: small,
            b: neg,
        });
        let nonzero = self.extend(error, 31, false)?;
        let opposite = self.word(W::Xor, sum, error)?;
        let opposite = self.word(W::And, opposite, sign)?;
        let minus = self.imm(u32::MAX)?;
        let one = self.imm(1)?;
        let dir = self.select(opposite, minus, one)?;
        let moved = self.add(sum, dir)?;
        let odd = self.word(W::And, sum, one)?;
        let jammed = self.select(odd, sum, moved)?;
        let infinity = self.imm(0x7f80_0000)?;
        let magnitude = self.extend(sum, 31, false)?;
        let special = self.word(W::Uge, magnitude, infinity)?;
        let corrected = self.select(nonzero, jammed, sum)?;
        self.select(special, sum, corrected)
    }

    pub(super) fn half_alu(&mut self, kind: Alu, packed: bool, args: &[Words]) -> Result<Reg> {
        let saved = self.occupied;
        let shift = self.imm(16)?;
        let mut result = ZERO;
        for lane in 0..if packed { 2 } else { 1 } {
            self.keep(saved, &[shift, result]);
            let mut inputs = Vec::new();
            for a in args {
                let x = if lane == 0 {
                    a[0]
                } else {
                    self.word(W::Shr, a[0], shift)?
                };
                inputs.push(self.widen_half(x)?);
            }
            let a = inputs[0];
            let value = match kind {
                Alu::Add => self.half_sum(a, inputs[1])?,
                Alu::Sub => {
                    let sign = self.imm(1 << 31)?;
                    let neg = self.word(W::Xor, inputs[1], sign)?;
                    self.half_sum(a, neg)?
                }
                Alu::Mul => {
                    let dst = self.temp()?;
                    self.emit(I::FMul {
                        dst,
                        a,
                        b: inputs[1],
                    });
                    dst
                }
                Alu::Fma => {
                    // Add negative zero to preserve the product's sign.
                    let nz = self.imm(1 << 31)?;
                    let product = self.temp()?;
                    self.emit(I::FFma {
                        dst: product,
                        a,
                        b: inputs[1],
                        c: nz,
                    });
                    self.half_sum(product, inputs[2])?
                }
                _ => return Err(unsupported(format!("half {kind:?}"))),
            };
            self.keep(saved, &[shift, result, value]);
            let half = self.narrow_half(value)?;
            result = if lane == 0 {
                half
            } else {
                let high = self.word(W::Shl, half, shift)?;
                self.word(W::Or, result, high)?
            };
        }
        self.keep(saved, &[result]);
        Ok(result)
    }
}

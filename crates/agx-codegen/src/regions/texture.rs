// SPDX-License-Identifier: MIT OR Apache-2.0
//! Software sampler using the same read-only RGBA32 layout as kir::texture.
//! The caller binds a validated descriptor in the global arena.
use super::{BASE, BaseAddr, Emitter, I, MemFormat, Reg, Result, W, Words, ZERO};
use kir::ir::{Float, Rounding, Sample, Scalar};
use kir::texture::{LINEAR, NORMALIZED};

#[derive(Clone, Copy)]
struct Axis {
    extent: Reg,
    low: Reg,
    high: Reg,
    weight: Reg,
}

impl Emitter {
    fn sample_load(&mut self, index: Reg) -> Result<Reg> {
        let dst = self.temp()?;
        self.emit(I::DeviceLoad {
            dst,
            base: BaseAddr::RegPair(BASE.index),
            index,
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        });
        self.emit(I::Wait { slot: 0 });
        Ok(dst)
    }

    fn sample_axis(
        &mut self,
        kind: Sample,
        integer: bool,
        coord: Reg,
        extent: Reg,
        normalized: Reg,
        linear: Reg,
    ) -> Result<Axis> {
        let saved = self.occupied;
        let one = self.imm(1)?;
        let last = self.sub(extent, one)?;
        if integer {
            let nonneg = self.word(W::MaxS, coord, ZERO)?;
            let low = self.word(W::MinU, nonneg, last)?;
            self.keep(saved, &[low]);
            return Ok(Axis {
                extent,
                low,
                high: low,
                weight: ZERO,
            });
        }
        let size = self.integer_to_float(extent, 32, false, Scalar::F32)?[0];
        let scaled = self.temp()?;
        self.emit(I::FMul {
            dst: scaled,
            a: coord,
            b: size,
        });
        let x = self.select(normalized, scaled, coord)?;
        let half = self.imm((-0.5f32).to_bits())?;
        let shifted = self.temp()?;
        self.emit(I::FAdd {
            dst: shifted,
            a: x,
            b: half,
        });
        let x = self.select(linear, shifted, x)?;
        self.keep(saved, &[last, x, one]);
        // Unsigned round-toward-zero clamps negative positions to zero.
        let raw = self.single_to_integer(
            x,
            32,
            false,
            Float {
                round: Rounding::Rz,
                ..Float::default()
            },
        )?;
        let low = self.word(W::MinU, raw, last)?;
        if kind.integer_channels() {
            self.keep(saved, &[low]);
            return Ok(Axis {
                extent,
                low,
                high: low,
                weight: ZERO,
            });
        }
        let next = self.add(low, one)?;
        let high = self.word(W::MinU, next, last)?;
        self.keep(saved, &[x, low, high, last]);
        let base = self.integer_to_float(low, 32, false, Scalar::F32)?[0];
        let sign = self.imm(1 << 31)?;
        let neg = self.word(W::Xor, base, sign)?;
        let t = self.temp()?;
        self.emit(I::FAdd {
            dst: t,
            a: x,
            b: neg,
        });
        let negative = self.word(W::Slt, x, ZERO)?;
        let edge = self.word(W::Eq, low, last)?;
        let clamp = self.word(W::Or, negative, edge)?;
        let weight = self.select(clamp, ZERO, t)?;
        self.keep(saved, &[low, high, weight]);
        Ok(Axis {
            extent,
            low,
            high,
            weight,
        })
    }

    fn texel(&mut self, axes: &[Axis], corner: usize) -> Result<Words> {
        let saved = self.occupied;
        let mut index = ZERO;
        for (i, axis) in axes.iter().enumerate().rev() {
            let coord = if corner & (1 << i) == 0 {
                axis.low
            } else {
                axis.high
            };
            index = self.mad(index, axis.extent, coord)?;
        }
        // Skip the four-word header, then fetch all four components.
        let four = self.imm(4)?;
        let mut index = self.mad(index, four, four)?;
        let one = self.imm(1)?;
        let mut pixel = Vec::with_capacity(4);
        for c in 0..4 {
            pixel.push(self.sample_load(index)?);
            if c < 3 {
                index = self.add(index, one)?;
            }
        }
        self.keep(saved, &pixel);
        Ok(pixel)
    }

    pub(super) fn sample(&mut self, kind: Sample, args: &[Words]) -> Result<Words> {
        let saved = self.occupied;
        if kind == Sample::Cube {
            let (x, y, z) = (args[1][0], args[2][0], args[3][0]);
            let mask = self.imm(0x7fffffff)?;
            let sign = self.imm(1 << 31)?;
            let ax = self.word(W::And, x, mask)?;
            let ay = self.word(W::And, y, mask)?;
            let az = self.word(W::And, z, mask)?;
            let yz = self.word(W::MaxU, ay, az)?;
            let m = self.word(W::MaxU, ax, yz)?;
            let is_x = self.word(W::Eq, ax, m)?;
            let is_y = self.word(W::Eq, ay, m)?;
            let major = self.select(is_y, y, z)?;
            let major = self.select(is_x, x, major)?;
            let neg = self.word(W::Slt, major, ZERO)?;
            let two = self.imm(2)?;
            let four = self.imm(4)?;
            let pair = self.select(is_y, two, four)?;
            let pair = self.select(is_x, ZERO, pair)?;
            let face = self.add(pair, neg)?;
            let nx = self.word(W::Xor, x, sign)?;
            let ny = self.word(W::Xor, y, sign)?;
            let nz = self.word(W::Xor, z, sign)?;
            let xu = self.select(neg, z, nz)?;
            let yv = self.select(neg, nz, z)?;
            let zu = self.select(neg, nx, x)?;
            let u = self.select(is_y, x, zu)?;
            let v = self.select(is_y, yv, ny)?;
            let u = self.select(is_x, xu, u)?;
            let v = self.select(is_x, ny, v)?;
            self.keep(saved, &[u, v, m, face]);
            let mut coords = vec![args[0].clone()];
            for val in [u, v] {
                let base = self.occupied;
                let ratio = self.divide_single(val, m)?;
                let one = self.imm(1f32.to_bits())?;
                let half = self.imm(0.5f32.to_bits())?;
                let dst = self.temp()?;
                self.emit(I::FAdd {
                    dst,
                    a: ratio,
                    b: one,
                });
                self.emit(I::FMul {
                    dst,
                    a: dst,
                    b: half,
                });
                self.keep(base, &[dst]);
                coords.push(vec![dst]);
            }
            coords.push(vec![face]);
            return self.sample(Sample::Layered2, &coords);
        }
        self.device_address(&args[0], false)?;
        if kind == Sample::Level2 {
            let count = self.sample_load(ZERO)?;
            let one = self.imm(1)?;
            let max = self.sub(count, one)?;
            let half = self.imm(0.5f32.to_bits())?;
            let biased = self.temp()?;
            self.emit(I::FAdd {
                dst: biased,
                a: args[3][0],
                b: half,
            });
            let level = self.single_to_integer(
                biased,
                32,
                false,
                Float {
                    round: Rounding::Rz,
                    ..Float::default()
                },
            )?;
            let selected = self.word(W::MinU, level, max)?;
            let four = self.imm(4)?;
            let index = self.add(selected, four)?;
            let offset = self.sample_load(index)?;
            let handle = self.wide(kir::ir::Alu::Add, &[args[0].clone(), vec![offset, ZERO]])?;
            self.keep(saved, &handle);
            return self.sample(Sample::Float2, &[handle, args[1].clone(), args[2].clone()]);
        }
        self.occupied = saved;
        let slot = self.imm(3)?;
        let flags = self.sample_load(slot)?;
        let bit = self.imm(NORMALIZED)?;
        let normalized = self.word(W::And, flags, bit)?;
        let bit = self.imm(LINEAR)?;
        let linear = self.word(W::And, flags, bit)?;
        self.keep(saved, &[linear, normalized]);
        let mut axes = Vec::new();
        for i in 0..kind.dimensions() {
            let slot = self.imm(i as u32)?;
            let extent = self.sample_load(slot)?;
            axes.push(self.sample_axis(
                kind,
                kind.integer_coordinates() || i >= kind.filtered_axes(),
                args[i + 1][0],
                extent,
                normalized,
                linear,
            )?);
        }
        let first = self.texel(&axes, 0)?;
        if kind.integer_channels() || kind.integer_coordinates() {
            return Ok(first);
        }
        // Point sampling takes exactly one tap. Linear sampling folds
        // adjacent corners along x, then y, then z.
        self.emit(I::Mask {
            test: linear,
            zero: false,
        });
        let mut taps = vec![first];
        for i in 1..1 << kind.filtered_axes() {
            taps.push(self.texel(&axes, i)?);
        }
        for axis in axes.into_iter().take(kind.filtered_axes()) {
            let one = self.imm(1f32.to_bits())?;
            let sign = self.imm(1 << 31)?;
            let neg = self.word(W::Xor, axis.weight, sign)?;
            let other = self.temp()?;
            self.emit(I::FAdd {
                dst: other,
                a: one,
                b: neg,
            });
            let a = self.temp()?;
            let b = self.temp()?;
            for pair in taps.as_chunks::<2>().0 {
                for (&left, &right) in pair[0].iter().zip(&pair[1]) {
                    self.emit(I::FMul {
                        dst: a,
                        a: left,
                        b: other,
                    });
                    self.emit(I::FMul {
                        dst: b,
                        a: right,
                        b: axis.weight,
                    });
                    self.emit(I::FAdd { dst: left, a, b });
                }
            }
            taps = taps.into_iter().step_by(2).collect();
        }
        self.emit(I::EndMask);
        Ok(taps.remove(0))
    }
}

impl Emitter {
    pub(super) fn surface_address(&mut self, bytes: u8, args: &[Words]) -> Result<Words> {
        self.device_address(&args[0], false)?;
        let mut h = Vec::new();
        for i in 0..4 {
            let index = self.imm(i)?;
            h.push(self.sample_load(index)?);
        }
        let (x, y, z) = (args[1][0], args[2][0], args[3][0]);
        let tag = self.imm(kir::texture::SURFACE_TAG)?;
        let mut invalid = self.word(W::Ne, h[3], tag)?;
        let count = self.imm(u32::from(bytes))?;
        let end = self.add(x, count)?;
        for (op, a, b) in [
            (W::Ult, end, x),
            (W::Ult, h[0], end),
            (W::Uge, y, h[1]),
            (W::Uge, z, h[2]),
        ] {
            let bad = self.word(op, a, b)?;
            invalid = self.word(W::Or, invalid, bad)?;
        }
        let align = self.imm(u32::from(bytes) - 1)?;
        let bits = self.word(W::Or, h[0], x)?;
        let bad = self.word(W::And, bits, align)?;
        invalid = self.word(W::Or, invalid, bad)?;
        self.emit(I::Mask {
            test: invalid,
            zero: false,
        });
        if self.isolated {
            self.report_fault()?;
            self.emit(I::EndMask);
            // Suppress the bad access and all subsequent side effects in
            // this block. The faulting lane's PC already points to exit.
            self.emit(I::Mask {
                test: invalid,
                zero: true,
            });
            self.fault_masks += 1;
        } else {
            self.emit(I::Trap);
            self.emit(I::EndMask);
        }
        let row = self.mad(z, h[1], y)?;
        let off = self.mad(row, h[0], x)?;
        let header = self.imm(16)?;
        let offset = self.add(off, header)?;
        self.wide(kir::ir::Alu::Add, &[args[0].clone(), vec![offset, ZERO]])
    }
}

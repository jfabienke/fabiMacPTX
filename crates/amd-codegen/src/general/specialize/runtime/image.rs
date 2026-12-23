// SPDX-License-Identifier: MIT OR Apache-2.0
//! Buffer-backed images. Header validation, coordinate conversion, addressing
//! and filtering all run on the device. No shape enters the compiler.
use super::{Alu, Cell, Cmp, Data, GLOBAL, Kind, LENGTH, Reg, Result, State};
use amd_isa::UnaryOp as U;
use kir::ir::Sample;

impl State<'_> {
    fn image_load(&mut self, lanes: &[usize], offset: Reg) -> Result<[Reg; 4]> {
        let mut regs = [0; 4];
        let active = self.mem_predicate(lanes)?;
        for (i, r) in regs.iter_mut().enumerate() {
            let delta = self.imm(i as u32 * 4);
            let mut args = vec![self.alu(Alu::Add, offset, delta)];
            args.extend(active);
            *r = self.b.push(Kind::Load(GLOBAL, 4), &args);
        }
        Ok(regs)
    }

    fn image_shape(
        &mut self,
        lanes: &[usize],
        handle: &[Cell],
        sample: Option<Sample>,
    ) -> Result<(Reg, [Reg; 4])> {
        let [base, hi] = self.pair_words(lanes, handle)?;
        let zero = self.imm(0);
        let one = self.imm(1);
        let length = self.b.push(Kind::Scalar(LENGTH), &[]);
        let high = self.cmp(Cmp::Ne, hi, zero);
        let end = self.cmp(Cmp::Ge, base, length);
        let invalid = self.alu(Alu::Or, high, end);
        self.runtime_fault(lanes, invalid)?;
        let h = self.image_load(lanes, base)?;
        let (tag, mask, dims, stride) = if let Some(s) = sample {
            let dims = s.dimensions();
            let flags = if s.integer_channels() {
                kir::texture::UINT
            } else {
                0
            };
            let allowed = if s.integer_coordinates() {
                0
            } else if s.integer_channels() {
                1
            } else {
                3
            };
            (
                0x4b540000 | ((dims as u32) << 8) | flags,
                !allowed,
                dims,
                16,
            )
        } else {
            (kir::texture::SURFACE_TAG, u32::MAX, 3, 1)
        };
        let tag = self.imm(tag);
        let mask = self.imm(mask);
        let actual = self.alu(Alu::And, h[3], mask);
        let mut bad = self.cmp(Cmp::Ne, actual, tag);
        let mut size = self.imm(stride);
        for (axis, &n) in h[..3].iter().enumerate() {
            let invalid = if axis >= dims {
                self.cmp(Cmp::Ne, n, one)
            } else {
                self.cmp(Cmp::Eq, n, zero)
            };
            bad = self.alu(Alu::Or, bad, invalid);
            if sample.is_some() {
                let max = self.imm(1 << 24);
                let large = self.cmp(Cmp::Gt, n, max);
                bad = self.alu(Alu::Or, bad, large);
            }
            let high = self.mul_high(size, n, false);
            let overflow = self.cmp(Cmp::Ne, high, zero);
            bad = self.alu(Alu::Or, bad, overflow);
            size = self.alu(Alu::Mul, size, n);
        }
        let header = self.imm(16);
        let start = self.alu(Alu::Add, base, header);
        let room = self.alu(Alu::Sub, length, start);
        let short = self.cmp(Cmp::Gt, start, length);
        let large = self.cmp(Cmp::Gt, size, room);
        bad = self.alu(Alu::Or, bad, large);
        bad = self.alu(Alu::Or, bad, short);
        self.runtime_fault(lanes, bad)?;
        Ok((start, h))
    }

    pub(super) fn runtime_surface(
        &mut self,
        lanes: &[usize],
        n: u8,
        args: &[Vec<Cell>],
    ) -> Result<Cell> {
        let (base, [w, h, d, _]) = self.image_shape(lanes, &args[0], None)?;
        let x = self.word(lanes, &args[1], false)?;
        let y = self.word(lanes, &args[2], false)?;
        let z = self.word(lanes, &args[3], false)?;
        let bytes = self.imm(n.into());
        let last = self.alu(Alu::Sub, w, bytes);
        let both = self.alu(Alu::Or, w, x);
        let mask = self.imm(u32::from(n) - 1);
        let rem = self.alu(Alu::And, both, mask);
        let zero = self.imm(0);
        let mut bad = self.cmp(Cmp::Ne, rem, zero);
        for (cmp, a, b) in [
            (Cmp::Lt, w, bytes),
            (Cmp::Gt, x, last),
            (Cmp::Ge, y, h),
            (Cmp::Ge, z, d),
        ] {
            let invalid = self.cmp(cmp, a, b);
            bad = self.alu(Alu::Or, bad, invalid);
        }
        self.runtime_fault(lanes, bad)?;
        let plane = self.alu(Alu::Mul, z, h);
        let row = self.alu(Alu::Add, plane, y);
        let start = self.alu(Alu::Mul, row, w);
        let offset = self.alu(Alu::Add, start, x);
        Ok(Data(self.alu(Alu::Add, base, offset), Some(zero)))
    }

    pub(super) fn runtime_sample_image(
        &mut self,
        lanes: &[usize],
        s: Sample,
        args: &[Vec<Cell>],
    ) -> Result<Cell> {
        let level;
        let handle = if s == Sample::Level2 {
            level = self.mip_handle(lanes, args)?;
            &level
        } else {
            &args[0]
        };
        let (base, h) = self.image_shape(lanes, handle, Some(s))?;
        let zero = self.imm(0);
        let one = self.imm(1);
        let two = self.imm(2);
        let sign = self.imm(0x80000000);
        let normalized = self.alu(Alu::And, h[3], one);
        let mode = self.alu(Alu::And, h[3], two);
        let linear = self.cmp(Cmp::Ne, mode, zero);
        let filtered = if s.integer_coordinates() || s.integer_channels() {
            0
        } else {
            s.filtered_axes()
        };
        let projection = if s == Sample::Cube {
            Some(self.project_cube(lanes, args, h, normalized)?)
        } else {
            None
        };
        let mut taps = vec![base; 1 << filtered];
        let mut pitch = self.imm(16);
        let mut factors = Vec::new();
        for axis in 0..s.dimensions() {
            let mut x = if let Some(uvw) = projection {
                uvw[axis]
            } else {
                self.word(lanes, &args[axis + 1], false)?
            };
            let n = h[axis];
            let last = self.alu(Alu::Sub, n, one);
            let low = if s.integer_coordinates() || axis >= s.filtered_axes() {
                let neg = self.cmp(Cmp::Ge, x, sign);
                let pos = self.select(neg, zero, x);
                let outside = self.cmp(Cmp::Gt, pos, last);
                self.select(outside, last, pos)
            } else {
                let bits = self.imm(0x7fffffff);
                let inf = self.imm(f32::INFINITY.to_bits());
                let abs = self.alu(Alu::And, x, bits);
                let bad = self.cmp(Cmp::Ge, abs, inf);
                self.runtime_fault(lanes, bad)?;
                let width = self.b.push(Kind::Unary(U::U32ToF32), &[n]);
                let scaled = self.b.push(Kind::Binary(Alu::Mul, true), &[x, width]);
                x = self.select(normalized, scaled, x);
                if filtered > 0 {
                    let half = self.imm((-0.5f32).to_bits());
                    let shifted = self.b.push(Kind::Binary(Alu::Add, true), &[x, half]);
                    x = self.select(linear, shifted, x);
                }
                let neg = self.cmp(Cmp::Gt, x, sign);
                let mz = self.cmp(Cmp::Eq, x, sign);
                x = self.select(neg, zero, x);
                let max = self.b.push(Kind::Unary(U::U32ToF32), &[last]);
                let high = self.cmp(Cmp::Gt, x, max);
                x = self.select(high, max, x);
                x = self.select(mz, zero, x);
                let lo = self.b.push(Kind::Unary(U::F32ToU32), &[x]);
                if filtered > 0 {
                    let whole = self.b.push(Kind::Unary(U::U32ToF32), &[lo]);
                    let minus = self.alu(Alu::Xor, whole, sign);
                    let x = self.select(mz, sign, x);
                    let w = self.b.push(Kind::Binary(Alu::Add, true), &[x, minus]);
                    let minus = self.alu(Alu::Xor, w, sign);
                    let f1 = self.imm(1f32.to_bits());
                    let inv = self.b.push(Kind::Binary(Alu::Add, true), &[f1, minus]);
                    factors.push((w, inv));
                }
                lo
            };
            let origin = self.alu(Alu::Mul, low, pitch);
            let next = self.alu(Alu::Add, origin, pitch);
            let edge = self.cmp(Cmp::Eq, low, last);
            let upper = self.select(edge, origin, next);
            let upper = self.select(linear, upper, origin);
            for (j, at) in taps.iter_mut().enumerate() {
                *at = self.alu(
                    Alu::Add,
                    *at,
                    if j & (1 << axis) == 0 { origin } else { upper },
                );
            }
            pitch = self.alu(Alu::Mul, pitch, n);
        }
        let pixels = taps
            .into_iter()
            .map(|at| self.image_load(lanes, at))
            .collect::<Result<Vec<_>>>()?;
        let point = pixels[0];
        if filtered == 0 {
            return Ok(Cell::Quad(point));
        }
        let Cell::Quad(result) = self.interpolate(pixels, factors) else {
            return Err("invalid interpolation".into());
        };
        Ok(Cell::Quad(std::array::from_fn(|i| {
            self.select(linear, result[i], point[i])
        })))
    }
}

impl State<'_> {
    fn mip_handle(&mut self, lanes: &[usize], args: &[Vec<Cell>]) -> Result<Vec<Cell>> {
        let at = self.checked_address(lanes, GLOBAL, &args[0], 4)?;
        let h = self.image_load(lanes, at)?;
        let level = self.word(lanes, &args[3], false)?;
        let zero = self.imm(0);
        let one = self.imm(1);
        let mask = self.imm(0x7fff_ffff);
        let abs = self.alu(Alu::And, level, mask);
        let inf = self.imm(f32::INFINITY.to_bits());
        let tag = self.imm(kir::texture::MIP_TAG);
        let max = self.imm(25);
        for bad in [
            self.cmp(Cmp::Ne, h[3], tag),
            self.cmp(Cmp::Eq, h[0], zero),
            self.cmp(Cmp::Gt, h[0], max),
            self.cmp(Cmp::Ge, abs, inf),
        ] {
            self.runtime_fault(lanes, bad)?;
        }
        let half = self.imm(0.5f32.to_bits());
        let rounded = self.b.push(Kind::Binary(Alu::Add, true), &[level, half]);
        let raw = self.b.push(Kind::Unary(U::F32ToU32), &[rounded]);
        let last = self.alu(Alu::Sub, h[0], one);
        let outside = self.cmp(Cmp::Gt, raw, last);
        let index = self.select(outside, last, raw);
        let header = self.imm(16);
        let four = self.imm(4);
        let delta = self.alu(Alu::Mul, four, index);
        let start = self.alu(Alu::Add, at, header);
        let slot = self.alu(Alu::Add, start, delta);
        let mut inputs = vec![slot];
        inputs.extend(self.mem_predicate(lanes)?);
        let rel = self.b.push(Kind::Load(GLOBAL, 4), &inputs);
        let bytes = self.alu(Alu::Mul, four, h[0]);
        let min = self.alu(Alu::Add, header, bytes);
        let level = self.alu(Alu::Add, at, rel);
        let mis = self.imm(3);
        let low = self.alu(Alu::And, rel, mis);
        for bad in [
            self.cmp(Cmp::Ne, low, zero),
            self.cmp(Cmp::Lt, rel, min),
            self.cmp(Cmp::Lt, level, at),
        ] {
            self.runtime_fault(lanes, bad)?;
        }
        Ok(vec![Data(level, Some(zero)); lanes.len()])
    }

    fn project_cube(
        &mut self,
        lanes: &[usize],
        args: &[Vec<Cell>],
        shape: [Reg; 4],
        normalized: Reg,
    ) -> Result<[Reg; 3]> {
        let x = self.word(lanes, &args[1], false)?;
        let y = self.word(lanes, &args[2], false)?;
        let z = self.word(lanes, &args[3], false)?;
        let zero = self.imm(0);
        let six = self.imm(6);
        let sign = self.imm(0x80000000);
        let mask = self.imm(0x7fff_ffff);
        let inf = self.imm(f32::INFINITY.to_bits());
        let mut major = zero;
        let mut axis = [zero; 3];
        for (i, c) in [x, y, z].into_iter().enumerate() {
            axis[i] = self.alu(Alu::And, c, mask);
            let take = self.cmp(Cmp::Gt, axis[i], major);
            major = self.select(take, axis[i], major);
        }
        for bad in [
            self.cmp(Cmp::Ge, major, inf),
            self.cmp(Cmp::Eq, major, zero),
            self.cmp(Cmp::Eq, normalized, zero),
            self.cmp(Cmp::Ne, shape[0], shape[1]),
            self.cmp(Cmp::Ne, shape[2], six),
        ] {
            self.runtime_fault(lanes, bad)?;
        }
        let first = self.cmp(Cmp::Eq, major, axis[0]);
        let second = self.cmp(Cmp::Eq, major, axis[1]);
        let flipped = self.alu(Alu::Xor, y, sign);
        let mut uvw = [zero; 3];
        for (i, c) in [x, y, z].into_iter().enumerate().rev() {
            let negative = self.cmp(Cmp::Ge, c, sign);
            let base = self.imm((2 * i) as u32);
            let face = self.alu(Alu::Add, base, negative);
            let negz = self.alu(Alu::Xor, z, sign);
            let negx = self.alu(Alu::Xor, x, sign);
            let pair = match i {
                0 => [self.select(negative, z, negz), flipped],
                1 => [x, self.select(negative, negz, z)],
                _ => [self.select(negative, negx, x), flipped],
            };
            for (dst, src) in uvw.iter_mut().zip([pair[0], pair[1], face]) {
                *dst = match i {
                    0 => self.select(first, src, *dst),
                    1 => self.select(second, src, *dst),
                    _ => src,
                };
            }
        }
        let one = self.imm(1f32.to_bits());
        let half = self.imm(0.5f32.to_bits());
        for v in &mut uvw[..2] {
            let ratio = self.div_f32(*v, major);
            let biased = self.b.push(Kind::Binary(Alu::Add, true), &[ratio, one]);
            *v = self.b.push(Kind::Binary(Alu::Mul, true), &[biased, half]);
        }
        Ok(uvw)
    }
}

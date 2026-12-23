// SPDX-License-Identifier: MIT OR Apache-2.0
//! Resolve coordinates against the bound header. Loads and interpolation
//! execute on the device, including edge taps with zero weights.
use super::{Alu, Cell, Global, Kind, Result, State};
use kir::interp::FloatMode;
use kir::ir::Sample;
use kir::texture::{footprint, surface_address};

use std::collections::BTreeMap;

// A small FIFO bounds both host storage and live VGPRs. The key is
// the full per-lane byte offset, never the contents of a texture.
#[derive(Default)]
pub(super) struct TapCache(std::collections::VecDeque<(u8, Vec<Cell>, [super::Reg; 4])>);

// Mip images are indirectly bound. Reconstruct the packed level directory
// from headers alone and verify its offsets against the arena on dispatch.
pub(super) fn bind_levels(
    headers: &BTreeMap<usize, [u32; 4]>,
    regions: &mut Vec<(usize, usize)>,
    buffers: &[(usize, usize)],
) -> Result<BTreeMap<usize, Vec<u32>>> {
    let mut tables = BTreeMap::new();
    for (&base, h) in headers {
        if h[3] != kir::texture::MIP_TAG {
            continue;
        }
        let &(_, len) = buffers
            .iter()
            .find(|&&(a, _)| a == base)
            .ok_or("missing mipmap")?;
        let end = base.checked_add(len).ok_or("mipmap overflow")?;
        if !base.is_multiple_of(4) || !(1..=25).contains(&h[0]) || len > u32::MAX as usize {
            return Err("invalid mipmap extent".into());
        }
        if !regions.contains(&(base, len)) {
            if regions.iter().any(|&(a, n)| a < end && base < a + n) {
                return Err("overlapping mipmap".into());
            }
            regions.push((base, len));
        }
        let mut at = 16 + 4 * h[0] as usize;
        let mut levels = Vec::new();
        for _ in 0..h[0] {
            if at > len {
                return Err("truncated mipmap".into());
            }
            let shape = headers
                .get(&(base + at))
                .ok_or("missing level descriptor")?;
            levels.push(at as u32);
            at = (shape[0] as usize)
                .checked_mul(shape[1] as usize)
                .and_then(|v| v.checked_mul(16))
                .and_then(|size| size.checked_add(at + 16))
                .ok_or("mip extent overflow")?;
        }
        if at != len {
            return Err("invalid mipmap size".into());
        }
        tables.insert(base, levels);
    }
    Ok(tables)
}

impl State<'_> {
    fn mip_sample(&mut self, lanes: &[usize], args: &[Vec<Cell>]) -> Result<Cell> {
        if self.spec.mip_tables.len() != 1
            || self.spec.serial
            || !self.spec.images.is_empty()
            || self.condition.is_some()
        {
            return Err("requires one isolated mipmap".into());
        }
        let (&base, levels) = self
            .spec
            .mip_tables
            .first_key_value()
            .ok_or("missing mipmap")?;
        let index = self
            .spec
            .regions
            .iter()
            .position(|&(a, _)| a == base)
            .ok_or("unbound mipmap")?;
        let s = super::sg(8 * index as u64);
        let len = self.spec.regions[index].1;
        if !args[0].iter().all(|&v| v == Global(s, 0)) {
            // This handle is a KIR arena offset read from device memory.
            // A mismatch must fail the dispatch without publishing writes.
            let [lo, hi] = self.pair_words(lanes, &args[0])?;
            let a = self.imm(base as u32);
            let b = self.imm(((base as u64) >> 32) as u32);
            let wrong = self.pair_cmp(super::Cmp::Ne, false, [lo, hi], [a, b])?;
            let active = self.predicate(lanes)?;
            let failed = self.alu(Alu::And, wrong, active);
            self.fault = Some(if let Some(prev) = self.fault {
                self.alu(Alu::Or, prev, failed)
            } else {
                failed
            });
        }
        let fps = (0..lanes.len())
            .map(|i| {
                let xyz = coords(args, i)?;
                let lod = f32::from_bits(xyz[2]);
                if !lod.is_finite() {
                    return Err("nonfinite level".to_string());
                }
                let offset = levels[((lod + 0.5) as usize).min(levels.len() - 1)] as usize;
                let h = self.spec.descriptors[&(base + offset)];
                let mut fp = footprint(Sample::Float2, h, len - offset, xyz, FloatMode::Ptx)
                    .map_err(|e| e.to_string())?;
                for addr in &mut fp.offsets[..fp.taps] {
                    *addr += offset;
                }
                Ok(fp)
            })
            .collect::<Result<Vec<_>>>()?;
        self.load_taps(lanes, s, Sample::Float2, &fps)
    }
    fn image_descriptor(&self, ptr: Cell) -> Result<(u8, [u32; 4], usize)> {
        let Global(s, 0) = ptr else {
            return Err("expected image base".into());
        };
        let &(base, len) = self
            .spec
            .regions
            .get(usize::from(s - 4) / 2)
            .ok_or("missing image argument")?;
        let header = self
            .spec
            .descriptors
            .get(&base)
            .ok_or("requires typed image")?;
        Ok((s, *header, len))
    }
    pub(super) fn surface(
        &self,
        lanes: &[usize],
        bytes: u8,
        args: &[Vec<Cell>],
    ) -> Result<Vec<Cell>> {
        (0..lanes.len())
            .map(|i| {
                let (s, h, len) = self.image_descriptor(args[0][i])?;
                let off =
                    surface_address(h, len, coords(args, i)?, bytes).map_err(|e| e.to_string())?;
                Ok(Global(s, u64::from(off)))
            })
            .collect()
    }
    pub(super) fn sample(
        &mut self,
        lanes: &[usize],
        kind: Sample,
        args: &[Vec<Cell>],
    ) -> Result<Cell> {
        if kind == Sample::Level2 {
            return self.mip_sample(lanes, args);
        }
        let (s, h, len) = self.image_descriptor(args[0][0])?;
        if args[0].iter().any(|&v| v != Global(s, 0)) {
            return Err("divergent sampler binding".into());
        }
        if args[1..]
            .iter()
            .flatten()
            .any(|v| matches!(v, Cell::Data(..)))
        {
            return self.runtime_sample(lanes, kind, args);
        }
        let fps = (0..lanes.len())
            .map(|i| {
                footprint(kind, h, len, coords(args, i)?, FloatMode::Ptx).map_err(|e| e.to_string())
            })
            .collect::<Result<Vec<_>>>()?;
        self.load_taps(lanes, s, kind, &fps)
    }
    // Descriptor validation proves the bounds of all taps without
    // consulting any texels. Coordinates are VGPRs, never host inputs.
    fn runtime_sample(
        &mut self,
        lanes: &[usize],
        kind: Sample,
        args: &[Vec<Cell>],
    ) -> Result<Cell> {
        use super::Cmp;
        use amd_isa::UnaryOp as U;
        let (s, h, len) = self.image_descriptor(args[0][0])?;
        if kind == Sample::Cube
            || len > i32::MAX as usize
            || self.spec.serial
            || self.b.written.contains(&s)
        {
            return Err("unsupported runtime texture layout".into());
        }
        let fp = footprint(kind, h, len, [0; 3], FloatMode::Ptx).map_err(|e| e.to_string())?;
        let mut offsets = vec![self.imm(16); fp.taps];
        let mut factors = Vec::new();
        let zero = self.imm(0);
        let mut stride = 16;
        for axis in 0..kind.dimensions() {
            let last = self.imm(h[axis] - 1);
            let mut x = self.word(lanes, &args[axis + 1], false)?;
            let low = if kind.integer_coordinates() || axis >= kind.filtered_axes() {
                let sign = self.imm(0x80000000);
                let neg = self.cmp(Cmp::Ge, x, sign);
                let positive = self.select(neg, zero, x);
                let high = self.cmp(Cmp::Gt, positive, last);
                self.select(high, last, positive)
            } else {
                let bits = self.imm(0x7fff_ffff);
                let inf = self.imm(f32::INFINITY.to_bits());
                let abs = self.alu(Alu::And, x, bits);
                let mut bad = self.cmp(Cmp::Ge, abs, inf);
                if let Some(active) = self.mem_predicate(lanes)? {
                    bad = self.alu(Alu::And, bad, active);
                }
                self.fault = Some(if let Some(prev) = self.fault {
                    self.alu(Alu::Or, bad, prev)
                } else {
                    bad
                });
                if h[3] & kir::texture::NORMALIZED != 0 {
                    let n = self.imm((h[axis] as f32).to_bits());
                    x = self.b.push(Kind::Binary(Alu::Mul, true), &[x, n]);
                }
                if fp.taps > 1 {
                    let minus_half = self.imm((-0.5f32).to_bits());
                    x = self.b.push(Kind::Binary(Alu::Add, true), &[x, minus_half]);
                }
                // Clamp in bit order after handling negative coordinates.
                let sign = self.imm(0x80000000);
                let neg = self.cmp(Cmp::Ge, x, sign);
                let minus_zero = self.cmp(Cmp::Eq, x, sign);
                x = self.select(neg, zero, x);
                let end = self.imm(((h[axis] - 1) as f32).to_bits());
                let high = self.cmp(Cmp::Gt, x, end);
                x = self.select(high, end, x);
                let lo = self.b.push(Kind::Unary(U::F32ToU32), &[x]);
                if fp.taps > 1 {
                    let whole = self.b.push(Kind::Unary(U::U32ToF32), &[lo]);
                    let negative = self.alu(Alu::Xor, whole, sign);
                    let x = self.select(minus_zero, sign, x);
                    let w = self.b.push(Kind::Binary(Alu::Add, true), &[x, negative]);
                    let one = self.imm(1f32.to_bits());
                    let negative = self.alu(Alu::Xor, w, sign);
                    let inv = self.b.push(Kind::Binary(Alu::Add, true), &[one, negative]);
                    factors.push((w, inv));
                }
                lo
            };
            let pitch = self.imm(stride);
            let origin = self.alu(Alu::Mul, low, pitch);
            let upper = if axis < kind.filtered_axes() && fp.taps > 1 {
                let edge = self.cmp(Cmp::Eq, low, last);
                let next = self.alu(Alu::Add, origin, pitch);
                self.select(edge, origin, next)
            } else {
                origin
            };
            for (c, offset) in offsets.iter_mut().enumerate() {
                *offset = self.alu(
                    Alu::Add,
                    *offset,
                    if c & (1 << axis) == 0 { origin } else { upper },
                );
            }
            stride *= h[axis];
        }
        let pred = self.mem_predicate(lanes)?;
        let mut pixels = Vec::new();
        for offset in offsets {
            let mut regs = [0; 4];
            for (j, reg) in regs.iter_mut().enumerate() {
                let delta = self.imm(4 * j as u32);
                let mut address = vec![self.alu(Alu::Add, offset, delta)];
                address.extend(pred);
                *reg = self.b.push(Kind::Load(s, 4), &address);
            }
            pixels.push(regs);
        }
        Ok(self.interpolate(pixels, factors))
    }
    fn load_taps(
        &mut self,
        lanes: &[usize],
        s: u8,
        kind: Sample,
        fps: &[kir::texture::Footprint],
    ) -> Result<Cell> {
        if fps.iter().any(|fp| fp.taps != fps[0].taps) {
            return Err("incompatible texture filtering".into());
        }
        let mut pixels = Vec::new();
        for corner in 0..fps[0].taps {
            let ptr = fps
                .iter()
                .map(|fp| Global(s, fp.offsets[corner] as u64))
                .collect::<Vec<_>>();
            if ptr.iter().any(|p| matches!(p,Global(_,off) if off%16!=0)) {
                let mut regs = [0; 4];
                for (j, r) in regs.iter_mut().enumerate() {
                    let ptr = fps
                        .iter()
                        .map(|fp| Global(s, (fp.offsets[corner] + 4 * j) as u64))
                        .collect::<Vec<_>>();
                    let Cell::Data(reg, None) = self.global(lanes, &ptr, None, 1)? else {
                        return Err("invalid channel".into());
                    };
                    *r = reg;
                }
                pixels.push(regs);
                continue;
            }
            let reuse = lanes.len() == self.count
                && lanes.iter().copied().eq(0..self.count)
                && self.condition.is_none()
                && self.fault.is_none()
                && !self.b.written.contains(&s)
                && !self.spec.serial;
            if reuse
                && let Some((_, _, regs)) = self
                    .taps
                    .0
                    .iter()
                    .find(|(slot, at, _)| *slot == s && *at == ptr)
            {
                pixels.push(*regs);
                continue;
            }
            let Cell::Quad(regs) = self.global(lanes, &ptr, None, 4)? else {
                return Err("invalid tap width".into());
            };
            if reuse {
                if self.taps.0.len() == 12 {
                    self.taps.0.pop_front();
                }
                self.taps.0.push_back((s, ptr, regs));
            }
            pixels.push(regs);
        }
        let mut factors = Vec::new();
        for axis in 0..kind.filtered_axes() {
            if pixels.len() == 1 {
                break;
            }
            let w = self.table(
                lanes,
                &fps.iter()
                    .map(|fp| fp.weights[axis].to_bits())
                    .collect::<Vec<_>>(),
            )?;
            let inv = self.table(
                lanes,
                &fps.iter()
                    .map(|fp| (1.0 - fp.weights[axis]).to_bits())
                    .collect::<Vec<_>>(),
            )?;
            factors.push((w, inv));
        }
        Ok(self.interpolate(pixels, factors))
    }
    pub(super) fn interpolate(
        &mut self,
        mut pixels: Vec<[super::Reg; 4]>,
        factors: Vec<(super::Reg, super::Reg)>,
    ) -> Cell {
        for (w, inv) in factors {
            for i in 0..pixels.len() / 2 {
                for c in 0..4 {
                    let a = self
                        .b
                        .push(Kind::Binary(Alu::Mul, true), &[pixels[i * 2][c], inv]);
                    let b = self
                        .b
                        .push(Kind::Binary(Alu::Mul, true), &[pixels[i * 2 + 1][c], w]);
                    pixels[i][c] = self.b.push(Kind::Binary(Alu::Add, true), &[a, b]);
                }
            }
            pixels.truncate(pixels.len() / 2);
        }
        Cell::Quad(pixels[0])
    }
}

fn coords(args: &[Vec<Cell>], i: usize) -> Result<[u32; 3]> {
    let mut xyz = [0; 3];
    for (c, a) in xyz.iter_mut().zip(&args[1..]) {
        *c = a[i].number()? as u32;
    }
    Ok(xyz)
}

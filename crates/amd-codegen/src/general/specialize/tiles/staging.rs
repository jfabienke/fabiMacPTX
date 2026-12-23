// SPDX-License-Identifier: MIT OR Apache-2.0
//! Remove shared staging only after proving the global source and final
//! destination of every word of every fragment. No matrix payload is read.
use super::super::{Barrier, Memory, Scope, Space};
use super::{Cell, Global, Inst, Job, M, Node, Num, Op, Result, State, T, Type, View};
use kir::ir::{CopySource, Scalar};

#[derive(Clone, Copy, Default)]
struct Word {
    // Slot zero denotes a result tile. Nonzero slots are kernarg SGPRs.
    tag: Option<(u8, u32)>,
    read: bool,
    written: bool,
}

struct ResultTile {
    node: usize,
    format: M,
    locations: Vec<Option<Cell>>,
}

#[derive(Default)]
pub(super) struct Stage {
    shared: Vec<Word>,
    outputs: Vec<ResultTile>,
    open: bool,
    pending: bool,
}
fn address(ptr: Cell, ty: Type) -> Result<usize> {
    let n = ptr.number()?;
    let raw = match ty {
        Type::Ptr(Space::Generic) => {
            kir::interp::cast_address(ty, Type::Ptr(Space::Shared), n).map_err(|e| e.to_string())?
        }
        Type::Ptr(Space::Shared) => n,
        _ => return Err("expected shared matrix staging".into()),
    };
    if raw > 98304 || raw % 4 != 0 {
        return Err("invalid stage address".into());
    }
    Ok(raw as usize / 4)
}
impl Stage {
    fn write(&mut self, at: usize, tag: (u8, u32)) -> Result<()> {
        let w = self.shared.get_mut(at).ok_or("stage write beyond LDS")?;
        if w.read || w.written {
            return Err("unordered staging write".into());
        }
        w.tag = Some(tag);
        w.written = true;
        Ok(())
    }
    fn read(&mut self, at: usize) -> Result<(u8, u32)> {
        let w = self.shared.get_mut(at).ok_or("stage read beyond LDS")?;
        if w.written || self.pending || self.open {
            return Err("unpublished staging data".into());
        }
        w.read = true;
        w.tag.ok_or_else(|| "uninitialized staging word".into())
    }
    fn vector(&mut self, at: usize, src: Option<Cell>) -> Result<Cell> {
        if !at.is_multiple_of(4) {
            return Err("unaligned staging vector".into());
        }
        if let Some(Cell::Transfer(slot, base, None)) = src
            && slot != 0
        {
            for j in 0..4 {
                self.write(at + j, (slot, base + j as u32 * 4))?;
            }
            return Ok(Cell::Missing);
        }
        let (slot, base) = self.read(at)?;
        if src.is_some() || slot != 0 {
            return Err("unsupported staging source".into());
        }
        for j in 1..4 {
            if self.read(at + j)? != (slot, base + j as u32 * 4) {
                return Err("noncontiguous output vector".into());
            }
        }
        Ok(Cell::Transfer(slot, base, None))
    }
    fn layout(ptr: Cell, stride: Cell, ty: Type, m: M, acc: bool) -> Result<(usize, usize, usize)> {
        let size = if acc { m.accumulator() } else { m.element() }.bits() as usize / 8;
        let columns = if acc { m.side() } else { m.depth() };
        let stride = stride.number()?;
        if stride > 65536 || stride < columns as u64 || !(stride as usize * size).is_multiple_of(4)
        {
            return Err("invalid staged stride".into());
        }
        Ok((
            address(ptr, ty)?,
            stride as usize * size / 4,
            columns * size / 4,
        ))
    }
    pub(super) fn input(
        &mut self,
        ptr: Cell,
        stride: Cell,
        ty: Type,
        op: T,
        m: M,
    ) -> Result<(Cell, Cell)> {
        let acc = op == T::LoadC;
        let (at, pitch, width) = Self::layout(ptr, stride, ty, m, acc)?;
        let (slot, base) = self.read(at)?;
        let step = self
            .read(at + pitch)?
            .1
            .checked_sub(base)
            .ok_or("reversed matrix input")?;
        for r in 0..m.side() {
            for j in 0..width {
                let expected = u64::from(base) + r as u64 * u64::from(step) + 4 * j as u64;
                let (s, off) = self.read(at + r * pitch + j)?;
                if s == 0 || s != slot || u64::from(off) != expected {
                    return Err("non-affine matrix input".into());
                }
            }
        }
        let size = if acc { m.accumulator() } else { m.element() }.bits() / 8;
        if !step.is_multiple_of(size) {
            return Err("invalid staged matrix pitch".into());
        }
        Ok((Global(slot, base.into()), Num((step / size).into())))
    }
    pub(super) fn result(
        &mut self,
        ptr: Cell,
        stride: Cell,
        ty: Type,
        format: M,
        node: usize,
    ) -> Result<()> {
        let (at, pitch, width) = Self::layout(ptr, stride, ty, format, true)?;
        let id = self.outputs.len();
        if id >= 256 {
            return Err("output tile limit".into());
        }
        self.outputs.push(ResultTile {
            node,
            format,
            locations: vec![None; width * format.side()],
        });
        for r in 0..format.side() {
            for j in 0..width {
                self.write(
                    at + r * pitch + j,
                    (0, (id * 1024 + 4 * (r * width + j)) as u32),
                )?;
            }
        }
        Ok(())
    }
    fn publish(&mut self, at: Cell, value: Cell) -> Result<()> {
        let (Global(slot, base), Cell::Transfer(0, key, None)) = (at, value) else {
            return Err("invalid staged output".into());
        };
        if !base.is_multiple_of(16) || base > i32::MAX as u64 {
            return Err("output vector extent".into());
        }
        let tile = self
            .outputs
            .get_mut(key as usize / 1024)
            .ok_or("unknown tile")?;
        for j in 0..4 {
            let dst = tile
                .locations
                .get_mut(key as usize % 1024 / 4 + j)
                .ok_or("invalid tile component")?;
            if dst.replace(Global(slot, base + j as u64 * 4)).is_some() {
                return Err("duplicate output word".into());
            }
        }
        Ok(())
    }
}

impl State<'_> {
    pub(in super::super) fn begin_staging(&mut self) -> Result<()> {
        if self.count != 256
            || self.width != 256
            || !self.spec.images.is_empty()
            || self.spec.profile.is_some()
        {
            return Err("requires one independent matrix CTA".into());
        }
        self.tiles.stage = Some(Stage {
            shared: vec![Word::default(); self.spec.shared / 4],
            ..Stage::default()
        });
        Ok(())
    }
    pub(in super::super) fn stage_transfer(
        &mut self,
        lanes: &[usize],
        i: &Inst,
        args: &[Vec<Cell>],
        source: Option<Type>,
    ) -> Result<bool> {
        let stage = self.tiles.stage.as_mut().ok_or("missing staging graph")?;
        let vec4 = Type::Vector(4, Scalar::I32);
        let full = lanes.len() == self.count;
        let transfer = matches!(
            args.first().and_then(|v| v.first()),
            Some(Cell::Transfer(..))
        );
        let mut input = |addr: Cell| -> Result<Cell> {
            let Global(slot, base) = addr else {
                return Err("missing staged input".into());
            };
            let len = if self.b.panel.is_some() {
                i32::MAX as usize
            } else {
                self.spec
                    .regions
                    .get(usize::from(slot.checked_sub(4).ok_or("invalid staging slot")?) / 2)
                    .ok_or("unknown staging buffer")?
                    .1
            };
            if !base.is_multiple_of(16) || base > i32::MAX as u64 || base + 16 > len as u64 {
                return Err("staged input vector extent".into());
            }
            self.tiles.reads.insert(slot);
            Ok(Cell::Transfer(slot, base as u32, None))
        };
        let shared = Type::Ptr(Space::Shared);
        let mut results = Vec::new();
        match i.op {
            Op::Barrier {
                kind: Barrier::Sync,
                counted: false,
                ..
            } if full && args[0].iter().all(|v| *v == Num(0)) => {
                if stage.pending || stage.open {
                    return Err("unwaited staged copy".into());
                }
                for w in &mut stage.shared {
                    w.read = false;
                    w.written = false;
                }
            }
            Op::AsyncCopy {
                bytes: 16,
                source: CopySource::Size,
            } if full && args[2].iter().all(|v| *v == Num(16)) => {
                for (&dst, &src) in args[0].iter().zip(&args[1]) {
                    stage.vector(address(dst, self.types[&i.args[0]])?, Some(input(src)?))?;
                }
                stage.open = true;
            }
            Op::AsyncCommit if full && stage.open => {
                stage.open = false;
                stage.pending = true;
            }
            Op::AsyncWait(Some(0)) if full && !stage.open => stage.pending = false,
            Op::Load(_) if source == Some(Type::Ptr(Space::Param)) => return Ok(false),
            Op::Load(mem) if i.results[0].ty == vec4 => {
                for &p in &args[0] {
                    results.push(
                        if source == Some(shared)
                            && mem
                                == (Memory {
                                    scope: Scope::Cta,
                                    ..Memory::default()
                                })
                        {
                            stage.vector(address(p, shared)?, None)?
                        } else if source == Some(Type::Ptr(Space::Global))
                            && mem == Memory::default()
                        {
                            input(p)?
                        } else {
                            return Err("unexpected staging load".into());
                        },
                    );
                }
            }
            Op::Store(mem) if self.types[&i.args[1]] == vec4 => {
                for (&p, &v) in args[0].iter().zip(&args[1]) {
                    if source == Some(shared)
                        && mem
                            == (Memory {
                                scope: Scope::Cta,
                                ..Memory::default()
                            })
                    {
                        stage.vector(address(p, shared)?, Some(v))?;
                    } else if source == Some(Type::Ptr(Space::Global)) && mem == Memory::default() {
                        stage.publish(p, v)?;
                    } else {
                        return Err("unexpected staging store".into());
                    }
                }
            }
            Op::Pack if transfer && i.results[0].ty == vec4 => {
                for pos in 0..lanes.len() {
                    let Cell::Transfer(s, off, _) = args[0][pos] else {
                        return Err("inconsistent vector".into());
                    };
                    if !args
                        .iter()
                        .enumerate()
                        .all(|(j, col)| col[pos] == Cell::Transfer(s, off, Some(j as u8)))
                    {
                        return Err("permuted staging vector".into());
                    }
                    results.push(Cell::Transfer(s, off, None));
                }
            }
            Op::Extract(j) if transfer => {
                for &v in &args[0] {
                    let Cell::Transfer(s, off, None) = v else {
                        return Err("invalid staged extraction".into());
                    };
                    results.push(Cell::Transfer(s, off, Some(j)));
                }
            }
            Op::Const(_)
            | Op::Alu { .. }
            | Op::Cmp { .. }
            | Op::Convert { .. }
            | Op::Bitcast
            | Op::Tf32(_)
            | Op::Select
            | Op::Matrix(..)
            | Op::Pack
            | Op::Extract(_)
            | Op::Address
            | Op::AddrBits
            | Op::SpaceCast
            | Op::Special(_) => return Ok(false),
            _ => return Err(format!("unsupported staging operation {:?}", i.op)),
        }
        for (&lane, v) in lanes.iter().zip(results) {
            self.put(i.results[0].id, lane, v)?;
        }
        Ok(true)
    }
    pub(in super::super) fn finish_staging(&mut self) -> Result<()> {
        let stage = self.tiles.stage.take().ok_or("missing graph")?;
        if stage.outputs.len() != 64 || stage.open || stage.pending {
            return Err("expected a complete 8x8 grid of tiles".into());
        }
        if self.b.panel.is_some() {
            self.b.required_shared = stage
                .shared
                .iter()
                .rposition(|w| w.tag.is_some())
                .map_or(0, |i| 4 * (i + 1));
        }
        let mut jobs = Vec::new();
        for tile in stage.outputs {
            let m = tile.format;
            let bytes = m.accumulator().bits() / 8;
            let width = m.side() * bytes as usize / 4;
            let Some(Global(slot, base)) = tile.locations[0] else {
                return Err("missing output origin".into());
            };
            let Some(Global(_, next)) = tile.locations[width] else {
                return Err("missing second row".into());
            };
            let pitch = next
                .checked_sub(base)
                .filter(|n| *n <= 65536 * 8 && n.is_multiple_of(bytes.into()))
                .ok_or("invalid output pitch")?;
            for (j, word) in tile.locations.into_iter().enumerate() {
                if word
                    != Some(Global(
                        slot,
                        base + (j / width) as u64 * pitch + (j % width) as u64 * 4,
                    ))
                {
                    return Err("non-affine matrix output".into());
                }
            }
            let dst = self.matrix_view(
                Global(slot, base),
                Num(pitch / u64::from(bytes)),
                T::StoreD,
                m,
            )?;
            jobs.push(self.tiles.seeded(tile.node, m, dst)?);
        }
        jobs.sort_by_key(|j| j.d.base);
        let first = &jobs[0];
        for (i, job) in jobs.iter().enumerate() {
            first.check_group(job, (i / 8) as u32, (i % 8) as u32)?;
        }
        self.b.tile_groups = Some(64);
        if first.dynamic != self.b.panel.is_some() {
            return Err("missing runtime scale".into());
        }
        first.emit(&mut self.b.tile_code, false);
        if let Some(compact) = &mut self.b.compact_tile {
            first.emit(compact, true);
        }
        if self.b.tile_code.len() > 65536 {
            return Err("staged instruction limit".into());
        }
        Ok(())
    }
}

// In staged GEMM the scaled C tile is the *initial* accumulator.
// Preserve that order through every panel and scale the result last.
impl super::Graph {
    fn seeded(&self, id: usize, m: M, d: View) -> Result<Job> {
        let ty = Type::Scalar(m.accumulator());
        let (t, mut acc, alpha, dynamic) = match self.nodes[id] {
            Node::Scale(t, a, n) => (t, a, n, false),
            Node::ParamScale(t, a, 0) => (t, a, 0, true),
            other => return Err(format!("missing final tile scale {other:?}")),
        };
        let Node::Product(kind, ..) = self.nodes[acc] else {
            return Err("missing staged product".into());
        };
        if t != ty || kind.output() != m.output() {
            return Err("wrong accumulator type".into());
        }
        let mut panels = Vec::new();
        while let Node::Product(k, a, b, prior) = self.nodes[acc] {
            if kind != k || panels.len() >= 1024 {
                return Err("unsupported staged panel count or type".into());
            }
            panels.push([self.input(a, k, T::LoadA)?, self.input(b, k, T::LoadB)?]);
            acc = prior;
        }
        panels.reverse();
        let (t, src, beta) = match self.nodes[acc] {
            Node::Scale(t, a, n) if !dynamic => (t, a, n),
            Node::ParamScale(t, a, 2) if dynamic => (t, a, 0),
            other => return Err(format!("invalid tile initializer {other:?}")),
        };
        let Node::Read(T::LoadC, format, c) = self.nodes[src] else {
            return Err("missing C tile".into());
        };
        if t != ty || format.output() != kind.output() {
            return Err("invalid C tile type".into());
        }
        Ok(Job {
            m: kind,
            c,
            d,
            panels,
            alpha,
            beta,
            seeded: true,
            dynamic,
        })
    }
}
impl Job {
    // All coordinates, panel order and strides must match the one
    // machine body parameterized by workgroup_id_x.
    fn check_group(&self, job: &Self, row: u32, col: u32) -> Result<()> {
        let side = self.m.side() as u32;
        let size = self.m.accumulator().bits() / 8;
        let matches = |x: View, y: View, r: u32, c: u32| {
            x.slot == y.slot
                && x.pitch == y.pitch
                && x.base + side * (r * x.pitch + c * size) == y.base
        };
        if self.dynamic != job.dynamic
            || self.m != job.m
            || self.alpha != job.alpha
            || self.beta != job.beta
            || self.panels.len() != job.panels.len()
            || !matches(self.c, job.c, row, col)
            || !matches(self.d, job.d, row, col)
            || self.panels.iter().zip(&job.panels).any(|(x, y)| {
                x[0].1 != y[0].1
                    || x[1].1 != y[1].1
                    || !matches(x[0].0, y[0].0, row, 0)
                    || !matches(x[1].0, y[1].0, col, 0)
                    || x[0].0.pitch != self.panels[0][0].0.pitch
                    || x[1].0.pitch != self.panels[0][1].0.pitch
            })
        {
            return Err("unsupported matrix workgroup mapping".into());
        }
        Ok(())
    }
}

use super::{Fp64Op, I, V, X, address as lane_address, bump, load, mov, offset, vm};
use crate::{
    fp64::shift,
    matrix::{mask, shr},
};
impl Job {
    fn scale(&self, dst: u8, src: u8, factor: u8) -> I {
        let reg = |r| X::Vgpr(V(r));
        match self.m {
            M::F64 => I::VF64 {
                op: Fp64Op::Mul,
                dst: V(dst),
                a: V(src),
                b: V(factor),
            },
            M::U8 => I::VMulLoU32 {
                dst: V(dst),
                lhs: reg(src),
                rhs: reg(factor),
            },
            _ => I::VMulF32 {
                dst: V(dst),
                lhs: reg(src),
                rhs: V(factor),
            },
        }
    }

    pub(super) fn seed(&self, code: &mut Vec<I>, compact: bool) {
        let wide = self.m == M::F64;
        let side = self.m.side().trailing_zeros();
        // Row and column die before v6..7 become operand scratch. The
        // panel offsets die before the epilogue materializes alpha in
        // v12..13. Beta occupies v14..15 throughout the C seed.
        let (row, col, a, b) = if compact {
            (6, 7, 12, 13)
        } else {
            (26, 27, 24, 25)
        };
        code.extend([
            I::VMovB32 {
                dst: V(row),
                src: X::Scalar(amd_isa::ScalarSrc::Sgpr(amd_isa::Sgpr(2))),
            },
            mask(col, row, 7),
            shr(row, row, 3),
            shift(a, row, side + self.panels[0][0].0.pitch.trailing_zeros()),
            shift(b, col, side + self.panels[0][1].0.pitch.trailing_zeros()),
            shift(col, col, side + if wide { 3 } else { 2 }),
        ]);
        for (reg, view) in [(4, self.c), (5, self.d)] {
            let pitch = view.pitch.trailing_zeros();
            if wide {
                if reg == 4 {
                    lane_address(code, reg, &[(7, 3), (48, pitch as i8 - 4)]);
                } else {
                    lane_address(
                        code,
                        reg,
                        &[(7, 3), (48, pitch as i8 - 4), (8, pitch as i8 - 1)],
                    );
                }
            } else {
                lane_address(code, reg, &[(15, 2), (48, pitch as i8 - 2)]);
            }
            offset(code, reg, view.base);
            code.extend([shift(1, row, pitch + side), bump(reg, 1), bump(reg, col)]);
        }
        if !self.dynamic {
            code.extend([mov(14, self.beta as u32), mov(15, (self.beta >> 32) as u32)]);
        }
        for j in 0..if wide { 2 } else { 4 } {
            if j > 0 {
                offset(code, 4, self.c.pitch * if wide { 4 } else { 1 });
            }
            code.push(load(8, 4, self.c.slot, 0));
            if wide {
                code.push(load(9, 4, self.c.slot, 4));
            }
            code.extend([vm(), self.scale(16 + j * if wide { 2 } else { 1 }, 8, 14)]);
        }
    }
    pub(super) fn store_scaled(&self, code: &mut Vec<I>) {
        let wide = self.m == M::F64;
        let factor = |v, n| {
            if self.dynamic {
                I::VMovB32 {
                    dst: V(v),
                    src: X::Scalar(amd_isa::ScalarSrc::Sgpr(amd_isa::Sgpr(v))),
                }
            } else {
                mov(v, n)
            }
        };
        code.push(factor(12, self.alpha as u32));
        if wide {
            code.extend([
                factor(13, (self.alpha >> 32) as u32),
                mask(1, 0, 8),
                I::VCmpNeU32 {
                    lhs: X::from_u32(0),
                    rhs: V(1),
                },
            ]);
            for j in 0..2 {
                code.push(I::VCndMaskB32 {
                    dst: V(6 + j),
                    false_src: X::Vgpr(V(16 + j)),
                    true_src: V(18 + j),
                });
            }
        }
        for j in 0..if wide { 1 } else { 4 } {
            if j > 0 {
                offset(code, 5, self.d.pitch);
            }
            code.push(self.scale(8, if wide { 6 } else { 16 + j }, 12));
            for w in 0..if wide { 2 } else { 1 } {
                code.push(I::GlobalStoreU32 {
                    data: V(8 + w),
                    vaddr: V(5),
                    saddr: super::S(self.d.slot),
                    offset: i32::from(w) * 4,
                });
            }
            code.push(vm());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{Cell, Global, Job, M, Num, Result, Space, Stage, T, Type, View, Word};

    #[test]
    fn compact_panel_keeps_both_tf32_slices_in_range() {
        use super::super::panel_address;
        use super::{I, V, bump, mov};
        for base in [0, 4079, 4080, 4095, 4096, u32::MAX - 16] {
            let (high, low) = panel_address(base);
            assert_eq!(high + low, base);
            assert!(low + 16 <= 4095);
        }

        let view = |slot, base, pitch| View { slot, base, pitch };
        let mut job = Job {
            dynamic: true,
            seeded: true,
            m: M::Tf32,
            c: view(8, 0, 256),
            d: view(10, 0, 256),
            panels: [(4076, 256), (4080, 256), (4100, 256), (4, 256), (8, 512)]
                .map(|(base, pitch)| [(view(4, base, pitch), false), (view(6, 24, 256), false)])
                .into(),
            alpha: 0,
            beta: 0,
        };
        let emit = |job: &Job, compact| {
            let mut code = Vec::new();
            job.emit(&mut code, compact);
            code
        };
        let code = emit(&job, true);
        let loads = |addr| {
            code.iter()
                .filter_map(|op| match op {
                    I::GlobalLoadU32 {
                        vaddr: V(reg),
                        offset,
                        ..
                    } if *reg == addr => Some(*offset),
                    _ => None,
                })
                .collect::<Vec<_>>()
        };
        assert_eq!(loads(2), [4076, 4092, 0, 16, 4, 20, 4, 20, 8, 24]);
        assert_eq!(loads(3), [24, 40].repeat(5));
        for delta in [4080, 16, 4096u32.wrapping_neg()] {
            assert!(code.windows(2).any(|w| w == [mov(1, delta), bump(2, 1)]));
        }
        // Only A changes pitch. Rebuild its lane address and reapply its group offset.
        assert_eq!(code.iter().filter(|i| **i == bump(2, 12)).count(), 2);
        assert_eq!(code.iter().filter(|i| **i == bump(3, 13)).count(), 1);
        job.dynamic = false;
        assert_eq!(emit(&job, true), emit(&job, false));
    }

    #[test]
    fn staged_input_requires_publication_and_affine_provenance() -> Result<()> {
        let mut stage = Stage {
            shared: vec![Word::default(); 128],
            ..Stage::default()
        };
        let input =
            |s: &mut Stage| s.input(Num(0), Num(16), Type::Ptr(Space::Shared), T::LoadA, M::F16);
        assert!(input(&mut Stage::default()).is_err());
        for at in 0..128 {
            stage.write(at, (4, (at / 8 * 64 + at % 8 * 4) as u32))?;
        }
        assert!(input(&mut stage).is_err());
        for w in &mut stage.shared {
            w.written = false;
        }
        stage.pending = true;
        assert!(input(&mut stage).is_err());
        stage.pending = false;
        assert_eq!(input(&mut stage)?, (Global(4, 0), Num(32)));
        assert!(stage.write(0, (6, 0)).is_err());
        stage.shared[127].tag = Some((6, 988));
        assert!(input(&mut stage).is_err());
        stage.shared[127].tag = Some((4, 984));
        assert!(input(&mut stage).is_err());
        Ok(())
    }

    #[test]
    fn staged_output_requires_distinct_complete_vectors() -> Result<()> {
        let mut stage = Stage {
            shared: vec![Word::default(); 256],
            ..Stage::default()
        };
        stage.result(Num(0), Num(16), Type::Ptr(Space::Shared), M::F16, 0)?;
        for w in &mut stage.shared {
            w.written = false;
        }
        let first = stage.vector(0, None)?;
        assert!(stage.vector(1, None).is_err());
        stage.publish(Global(6, 0), first)?;
        assert!(stage.publish(Global(6, 16), first).is_err());
        assert!(
            stage
                .publish(Global(6, 16), Cell::Transfer(0, 1024, None))
                .is_err()
        );
        stage.shared[7].tag = Some((0, 24));
        assert!(stage.vector(4, None).is_err());
        Ok(())
    }

    #[test]
    fn staged_groups_check_both_panel_offsets() -> Result<()> {
        let view = |slot, base| View {
            slot,
            base,
            pitch: 256,
        };
        let make = |row: u32, col: u32| Job {
            dynamic: false,
            seeded: true,
            m: M::F16,
            c: view(8, row * 4096 + col * 64),
            d: view(10, row * 4096 + col * 64),
            panels: vec![[(view(4, row * 4096), false), (view(6, col * 4096), false)]],
            alpha: 1,
            beta: 0,
        };
        let first = make(0, 0);
        let mut next = make(2, 3);
        first.check_group(&next, 2, 3)?;
        assert!(first.check_group(&next, 3, 2).is_err());
        next.panels[0][1].0.base += 16;
        assert!(first.check_group(&next, 2, 3).is_err());
        Ok(())
    }
}

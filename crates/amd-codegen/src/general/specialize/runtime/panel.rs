// SPDX-License-Identifier: MIT OR Apache-2.0
//! Strip-mine a grid-stride GEMM into independent batches of 64 wave jobs.
//! Each Plane is a symbolic pointer slot plus base + row*r + column*c.
//! Tile coordinates, allocations, and the two factors remain runtime values.
use super::{
    AbiArg, AbiLayout, Alu, AmdTarget, Builder, Cell, Cmp, Data, Inst, Instant, Kernel, Kind,
    Launch, Num, Op, Result, ReusableProgram, SimMemory, SimReport, Space, Special, State, Type,
    bad, emit, execute_decoded, verify_hsaco_against_contract,
};
use Cell::{Factor, GridExit, GridTest, NextTile, Plane, Stride};
use kir::ir::{Float, Memory, Scalar, Terminator};
pub(in crate::general::specialize) const MAX_STAGING: usize = 96 * 1024;
#[derive(Clone, Debug, PartialEq, Eq)]
pub(in crate::general) struct Plan {
    side: u64,
    ty: Type,
    strides: [Option<[u64; 2]>; 4],
    extent: [usize; 4],
    entry: bool,
    latch: bool,
    scale: bool,
}
impl Plan {
    pub(super) fn new(k: &Kernel, block: [u32; 3]) -> Result<Self> {
        if block != [256, 1, 1] || k.params.len() != 6 || k.layout.local != 0 || !k.data.is_empty()
        {
            return Err("unsupported staged grid ABI".into());
        }
        let ty = k.params[4].ty;
        if !matches!(ty, Type::I32 | Type::Scalar(Scalar::F32 | Scalar::F64))
            || k.params.iter().enumerate().any(|(i, p)| {
                p.ty != if i < 4 { Type::I64 } else { ty }
                    || p.offset
                        != if i <= 4 {
                            8 * i as u64
                        } else {
                            32 + k.params[4].size as u64
                        }
            })
        {
            return Err("unsupported matrix parameters".into());
        }
        let mut side = 0;
        for i in k.blocks.iter().flat_map(|b| &b.insts) {
            if let Op::Const(n) = i.op
                && i.results[0].ty == Type::I32
                && n > 0
                && n < 1 << 29
            {
                let area = (1 << 29) - n;
                if area.is_power_of_two()
                    && area.trailing_zeros().is_multiple_of(2)
                    && area <= 65536
                {
                    side = 1 << (area.trailing_zeros() / 2);
                }
            }
        }
        if side < 2 {
            return Err("missing grid mask".into());
        }
        Ok(Self {
            side,
            ty,
            extent: [0; 4],
            strides: [None; 4],
            entry: false,
            latch: false,
            scale: false,
        })
    }
    fn tile(&self) -> Cell {
        Plane(0, 0, self.side, 1)
    }
    fn mask(&self) -> u64 {
        (1 << 29) - self.side * self.side
    }
    fn operand(&self, op: &Op, ty: Type, x: Cell, y: Cell) -> Result<Cell> {
        let kind = match *op {
            Op::Alu { kind, float, .. } if float == Float::default() => kind,
            Op::Convert {
                from_signed: false, ..
            } if ty == Type::I64 && matches!(x, Plane(0, ..)) => return Ok(x),
            Op::Address | Op::SpaceCast
                if matches!(ty, Type::Ptr(Space::Global | Space::Generic))
                    && matches!(x, Plane(4 | 6 | 8 | 10, ..)) =>
            {
                return Ok(x);
            }
            Op::AddrBits if ty == Type::I64 => return Ok(x),
            Op::Cmp { kind, .. }
                if y == Num(0)
                    && matches!(
                        (x, kind),
                        (GridTest(false), Cmp::Ne) | (GridTest(true), Cmp::Eq)
                    ) =>
            {
                return Ok(GridExit(x == GridTest(true)));
            }
            _ => return Err(format!("invalid tile operation {op:?} {x:?} {y:?}")),
        };
        if !matches!(ty, Type::I32 | Type::I64) {
            return Err("invalid tile arithmetic".into());
        }
        if kind == Alu::Add
            && ((x == self.tile() && y == Stride) || (x == Stride && y == self.tile()))
        {
            return Ok(NextTile);
        }
        if kind == Alu::And && (x == self.tile() || x == NextTile) && y == Num(self.mask()) {
            return Ok(GridTest(x == NextTile));
        }
        let split = |v| match v {
            Plane(s, b, r, c) => Ok((s, b, r, c)),
            Num(n) => Ok((0, n, 0, 0)),
            _ => Err("invalid affine term"),
        };
        let (s, b, r, c) = split(x)?;
        let (t, d, u, v) = split(y)?;
        let add = |a: u64, b| a.checked_add(b).ok_or("tile sum overflow");
        let mul = |a: u64, b| a.checked_mul(b).ok_or("tile product overflow");
        let max = self.side - 1;
        let span = |a: u64| {
            if a == 0 {
                Ok(0)
            } else if a.is_power_of_two() {
                mul(a, max)
            } else {
                Err("non-bitwise stride")
            }
        };
        let bits = |base, row, col| -> Result<u64> {
            let (h, l) = (span(row)?, span(col)?);
            if h & l != 0 || base & (h | l) != 0 {
                return Err("overlapping plane fields".into());
            }
            Ok(base | h | l)
        };
        let (base, row, col) = match kind {
            Alu::Add | Alu::Or if s == 0 || t == 0 => {
                if kind == Alu::Or && (s + t != 0 || bits(b, r, c)? & bits(d, u, v)? != 0) {
                    return Err("overlapping tile OR".into());
                }
                (add(b, d)?, add(r, u)?, add(c, v)?)
            }
            Alu::Mul | Alu::Shl if s == 0 && t == 0 && u == 0 && v == 0 => {
                let q = if kind == Alu::Shl {
                    1u64.checked_shl(u32::try_from(d).map_err(bad)?)
                        .ok_or("tile shift")?
                } else {
                    d
                };
                (mul(b, q)?, mul(r, q)?, mul(c, q)?)
            }
            Alu::And | Alu::Shr if s == 0 && t == 0 && u == 0 && v == 0 => {
                bits(b, r, c)?;
                let f = |n: u64| -> Result<u64> {
                    if kind == Alu::And {
                        let mask = span(n)?;
                        if mask & d == 0 {
                            Ok(0)
                        } else if mask & d == mask {
                            Ok(n)
                        } else {
                            Err("partial tile field".into())
                        }
                    } else if d >= 32 {
                        Err("invalid grid shift".into())
                    } else if span(n)? >> d == 0 {
                        Ok(0)
                    } else if n >> d == 0 {
                        Err("partial grid shift".into())
                    } else {
                        Ok(n >> d)
                    }
                };
                (
                    if kind == Alu::And {
                        b & d
                    } else {
                        b.checked_shr(d as u32).ok_or("shift")?
                    },
                    f(r)?,
                    f(c)?,
                )
            }
            _ => return Err(format!("unsupported tile expression {x:?} {kind:?} {y:?}")),
        };
        let limit = add(base, mul(add(row, col)?, max)?)?;
        if limit > i32::MAX as u64 {
            return Err("tile expression exceeds signed range".into());
        }
        if s + t == 0 && row == 0 && col == 0 {
            Ok(Num(base))
        } else {
            Ok(Plane(s + t, base, row, col))
        }
    }
    fn vector(&mut self, ptr: Cell, write: bool) -> Result<Cell> {
        let Plane(s, b, r, c) = ptr else {
            return Err("lost panel provenance".into());
        };
        if !matches!(s, 4 | 6 | 8 | 10) || (s == 10) != write || (r | c | b) & 15 != 0 {
            return Err("unexpected panel access".into());
        }
        let j = usize::from((s - 4) / 2);
        if self.strides[j].replace([r, c]).is_some_and(|p| p != [r, c]) {
            return Err(format!("inconsistent panel strides {s} {r} {c}"));
        }
        self.extent[j] = self.extent[j].max(b as usize + 16);
        Ok(Cell::Global(s, b))
    }
}
impl State<'_> {
    pub(in crate::general::specialize) fn panel_issue(
        &mut self,
        lanes: &[usize],
        i: &Inst,
        args: &mut [Vec<Cell>],
        src: Option<Type>,
    ) -> Result<bool> {
        let plan = self.b.panel.as_mut().ok_or("missing panel plan")?;
        let dst = i.results.first();
        let same = match i.op {
            Op::Special(Special::CtaidX) => plan.tile(),
            Op::Special(Special::NctaidX) => Stride,
            Op::Load(m) if src == Some(Type::Ptr(Space::Param)) && m == Memory::default() => {
                let off = args[0][0].number()?;
                if !args[0].iter().all(|v| *v == Num(off)) {
                    return Err("nonuniform parameter load".into());
                }
                let ty = dst.ok_or("parameter result")?.ty;
                match off {
                    0 | 8 | 16 | 24 if ty == Type::I64 => Plane(4 + (off / 4) as u8, 0, 0, 0),
                    32 if ty == plan.ty => Factor(0),
                    36 | 40
                        if ty == plan.ty
                            && off
                                == if ty == Type::Scalar(Scalar::F64) {
                                    40
                                } else {
                                    36
                                } =>
                    {
                        Factor(1)
                    }
                    _ => return Err("invalid panel parameter".into()),
                }
            }
            Op::Alu {
                kind: Alu::Div,
                signed,
                float,
                ..
            } if args[0].iter().all(|v| *v == Factor(1))
                && args[1].iter().all(|v| *v == Factor(0))
                && float == Float::default() =>
            {
                if plan.scale || dst.ok_or("missing scale")?.ty != plan.ty {
                    return Err("unexpected scale".into());
                }
                plan.scale = true;
                let ty = plan.ty;
                let alpha = self.b.push(Kind::Scalar(12), &[]);
                let beta = self.b.push(
                    Kind::Scalar(if ty == Type::Scalar(Scalar::F64) {
                        14
                    } else {
                        13
                    }),
                    &[],
                );
                let result = match ty {
                    Type::I32 => vec![self.div_rem(Alu::Div, beta, alpha, signed)],
                    Type::Scalar(Scalar::F32) => vec![self.div_f32(beta, alpha)],
                    Type::Scalar(Scalar::F64) => {
                        let ah = self.b.push(Kind::Scalar(13), &[]);
                        let bh = self.b.push(Kind::Scalar(15), &[]);
                        let Data(lo, Some(hi)) = self.div_f64([beta, bh], [alpha, ah])? else {
                            return Err("invalid quotient".into());
                        };
                        vec![lo, hi]
                    }
                    _ => return Err("invalid scalar type".into()),
                };
                self.b.push(Kind::PanelScale(result.len() == 2), &result);
                Factor(2)
            }
            Op::Load(_) | Op::Store(_) | Op::AsyncCopy { .. } => {
                let pos = usize::from(matches!(i.op, Op::AsyncCopy { .. }));
                if self.types[&i.args[pos]] == Type::Ptr(Space::Global) {
                    for addr in &mut args[pos] {
                        *addr = plan.vector(*addr, matches!(i.op, Op::Store(_)))?;
                    }
                }
                return Ok(false);
            }
            _ if args.iter().any(|a| {
                matches!(a.first(), Some(Plane(..) | GridTest(_) | NextTile | Stride))
            }) =>
            {
                let d = dst.ok_or("missing plane result")?;
                let mut out = Vec::with_capacity(lanes.len());
                for j in 0..lanes.len() {
                    out.push(plan.operand(
                        &i.op,
                        d.ty,
                        args[0][j],
                        args.get(1).map_or(Num(0), |a| a[j]),
                    )?);
                }
                for (&lane, v) in lanes.iter().zip(out) {
                    self.put(d.id, lane, v)?;
                }
                return Ok(true);
            }
            _ => return Ok(false),
        };
        let id = dst.ok_or("missing grid value")?.id;
        for &l in lanes {
            self.put(id, l, same)?;
        }
        Ok(true)
    }
    pub(in crate::general::specialize) fn panel_edge(
        &mut self,
        k: &Kernel,
        pc: usize,
        lanes: &[usize],
    ) -> Result<Option<bool>> {
        let Terminator::Cond { pred, yes, no } = &k.blocks[pc].term else {
            return Ok(None);
        };
        let GridExit(latch) = self.get(*pred, lanes[0])? else {
            return Ok(None);
        };
        let exit = if latch { no } else { yes };
        let returning = &k.blocks[exit.target.0];
        if lanes.len() != self.count
            || !returning.insts.is_empty()
            || returning.term != Terminator::Return
            || lanes
                .iter()
                .any(|&l| self.get(*pred, l) != Ok(GridExit(latch)))
        {
            return Err("nonuniform matrix grid exit".into());
        }
        let plan = self.b.panel.as_ref().ok_or("missing plan")?;
        if latch {
            if !plan.entry || plan.latch || yes.target.0 >= pc {
                return Err("invalid matrix backedge".into());
            }
            // A new launch of the tile body can replace this edge only
            // if every loop input is unchanged except the tile counter.
            for &l in lanes {
                let mut changed = false;
                for (d, &v) in k.blocks[yes.target.0].args.iter().zip(&yes.args) {
                    let before = self.get(d.id, l)?;
                    let after = self.get(v, l)?;
                    if before == plan.tile() && after == NextTile {
                        changed = true;
                    } else if before != after {
                        return Err(format!(
                            "noninvariant panel input {:?} {before:?} {after:?}",
                            d.id
                        ));
                    }
                }
                if !changed {
                    return Err("missing grid step".into());
                }
            }
            self.b.panel.as_mut().ok_or("plan")?.latch = true;
        } else {
            if plan.entry || plan.latch || no.target.0 <= pc {
                return Err("invalid matrix entry".into());
            }
            self.b.panel.as_mut().ok_or("plan")?.entry = true;
        }
        Ok(Some(false))
    }
}
pub(super) fn finish(
    k: &Kernel,
    mut b: Builder,
    target: AmdTarget,
    now: Instant,
    alternate: Option<&mut Option<ReusableProgram>>,
) -> Result<ReusableProgram> {
    let plan = b.panel.take().ok_or("missing matrix plan")?;
    if !plan.entry
        || !plan.latch
        || !plan.scale
        || plan.strides.contains(&None)
        || b.tile_groups != Some(64)
        || b.fault_bytes != 0
        || b.zero_lds != 0
        || b.written.len() != 1
        || !b.written.contains(&10)
        || !b.checks.is_empty()
        || b.steps.iter().any(|s| {
            !matches!(
                s.kind,
                Kind::Thread
                    | Kind::Literal(_)
                    | Kind::Scalar(_)
                    | Kind::Binary(..)
                    | Kind::Pair
                    | Kind::High
                    | Kind::Double(_)
                    | Kind::Compare(..)
                    | Kind::Select
                    | Kind::Unary(_)
                    | Kind::Fma
                    | Kind::PanelScale(_)
            )
        })
    {
        return Err("unproven matrix schedule".into());
    }
    let wide = plan.ty == Type::Scalar(Scalar::F64);
    let args = k
        .params
        .iter()
        .zip(["a", "b", "c", "d", "alpha", "beta"])
        .enumerate()
        .map(|(i, (p, name))| AbiArg {
            name: name.into(),
            offset: p.offset as u32,
            size: p.size as u32,
            is_global_buffer: i < 4,
            is_const: i < 3,
            type_name: if i < 4 {
                "uint*"
            } else if wide {
                "ulong"
            } else {
                "uint"
            }
            .into(),
        })
        .collect();
    let abi = AbiLayout {
        args,
        kernarg_size: k.layout.param as u32,
        kernarg_align: 8,
        enable_kernarg_ptr: true,
        enable_workgroup_id_x: true,
        enable_workitem_id_x: true,
    };
    let (mut code, allocation) =
        emit(target, &b.steps, &abi, 64, 0, &mut Default::default(), None)?;
    if !matches!(code.pop(), Some(amd_isa::AmdInst::SEndpgm)) {
        return Err("invalid scale prologue".into());
    }
    let assemble = |mut code: Vec<_>, mut body: Vec<_>, plan: Plan| -> Result<ReusableProgram> {
        code.append(&mut body);
        code.push(amd_isa::AmdInst::SEndpgm);
        let artifact = crate::lower::finalize_artifact(
            target,
            "kir_main",
            64,
            abi.clone(),
            32,
            "reusable",
            true,
            &code,
            now.elapsed().as_micros() as u64,
        )
        .map_err(bad)?
        .with_allocation(allocation);
        Ok(ReusableProgram {
            artifact,
            panel: Some(plan),
            block: b.block,
            params: k.layout.param,
            shared: k.layout.shared,
            required: b.required_shared,
            sync: Default::default(),
            audit_lds: false,
            needs_private_lds: false,
            log: None,
            faults: false,
            frame: 0,
            multidimensional: false,
            ordered: false,
            clock: false,
        })
    };
    // Share the verified scale prologue, never the final code object.
    // The alternate has its own hazard, descriptor and decoded checks.
    let control = assemble(code.clone(), b.tile_code, plan.clone())?;
    if let (Some(out), Some(body)) = (alternate, b.compact_tile)
        && control.artifact.report().code_bytes <= 512 * 1024
        && body.len() <= 65536
    {
        *out = Some(assemble(code, body, plan)?);
    }
    Ok(control)
}

impl Plan {
    pub(super) fn execute(
        &self,
        prog: &ReusableProgram,
        launch: Launch,
        params: &[u8],
        arena: &mut [u8],
        ranges: &[(usize, usize)],
        logical: [u32; 3],
    ) -> Result<(SimReport, Option<u32>)> {
        let area = self.side * self.side;
        if launch.block != prog.block
            || logical[1..] != [1, 1]
            || launch.grid[0] == 0
            || u64::from(logical[0]) + area >= 1 << 29
            || params.len() != prog.params
            || prog
                .shared
                .checked_add(launch.dynamic_shared)
                .is_none_or(|n| n < prog.required || n > MAX_STAGING)
        {
            return Err("incompatible matrix dispatch".into());
        }
        let art = prog.artifact();
        let info = verify_hsaco_against_contract(art.hsaco_bytes(), art.target(), art.contract())
            .map_err(bad)?;
        let text = &art.hsaco_bytes()[info.code_file_offset..][..info.code_bytes];
        let code = amd_isa::decode_program(art.target().arch(), text).map_err(bad)?;
        let mut mem = SimMemory::new();
        mem.separate_word_arrays();
        let mut regions = [0..0, 0..0, 0..0, 0..0];
        let mut bases = [0u64; 4];
        for (i, p) in params[..32].as_chunks::<8>().0.iter().enumerate() {
            let start = usize::try_from(u64::from_le_bytes(*p)).map_err(bad)?;
            let end = ranges
                .iter()
                .filter_map(|&(b, n)| {
                    b.checked_add(n)
                        .filter(|&e| b <= start && start < e && e <= arena.len())
                })
                .min()
                .ok_or("missing matrix binding")?;
            if !start.is_multiple_of(16) || end - start > i32::MAX as usize {
                return Err("invalid matrix base or extent".into());
            }
            regions[i] = start..end;
            bases[i] = mem.alloc(["a", "b", "c", "d"][i], &arena[start..end], i == 3);
        }
        if regions[..3]
            .iter()
            .any(|r| r.start < regions[3].end && regions[3].start < r.end)
        {
            return Err("matrix output aliases input".into());
        }
        let mut result = SimReport {
            workgroups: 0,
            waves_executed: 0,
            instructions_executed: 0,
        };
        let mut bytes = params.to_vec();
        let ka = mem.alloc("kernarg", &bytes, false);
        // CUDA may expose fewer physical CTAs than its logical grid stride.
        // Rebase each of the four runtime pointers at the current panel.
        for group in 0..area.min(u64::from(launch.grid[0])) {
            let mut tile = group;
            while tile < area {
                for (i, word) in bytes[..32].as_chunks_mut::<8>().0.iter_mut().enumerate() {
                    let [r, c] = self.strides[i].ok_or("missing matrix stride")?;
                    let offset = tile / self.side * r + tile % self.side * c;
                    if offset + self.extent[i] as u64 > regions[i].len() as u64 {
                        return Err(format!("panel {tile} exceeds matrix {i}"));
                    }
                    *word = (bases[i] + offset).to_le_bytes();
                }
                mem.next_dispatch(ka, &bytes)?;
                let stats =
                    execute_decoded(art.target(), &info.descriptor, &code, 64, 64, ka, &mut mem)
                        .map_err(bad)?;
                result.workgroups += stats.workgroups;
                result.waves_executed += stats.waves_executed;
                result.instructions_executed += stats.instructions_executed;
                tile += u64::from(logical[0]);
            }
        }
        mem.verify_all_guards().map_err(bad)?;
        arena[regions[3].clone()]
            .copy_from_slice(mem.payload_at(bases[3]).ok_or("missing matrix output")?);
        Ok((result, None))
    }
}

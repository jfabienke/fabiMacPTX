// SPDX-License-Identifier: MIT OR Apache-2.0
//! Track a whole warp's fragment provenance through SSA and scalarized
//! epilogues. Emit a wave64 job only when all components agree.
mod staging;
use super::Cell::Tile;
use super::{Alu, Cell, Float, Global, Inst, Num, Op, Result, State, Type};
use crate::fp64::{bump, mov, vm};
use crate::tensor::address;
use amd_isa::{AmdInst as I, Fp64Op, Mfma, SgprPair as S, VecSrc as X, Vgpr as V};
use kir::ir::{Matrix as M, MatrixOp as T, Rounding, Scalar};

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct View {
    slot: u8,
    base: u32,
    pitch: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
enum Node {
    Zero,
    Read(T, M, View),
    Round(usize),
    Product(M, usize, usize, usize),
    Scale(Type, usize, u64),
    ParamScale(Type, usize, u8),
    Epilogue(Type, usize, u64, usize),
}

#[derive(Default)]
pub(super) struct Graph {
    nodes: Vec<Node>,
    cache: std::collections::HashMap<Node, usize>,
    stage: Option<staging::Stage>,
    reads: std::collections::BTreeSet<u8>,
    stores: Vec<(u8, u64, u64)>,
}

impl Graph {
    fn intern(&mut self, node: Node, component: Option<u8>) -> Result<Cell> {
        if let Some(&id) = self.cache.get(&node) {
            return Ok(Tile(id, component));
        }
        let id = self.nodes.len();
        if id >= if self.stage.is_some() { 262_144 } else { 4096 } {
            return Err("matrix expression budget".into());
        }
        self.nodes.push(node);
        self.cache.insert(node, id);
        Ok(Tile(id, component))
    }

    fn scalar(&mut self, i: &Inst, args: &[Cell], ty: Type) -> Result<Cell> {
        match (&i.op, args) {
            (Op::Pack, parts) if matches!(ty, Type::Fragment(..)) => {
                if parts.iter().all(|v| *v == Num(0)) {
                    return self.intern(Node::Zero, None);
                }
                let Some(Tile(id, _)) = parts.first() else {
                    return Err("unknown fragment pack".into());
                };
                if !parts
                    .iter()
                    .enumerate()
                    .all(|(j, &part)| part == Tile(*id, Some(j as u8)))
                {
                    return Err("unsupported fragment permutation".into());
                }
                Ok(Tile(*id, None))
            }
            (Op::Extract(j), [Tile(id, None)]) => Ok(Tile(*id, Some(*j))),
            (Op::Bitcast, [v @ Tile(_, Some(_))]) => Ok(*v),
            (Op::Tf32(Rounding::Rna), [Tile(id, Some(j))]) => {
                self.intern(Node::Round(*id), Some(*j))
            }
            (
                Op::Alu {
                    kind: Alu::Mul,
                    float,
                    ..
                },
                [Tile(id, Some(j)), Num(scale)] | [Num(scale), Tile(id, Some(j))],
            ) if *float == Float::default() => self.intern(Node::Scale(ty, *id, *scale), Some(*j)),
            (
                Op::Alu {
                    kind: Alu::Mul,
                    float,
                    ..
                },
                [Tile(id, Some(j)), Cell::Factor(n)] | [Cell::Factor(n), Tile(id, Some(j))],
            ) if *float == Float::default() => self.intern(Node::ParamScale(ty, *id, *n), Some(*j)),
            (Op::Alu { kind, float, .. }, [Tile(id, Some(j)), Num(scale), Tile(add, Some(k))])
                if j == k
                    && *float == Float::default()
                    && ((*kind == Alu::Fma
                        && matches!(ty, Type::Scalar(Scalar::F32 | Scalar::F64)))
                        || (*kind == Alu::Mad && ty == Type::I32)) =>
            {
                self.intern(Node::Epilogue(ty, *id, *scale, *add), Some(*j))
            }
            _ => Err(format!("unsupported fragment operation {:?}", i.op)),
        }
    }

    fn input(&self, id: usize, m: M, op: T) -> Result<(View, bool)> {
        let (id, round) = match self.nodes[id] {
            Node::Round(src) if m == M::Tf32 => (src, true),
            _ => (id, false),
        };
        match self.nodes[id] {
            Node::Read(role, format, view) if role == op && format == m => Ok((view, round)),
            _ => Err("matrix input lost its layout".into()),
        }
    }

    fn job(&self, id: usize, m: M, d: View) -> Result<Job> {
        let ty = Type::Scalar(m.accumulator());
        let Node::Epilogue(out, mut acc, alpha, add) = self.nodes[id] else {
            return Err("expected scaled matrix epilogue".into());
        };
        let Node::Scale(t, src, beta) = self.nodes[add] else {
            return Err("expected scaled matrix addend".into());
        };
        // Integer multiplication and addition wrap modulo 2^32. Only
        // that case permits exchanging the two product terms.
        let (product, alpha, src, beta) =
            if ty == Type::I32 && matches!(self.nodes[acc], Node::Read(T::LoadC, ..)) {
                (src, beta, acc, alpha)
            } else {
                (acc, alpha, src, beta)
            };
        acc = product;
        let Node::Read(T::LoadC, format, c) = self.nodes[src] else {
            return Err("expected C tile".into());
        };
        if t != ty || out != ty || format.output() != m.output() {
            return Err("matrix epilogue type mismatch".into());
        }
        // LoadC and StoreD encode the accumulator layout only. BF16
        // operands, for example, use the same FP32 layout as F16.
        let Node::Product(input, ..) = self.nodes[acc] else {
            return Err("missing product".into());
        };
        if input.output() != m.output() {
            return Err("incompatible accumulator shape".into());
        }
        let m = input;
        let mut panels = Vec::new();
        while let Node::Product(kind, a, b, prior) = self.nodes[acc] {
            if kind != m || panels.len() >= 64 {
                return Err("unsupported matrix panel chain".into());
            }
            panels.push([self.input(a, m, T::LoadA)?, self.input(b, m, T::LoadB)?]);
            acc = prior;
        }
        if panels.is_empty() || self.nodes[acc] != Node::Zero {
            return Err("expected zero-initialized matrix product".into());
        }
        panels.reverse();
        Ok(Job {
            m,
            c,
            d,
            panels,
            seeded: false,
            dynamic: false,
            alpha,
            beta,
        })
    }
}

impl State<'_> {
    fn matrix_view(&mut self, ptr: Cell, stride: Cell, op: T, m: M) -> Result<View> {
        let Global(slot, base) = ptr else {
            return Err("requires a global matrix tile".into());
        };
        let stride = stride.number()?;
        let acc = matches!(op, T::LoadC | T::StoreD);
        let element = if acc { m.accumulator() } else { m.element() };
        let size = u64::from(element.bits() / 8);
        let cols = if acc { m.side() } else { m.depth() } as u64;
        let len = if self.b.panel.is_some() {
            i32::MAX as usize
        } else {
            self.spec
                .regions
                .get(usize::from(slot - 4) / 2)
                .ok_or("missing matrix buffer")?
                .1
        };
        if stride < cols || !stride.is_power_of_two() || stride > 65536 || !base.is_multiple_of(4) {
            return Err("unsupported matrix stride or alignment".into());
        }
        let pitch = stride * size;
        let end = base
            .checked_add((m.side() as u64 - 1) * pitch + cols * size)
            .ok_or("matrix extent overflow")?;
        if end > len as u64 || end > i32::MAX as u64 {
            return Err("matrix outside allocation".into());
        }
        if op == T::StoreD {
            if self.tiles.reads.contains(&slot) {
                return Err("matrix output aliases input".into());
            }
            self.b.written.insert(slot);
            for row in 0..m.side() as u64 {
                let start = base + row * pitch;
                let end = start + cols * size;
                if self
                    .tiles
                    .stores
                    .iter()
                    .any(|&(s, a, b)| s == slot && a < end && start < b)
                {
                    return Err("overlapping matrix stores".into());
                }
                self.tiles.stores.push((slot, start, end));
            }
        } else {
            if self.b.written.contains(&slot) {
                return Err("matrix read after write".into());
            }
            self.tiles.reads.insert(slot);
        }
        Ok(View {
            slot,
            base: base as u32,
            pitch: pitch as u32,
        })
    }

    pub(super) fn fragment(&mut self, lanes: &[usize], i: &Inst, args: &[Vec<Cell>]) -> Result<()> {
        if self.condition.is_some()
            || self.spec.groups() != 1
            || self.spec.serial
            || (self.spec.shared != 0 && self.tiles.stage.is_none())
            || !self.spec.images.is_empty()
            || !self.width.is_multiple_of(32)
        {
            return Err("requires whole warps in a single matrix block".into());
        }
        if let Op::Matrix(op, m) = i.op {
            if !lanes.len().is_multiple_of(32) {
                return Err("incomplete matrix warp".into());
            }
            for (w, warp) in lanes.as_chunks::<32>().0.iter().enumerate() {
                if !warp[0].is_multiple_of(32)
                    || warp[31] != warp[0] + 31
                    || args
                        .iter()
                        .any(|v| v[w * 32..w * 32 + 32].iter().any(|&a| a != v[w * 32]))
                {
                    return Err("nonuniform matrix reference".into());
                }
                let arg = |j: usize| args[j][w * 32];
                let value = match op {
                    T::LoadA | T::LoadB | T::LoadC => {
                        let view = if let Some(stage) = &mut self.tiles.stage {
                            let (base, stride) =
                                stage.input(arg(0), arg(1), self.types[&i.args[0]], op, m)?;
                            self.matrix_view(base, stride, op, m)?
                        } else {
                            self.matrix_view(arg(0), arg(1), op, m)?
                        };
                        self.tiles.intern(Node::Read(op, m, view), None)?
                    }
                    T::Mma => {
                        let (Tile(a, None), Tile(b, None), Tile(acc, None)) =
                            (arg(0), arg(1), arg(2))
                        else {
                            return Err("invalid fragment chain".into());
                        };
                        self.tiles.intern(Node::Product(m, a, b, acc), None)?
                    }
                    T::StoreD => {
                        let Tile(id, None) = arg(1) else {
                            return Err("invalid matrix result".into());
                        };
                        if let Some(stage) = &mut self.tiles.stage {
                            stage.result(arg(0), arg(2), self.types[&i.args[0]], m, id)?;
                            continue;
                        }
                        let dst = self.matrix_view(arg(0), arg(2), op, m)?;
                        let job = self.tiles.job(id, m, dst)?;
                        job.emit(&mut self.b.tile_code, false);
                        if self.b.tile_code.len() > 65536 {
                            return Err("matrix instruction budget".into());
                        }
                        continue;
                    }
                    _ => return Err("unsupported matrix opcode".into()),
                };
                for &lane in warp {
                    self.put(i.results[0].id, lane, value)?
                }
            }
        } else {
            let def = i
                .results
                .first()
                .ok_or("unsupported fragment side effect")?;
            for (p, &lane) in lanes.iter().enumerate() {
                let values = args.iter().map(|col| col[p]).collect::<Vec<_>>();
                let out = self.tiles.scalar(i, &values, def.ty)?;
                self.put(def.id, lane, out)?;
            }
        }
        Ok(())
    }
}

struct Job {
    dynamic: bool,
    seeded: bool,
    m: M,
    c: View,
    d: View,
    panels: Vec<[(View, bool); 2]>,
    alpha: u64,
    beta: u64,
}

fn offset(code: &mut Vec<I>, reg: u8, base: u32) {
    if base != 0 {
        code.push(mov(1, base));
        code.push(bump(reg, 1));
    }
}
fn load(dst: u8, vaddr: u8, s: u8, offset: u32) -> I {
    I::GlobalLoadU32 {
        dst: V(dst),
        vaddr: V(vaddr),
        saddr: S(s),
        offset: offset as i32,
    }
}

// Keep the full set of loads in range of the signed 13-bit CDNA
// displacement. The largest extra offset is 16 for the second TF32
// slice. A near-boundary panel can always use its exact base.
fn panel_address(base: u32) -> (u32, u32) {
    let low = base & 4095;
    if low <= 4095 - 16 {
        (base - low, low)
    } else {
        (base, 0)
    }
}

impl Job {
    // v0 is the physical lane. v1 is scratch, v2..5 are byte addresses,
    // v8..11 hold inputs and v16..23 are the accumulator bank.
    fn emit(&self, code: &mut Vec<I>, compact: bool) {
        let compact = compact && self.seeded && self.dynamic;
        let wide = self.m == M::F64;
        // A staged job initializes v16..19 from scaled C before its first
        // multiply. Leave the remaining FP64 accumulator bank initialized.
        let start = if compact { 20 } else { 16 };
        for r in start..if wide { 24 } else { 20 } {
            code.push(mov(r, 0))
        }
        if self.seeded {
            self.seed(code, compact);
        }
        let mut previous = [None; 2];
        for &[(a, round_a), (b, round_b)] in &self.panels {
            let mut disp = [0; 2];
            for (i, view) in [a, b].into_iter().enumerate() {
                let reg = 2 + i as u8;
                let base = if compact {
                    let (base, low) = panel_address(view.base);
                    disp[i] = low;
                    // The lane and group contributions survive each panel.
                    // The U8 dot loop restores v2 after every fourth row.
                    if let Some((pitch, prior)) = previous[i].replace((view.pitch, base))
                        && pitch == view.pitch
                    {
                        offset(code, reg, base.wrapping_sub(prior));
                        continue;
                    }
                    base
                } else {
                    view.base
                };
                let shift = view.pitch.trailing_zeros() as i8;
                match self.m {
                    M::U8 if reg == 2 => address(code, reg, &[(48, shift - 2)]),
                    M::U8 => address(code, reg, &[(15, shift)]),
                    M::F64 => address(code, reg, &[(7, shift), (48, -1)]),
                    M::Tf32 => address(code, reg, &[(15, shift), (48, -2)]),
                    _ => address(code, reg, &[(15, shift), (48, -1)]),
                }
                offset(code, reg, base);
                if self.seeded {
                    code.push(bump(reg, reg + if compact { 10 } else { 22 }));
                }
            }
            if self.m == M::U8 {
                for k in [0, 4, 8, 12] {
                    code.push(load(6, 3, b.slot, disp[1] + k));
                    for j in 0..4 {
                        offset(code, 2, if j == 0 { 0 } else { a.pitch });
                        code.push(load(8 + j, 2, a.slot, disp[0] + k));
                    }
                    code.push(vm());
                    for j in 0..4 {
                        code.push(I::VDot4U8 {
                            dst: V(16 + j),
                            a: V(8 + j),
                            b: V(6),
                            c: V(16 + j),
                        });
                    }
                    offset(code, 2, (3 * a.pitch).wrapping_neg());
                }
                continue;
            }
            let kind = match self.m {
                M::F16 => Mfma::F16,
                M::Bf16 => Mfma::Bf16,
                M::F64 => Mfma::F64,
                _ => Mfma::F32,
            };
            for sub in 0..if self.m == M::Tf32 { 2 } else { 1 } {
                for (dst, addr, view) in [(8, 2, a), (10, 3, b)] {
                    let low = disp[usize::from(addr - 2)];
                    code.push(load(dst, addr, view.slot, low + sub * 16));
                    if self.m != M::Tf32 {
                        code.push(load(dst + 1, addr, view.slot, low + 4))
                    }
                }
                code.push(vm());
                if round_a {
                    round_tf32(code, 8)
                }
                if round_b {
                    round_tf32(code, 10)
                }
                code.extend([
                    I::Matrix {
                        kind,
                        acc: V(16),
                        a: V(8),
                        b: V(10),
                    },
                    I::SNop { count: 15 },
                    I::SNop { count: 3 },
                ]);
            }
        }

        if self.seeded {
            self.store_scaled(code);
            return;
        }
        for (reg, view) in [(4, self.c), (5, self.d)] {
            let shift = view.pitch.trailing_zeros() as i8;
            if wide {
                // In the replicated 8x8 product, columns 8..15 own
                // rows 4..7. The lower columns own rows 0..3.
                address(code, reg, &[(7, 3), (48, shift - 4), (8, shift - 1)]);
            } else {
                address(code, reg, &[(15, 2), (48, shift - 2)]);
            }
            offset(code, reg, view.base);
        }
        code.extend([mov(12, self.alpha as u32), mov(14, self.beta as u32)]);
        if wide {
            code.extend([
                mov(13, (self.alpha >> 32) as u32),
                mov(15, (self.beta >> 32) as u32),
                crate::matrix::mask(1, 0, 8),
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
                offset(code, 4, self.c.pitch);
                offset(code, 5, self.d.pitch);
            }
            code.push(load(8, 4, self.c.slot, 0));
            if wide {
                code.push(load(9, 4, self.c.slot, 4))
            }
            code.push(vm());
            let acc = V(16 + j);
            let reg = |r| X::Vgpr(V(r));
            match self.m {
                M::F64 => code.extend([
                    I::VF64 {
                        op: Fp64Op::Mul,
                        dst: V(10),
                        a: V(8),
                        b: V(14),
                    },
                    I::VF64 {
                        op: Fp64Op::Fma(V(10)),
                        dst: V(8),
                        a: V(6),
                        b: V(12),
                    },
                ]),
                M::U8 => code.extend([
                    I::VMulLoU32 {
                        dst: V(10),
                        lhs: reg(14),
                        rhs: reg(8),
                    },
                    I::VMulLoU32 {
                        dst: V(11),
                        lhs: reg(12),
                        rhs: X::Vgpr(acc),
                    },
                    I::VAddU32 {
                        dst: V(8),
                        lhs: reg(10),
                        rhs: V(11),
                    },
                ]),
                _ => code.extend([
                    I::VMulF32 {
                        dst: V(10),
                        lhs: reg(14),
                        rhs: V(8),
                    },
                    I::VFmaF32 {
                        dst: V(8),
                        a: acc,
                        b: V(12),
                        c: V(10),
                    },
                ]),
            }
            for w in 0..if wide { 2 } else { 1 } {
                code.push(I::GlobalStoreU32 {
                    data: V(8 + w),
                    vaddr: V(5),
                    saddr: S(self.d.slot),
                    offset: i32::from(w) * 4,
                });
            }
            code.push(vm());
        }
    }
}

// KIR tf32.rna keeps ten fraction bits, rounding ties away from zero.
// Preserve infinity and canonicalize NaNs before clearing low mantissa bits.
fn round_tf32(code: &mut Vec<I>, r: u8) {
    code.extend([
        mov(1, 0x7fff_ffff),
        I::VAndB32 {
            dst: V(6),
            lhs: X::Vgpr(V(1)),
            rhs: V(r),
        },
        mov(1, 0x7f80_0000),
        I::VCmpLt {
            lhs: X::Vgpr(V(1)),
            rhs: V(6),
            signed: false,
            mask: false,
        },
        mov(1, 0x1000),
        bump(r, 1),
        mov(1, 0xffff_e000),
        I::VAndB32 {
            dst: V(r),
            lhs: X::Vgpr(V(1)),
            rhs: V(r),
        },
        mov(1, 0x7fc0_0000),
        I::VCndMaskB32 {
            dst: V(r),
            false_src: X::Vgpr(V(r)),
            true_src: V(1),
        },
    ]);
}

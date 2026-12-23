// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cooperative scalar fallback. Lanes 0..M own rows of A and columns of B,
//! with each subsequent group of M lanes covering the next K segment.
//! For C/D the group selects contiguous output columns instead.
use super::{
    BASE, BaseAddr, Emitter, FIRST, HIGH, I, MemFormat, Reg, Result, W, Words, ZERO, unsupported,
};
use crate::isa::WarpOp;
use kir::ir::{Alu, Matrix as M, MatrixOp as T, Space, Special, Type};

type Runs = std::collections::BTreeMap<usize, (usize, std::rc::Rc<[kir::ir::ValueId]>)>;

impl Emitter {
    pub(super) fn matrix(
        &mut self,
        op: T,
        m: M,
        ptr: Option<Type>,
        args: &[Words],
    ) -> Result<Words> {
        if op == T::Mma16816 {
            return Err(unsupported(
                "m16n8k16 register fragments require lane remapping",
            ));
        }
        if op == T::Mma {
            return self.multiply_tile(m, args);
        }
        let acc = matches!(op, T::LoadC | T::StoreD);
        let store = op == T::StoreD;
        let size = if acc { m.accumulator() } else { m.element() }.bits() / 8;
        let count = if acc {
            m.columns()
        } else {
            m.depth() / m.groups()
        };
        let words = count * size as usize / 4;
        let lane = self.special(Special::LaneId)?;
        let mask = self.imm(m.side() as u32 - 1)?;
        let row = self.word(W::And, lane, mask)?;
        let shift = self.imm(m.side().trailing_zeros())?;
        let group = self.word(W::Shr, lane, shift)?;
        let n = self.imm(count as u32)?;
        let col = self.mad(group, n, ZERO)?;
        let index = self.mad(row, args[1 + usize::from(store)][0], col)?;
        let scale = self.imm(size)?;
        let bytes = self.mad(index, scale, ZERO)?;
        let addr = self.wide(Alu::Add, &[args[0].clone(), vec![bytes, ZERO]])?;
        self.device_address(&addr, false)?;
        if ptr == Some(Type::Ptr(Space::Shared))
            || (ptr == Some(Type::Ptr(Space::Generic)) && self.tagged.contains(&Space::Shared))
        {
            if self.cta_stride == 0 {
                return Err(unsupported("shared matrix needs CTA backing"));
            }
            let base = vec![Reg::r32(FIRST + 2), Reg::r32(FIRST + 3)];
            let shared = self.wide(Alu::Add, &[base, vec![addr[0], ZERO]])?;
            let test = if ptr == Some(Type::Ptr(Space::Shared)) {
                self.imm(1)?
            } else {
                let tag = self.imm(1 << 29)?;
                self.word(W::And, addr[1], tag)?
            };
            for (dst, a) in [BASE, HIGH].into_iter().zip(shared) {
                self.emit(I::Word {
                    op: W::Select,
                    dst,
                    a: test,
                    b: a,
                    c: dst,
                });
            }
        }
        let mut frag = Vec::new();
        for j in 0..words as u32 {
            let index = self.imm(j)?;
            let base = BaseAddr::RegPair(BASE.index);
            if store {
                self.emit(I::DeviceStore {
                    src: args[1][j as usize],
                    base,
                    index,
                    shift: 2,
                    format: MemFormat::U32,
                    scoreboard: 0,
                });
            } else {
                let dst = self.temp()?;
                self.emit(I::DeviceLoad {
                    dst,
                    base,
                    index,
                    shift: 2,
                    format: MemFormat::U32,
                    scoreboard: 0,
                });
                frag.push(dst);
            }
            self.emit(I::Wait { slot: 0 });
        }
        if !acc && m == M::F16 {
            frag.extend_from_within(..);
        }
        Ok(frag)
    }

    fn component(&mut self, m: M, words: &[Reg], i: usize) -> Result<Words> {
        if m == M::F64 {
            return Ok(words.to_vec());
        }
        let bits = m.element().bits() as usize;
        let x = words[i * bits / 32];
        let offset = i * bits % 32;
        let x = if offset != 0 {
            let shift = self.imm(offset as u32)?;
            self.word(W::Shr, x, shift)?
        } else {
            x
        };
        Ok(vec![match m {
            M::F16 => self.widen_half(x)?,
            M::Bf16 => {
                let shift = self.imm(16)?;
                self.word(W::Shl, x, shift)?
            }
            M::U8 => self.extend(x, 8, false)?,
            _ => x,
        }])
    }

    // Broadcast a row component from group g by conditionally flipping
    // each group bit. The warp exchange itself always executes in all lanes.
    fn row_value(&mut self, groups: usize, lane: Reg, x: Reg, g: usize) -> Result<Reg> {
        let mut v = x;
        for bit in 0..groups.trailing_zeros() {
            let stride = (32 / groups) << bit;
            let mask = self.imm(stride as u32)?;
            let hi = self.word(W::And, lane, mask)?;
            let other = self.exchange(WarpOp::Xor(stride as u8), v)?;
            v = if g & (1 << bit) == 0 {
                self.select(hi, other, v)?
            } else {
                self.select(hi, v, other)?
            };
        }
        Ok(v)
    }

    fn column_value(&mut self, m: M, group: Reg, x: Reg, g: usize, j: usize) -> Result<Reg> {
        let mut result = ZERO;
        for i in 0..m.groups() {
            let which = g * m.side() + i * m.columns() + j;
            let broadcast = self.exchange(WarpOp::Broadcast(which as u8), x)?;
            result = if i == 0 {
                broadcast
            } else {
                let idx = self.imm(i as u32)?;
                let yes = self.word(W::Eq, group, idx)?;
                self.select(yes, broadcast, result)?
            };
        }
        Ok(result)
    }

    /// Test for a positive integer below 2^bits (bits <= 20). Its low
    /// binary64 word must be zero. After discarding the sign, exponent
    /// and e integer fraction bits, every remaining bit must be zero.
    fn small_integer(&mut self, x: &[Reg], bits: u32) -> Result<Reg> {
        let saved = self.occupied;
        let shift = self.imm(20)?;
        let biased = self.word(W::Shr, x[1], shift)?;
        let offset = self.imm(1023)?;
        let e = self.sub(biased, offset)?;
        let limit = self.imm(bits)?;
        let in_range = self.word(W::Ult, e, limit)?;
        let header = self.imm(12)?;
        let count = self.add(header, e)?;
        let fraction = self.word(W::Shl, x[1], count)?;
        let tail = self.word(W::Or, x[0], fraction)?;
        let exact = self.word(W::Eq, tail, ZERO)?;
        let ok = self.word(W::And, in_range, exact)?;
        self.keep(saved, &[ok]);
        Ok(ok)
    }

    /// Avoid the software binary64 FMA in tiled GEMMs when the operands
    /// prove that both product and sum are exact binary32 integers. The
    /// result is positive and below 2^21, so its binary64 low word is zero.
    /// Other lanes execute the original full-precision path.
    fn tiled_double_fma(&mut self, a: Words, b: Words, dst: &[Reg]) -> Result<()> {
        let saved = self.occupied;
        let lhs = self.small_integer(&a, 10)?;
        let rhs = self.small_integer(&b, 10)?;
        let acc = self.small_integer(dst, 20)?;
        let both = self.word(W::And, lhs, rhs)?;
        let fast = self.word(W::And, both, acc)?;
        self.keep(saved, &[fast]);
        self.emit(I::Mask {
            test: fast,
            zero: false,
        });
        let shift = self.imm(3)?;
        let bias = self.imm((1023 - 127) << 20)?;
        let mut narrow = |hi| {
            let word = self.sub(hi, bias)?;
            self.word(W::Shl, word, shift)
        };
        let x = narrow(a[1])?;
        let y = narrow(b[1])?;
        let z = narrow(dst[1])?;
        let sum = self.temp()?;
        self.emit(I::FFma {
            dst: sum,
            a: x,
            b: y,
            c: z,
        });
        let word = self.word(W::Shr, sum, shift)?;
        let high = self.add(word, bias)?;
        self.mov(dst[1], high);
        self.emit(I::EndMask);
        self.keep(saved, &[fast]);
        self.emit(I::Mask {
            test: fast,
            zero: true,
        });
        let pair = self.double(Alu::Fma, &[a, b, dst.to_vec()])?;
        self.copies(dst.iter().copied().zip(pair).collect());
        self.emit(I::EndMask);
        self.occupied = saved;
        Ok(())
    }

    pub(super) fn multiply_tile(&mut self, m: M, args: &[Words]) -> Result<Words> {
        let lane = self.special(Special::LaneId)?;
        let shift = self.imm(m.side().trailing_zeros())?;
        let group = self.word(W::Shr, lane, shift)?;
        let mut c = Vec::new();
        for &src in &args[2] {
            let r = self.temp()?;
            self.mov(r, src);
            c.push(r);
        }
        let saved = self.occupied;
        if m == M::F64 {
            for k in 0..m.depth() {
                for j in 0..m.columns() {
                    let mut a = Vec::new();
                    let mut b = Vec::new();
                    for i in 0..2 {
                        a.push(self.row_value(m.groups(), lane, args[0][i], k)?);
                        b.push(self.column_value(m, group, args[1][i], k, j)?);
                    }
                    self.keep(saved, &[a[0], a[1], b[0], b[1]]);
                    let dst = &c[2 * j..2 * j + 2];
                    if self.cta_stride != 0 {
                        self.tiled_double_fma(a, b, dst)?;
                    } else {
                        let pair = self.double(Alu::Fma, &[a, b, dst.to_vec()])?;
                        self.copies(dst.iter().copied().zip(pair).collect());
                    }
                    self.occupied = saved;
                }
            }
            return Ok(c);
        }
        let chunk = m.depth() / m.groups();
        for k in 0..m.depth() {
            let a = self.component(m, &args[0], k % chunk)?;
            self.keep(saved, &a);
            let b = self.component(m, &args[1], k % chunk)?;
            self.keep(saved, &[a[0], b[0]]);
            let lhs = self.row_value(m.groups(), lane, a[0], k / chunk)?;
            self.keep(saved, &[lhs, b[0]]);
            let next = self.occupied;
            for (j, &dst) in c.iter().enumerate() {
                let rhs = self.column_value(m, group, b[0], k / chunk, j)?;
                if m == M::U8 {
                    self.emit(I::IMad {
                        dst,
                        a: lhs,
                        b: rhs,
                        c: dst,
                    });
                } else {
                    self.emit(I::FFma {
                        dst,
                        a: lhs,
                        b: rhs,
                        c: dst,
                    });
                }
                self.occupied = next;
            }
            self.occupied = saved;
        }
        Ok(c)
    }
}

// A CUDA compiler can unroll thousands of MMA calls in one block.
// Spill slots make the call interface identical at every site. Outline
// short runs into a counted loop, executing each intervening instruction
// once under its iteration mask. Only the contraction body is shared.
impl Emitter {
    pub(super) fn matrix_runs(&self, block: &kir::ir::Block) -> Runs {
        use kir::ir::Op;
        let mut runs = std::collections::BTreeMap::new();
        if self.frame.stride == 0
            || !self.ticks.is_empty()
            || block
                .insts
                .iter()
                .any(|i| matches!(i.op, Op::Trap | Op::SurfaceAddress(_)))
        {
            return runs;
        }
        let sites = block
            .insts
            .iter()
            .enumerate()
            .filter_map(|(i, inst)| {
                if let Op::Matrix(T::Mma, m) = inst.op {
                    Some((i, m, inst.results[0].id))
                } else {
                    None
                }
            })
            .collect::<Vec<_>>();
        for group in sites.chunk_by(|a, b| a.1 == b.1) {
            for chunk in group.chunks(64).filter(|c| c.len() > 1) {
                let ids = chunk.iter().map(|s| s.2).collect::<std::rc::Rc<[_]>>();
                for (idx, site) in chunk.iter().enumerate() {
                    runs.insert(site.0, (idx, ids.clone()));
                }
            }
        }
        runs
    }

    pub(super) fn iteration_mask(&mut self, counter: Reg, idx: usize) {
        self.set(super::TMP, idx as u32);
        self.emit(I::Word {
            op: W::Eq,
            dst: super::PRED,
            a: counter,
            b: super::TMP,
            c: counter,
        });
        self.emit(I::Mask {
            test: super::PRED,
            zero: false,
        });
    }

    pub(super) fn finish_run(&mut self, counter: Reg, ids: &[kir::ir::ValueId], result: &[Reg]) {
        for (i, id) in ids.iter().enumerate() {
            if let Some(slots) = self.frame.slots.get(id).cloned() {
                self.iteration_mask(counter, i);
                for (slot, &value) in slots.into_iter().zip(result) {
                    self.frame_write(slot, value);
                }
                self.emit(I::EndMask);
            }
        }
        self.set(super::TMP, 1);
        self.emit(I::IAdd {
            dst: counter,
            a: crate::isa::Src::Reg(counter),
            b: crate::isa::Src::Reg(super::TMP),
        });
        self.set(super::TMP, ids.len() as u32);
        self.emit(I::Word {
            op: W::Ult,
            dst: super::PRED,
            a: counter,
            b: super::TMP,
            c: counter,
        });
        self.emit(I::Repeat { test: super::PRED });
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! KIR row-partitioned dense fragments. Exchange within logical warps
//! and accumulate in K order, independent of the physical wave width.
use super::{Alu, Cell, Cmp, Data, GLOBAL, Inst, Kind, Op, Reg, Result, Space, State, Type};
use kir::ir::{Matrix as M, MatrixOp as T, Rounding};

impl State<'_> {
    fn fragment_words(&self, col: &[Cell]) -> Result<Vec<Cell>> {
        let Some(&Cell::Tile(index, None)) = col.first() else {
            return Err("expected dense fragment".into());
        };
        if col.iter().any(|v| *v != col[0]) {
            return Err("mixed fragment producers".into());
        }
        self.runtime_fragments
            .get(index)
            .cloned()
            .ok_or("invalid fragment".into())
    }
    fn matrix_index(&mut self, lanes: &[usize], index: impl Fn(usize) -> usize) -> Result<Reg> {
        let indices = lanes
            .iter()
            .map(|&l| ((l & 32) + index(l % 32)) as u32)
            .collect::<Vec<_>>();
        self.table(lanes, &indices)
    }
    fn matrix_uniform(&mut self, lanes: &[usize], first: Reg, reg: Reg) -> Result<()> {
        let reference = self.b.push(Kind::Permute, &[first, reg]);
        let differs = self.cmp(Cmp::Ne, reference, reg);
        self.runtime_fault(lanes, differs)
    }
    pub(super) fn warp_matrix(
        &mut self,
        lanes: &[usize],
        i: &Inst,
        args: &[Vec<Cell>],
    ) -> Result<()> {
        if !self.count.is_multiple_of(32) || lanes.len() != self.count {
            return Err("requires complete logical warps".into());
        }
        let mut values = Vec::new();
        match i.op {
            Op::Extract(index) => {
                let frag = self.fragment_words(&args[0])?;
                let value = *frag.get(index as usize).ok_or("fragment index")?;
                for &l in lanes {
                    self.put(i.results[0].id, l, value)?;
                }
                return Ok(());
            }
            Op::Pack => {
                for (id, col) in i.args.iter().zip(args) {
                    let lo = self.word(lanes, col, false)?;
                    let hi = if super::bytes(self.types[id])? == 8 {
                        Some(self.word(lanes, col, true)?)
                    } else {
                        None
                    };
                    values.push(Data(lo, hi));
                }
            }
            Op::Tf32(Rounding::Rna) => {
                let r = self.word(lanes, &args[0], false)?;
                let abs = self.imm(0x7fff_ffff);
                let mag = self.alu(Alu::And, r, abs);
                let inf = self.imm(0x7f80_0000);
                let nan = self.cmp(Cmp::Gt, mag, inf);
                let bit = self.imm(0x1000);
                let rounded = self.alu(Alu::Add, r, bit);
                let keep = self.imm(0xffff_e000);
                let top = self.alu(Alu::And, rounded, keep);
                let qnan = self.imm(0x7fc0_0000);
                let result = self.select(nan, qnan, top);
                for &l in lanes {
                    self.put(i.results[0].id, l, Data(result, None))?;
                }
                return Ok(());
            }
            Op::Matrix(op, m) => {
                let first = self.matrix_index(lanes, |_| 0)?;
                if let Some(active) = self.condition.take() {
                    self.matrix_uniform(lanes, first, active)?;
                    self.condition = Some(active);
                }
                if op == T::Mma {
                    values = self.dense_product(lanes, m, args)?;
                } else if matches!(op, T::LoadA | T::LoadB | T::LoadC | T::StoreD) {
                    let acc = matches!(op, T::LoadC | T::StoreD);
                    let size = if acc { m.accumulator() } else { m.element() }.bits() as usize / 8;
                    let count = if acc {
                        m.columns()
                    } else {
                        m.depth() / m.groups()
                    };
                    let pack = if acc { 1 } else { (4 / size).max(1) };
                    let n = size * pack;
                    let store = op == T::StoreD;
                    let data = if store {
                        self.fragment_words(&args[1])?
                    } else {
                        vec![]
                    };
                    let [base, hi] = self.pair_words(lanes, &args[0])?;
                    let stride = self.word(lanes, args.last().ok_or("missing stride")?, false)?;
                    for reg in [base, hi, stride] {
                        self.matrix_uniform(lanes, first, reg)?;
                    }
                    let limit = self.imm(u32::MAX / (size * m.side()) as u32 - 1);
                    let bad = self.cmp(Cmp::Gt, stride, limit);
                    self.runtime_fault(lanes, bad)?;
                    let row = self.table(
                        lanes,
                        &lanes
                            .iter()
                            .map(|&l| ((l % m.side()) * size) as u32)
                            .collect::<Vec<_>>(),
                    )?;
                    let start = self.table(
                        lanes,
                        &lanes
                            .iter()
                            .map(|&l| (l % 32 / m.side() * count * size) as u32)
                            .collect::<Vec<_>>(),
                    )?;
                    let delta = self.alu(Alu::Mul, stride, row);
                    let delta = self.alu(Alu::Add, delta, start);
                    for j in 0..count / pack {
                        let off = self.imm((j * n) as u32);
                        let off = self.alu(Alu::Add, delta, off);
                        let at = self.alu(Alu::Add, base, off);
                        let overflow = self.cmp(Cmp::Lt, at, base);
                        self.runtime_fault(lanes, overflow)?;
                        let ptr = vec![Data(at, Some(hi)); lanes.len()];
                        let src = if store {
                            Some(vec![
                                *data.get(j).ok_or("missing matrix element")?;
                                lanes.len()
                            ])
                        } else {
                            None
                        };
                        if !matches!(
                            self.types[&i.args[0]],
                            Type::Ptr(Space::Global | Space::Generic)
                        ) {
                            return Err("requires global dense matrices".into());
                        }
                        values.push(self.transfer(lanes, GLOBAL, &ptr, src.as_deref(), n)?);
                    }
                    if store {
                        return Ok(());
                    }
                    if !acc && m == M::F16 {
                        values.extend_from_within(..);
                    }
                } else {
                    return Err("unsupported matrix layout".into());
                }
            }
            _ => return Err(format!("unsupported fragment operation {:?}", i.op)),
        }
        let id = self.runtime_fragments.len();
        self.runtime_fragments.push(values);
        for &l in lanes {
            self.put(i.results[0].id, l, Cell::Tile(id, None))?;
        }
        Ok(())
    }

    fn matrix_input(&mut self, m: M, src: Cell, index: Reg, k: usize) -> Result<Reg> {
        let Data(lo, hi) = src else {
            return Err("non-register fragment".into());
        };
        let mut v = self.b.push(Kind::Permute, &[index, lo]);
        if m == M::F64 {
            let h = self
                .b
                .push(Kind::Permute, &[index, hi.ok_or("incomplete f64")?]);
            return Ok(self.b.push(Kind::Pair, &[v, h]));
        }
        let bits = m.element().bits() as usize;
        if bits < 32 {
            let shift = self.imm((k * bits % 32) as u32);
            v = self.alu(Alu::Shr, v, shift);
            v = self.extend(v, bits as u32, false);
            if m == M::F16 {
                v = self.b.push(Kind::Unary(amd_isa::UnaryOp::F16ToF32), &[v]);
            }
            if m == M::Bf16 {
                let shift = self.imm(16);
                v = self.alu(Alu::Shl, v, shift);
            }
        }
        Ok(v)
    }
    fn dense_product(&mut self, lanes: &[usize], m: M, args: &[Vec<Cell>]) -> Result<Vec<Cell>> {
        let a = self.fragment_words(&args[0])?;
        let b = self.fragment_words(&args[1])?;
        let mut c = self.fragment_words(&args[2])?;
        let chunk = m.depth() / m.groups();
        let pack = (32 / m.element().bits() as usize).max(1);
        for k in 0..m.depth() {
            let j = k % chunk / pack;
            let group = (k / chunk) * m.side();
            let index = self.matrix_index(lanes, |l| l % m.side() + group)?;
            let x = self.matrix_input(m, a[j], index, k)?;
            for (col, acc) in c.iter_mut().enumerate() {
                let index =
                    self.matrix_index(lanes, |l| l / m.side() * m.columns() + col + group)?;
                let y = self.matrix_input(m, b[j], index, k)?;
                let Data(z, hi) = *acc else {
                    return Err("non-register accumulator".into());
                };
                *acc = match m {
                    M::U8 => {
                        let xy = self.alu(Alu::Mul, x, y);
                        Data(self.alu(Alu::Add, z, xy), None)
                    }
                    M::F64 => {
                        let z = self
                            .b
                            .push(Kind::Pair, &[z, hi.ok_or("incomplete double")?]);
                        let r = self.b.push(Kind::Double(Alu::Fma), &[x, y, z]);
                        Data(r, Some(self.b.push(Kind::High, &[r])))
                    }
                    _ => Data(self.b.push(Kind::Fma, &[x, y, z]), None),
                };
            }
        }
        Ok(c)
    }
}

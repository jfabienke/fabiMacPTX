// SPDX-License-Identifier: MIT OR Apache-2.0
//! Recover cooperative multiply-accumulate chains from verified SSA.
use crate::ir::{
    Alu, Float, Kernel, Matrix, MatrixOp as T, Memory, Op, Scalar, Space, Special, Terminator, Type,
};
use crate::{Error, error};
use std::collections::HashMap;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum TensorLayout {
    /// Dense A row-major, B column-major, C/D row-major.
    Dense16,
    /// Dense 8 by 8 double-precision output.
    Dense8,
    /// Per-lane PTX register files, with 4/2/4/4 words per lane.
    Fragments16x8,
}

/// D = A B + C, one logical warp. Each panel contributes one K tile.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TensorPlan {
    layout: TensorLayout,
    input: Matrix,
    panels: u8,
    contiguous: bool,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Fact {
    Number(u64),
    Param(u64),
    Lane,
    Step(u64),
    Base(u64, u64),
    // Parameter offset, lane stride, panel index. A and B have independent
    // panel sizes. Keep the index on every extracted word to prove ordering.
    Panel(u64, u64, u8),
    Global(u64, u64, u8),
    Tile(u64, u8),
    Word(u64, u8, u8),
    OutputVector,
}

impl TensorPlan {
    pub fn layout(self) -> TensorLayout {
        self.layout
    }
    pub fn input(self) -> Matrix {
        self.input
    }
    /// Leading dimension of each dense A row and B column, in elements.
    pub fn leading_dimension(self) -> u32 {
        self.input.depth() as u32
            * if self.contiguous {
                u32::from(self.panels)
            } else {
                1
            }
    }
    /// Byte distance between adjacent dense K panels of either input.
    pub fn panel_step(self) -> u32 {
        let row = self.input.depth() as u32 * self.input.element().bits() / 8;
        if self.contiguous {
            row
        } else {
            row * self.input.side() as u32
        }
    }
    pub fn panels(self) -> u8 {
        self.panels
    }
    pub fn byte_lengths(self) -> [usize; 4] {
        let n = usize::from(self.panels);
        match self.layout {
            TensorLayout::Dense16 | TensorLayout::Dense8 => {
                let side = self.input.side();
                let a = side * self.input.depth() * self.input.element().bits() as usize / 8 * n;
                let c = side * side * self.input.accumulator().bits() as usize / 8;
                [a, a, c, c]
            }
            TensorLayout::Fragments16x8 => [512 * n, 256 * n, 512, 512],
        }
    }

    /// Prove the whole kernel, including every load, register shuffle and store.
    /// No assumption about SSA numbering, register names or parameter names.
    pub fn from_kernel(kernel: &Kernel) -> Result<Self, Error> {
        kernel.verify()?;
        if kernel.params.len() != 4
            || kernel
                .params
                .iter()
                .enumerate()
                .any(|(i, p)| p.ty != Type::I64 || p.offset != 8 * i as u64 || p.size != 8)
            || kernel.layout.param != 32
            || kernel.layout.local != 0
            || kernel.layout.shared != 0
            || !kernel.data.is_empty()
        {
            return Err(error(
                "tensor kernel requires four global pointers A, B, C, D",
            ));
        }
        let mut ops = kernel
            .blocks
            .iter()
            .flat_map(|b| &b.insts)
            .filter_map(|i| match i.op {
                Op::Matrix(T::Mma, input) => Some(Self {
                    layout: if input == Matrix::F64 {
                        TensorLayout::Dense8
                    } else {
                        TensorLayout::Dense16
                    },
                    input,
                    panels: 1,
                    contiguous: false,
                }),
                Op::Matrix(T::Mma16816, input) => Some(Self {
                    layout: TensorLayout::Fragments16x8,
                    input,
                    panels: 1,
                    contiguous: false,
                }),
                _ => None,
            });
        let Some(mut plan) = ops.next() else {
            return Err(error("no cooperative MMA"));
        };
        if plan.layout == TensorLayout::Fragments16x8
            && !matches!(plan.input, Matrix::F16 | Matrix::Bf16)
        {
            return Err(error("expected FP16 or BF16 MMA"));
        }
        for next in ops {
            if next.input != plan.input || next.layout != plan.layout || plan.panels >= 8 {
                return Err(error("expected up to eight homogeneous MMA panels"));
            }
            plan.panels += 1;
        }
        // A K-contiguous matrix advances one row of a panel, while
        // panel-major storage advances one full tile. Prove the same layout
        // for every load in the chain, including stage zero.
        if plan.layout != TensorLayout::Fragments16x8
            && plan.panels > 1
            && plan.panels.is_power_of_two()
        {
            let contiguous = Self {
                contiguous: true,
                ..plan
            };
            if contiguous.prove(kernel).is_ok() {
                return Ok(contiguous);
            }
        }
        plan.prove(kernel)?;
        Ok(plan)
    }

    fn prove(self, kernel: &Kernel) -> Result<(), Error> {
        use Fact::{Base, Global, Lane, Number, OutputVector, Panel, Param, Step, Tile, Word};
        let dense = self.layout != TensorLayout::Fragments16x8;
        let acc = if self.input == Matrix::Bf16 {
            Matrix::F16
        } else {
            self.input
        };
        let side = self.input.side() as u64;
        let mut facts = HashMap::new();
        let mut effects = [0usize; 4];
        let mut completed = 0;
        for (index, block) in kernel.blocks.iter().enumerate() {
            let straight = match &block.term {
                Terminator::Return => index + 1 == kernel.blocks.len(),
                Terminator::Branch(e) => e.target.0 == index + 1 && e.args.is_empty(),
                _ => false,
            };
            if !block.args.is_empty() || !straight {
                return Err(error("tensor kernel requires straight-line control flow"));
            }
            for inst in &block.insts {
                let args = inst
                    .args
                    .iter()
                    .map(|id| {
                        facts
                            .get(id)
                            .copied()
                            .ok_or_else(|| error("unknown tensor operand"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                let ty = inst.results.first().map(|d| d.ty);
                let fact = match (&inst.op, args.as_slice(), ty) {
                    (Op::Const(n), [], Some(Type::I32 | Type::I64)) => Number(*n),
                    (
                        Op::Address,
                        [Number(n @ (0 | 8 | 16 | 24))],
                        Some(Type::Ptr(Space::Param)),
                    ) => Param(*n),
                    (Op::Load(m), [Param(n)], Some(Type::I64)) if *m == Memory::default() => {
                        Base(*n, 0)
                    }
                    (Op::Special(Special::LaneId), [], _) => Lane,
                    (
                        Op::Convert {
                            from_signed: false,
                            to_signed: false,
                            integral: false,
                            float,
                        },
                        [x @ (Lane | Number(8 | 16))],
                        Some(Type::I64),
                    ) if *float == Float::default() => *x,
                    (
                        Op::Alu {
                            kind: Alu::Mul,
                            float,
                            ..
                        },
                        [Lane, Number(n @ (8 | 16))] | [Number(n @ (8 | 16)), Lane],
                        Some(Type::I64),
                    ) if *float == Float::default() => Step(*n),
                    (
                        Op::Alu {
                            kind: Alu::Add,
                            float,
                            ..
                        },
                        [Base(p, 0), Step(s)] | [Step(s), Base(p, 0)],
                        Some(Type::I64),
                    ) if *float == Float::default() => Base(*p, *s),
                    (
                        Op::Alu {
                            kind: Alu::Add,
                            float,
                            ..
                        },
                        [Base(p @ (0 | 8), s), Number(n)],
                        Some(Type::I64),
                    ) if *float == Float::default() => {
                        let size = if dense {
                            u64::from(self.panel_step())
                        } else if *p == 0 {
                            512
                        } else {
                            256
                        };
                        if !n.is_multiple_of(size) || n / size >= u64::from(self.panels) {
                            return Err(error("invalid input panel offset"));
                        }
                        Panel(*p, *s, (n / size) as u8)
                    }
                    (Op::Address, [Base(p, s)], Some(Type::Ptr(Space::Global))) => {
                        Global(*p, *s, 0)
                    }
                    (Op::Address, [Panel(p, s, j)], Some(Type::Ptr(Space::Global))) => {
                        Global(*p, *s, *j)
                    }
                    (Op::Load(m), [Global(p, s, j)], Some(t))
                        if !dense
                            && *m == Memory::default()
                            && matches!(
                                (p, s, t),
                                (0, 16, Type::Vector(4, Scalar::I32))
                                    | (8, 8, Type::Vector(2, Scalar::I32))
                                    | (16, 16, Type::Vector(4, Scalar::F32))
                            ) =>
                    {
                        effects[*p as usize / 8] += 1;
                        Tile(*p, *j)
                    }
                    (Op::Matrix(op, m), [Global(p, 0, j), Number(stride)], _)
                        if dense
                            && match (op, p) {
                                (T::LoadA, 0) | (T::LoadB, 8) => {
                                    *m == self.input
                                        && *stride == u64::from(self.leading_dimension())
                                }
                                // The PTX FP32 C/D opcodes are shared by both input formats.
                                (T::LoadC, 16) => *m == acc && *stride == side,
                                _ => false,
                            } =>
                    {
                        effects[*p as usize / 8] += 1;
                        Tile(*p, *j)
                    }
                    (Op::Extract(i), [Tile(p, j)], _) => Word(*p, *j, *i),
                    (Op::Pack, [Word(p, j, 0), ..], _)
                        if args
                            .iter()
                            .enumerate()
                            .all(|(i, x)| *x == Word(*p, *j, i as u8)) =>
                    {
                        if !dense
                            && *p == 24
                            && *j == self.panels
                            && ty == Some(Type::Vector(4, Scalar::F32))
                        {
                            OutputVector
                        } else {
                            Tile(*p, *j)
                        }
                    }
                    (
                        Op::Matrix(T::Mma | T::Mma16816, _),
                        [Tile(0, a), Tile(8, b), Tile(src, c)],
                        _,
                    ) if *a == completed
                        && *b == completed
                        && *c == completed
                        && *src == if completed == 0 { 16 } else { 24 } =>
                    {
                        completed += 1;
                        Tile(24, completed)
                    }
                    (Op::Store(m), [Global(24, 16, 0), OutputVector], None)
                        if !dense && *m == Memory::default() =>
                    {
                        effects[3] += 1;
                        continue;
                    }
                    (
                        Op::Matrix(T::StoreD, m),
                        [Global(24, 0, 0), Tile(24, j), Number(stride)],
                        None,
                    ) if dense && *j == self.panels && *m == acc && *stride == side => {
                        effects[3] += 1;
                        continue;
                    }
                    _ => {
                        return Err(error(format!(
                            "unsupported tensor dataflow at {:?}",
                            inst.op
                        )));
                    }
                };
                facts.insert(inst.results[0].id, fact);
            }
        }
        let count = usize::from(self.panels);
        if completed != self.panels || effects != [count, count, 1, 1] {
            return Err(error("expected A/B per panel, one C and one D"));
        }
        Ok(())
    }
}

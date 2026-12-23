// SPDX-License-Identifier: MIT OR Apache-2.0
//! Structured double-precision programs with an ordinary KIR expansion.
//! Buffers hold doubles. The separate 32-bit Element ABI is unchanged.
use super::{Binding, Dtype, KernelBuilder};
use crate::ir::{Alu, Inst, Memory, Module, Op, Scalar, Type, ValueId};
use crate::{Error, error};

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Fp64Plan {
    /// y = x + y
    Add,
    /// y = x * y
    Multiply,
    /// y = fma(alpha, x, y)
    Daxpy { alpha: f64 },
    /// One explicit 1D heat step with coefficient 1/4. x has one halo on each side.
    Heat1d,
    /// Independent recurrences initialized to 1..=chains and summed in order.
    FmaChains { chains: u8, steps: u32 },
    /// x contains column-major A followed by row-major B. y receives row-major A*B.
    Dgemm { n: u32 },
}

impl Fp64Plan {
    pub fn validate(self) -> Result<(), Error> {
        match self {
            Self::Daxpy { alpha } if !alpha.is_finite() => {
                Err(error("DAXPY requires finite alpha"))
            }
            Self::FmaChains { chains, steps }
                if !(1..=32).contains(&chains) || !(1..=4096).contains(&steps) =>
            {
                Err(error("FP64 requires 1..32 chains and 1..4096 steps"))
            }
            Self::Dgemm { n } if !n.is_power_of_two() || !(8..=2048).contains(&n) => Err(error(
                "DGEMM requires a power-of-two dimension from 8 to 2048",
            )),
            _ => Ok(()),
        }
    }

    /// One logical KIR invocation per output, independent of physical tiling.
    pub fn expand(self) -> Result<Module, Error> {
        self.validate()?;
        let mut b = KernelBuilder::new("fp64");
        // Both pointer parameters have the same 64-bit layout as other views.
        let x = b.param("x", Binding::Input(Dtype::U32));
        let y = b.param("y", Binding::InOut(Dtype::U32));
        let i = b.global_id_x_i32().0.id;
        let f = Type::from(Scalar::F64);
        let result = match self {
            Self::Heat1d => {
                let mut sample = |delta| {
                    let off = b.emit(Type::I32, Op::Const(delta), vec![]);
                    let idx = b.alu(Alu::Add, Type::I32, false, vec![i, off]);
                    load(&mut b, x, idx)
                };
                let (left, center, right) = (sample(0), sample(1), sample(2));
                let edges = b.alu(Alu::Add, f, false, vec![left, right]);
                let mid = b.alu(Alu::Add, f, false, vec![center, center]);
                let total = b.alu(Alu::Add, f, false, vec![edges, mid]);
                let quarter = b.emit(f, Op::Const(0.25f64.to_bits()), vec![]);
                b.alu(Alu::Mul, f, false, vec![total, quarter])
            }
            Self::Dgemm { n } => {
                let dim = b.emit(Type::I32, Op::Const(n.into()), vec![]);
                let mask = b.emit(Type::I32, Op::Const((n - 1).into()), vec![]);
                let shift = b.emit(Type::I32, Op::Const(n.trailing_zeros().into()), vec![]);
                let row = b.alu(Alu::Shr, Type::I32, false, vec![i, shift]);
                let col = b.alu(Alu::And, Type::I32, false, vec![i, mask]);
                let mut sum = b.emit(f, Op::Const(0), vec![]);
                for k in 0..n {
                    let ki = b.emit(Type::I32, Op::Const(k.into()), vec![]);
                    let kb = b.emit(Type::I32, Op::Const((n + k).into()), vec![]);
                    let ai = b.alu(Alu::Mad, Type::I32, false, vec![ki, dim, row]);
                    let bi = b.alu(Alu::Mad, Type::I32, false, vec![kb, dim, col]);
                    let a = load(&mut b, x, ai);
                    let rhs = load(&mut b, x, bi);
                    sum = b.alu(Alu::Fma, f, false, vec![a, rhs, sum]);
                }
                sum
            }
            Self::FmaChains { chains, steps } => {
                let s = load(&mut b, x, i);
                let mut sum = b.emit(f, Op::Const(0), vec![]);
                for j in 1..=chains {
                    let mut acc = b.emit(f, Op::Const(f64::from(j).to_bits()), vec![]);
                    for _ in 0..steps {
                        acc = b.alu(Alu::Fma, f, false, vec![acc, s, s]);
                    }
                    sum = b.alu(Alu::Add, f, false, vec![sum, acc]);
                }
                sum
            }
            _ => {
                let a = load(&mut b, x, i);
                let old = load(&mut b, y, i);
                if let Self::Daxpy { alpha } = self {
                    let v = b.emit(f, Op::Const(alpha.to_bits()), vec![]);
                    b.alu(Alu::Fma, f, false, vec![v, a, old])
                } else {
                    b.alu(
                        if self == Self::Add {
                            Alu::Add
                        } else {
                            Alu::Mul
                        },
                        f,
                        false,
                        vec![a, old],
                    )
                }
            }
        };
        let dst = address(&mut b, y, i);
        b.block.insts.push(Inst {
            op: Op::Store(Memory::default()),
            args: vec![dst, result],
            results: vec![],
        });
        b.kernel.blocks.push(b.block);
        let module = Module {
            kernels: vec![b.kernel],
        };
        module.verify()?;
        Ok(module)
    }
}

fn address(b: &mut KernelBuilder, base: ValueId, index: ValueId) -> ValueId {
    let scaled = b.alu(Alu::Add, Type::I32, false, vec![index, index]);
    let idx = super::Index(b.value(scaled));
    b.address(b.value(base), idx)
}
fn load(b: &mut KernelBuilder, base: ValueId, index: ValueId) -> ValueId {
    let ptr = address(b, base, index);
    b.emit(Scalar::F64.into(), Op::Load(Memory::default()), vec![ptr])
}

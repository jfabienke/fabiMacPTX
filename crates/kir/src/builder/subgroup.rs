// SPDX-License-Identifier: MIT OR Apache-2.0
//! An opt-in, width-polymorphic integer reduction with an ordinary KIR expansion.
use super::{KernelBuilder, VerifiedKernel};
use crate::ir::{Alu, Barrier, Inst, Memory, Op, Scope, Space, Special, Type};
use crate::{Error, error};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum SubgroupWidth {
    Logical32,
    Native,
}

/// Each invocation receives the wrapping sum of its subgroup. The input and
/// output each contain one u32 per invocation in a one-dimensional grid.
/// Only full waves are legal in this first structured operation.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct SubgroupSum {
    width: u32,
    physical: u32,
    block_x: u32,
}

impl SubgroupSum {
    pub fn plan(width: SubgroupWidth, physical: u32, block_x: u32) -> Result<Self, Error> {
        if !matches!(physical, 32 | 64)
            || !(1..=1024).contains(&block_x)
            || !block_x.is_multiple_of(physical)
        {
            return Err(error("subgroup sum requires complete 32- or 64-lane waves"));
        }
        let width = match width {
            SubgroupWidth::Logical32 => 32,
            SubgroupWidth::Native => physical,
        };
        Ok(Self {
            width,
            physical,
            block_x,
        })
    }

    pub fn width(self) -> u32 {
        self.width
    }
    pub fn physical_width(self) -> u32 {
        self.physical
    }
    pub fn block_x(self) -> u32 {
        self.block_x
    }

    /// Expand the chosen partition using KIR's fixed 32-lane redux. For
    /// width 64, each lane exchanges its partial sum with its opposite half
    /// through a distinct shared word. No change to serialized KIR is needed.
    pub fn expand(self) -> Result<VerifiedKernel, Error> {
        let mut b = KernelBuilder::new("subgroup_sum_u32");
        let input = b.input::<u32>("input");
        let output = b.inout::<u32>("output");
        let index = b.global_id_x_i32();
        let x = b.load(input, index);
        let mask = b.constant(u32::MAX);
        let mut sum = b.emit(
            Type::I32,
            Op::Redux {
                kind: Alu::Add,
                signed: false,
            },
            vec![x.id, mask.id],
        );
        if self.width == 64 {
            b.kernel.layout.shared = self.block_x as usize * 4;
            let mem = Memory {
                scope: Scope::Cta,
                ..Memory::default()
            };
            let lane = b.emit(Type::I32, Op::Special(Special::TidX), vec![]);
            let bytes = b.constant(4_u32);
            let offset = b.alu(Alu::Mul, Type::I32, false, vec![lane, bytes.id]);
            let slot = b.emit(Type::Ptr(Space::Shared), Op::Address, vec![offset]);
            b.block.insts.push(Inst {
                results: vec![],
                op: Op::Store(mem),
                args: vec![slot, sum],
            });
            let zero = b.constant(0_u32);
            b.block.insts.push(Inst {
                results: vec![],
                op: Op::Barrier {
                    kind: Barrier::Sync,
                    aligned: true,
                    counted: false,
                },
                args: vec![zero.id],
            });
            let half = b.constant(32_u32 * 4);
            let other = b.alu(Alu::Xor, Type::I32, false, vec![offset, half.id]);
            let peer = b.emit(Type::Ptr(Space::Shared), Op::Address, vec![other]);
            let part = b.emit(Type::I32, Op::Load(mem), vec![peer]);
            sum = b.alu(Alu::Add, Type::I32, false, vec![sum, part]);
        }
        b.store(output, index, b.value(sum));
        b.finish_verified(false)
    }
}

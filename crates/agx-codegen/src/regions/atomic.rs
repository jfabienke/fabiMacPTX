// SPDX-License-Identifier: MIT OR Apache-2.0
//! Serialized 64-bit adds for targets with only word-sized atomic operations.
use super::{BASE, BaseAddr, Emitter, I, MemFormat, Reg, Result, Words, ZERO, unsupported};
use crate::{AtomicOp, BarrierScope};
use kir::ir::Alu;

impl Emitter {
    fn lock_address(&mut self) -> Result<()> {
        let slot = self
            .static_base
            .ok_or_else(|| unsupported("missing atomic lock"))?
            + 2;
        let low = self.imm(u32::MAX - 3)?;
        let high = self.imm(u32::MAX)?;
        self.address_from_uniform(&[low, high], slot)
    }

    fn atomic_fence(&mut self, shared: bool) {
        self.emit(I::MemoryBarrier {
            scope: BarrierScope::Device,
        });
        if shared {
            self.emit(I::MemoryBarrier {
                scope: BarrierScope::Threadgroup,
            });
        }
    }

    pub(super) fn wide_atomic_add(
        &mut self,
        args: &[Words],
        shared: bool,
        float: bool,
    ) -> Result<Words> {
        // Only failed lanes retry. The winner releases inside its mask
        // before any contender loops, including lanes in the same SIMD.
        let retry = self.imm(1)?;
        let one = self.imm(1)?;
        let address = Reg::r64(BASE.index);
        let saved = self.occupied;
        self.emit(I::LoopHead);
        self.emit(I::Mask {
            test: retry,
            zero: false,
        });
        self.lock_address()?;
        self.emit(I::Atomic {
            op: AtomicOp::Exchange,
            address,
            dst: retry,
            src: one,
        });
        self.emit(I::Wait { slot: 0 });
        self.emit(I::Mask {
            test: retry,
            zero: true,
        });
        self.atomic_fence(shared);
        self.occupied = saved;
        let base = BaseAddr::RegPair(BASE.index);
        let indices = if shared {
            self.shared = self.shared.max(32768);
            let four = self.imm(4)?;
            [args[0][0], self.add(args[0][0], four)?]
        } else {
            self.device_address(&args[0], false)?;
            [ZERO, one]
        };
        let format = MemFormat::U32;
        let mut old = Vec::new();
        for index in indices {
            let dst = self.temp()?;
            if shared {
                self.emit(I::LocalLoad {
                    dst,
                    offset: index,
                    format,
                });
            } else {
                self.emit(I::DeviceLoad {
                    dst,
                    base,
                    index,
                    format,
                    shift: 2,
                    scoreboard: 0,
                });
            }
            self.emit(I::Wait { slot: 0 });
            old.push(dst);
        }
        let pair = [old.clone(), args[1].clone()];
        let sum = if float {
            self.double(Alu::Add, &pair)?
        } else {
            self.wide(Alu::Add, &pair)?
        };
        for (src, index) in sum.into_iter().zip(indices) {
            if shared {
                self.emit(I::LocalStore {
                    src,
                    offset: index,
                    format,
                });
            } else {
                self.emit(I::DeviceStore {
                    src,
                    base,
                    index,
                    format,
                    shift: 2,
                    scoreboard: 0,
                });
            }
            self.emit(I::Wait { slot: 0 });
        }
        self.keep(saved, &old);
        self.atomic_fence(shared);
        self.lock_address()?;
        let dst = self.temp()?;
        self.emit(I::Atomic {
            op: AtomicOp::Exchange,
            address,
            dst,
            src: ZERO,
        });
        self.emit(I::Wait { slot: 0 });
        self.emit(I::EndMask);
        self.emit(I::EndMask);
        self.emit(I::Repeat { test: retry });
        Ok(old)
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fallback for kernels whose local arrays or SSA live sets exceed the G13
//! register file. A private frame belongs to one grid lane. Cross-block values
//! and block arguments have stable slots, expression slots are recycled at
//! last use, and simultaneous edge copies use a disjoint staging area.
use super::{
    BaseAddr, Emitter, FIRST, I, Kernel, MemFormat, Reg, Result, Special, ValueId, Words, ZERO,
    term_inputs, unsupported, width,
};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default)]
pub(super) struct Frame {
    pub stride: u32,
    pub stage: u32,
    pub slots: BTreeMap<ValueId, Vec<u32>>,
}

impl Frame {
    pub fn plan(k: &Kernel) -> Result<Self> {
        let mut frame = Frame::default();
        let mut next = k.layout.local.div_ceil(4);
        let mut owners = BTreeMap::new();
        let mut fixed = BTreeSet::new();
        for (i, b) in k.blocks.iter().enumerate() {
            for d in b.args.iter().chain(b.insts.iter().flat_map(|x| &x.results)) {
                owners.insert(d.id, i);
            }
            fixed.extend(b.args.iter().map(|d| d.id));
        }
        for (i, b) in k.blocks.iter().enumerate() {
            for id in b
                .insts
                .iter()
                .flat_map(|x| x.args.iter().copied())
                .chain(term_inputs(&b.term))
            {
                if owners[&id] != i {
                    fixed.insert(id);
                }
            }
        }
        let mut stage = 0;
        for b in &k.blocks {
            stage = stage.max(b.args.iter().map(|d| width(d.ty)).sum::<usize>());
            for d in b.args.iter().chain(b.insts.iter().flat_map(|x| &x.results)) {
                if fixed.contains(&d.id) {
                    frame
                        .slots
                        .insert(d.id, (next..next + width(d.ty)).map(|n| n as u32).collect());
                    next += width(d.ty);
                }
            }
        }
        let mut peak = next;
        for b in &k.blocks {
            let mut last = BTreeMap::new();
            for (p, inst) in b.insts.iter().enumerate() {
                for id in &inst.args {
                    last.insert(*id, p);
                }
            }
            for id in term_inputs(&b.term) {
                last.insert(id, b.insts.len());
            }
            let mut free = Vec::new();
            let mut end = next;
            for (p, inst) in b.insts.iter().enumerate() {
                for id in &inst.args {
                    if !fixed.contains(id) && last.get(id) == Some(&p) {
                        free.extend(frame.slots[id].iter().copied());
                        last.remove(id);
                    }
                }
                for d in &inst.results {
                    if !fixed.contains(&d.id) && last.contains_key(&d.id) {
                        frame.slots.insert(
                            d.id,
                            (0..width(d.ty))
                                .map(|_| {
                                    free.pop().unwrap_or_else(|| {
                                        end += 1;
                                        (end - 1) as u32
                                    })
                                })
                                .collect(),
                        );
                    }
                }
            }
            peak = peak.max(end);
        }
        frame.stage = peak as u32;
        frame.stride = u32::try_from((peak + stage).max(1))
            .ok()
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| unsupported("spill frame overflow"))?;
        Ok(frame)
    }
}

impl Emitter {
    pub(super) fn init_frame(&mut self) -> Result<()> {
        self.occupied = (1u128 << self.first_free) - 1;
        let mut lane = ZERO;
        let mut groups = self.imm(1)?;
        let mut shared_bytes = ZERO;
        for (group, size) in [
            (Special::CtaidZ, Special::NctaidZ),
            (Special::CtaidY, Special::NctaidY),
            (Special::CtaidX, Special::NctaidX),
            (Special::TidZ, Special::NtidZ),
            (Special::TidY, Special::NtidY),
            (Special::TidX, Special::NtidX),
        ] {
            let n = self.special(size)?;
            let pos = self.special(group)?;
            lane = self.mad(lane, n, pos)?;
            if self.cta_stride != 0
                && matches!(group, Special::CtaidX | Special::CtaidY | Special::CtaidZ)
            {
                groups = self.mad(groups, n, ZERO)?;
                if group == Special::CtaidX {
                    let bytes = self.imm(self.cta_stride)?;
                    let offset = self.mad(lane, bytes, ZERO)?;
                    shared_bytes = self.mad(groups, bytes, ZERO)?;
                    self.address_from_uniform(&[offset, ZERO], self.param_words - 2)?;
                    self.mov(Reg::r32(FIRST + 2), super::BASE);
                    self.mov(Reg::r32(FIRST + 3), super::HIGH);
                }
            }
        }
        let stride = self.imm(self.frame.stride)?;
        let offset = self.mad(lane, stride, shared_bytes)?;
        self.address_from_uniform(&[offset, ZERO], self.param_words - 2)?;
        self.mov(Reg::r32(FIRST), super::BASE);
        self.mov(Reg::r32(FIRST + 1), super::HIGH);
        Ok(())
    }

    pub(super) fn frame_read(&mut self, slot: u32) -> Result<Reg> {
        let dst = self.temp()?;
        self.set(super::TMP, slot);
        self.emit(I::DeviceLoad {
            dst,
            base: BaseAddr::RegPair(FIRST),
            index: super::TMP,
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        });
        self.emit(I::Wait { slot: 0 });
        Ok(dst)
    }

    pub(super) fn frame_write(&mut self, slot: u32, src: Reg) {
        self.set(super::TMP, slot);
        self.emit(I::DeviceStore {
            src,
            base: BaseAddr::RegPair(FIRST),
            index: super::TMP,
            shift: 2,
            format: MemFormat::U32,
            scoreboard: 0,
        });
        self.emit(I::Wait { slot: 0 });
    }

    pub(super) fn reload(&mut self, id: ValueId) -> Result<Words> {
        self.frame.slots[&id]
            .clone()
            .into_iter()
            .map(|slot| self.frame_read(slot))
            .collect()
    }
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Serialized ticket protocol for an isolated launch. Both logical CTAs
//! execute in order in one physical workgroup, with disjoint LDS slices.
//! Only a private four-byte module counter starting and ending at zero can
//! be promoted. Its sole observable use is the old value of one INC per CTA.
use super::{Binding, Cell, Global, Kind, Num, Result, Space, State, sg};

#[derive(Default)]
pub(super) struct Ticket {
    pub(super) group: usize,
    fenced: bool,
    issued: bool,
    published: bool,
    flag: Option<Cell>,
    reset: bool,
}
impl Ticket {
    pub(super) fn between_phases(&self) -> bool {
        self.fenced && !(self.group == 1 && self.published)
    }
    pub(super) fn new(group: usize) -> Self {
        Self {
            group,
            ..Self::default()
        }
    }
}
impl Binding {
    pub(super) fn counter(&self) -> Option<Cell> {
        (self.serial && self.images == [(Space::Global, 4)])
            .then(|| Global(sg((self.regions.len() * 8) as u64), 0))
    }
}
impl State<'_> {
    pub(super) fn fence(&mut self, lanes: &[usize]) -> Result<()> {
        if !self.spec.serial || self.ticket.fenced || self.count != lanes.len() {
            return Err("unsupported device fence".into());
        }
        // Every VMEM operation is already drained with vmcnt(0).
        if self.width > 64 {
            self.b.push(Kind::SharedSync, &[]);
        }
        self.ticket.fenced = true;
        Ok(())
    }
    pub(super) fn issue_ticket(&mut self, args: &[Vec<Cell>]) -> Result<Cell> {
        if !self.ticket.fenced
            || self.ticket.issued
            || args[0].len() != 1
            || Some(args[0][0]) != self.spec.counter()
            || args[1][0] != Num(2)
        {
            return Err("unsupported ticket increment".into());
        }
        self.ticket.issued = true;
        Ok(Num(self.ticket.group as u64))
    }
    pub(super) fn publish_ticket(&mut self) {
        if self.ticket.issued && !self.ticket.published {
            self.ticket.published = true;
            if self.ticket.group == 1 {
                // Only the last CTA can consume the partial outputs.
                self.access.clear();
            }
        }
    }
    pub(super) fn flag_access(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
    ) -> Result<Cell> {
        if !self.ticket.issued || self.condition.is_some() || !ptr.iter().all(|&p| p == Num(0)) {
            return Err("unsupported ticket flag access".into());
        }
        for &lane in lanes {
            self.access((0, 0, 0), lane, data.is_some())?;
        }
        if let Some([Num(value)]) = data
            && !self.ticket.published
            && self.ticket.flag.is_none()
        {
            self.ticket.flag = Some(Num(*value & 255));
            Ok(Cell::Missing)
        } else if data.is_none() && self.ticket.published {
            self.ticket
                .flag
                .ok_or_else(|| "unsupported missing ticket flag".into())
        } else {
            Err("unsupported ticket publication".into())
        }
    }
    pub(super) fn reset_counter(
        &mut self,
        ptr: &[Cell],
        data: Option<&[Cell]>,
        ty: super::Type,
    ) -> Result<()> {
        if ptr.len() != 1
            || self.condition.is_some()
            || !self.ticket.published
            || self.ticket.group != 1
            || self.ticket.reset
            || data != Some(&[Num(0)][..])
            || ty != super::Type::I32
        {
            return Err("unsupported module counter use".into());
        }
        self.ticket.reset = true;
        Ok(())
    }
    pub(super) fn finish_ticket(&self) -> Result<()> {
        if self.spec.serial
            && !(self.ticket.published
                && self.ticket.reset == (self.ticket.group == 1)
                && self.ticket.flag.is_some())
        {
            return Err("unsupported incomplete ticket protocol".into());
        }
        Ok(())
    }
}

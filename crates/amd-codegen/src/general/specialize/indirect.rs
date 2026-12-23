// SPDX-License-Identifier: MIT OR Apache-2.0
//! Native loads, stores and scaled addresses. Immutable index chains can
//! be checked on the host. Mutable object pointers and vector offsets use
//! device-side bounds and alignment checks before every transfer.
use super::{Alu, Cell, Data, Kind, Reg, Result, State};
use std::collections::{HashMap, HashSet};

#[derive(Debug, Clone, Copy)]
enum Location {
    Direct(usize),
    Previous(usize),
}
#[derive(Debug)]
pub(crate) struct Check {
    source: Location,
    base: usize,
    len: usize,
    bias: u32,
    scatter: bool,
}
impl Check {
    pub(crate) fn validate(checks: &[Self], arena: &[u8]) -> Result<()> {
        let mut addresses = Vec::<usize>::with_capacity(checks.len());
        let mut written = HashSet::new();
        for check in checks {
            let at = match check.source {
                Location::Direct(at) => at,
                Location::Previous(i) => addresses[i],
            };
            let bytes = arena.get(at..at + 4).ok_or("short index buffer")?;
            let index = u32::from_le_bytes(bytes.try_into().map_err(|_| "invalid index")?);
            let off = u64::from(index) * 4 + u64::from(check.bias);
            if off > i32::MAX as u64 || off + 4 > check.len as u64 {
                return Err("indirect access outside allocation".into());
            }
            let address = check.base + off as usize;
            if check.scatter && !written.insert(address) {
                return Err("overlapping scatter destinations".into());
            }
            addresses.push(address);
        }
        Ok(())
    }
}
#[derive(Default)]
pub(super) struct Sources {
    loads: HashMap<Reg, HashMap<usize, Location>>,
    elected_update: bool,
    immutable: HashSet<u8>,
    pub(super) phase_reads: HashSet<u8>,
    pub(super) phase_writes: HashSet<u8>,
    pub(super) overlap: HashSet<u8>,
    scatter: HashSet<u8>,
    pub(super) direct: HashSet<u8>,
    pub(super) direct_reads: HashSet<u8>,
    pub(super) read_after_write: HashSet<u8>,
}
impl State<'_> {
    pub(super) fn remember(&mut self, r: Reg, s: u8, lanes: &[usize], offsets: &[u32]) {
        // A later lane-private store cannot change the value already loaded.
        // Never prevalidate a direct index loaded after a possible write.
        if self.condition.is_none()
            && !self.b.written.contains(&s)
            && let Some(&(base, _)) = self.spec.regions.get(usize::from(s - 4) / 2)
        {
            let locations = lanes
                .iter()
                .copied()
                .zip(
                    offsets
                        .iter()
                        .map(|&off| Location::Direct(base + off as usize)),
                )
                .collect();
            self.sources.loads.insert(r, locations);
        }
    }

    // Each partition elects a single lane. The scatter audit verifies
    // disjointness over the entire dispatch, including other writers.
    // Only the read paired with this very store may alias the destination.
    pub(super) fn elected_update(
        &mut self,
        lanes: &[usize],
        mut args: Vec<Vec<Cell>>,
        kind: kir::ir::Atomic,
        signed: bool,
    ) -> Result<Cell> {
        let p = args[0][0];
        if !args[0].iter().all(|&v| v == p) {
            return Err("nonuniform elected update expression".into());
        }
        let slot = match p {
            Cell::Global(s, off) => {
                let lo = self.imm(off as u32);
                let hi = self.imm((off >> 32) as u32);
                args[0].fill(Cell::BytePtr(s, lo, hi));
                s
            }
            Cell::BytePtr(s, ..) | Cell::Indirect(s, ..) => s,
            _ => return Err("unsupported elected update address".into()),
        };
        if usize::from(slot - 4) / 2 >= self.spec.regions.len() {
            return Err("requires a bound partition counter".into());
        }
        self.acquired.clear();
        self.sources.elected_update = true;
        let old = self.isolated_rmw(lanes, &args, kind, signed);
        self.sources.elected_update = false;
        old
    }

    pub(super) fn module_pointer(&self, ptr: Cell) -> bool {
        self.count == 1
            && matches!(ptr,Cell::BytePtr(slot,..) if self.spec.image(super::Space::Global,0)==Ok(super::Global(slot,0)))
    }

    pub(super) fn check_aliases(&mut self) -> Result<()> {
        // A single warp can gather a snapshot and then update the same
        // array. No read can follow a write. Audit *all* stores, including
        // direct ones, and require identical values across separate issues.
        for &s in self
            .sources
            .immutable
            .intersection(&self.b.written)
            .chain(self.sources.direct.intersection(&self.sources.scatter))
        {
            if self.count <= 32
                && self.count == self.width
                && self.spec.groups() == 1
                && !self.spec.serial
                && self.spec.log.is_none()
                && !self.sources.scatter.contains(&s)
                && !self.sources.overlap.contains(&s)
            {
                self.b.exclusive = true;
                continue;
            }
            if self.b.scatters.contains(&s)
                && !self.sources.direct_reads.contains(&s)
                && !self.sources.immutable.contains(&s)
                && !self.sources.read_after_write.contains(&s)
            {
                continue;
            }
            if self.count > 32
                || self.count != self.width
                || self.spec.groups() != 1
                || self.spec.serial
                || self.spec.log.is_some()
                || !self.b.scatters.contains(&s)
                || self.sources.read_after_write.contains(&s)
            {
                return Err("unsupported mutable index or aliased indirect access".into());
            }
            self.b.exclusive = true;
            self.b.idempotent.insert(s);
        }
        Ok(())
    }

    // Generic pointers loaded from single-thread objects carry KIR
    // address tags. Issue each memory operation under the corresponding
    // EXEC mask. Invalid tags reach the module's high-word fault check.
    pub(super) fn generic_object(
        &mut self,
        lanes: &[usize],
        pointer: Cell,
        data: Option<&[Cell]>,
        ty: super::Type,
    ) -> Result<Cell> {
        use super::{Cmp, Global, Space, Type};
        let Data(lo, Some(hi)) = pointer else {
            return Err("invalid tagged pointer".into());
        };
        let Global(slot, _) = self.spec.image(Space::Global, 0)? else {
            return Err("missing object image".into());
        };
        let tag = kir::interp::cast_address(Type::Ptr(Space::Shared), Type::Ptr(Space::Generic), 0)
            .map_err(|e| e.to_string())?;
        let expected = self.imm((tag >> 32) as u32);
        let shared = self.cmp(Cmp::Eq, hi, expected);
        let global = self.cmp(Cmp::Ne, hi, expected);
        let outer = self.condition;
        self.condition = Some(if let Some(p) = outer {
            self.alu(Alu::And, shared, p)
        } else {
            shared
        });
        let local = self.direct_shared(lanes, &[Data(lo, None)], data, ty)?;
        self.condition = Some(if let Some(p) = outer {
            self.alu(Alu::And, global, p)
        } else {
            global
        });
        let width = super::words(ty)?;
        let device = self.byte_address(lanes, &[Cell::BytePtr(slot, lo, hi)], data, width * 4)?;
        self.condition = outer;
        if data.is_some() {
            return Ok(device);
        }
        let mut regs = [0; 4];
        for (i, dst) in regs.iter_mut().enumerate().take(width) {
            let a = self.word(lanes, &[local.component(i)?], false)?;
            let b = self.word(lanes, &[device.component(i)?], false)?;
            *dst = self.select(shared, a, b);
        }
        Ok(Cell::from_words(regs, width))
    }

    // A computed byte offset can retain significant high bits. Check the
    // complete address at the memory use, before narrowing to an AMD index.
    pub(super) fn byte_address(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        bytes: usize,
    ) -> Result<Cell> {
        let Cell::BytePtr(slot, lo, hi) = ptr[0] else {
            return Err("invalid pointer".into());
        };
        if self.spec.serial
            || self.spec.affine_grid
            || self.spec.log.is_some()
            || !matches!(bytes, 4 | 8 | 16)
            || ptr.iter().any(|&v| v != ptr[0])
        {
            return Err("unsupported indirect byte address".into());
        }
        let mask = self.imm((bytes - 1) as u32);
        let align = self.alu(Alu::And, lo, mask);
        let bad = self.alu(Alu::Or, hi, align);
        let zero = self.imm(0);
        let mut failed = self.cmp(super::Cmp::Ne, bad, zero);
        if let Some(active) = self.mem_predicate(lanes)? {
            failed = self.alu(Alu::And, failed, active);
        }
        self.fault = Some(if let Some(prev) = self.fault {
            self.alu(Alu::Or, prev, failed)
        } else {
            failed
        });
        // A single work item may follow mutable object pointers in the
        // KIR module's global image. Keep 64-bit offsets until tag, bounds
        // and alignment have been checked. No address may reach the
        // separately relocated argument buffers or the printf counter.
        let module = self
            .spec
            .images
            .iter()
            .enumerate()
            .find(|(i, _)| (self.spec.regions.len() + i) == usize::from(slot - 4) / 2);
        if let Some((_, &(space, len))) = module {
            // Immutable constant tables support independent per-lane
            // indices. Mutable module data still requires a single owner.
            let mutable = space == super::Space::Global;
            if (mutable && self.count != 1)
                || (!mutable && data.is_some())
                || len < bytes
                || len > i32::MAX as usize
            {
                return Err("unsupported mutable module extent".into());
            }
            let limit = self.imm((len - bytes) as u32);
            let mut outside = self.cmp(super::Cmp::Gt, lo, limit);
            if let Some(active) = self.mem_predicate(lanes)? {
                outside = self.alu(Alu::And, active, outside);
            }
            self.fault =
                Some(self.alu(Alu::Or, self.fault.ok_or("missing address check")?, outside));
            self.b.exclusive |= mutable;
            self.acquired.clear();
            let pred = self.mem_predicate(lanes)?;
            let mut regs = [0; 4];
            for (j, reg) in regs.iter_mut().enumerate().take(bytes / 4) {
                let delta = self.imm(4 * j as u32);
                let mut args = vec![self.alu(Alu::Add, lo, delta)];
                let kind = if let Some(values) = data {
                    let v = values[0].component(j)?;
                    args.push(self.word(lanes, &[v], false)?);
                    self.b.written.insert(slot);
                    Kind::Store(slot, 4)
                } else {
                    Kind::Load(slot, 4)
                };
                args.extend(pred);
                *reg = self.b.push(kind, &args);
            }
            return Ok(Cell::from_words(regs, bytes / 4));
        }
        let two = self.imm(2);
        let word = self.alu(Alu::Shr, lo, two);
        // The aligned base cannot wrap within a vector. Validate each
        // word before its transfer, with the original high half checked
        // above. Any fault discards the entire dispatch.
        let mut regs = [0; 4];
        for (i, reg) in regs.iter_mut().enumerate().take(bytes / 4) {
            let parts = data
                .map(|v| {
                    v.iter()
                        .map(|cell| cell.component(i))
                        .collect::<Result<Vec<_>>>()
                })
                .transpose()?;
            let Data(r, None) = self.indirect(
                lanes,
                &vec![Cell::Indirect(slot, word, (4 * i) as u32); lanes.len()],
                parts.as_deref(),
                4,
            )?
            else {
                return Err("invalid indirect word".into());
            };
            *reg = r;
        }
        Ok(Cell::from_words(regs, bytes / 4))
    }

    pub(super) fn indirect(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        bytes: usize,
    ) -> Result<Cell> {
        let Cell::Indirect(s, index, bias) = ptr[0] else {
            return Err("invalid indirect access".into());
        };
        if self.spec.serial
            || bytes != 4
            || !bias.is_multiple_of(4)
            || ptr.iter().any(|&v| v != ptr[0])
        {
            return Err("unsupported indirect access shape".into());
        }
        let &(base, len) = self
            .spec
            .regions
            .get(usize::from(s - 4) / 2)
            .ok_or("unsupported indirect module access")?;
        if self.spec.descriptors.contains_key(&base) {
            return Err("unsupported indirect image access".into());
        }
        if data.is_none() && self.sources.phase_writes.contains(&s) {
            self.sources.overlap.insert(s);
        }
        if data.is_none() && self.b.written.contains(&s) {
            self.sources.read_after_write.insert(s);
        }
        let mut next = HashMap::new();
        if self.condition.is_none()
            && let Some(locations) = self.sources.loads.get(&index)
        {
            for &lane in lanes {
                next.insert(lane, Location::Previous(self.b.checks.len()));
                self.b.checks.push(Check {
                    source: *locations.get(&lane).ok_or("missing lane index source")?,
                    base,
                    len,
                    bias,
                    scatter: data.is_some(),
                });
            }
        } else {
            // Check the original unsigned index before scaling. A wrapped
            // byte offset must never look like a valid address. Only a
            // participating lane can fault or claim a scatter destination.
            if self.spec.log.is_some() || len < 4 || u64::from(bias) + 4 > len as u64 {
                return Err("unsupported checked indirect extent".into());
            }
            let max = (len - 4).min(i32::MAX as usize);
            let available = max
                .checked_sub(bias as usize)
                .ok_or("index bias outside allocation")?;
            let limit = self.imm((available / 4) as u32);
            let mut failed = self.cmp(super::Cmp::Gt, index, limit);
            if let Some(active) = self.mem_predicate(lanes)? {
                failed = self.alu(Alu::And, failed, active);
            }
            self.fault = Some(if let Some(prev) = self.fault {
                self.alu(Alu::Or, prev, failed)
            } else {
                failed
            });
            if data.is_some() {
                self.b.scatters.insert(s);
            }
        }
        let four = self.imm(4);
        let mut addr = self.alu(Alu::Mul, index, four);
        if bias != 0 {
            let c = self.imm(bias);
            addr = self.alu(Alu::Add, addr, c);
        }
        let mut args = vec![addr];
        let op = if let Some(values) = data {
            args.push(self.word(lanes, values, false)?);
            self.b.written.insert(s);
            self.sources.scatter.insert(s);
            Kind::Store(s, 4)
        } else {
            if !self.sources.elected_update {
                self.sources.immutable.insert(s);
                self.sources.phase_reads.insert(s);
            }
            Kind::Load(s, 4)
        };
        args.extend(self.mem_predicate(lanes)?);
        let r = self.b.push(op, &args);
        if data.is_none() && !next.is_empty() && !self.b.written.contains(&s) {
            self.sources.loads.insert(r, next);
        }
        Ok(Data(r, None))
    }
}

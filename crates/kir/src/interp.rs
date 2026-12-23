//! CPU execution of KIR over a three-dimensional grid.

use std::cmp::Ordering as Compare;
use std::collections::{BTreeMap, HashMap, VecDeque};

use crate::ir::{
    Alu, Atomic, Barrier, Cmp, CopySource, Def, Edge, Float, Inst, Kernel, Module, Op, Scalar,
    Shuffle, Space, Special, Terminator, Type, ValueId, Vote,
};
use crate::softfloat::{self, mask, signed};
use crate::{Error, error};

mod matrix;
mod rendezvous;
mod split;
pub mod wave64;
pub use rendezvous::ordered_rendezvous;
pub use split::collective_split;
const WARP: usize = crate::requirements::LOGICAL_WARP_SIZE as usize;

/// Launch dimensions and the execution budget.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Launch {
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub dynamic_shared: usize,
    pub step_limit: u64,
}

impl Default for Launch {
    fn default() -> Self {
        Self {
            grid: [1; 3],
            block: [1; 3],
            dynamic_shared: 0,
            step_limit: 10_000_000,
        }
    }
}

/// Selects the floating-point semantics used by the CPU interpreter.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
#[non_exhaustive]
pub enum FloatMode {
    /// Honor the PTX floating-point controls in KIR.
    #[default]
    Ptx,
    /// Model native G13 binary16 and binary32 add, subtract, multiply, and fused multiply-add.
    ///
    /// These instructions round to nearest with ties to even. Binary32 flushes subnormal inputs
    /// and results before rounding, preserving the sign. Binary16 supports gradual underflow.
    /// Other operations and formats, explicit non-nearest rounding, and binary16 with explicit
    /// FTZ retain PTX semantics.
    G13,
}

/// Initial contents of a module's static global and constant address spaces.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct StaticMemory {
    pub global: Vec<u8>,
    pub constant: Vec<u8>,
}

/// Allocates and initializes the storage referenced by the module's kernels.
///
/// # Errors
///
/// Returns an error for invalid KIR, an unrepresentable size, or an allocation failure.
pub fn static_memory(module: &Module) -> Result<StaticMemory, Error> {
    module.verify()?;
    static_memory_inner(module)
}

fn static_memory_inner(module: &Module) -> Result<StaticMemory, Error> {
    let objects = || module.kernels.iter().flat_map(|kernel| &kernel.data);
    let extent = |space| -> Result<_, Error> {
        let size = objects()
            .filter(|obj| obj.space == space)
            .map(|obj| obj.offset + obj.size as u64)
            .max()
            .unwrap_or(0);
        usize::try_from(size).map_err(|_| error("static data size does not fit host index"))
    };
    let mut memory = StaticMemory {
        global: zero_bytes(extent(Space::Global)?)?,
        constant: zero_bytes(extent(Space::Const)?)?,
    };
    for obj in objects() {
        let bytes = if obj.space == Space::Global {
            &mut memory.global
        } else {
            &mut memory.constant
        };
        let offset = obj.offset as usize;
        bytes[offset..offset + obj.initial.len()].copy_from_slice(&obj.initial);
    }
    Ok(memory)
}

/// Packs raw scalar or pointer arguments according to their parameter offsets.
///
/// # Errors
///
/// Returns an error for an invalid kernel or incompatible arguments.
pub fn pack_params(kernel: &Kernel, args: &[u64]) -> Result<Vec<u8>, Error> {
    kernel.verify()?;
    pack_inner(kernel, args)
}

fn pack_inner(kernel: &Kernel, args: &[u64]) -> Result<Vec<u8>, Error> {
    if args.len() != kernel.params.len() {
        return Err(error("argument count does not match kernel parameters"));
    }
    let mut bytes = zero_bytes(kernel.layout.param)?;
    for (param, bits) in kernel.params.iter().zip(args) {
        let size = param.ty.bits().div_ceil(8) as usize;
        if param.size != size || size > 8 || matches!(param.ty, Type::Vector(..)) {
            return Err(error("pack_params requires scalar or pointer parameters"));
        }
        let offset = param.offset as usize;
        bytes[offset..offset + size].copy_from_slice(&bits.to_le_bytes()[..size]);
    }
    Ok(bytes)
}

/// Executes one verified kernel against byte-addressable memory.
///
/// # Errors
///
/// Returns an error for invalid KIR, launch parameters, memory accesses, undefined inputs to
/// side effects, synchronization deadlock, opaque instructions, or exhaustion of the budget.
pub fn run(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
) -> Result<(), Error> {
    run_with_float_mode(
        kernel,
        launch,
        params,
        global,
        constant,
        FloatMode::default(),
    )
}

/// Executes one verified kernel with the selected floating-point semantics.
///
/// # Errors
/// Returns the same execution errors as [`run`].
pub fn run_with_float_mode(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    float_mode: FloatMode,
) -> Result<(), Error> {
    kernel.verify()?;
    execute(kernel, launch, params, global, constant, float_mode, None)
}

impl crate::builder::VerifiedKernel {
    pub fn static_memory(&self) -> Result<StaticMemory, Error> {
        static_memory_inner(self.module())
    }
    pub fn pack_params(&self, args: &[u64]) -> Result<Vec<u8>, Error> {
        pack_inner(self.kernel(), args)
    }
    pub fn run(
        &self,
        launch: Launch,
        params: &[u8],
        global: &mut [u8],
        constant: &[u8],
        mode: FloatMode,
    ) -> Result<(), Error> {
        execute(self.kernel(), launch, params, global, constant, mode, None)
    }
}

/// Bounded conditional-branch history for one logical warp. No operands,
/// addresses or computed results are available to the compiler.
#[derive(Clone, Debug)]
pub struct BranchProfile {
    paths: Vec<std::collections::VecDeque<(usize, bool)>>,
    recorded: usize,
}

impl BranchProfile {
    /// Consume exactly the next decision for this lane and block.
    pub fn next_edge(&mut self, lane: usize, block: usize) -> Option<bool> {
        self.paths
            .get_mut(lane)?
            .pop_front()
            .and_then(|(pc, taken)| (pc == block).then_some(taken))
    }
    pub fn is_empty(&self) -> bool {
        self.paths.iter().all(|p| p.is_empty())
    }
}

impl MemoryAudit for BranchProfile {
    fn branch(&mut self, lane: usize, block: usize, taken: bool) -> Result<(), Error> {
        if self.recorded >= 65_536 {
            return Err(error("branch profile budget"));
        }
        self.recorded += 1;
        self.paths[lane].push_back((block, taken));
        Ok(())
    }
    fn observe(
        &mut self,
        _: Pc,
        _: usize,
        _: &Op,
        _: [Type; 2],
        _: &[Value],
        _: Option<&Value>,
    ) -> Result<(), Error> {
        Ok(())
    }
}

/// Train a guarded path on a private copy. Callers must still validate the
/// emitted program against an independent execution and reject any side exit.
pub fn profile_branches(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &[u8],
    constant: &[u8],
) -> Result<BranchProfile, Error> {
    kernel.verify()?;
    let Some(width) = launch.block.into_iter().try_fold(1u32, u32::checked_mul) else {
        return Err(error("invalid profile dimensions"));
    };
    if launch.grid != [1; 3] || !(1..=32).contains(&width) {
        return Err(error("branch profile requires one warp"));
    }
    let mut profile = BranchProfile {
        paths: vec![Default::default(); width as usize],
        recorded: 0,
    };
    execute(
        kernel,
        launch,
        params,
        &mut global.to_vec(),
        constant,
        FloatMode::Ptx,
        Some(&mut profile),
    )?;
    Ok(profile)
}

trait MemoryAudit {
    fn branch(&mut self, _lane: usize, _block: usize, _taken: bool) -> Result<(), Error> {
        Ok(())
    }
    fn barrier(&mut self, _lane: usize, _op: &Op) -> Result<(), Error> {
        Ok(())
    }

    fn observe(
        &mut self,
        pc: Pc,
        lane: usize,
        op: &Op,
        types: [Type; 2],
        args: &[Value],
        result: Option<&Value>,
    ) -> Result<(), Error>;
}

fn execute(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    float_mode: FloatMode,
    audit: Option<&mut (dyn MemoryAudit + 'static)>,
) -> Result<(), Error> {
    execute_grid(
        kernel,
        launch,
        params,
        global,
        constant,
        float_mode,
        Engine::Reference(audit),
    )
    .map(|_| ())
}

/// Execute verified KIR and return the number of issued interpreter steps,
/// including terminators. This is a virtual clock for differential testing.
pub fn run_counted(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    float_mode: FloatMode,
) -> Result<u64, Error> {
    kernel.verify()?;
    execute_grid(
        kernel,
        launch,
        params,
        global,
        constant,
        float_mode,
        Engine::Reference(None),
    )
}

enum Engine<'a> {
    Reference(Option<&'a mut (dyn MemoryAudit + 'static)>),
    Wave64(&'a mut wave64::Stats, &'a [std::ops::Range<usize>]),
}

fn execute_grid(
    kernel: &Kernel,
    launch: Launch,
    params: &[u8],
    global: &mut [u8],
    constant: &[u8],
    float_mode: FloatMode,
    mut engine: Engine<'_>,
) -> Result<u64, Error> {
    if params.len() != kernel.layout.param || launch.grid.contains(&0) || launch.block.contains(&0)
    {
        return Err(error("invalid launch allocation or dimensions"));
    }
    let threads = launch
        .block
        .iter()
        .try_fold(1usize, |n, &axis| n.checked_mul(axis as usize))
        .filter(|&n| n <= 1024)
        .ok_or_else(|| error("CTA has more than 1024 threads"))?;
    let shared = kernel
        .shared_allocation(launch.dynamic_shared)
        .ok_or_else(|| error("shared allocation overflow"))?;
    let joins = postdominators(kernel);
    let value_types: HashMap<_, _> = kernel
        .blocks
        .iter()
        .flat_map(|block| {
            block
                .args
                .iter()
                .chain(block.insts.iter().flat_map(|inst| inst.results.iter()))
        })
        .map(|def| (def.id, def.ty))
        .collect();
    // Sparse IDs are legal in textual KIR. Only preallocate a dense file when
    // IDs are compact and the per-CTA working set is bounded.
    const MAX_DENSE_VALUES: usize = 1 << 18;
    let slots = value_types
        .keys()
        .map(|id| id.0 as usize)
        .max()
        .and_then(|max| max.checked_add(1))
        .filter(|&n| n <= value_types.len().saturating_mul(2) && n <= MAX_DENSE_VALUES / threads);
    let mut registers = Registers::new(slots, threads);
    let lane_ids: Vec<_> = match engine {
        Engine::Reference(_) => (0..threads).collect(),
        Engine::Wave64(..) => Vec::new(),
    };
    let mut remaining = launch.step_limit;
    for z in 0..launch.grid[2] {
        for y in 0..launch.grid[1] {
            for x in 0..launch.grid[0] {
                // Verified SSA guarantees a definition before every read. Clear
                // sparse entries so distinct paths across CTAs cannot accumulate.
                if let Registers::Sparse(values) = &mut registers {
                    values.clear();
                }
                let (audit, wave_stats, resources) = match &mut engine {
                    Engine::Reference(audit) => (audit.as_deref_mut(), None, None),
                    Engine::Wave64(stats, ranges) => (None, Some(&mut **stats), Some(*ranges)),
                };
                let mut cta = Cta {
                    audit,
                    resources,
                    registers: &mut registers,
                    cta_waiting: 0,
                    warp_waiting: 0,
                    threads: (0..threads)
                        .map(|_| Thread::new(kernel.layout.local))
                        .collect::<Result<_, _>>()?,
                    launch,
                    float_mode,
                    group: [x, y, z],
                    params,
                    global,
                    constant,
                    shared: zero_bytes(shared)?,
                    frames: BTreeMap::new(),
                    next_frame: 0,
                    clock: 0,
                    arrivals: BTreeMap::new(),
                    kernel,
                    joins: &joins,
                    types: &value_types,
                };
                if let Some(stats) = wave_stats {
                    wave64::execute_cta(&mut cta, &mut remaining, stats)?;
                } else {
                    cta.execute(&mut remaining, &lane_ids)?;
                }
            }
        }
    }
    Ok(launch.step_limit - remaining)
}

fn zero_bytes(len: usize) -> Result<Vec<u8>, Error> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|_| error("memory allocation failed"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

#[derive(Clone, Debug)]
enum Value {
    Undef,
    Bits(u64),
    Aggregate(Vec<u64>),
}

impl Value {
    fn bits(&self) -> Result<u64, Error> {
        match self {
            Self::Bits(bits) => Ok(*bits),
            _ => Err(error("expected a defined scalar")),
        }
    }

    fn elements(&self) -> Result<&[u64], Error> {
        match self {
            Self::Bits(bits) => Ok(std::slice::from_ref(bits)),
            Self::Aggregate(items) => Ok(items),
            Self::Undef => Err(error("read of undefined value")),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
struct Pc {
    block: usize,
    inst: usize,
}

#[derive(Clone, Copy, Eq, PartialEq)]
enum Wait {
    Cta {
        id: u64,
        count: Option<usize>,
        kind: Barrier,
        aligned: bool,
        pred: bool,
    },
    Warp {
        mask: u32,
        // Warp barriers can match across sites. Other collectives keep their instruction site.
        site: Option<Pc>,
    },
}

struct Copy {
    dest: std::ops::Range<usize>,
    data: [u8; 16],
}

#[derive(Default)]
struct Copies {
    open: Vec<Copy>,
    groups: VecDeque<Vec<Copy>>,
}

impl Copies {
    fn commit(&mut self) {
        self.groups.push_back(std::mem::take(&mut self.open));
    }

    fn wait(&mut self, shared: &mut [u8], keep: Option<u8>) {
        if keep.is_none() {
            self.commit();
        }
        for group in self.groups.drain(
            ..self
                .groups
                .len()
                .saturating_sub(usize::from(keep.unwrap_or(0))),
        ) {
            for copy in group {
                let size = copy.dest.len();
                shared[copy.dest].copy_from_slice(&copy.data[..size]);
            }
        }
    }
}

// Instructions execute across adjacent lanes, so the register index is
// the outer dimension. A single allocation replaces a hash table per lane.
enum Registers {
    Dense { lanes: usize, values: Vec<Value> },
    Sparse(HashMap<(ValueId, usize), Value>),
}

impl Registers {
    fn new(slots: Option<usize>, lanes: usize) -> Self {
        match slots {
            Some(n) => Self::Dense {
                lanes,
                values: vec![Value::Undef; n * lanes],
            },
            None => Self::Sparse(HashMap::new()),
        }
    }

    fn get(&self, lane: usize, id: ValueId) -> &Value {
        match self {
            Self::Dense { lanes, values } => &values[id.0 as usize * lanes + lane],
            Self::Sparse(values) => &values[&(id, lane)],
        }
    }

    fn set(&mut self, lane: usize, id: ValueId, value: Value) {
        match self {
            Self::Dense { lanes, values } => values[id.0 as usize * *lanes + lane] = value,
            Self::Sparse(values) => {
                values.insert((id, lane), value);
            }
        }
    }
}

struct Thread {
    pc: Option<Pc>,
    wait: Option<Wait>,
    frames: Vec<usize>,
    local: Vec<u8>,
    copies: Copies,
}

impl Thread {
    fn new(local: usize) -> Result<Self, Error> {
        Ok(Self {
            pc: Some(Pc::default()),
            wait: None,
            frames: Vec::new(),
            local: zero_bytes(local)?,
            copies: Copies::default(),
        })
    }

    fn advance(&mut self) {
        if let Some(pc) = &mut self.pc {
            pc.inst += 1;
        }
        self.wait = None;
    }
}

struct Frame {
    join: usize,
    members: Vec<usize>,
}

struct Arrivals {
    count: usize,
    lanes: Vec<usize>,
}

struct Cta<'a> {
    resources: Option<&'a [std::ops::Range<usize>]>,
    audit: Option<&'a mut (dyn MemoryAudit + 'static)>,
    registers: &'a mut Registers,
    cta_waiting: usize,
    warp_waiting: usize,
    threads: Vec<Thread>,
    launch: Launch,
    float_mode: FloatMode,
    group: [u32; 3],
    shared: Vec<u8>,
    global: &'a mut [u8],
    constant: &'a [u8],
    params: &'a [u8],
    frames: BTreeMap<usize, Frame>,
    next_frame: usize,
    clock: u64,
    arrivals: BTreeMap<u64, Arrivals>,
    kernel: &'a Kernel,
    joins: &'a [Option<usize>],
    types: &'a HashMap<ValueId, Type>,
}

impl Cta<'_> {
    // Keep an invalid descriptor from consuming padding or the next buffer.
    fn resource(&self, base: u64) -> Option<&[u8]> {
        let start = usize::try_from(base).ok()?;
        let end = match self.resources {
            Some(ranges) => ranges.iter().find(|r| r.contains(&start))?.end,
            None => self.global.len(),
        };
        self.global.get(start..end)
    }

    fn enter(&mut self, lane: usize, edge: &Edge) {
        let args = &self.kernel.blocks[edge.target.0].args;
        // A loop backedge can swap block arguments. Read all inputs before
        // writing any destination, even when both refer to the same block.
        if !args.is_empty() {
            let values: Vec<_> = edge
                .args
                .iter()
                .map(|&id| self.registers.get(lane, id).clone())
                .collect();
            for (def, value) in args.iter().zip(values) {
                self.registers.set(lane, def.id, value);
            }
        }
        self.threads[lane].pc = Some(Pc {
            block: edge.target.0,
            inst: 0,
        });
    }

    fn complete(&mut self, lane: usize, defs: &[Def], values: impl IntoIterator<Item = Value>) {
        for (def, value) in defs.iter().zip(values) {
            self.registers.set(lane, def.id, value);
        }
        self.threads[lane].advance();
    }

    fn execute(&mut self, remaining: &mut u64, lane_ids: &[usize]) -> Result<(), Error> {
        // Until a warp diverges or waits, all its lanes issue together.
        // Keep rotating the cursor so fallback preserves scheduling order.
        let mut next = vec![(0, true); self.threads.len().div_ceil(WARP)];
        let mut group = Vec::with_capacity(WARP);
        let mut operands = Vec::with_capacity(4);
        while self.threads.iter().any(|thread| thread.pc.is_some()) {
            self.release_joins();
            let mut progress = false;
            for (warp, (cursor, lockstep)) in next.iter_mut().enumerate() {
                let start = warp * WARP;
                let width = (self.threads.len() - start).min(WARP);
                let lanes = start..start + width;
                let first = if *lockstep {
                    self.threads[start].pc.map(|_| start + *cursor)
                } else {
                    (0..width)
                        .map(|i| start + (*cursor + i) % width)
                        .find(|&lane| self.ready(lane))
                };
                if let Some(first) = first {
                    *cursor = (first - start + 1) % width;
                    let thread = &self.threads[first];
                    let pc = thread.pc.ok_or_else(|| error("missing program counter"))?;
                    let issued = if *lockstep {
                        &lane_ids[lanes.clone()]
                    } else {
                        group.clear();
                        group.extend(lanes.clone().filter(|&lane| {
                            self.ready(lane)
                                && self.threads[lane].pc == Some(pc)
                                && self.threads[lane].frames == thread.frames
                        }));
                        &group[..]
                    };
                    *remaining = remaining
                        .checked_sub(1)
                        .ok_or_else(|| error("execution step budget exhausted"))?;
                    self.clock = self.launch.step_limit - *remaining;
                    self.issue(pc, issued, &mut operands).map_err(|e| {
                        error(format!(
                            "{} CTA {:?} warp {warp} ^{}:{}: {e}",
                            self.kernel.name, self.group, pc.block, pc.inst
                        ))
                    })?;
                    if *lockstep
                        && (self.threads[start].wait.is_some()
                            || pc.inst == self.kernel.blocks[pc.block].insts.len())
                    {
                        *lockstep = false;
                    }
                    progress = true;
                }
                // Only scan for rendezvous while there are participants.
                // Exiting lanes can unblock an existing wait, so the check
                // must also run on iterations that issue no barrier.
                if self.warp_waiting != 0 {
                    progress |= self.release_warp(lanes)?;
                }
                if self.cta_waiting != 0 || !self.arrivals.is_empty() {
                    progress |= self.release_cta()?;
                }
            }
            if !progress {
                // A postdominator preference cannot prevent independent lane progress.
                let holding = self.frames.iter().find_map(|(&id, frame)| {
                    frame
                        .members
                        .iter()
                        .any(|&lane| self.at_join(lane, id, frame.join))
                        .then_some(id)
                });
                if let Some(id) = holding {
                    self.pop_frame(id);
                } else {
                    return Err(error(format!(
                        "synchronization deadlock in CTA {:?}",
                        self.group
                    )));
                }
            }
        }
        Ok(())
    }

    fn at_join(&self, lane: usize, id: usize, join: usize) -> bool {
        let thread = &self.threads[lane];
        thread.frames.last() == Some(&id)
            && thread.pc
                == Some(Pc {
                    block: join,
                    inst: 0,
                })
    }

    fn ready(&self, lane: usize) -> bool {
        let thread = &self.threads[lane];
        thread.pc.is_some()
            && thread.wait.is_none()
            && thread
                .frames
                .last()
                .is_none_or(|id| !self.at_join(lane, *id, self.frames[id].join))
    }

    fn pop_frame(&mut self, id: usize) {
        if let Some(frame) = self.frames.remove(&id) {
            for lane in frame.members {
                self.threads[lane].frames.retain(|&member| member != id);
            }
        }
    }

    fn release_joins(&mut self) {
        loop {
            let frame = self.frames.iter().find_map(|(&id, frame)| {
                frame
                    .members
                    .iter()
                    .all(|&lane| {
                        self.threads[lane].pc.is_none() || self.at_join(lane, id, frame.join)
                    })
                    .then_some(id)
            });
            if let Some(id) = frame {
                self.pop_frame(id);
            } else {
                break;
            }
        }
    }

    fn issue(&mut self, pc: Pc, lanes: &[usize], operands: &mut Vec<Value>) -> Result<(), Error> {
        let block = &self.kernel.blocks[pc.block];
        let Some(inst) = block.insts.get(pc.inst) else {
            return self.terminate(pc, lanes);
        };
        // Source types are invariant across an issue. Only the first two
        // operands carry types needed by the scalar evaluator.
        let mut types = [Type::I32; 2];
        for (ty, id) in types.iter_mut().zip(&inst.args) {
            *ty = self.types[id];
        }
        let active = if inst.op == Op::ActiveMask {
            lanes.iter().fold(0u32, |bits, lane| bits | lane_bit(*lane))
        } else {
            0
        };
        for &lane in lanes {
            match &inst.op {
                Op::Barrier {
                    kind,
                    counted,
                    aligned,
                } => {
                    if let Some(audit) = &mut self.audit {
                        audit.barrier(lane, &inst.op)?;
                    }
                    let args = &inst.args;
                    let count = if *counted {
                        let count = self.registers.get(lane, args[1]).bits()? as usize;
                        if count == 0 || !count.is_multiple_of(WARP) || count > self.threads.len() {
                            return Err(error(format!("invalid CTA barrier count {count}")));
                        }
                        Some(count)
                    } else {
                        None
                    };
                    let id = self.registers.get(lane, args[0]).bits()?;
                    if id > 15 {
                        return Err(error(format!("invalid CTA barrier ID {id}")));
                    }
                    if *kind == Barrier::Arrive {
                        let count = count.ok_or_else(|| error("arrive requires a count"))?;
                        let arrivals = self.arrivals.entry(id).or_insert_with(|| Arrivals {
                            count,
                            lanes: Vec::new(),
                        });
                        if arrivals.count != count || arrivals.lanes.contains(&lane) {
                            return Err(error("incompatible CTA barrier arrivals"));
                        }
                        arrivals.lanes.push(lane);
                        self.threads[lane].advance();
                    } else {
                        let pred = if *kind == Barrier::Sync {
                            false
                        } else {
                            self.registers
                                .get(lane, args[1 + usize::from(*counted)])
                                .bits()?
                                != 0
                        };
                        self.cta_waiting += 1;
                        self.threads[lane].wait = Some(Wait::Cta {
                            id,
                            count,
                            kind: *kind,
                            aligned: *aligned,
                            pred,
                        });
                    }
                }
                Op::Matrix(..)
                | Op::MovMatrix
                | Op::WarpBarrier
                | Op::Shuffle(_)
                | Op::Vote(_)
                | Op::Match { .. }
                | Op::Redux { .. } => {
                    let mask = if matches!(inst.op, Op::MovMatrix | Op::Matrix(..)) {
                        u32::MAX
                    } else {
                        self.registers
                            .get(lane, inst.args[inst.args.len() - 1])
                            .bits()? as u32
                    };
                    if mask & lane_bit(lane) == 0 {
                        return Err(error("warp collective caller is outside its member mask"));
                    }
                    self.warp_waiting += 1;
                    self.threads[lane].wait = Some(Wait::Warp {
                        mask,
                        site: (inst.op != Op::WarpBarrier).then_some(pc),
                    });
                }
                _ => {
                    operands.clear();
                    operands.extend(
                        inst.args
                            .iter()
                            .map(|&id| self.registers.get(lane, id).clone()),
                    );
                    let result = self.evaluate(lane, inst, active, operands, types)?;
                    if let Some(audit) = &mut self.audit {
                        audit.observe(pc, lane, &inst.op, types, operands, result.as_ref())?;
                    }
                    self.complete(lane, &inst.results, result);
                }
            }
        }
        Ok(())
    }

    fn terminate(&mut self, pc: Pc, lanes: &[usize]) -> Result<(), Error> {
        match &self.kernel.blocks[pc.block].term {
            Terminator::Return => {
                for &lane in lanes {
                    self.threads[lane].pc = None;
                }
            }
            Terminator::Unreachable => return Err(error("reached unreachable terminator")),
            Terminator::Branch(edge) => {
                for &lane in lanes {
                    self.enter(lane, edge);
                }
            }
            Terminator::Cond { pred, yes, no } => {
                let conditions: Vec<_> = lanes
                    .iter()
                    .map(|&lane| self.registers.get(lane, *pred).bits())
                    .collect::<Result<_, _>>()?;
                if yes.target != no.target
                    && conditions.iter().any(|&bit| bit != conditions[0])
                    && let Some(join) = self.joins[pc.block]
                {
                    let id = self.next_frame;
                    self.next_frame += 1;
                    self.frames.insert(
                        id,
                        Frame {
                            join,
                            members: lanes.to_vec(),
                        },
                    );
                    for &lane in lanes {
                        self.threads[lane].frames.push(id);
                    }
                }
                for (&lane, bit) in lanes.iter().zip(conditions) {
                    if let Some(audit) = &mut self.audit {
                        audit.branch(lane, pc.block, bit != 0)?;
                    }
                    let edge = if bit != 0 { yes } else { no };
                    self.enter(lane, edge);
                }
            }
        }
        Ok(())
    }

    fn release_cta(&mut self) -> Result<bool, Error> {
        let mut pending = BTreeMap::<u64, Vec<usize>>::new();
        let live = self
            .threads
            .iter()
            .filter(|thread| thread.pc.is_some())
            .count();
        for (lane, thread) in self.threads.iter().enumerate() {
            if let Some(Wait::Cta { id, .. }) = thread.wait {
                pending.entry(id).or_default().push(lane);
            }
        }
        let mut changed = false;
        for &id in self.arrivals.keys() {
            pending.entry(id).or_default();
        }
        for (id, lanes) in pending {
            let arrivals = self.arrivals.get(&id);
            if lanes.is_empty() {
                if let Some(arrivals) = arrivals {
                    if arrivals.lanes.len() > arrivals.count {
                        return Err(error("CTA barrier received too many arrivals"));
                    }
                    if arrivals.lanes.len() == arrivals.count {
                        self.arrivals.remove(&id);
                        changed = true;
                    }
                }
                continue;
            }
            let first = &self.threads[lanes[0]];
            let Some(Wait::Cta {
                count,
                kind,
                aligned,
                ..
            }) = first.wait
            else {
                return Err(error("missing CTA arrival"));
            };
            let mut votes = 0;
            for &lane in &lanes {
                let thread = &self.threads[lane];
                if let Some(Wait::Cta {
                    count: c,
                    kind: k,
                    aligned: a,
                    pred,
                    ..
                }) = thread.wait
                {
                    if c != count || k != kind || a != aligned || aligned && thread.pc != first.pc {
                        return Err(error("incompatible CTA barrier arrivals"));
                    }
                    votes += u64::from(pred);
                }
            }
            let arrived = if let Some(arrivals) = arrivals {
                if kind != Barrier::Sync
                    || count != Some(arrivals.count)
                    || lanes.iter().any(|lane| arrivals.lanes.contains(lane))
                {
                    return Err(error("incompatible CTA barrier arrivals"));
                }
                arrivals.lanes.len()
            } else {
                0
            };
            let count = count.unwrap_or(live);
            let participants = lanes.len() + arrived;
            if participants > count {
                return Err(error("CTA barrier received too many arrivals"));
            }
            if participants == count {
                for &lane in &lanes {
                    let pc = self.threads[lane]
                        .pc
                        .ok_or_else(|| error("missing CTA barrier PC"))?;
                    let defs = &self.kernel.blocks[pc.block].insts[pc.inst].results;
                    let out = match kind {
                        Barrier::Sync => Vec::new(),
                        Barrier::Arrive => return Err(error("barrier arrive cannot wait")),
                        Barrier::Popc => vec![Value::Bits(votes)],
                        Barrier::And => vec![Value::Bits(u64::from(votes == count as u64))],
                        Barrier::Or => vec![Value::Bits(u64::from(votes != 0))],
                    };
                    self.cta_waiting -= 1;
                    self.complete(lane, defs, out);
                }
                self.arrivals.remove(&id);
                changed = true;
            }
        }
        Ok(changed)
    }

    fn release_warp(&mut self, warp: std::ops::Range<usize>) -> Result<bool, Error> {
        let mut progress = false;
        for caller in warp.clone() {
            let Some(wait @ Wait::Warp { mask, .. }) = self.threads[caller].wait else {
                continue;
            };
            let lanes: Vec<_> = warp
                .clone()
                .filter(|&lane| mask & lane_bit(lane) != 0 && self.threads[lane].pc.is_some())
                .collect();
            if !lanes
                .iter()
                .all(|&lane| self.threads[lane].wait == Some(wait))
            {
                continue;
            }
            let pc = self.threads[caller]
                .pc
                .ok_or_else(|| error("missing warp collective PC"))?;
            // Cross-site arrivals are barriers and have no result definitions to share.
            let inst = &self.kernel.blocks[pc.block].insts[pc.inst];
            let results = if let Op::Matrix(op, m) = inst.op {
                self.matrix(inst, &lanes, op, m)?
            } else {
                warp_results(inst, self.registers, &lanes)?
            };
            for (&lane, values) in lanes.iter().zip(results) {
                self.warp_waiting -= 1;
                self.complete(lane, &inst.results, values);
            }
            progress = true;
        }
        Ok(progress)
    }
}

fn lane_bit(tid: usize) -> u32 {
    1 << (tid % WARP)
}

fn warp_results(
    inst: &Inst,
    registers: &Registers,
    lanes: &[usize],
) -> Result<Vec<Vec<Value>>, Error> {
    if inst.op == Op::WarpBarrier {
        return Ok(vec![Vec::new(); lanes.len()]);
    }
    let member_bits = lanes.iter().fold(0, |mask, &i| mask | lane_bit(i));
    let input = |lane: usize, arg: usize| registers.get(lane, inst.args[arg]).bits();
    if let Op::Vote(kind) = inst.op {
        let mut ballot = 0;
        for &lane in lanes {
            if input(lane, 0)? != 0 {
                ballot |= lane_bit(lane);
            }
        }
        let result = match kind {
            Vote::All => u32::from(ballot == member_bits),
            Vote::Any => u32::from(ballot != 0),
            Vote::Uni => u32::from(ballot == member_bits || ballot == 0),
            Vote::Ballot => ballot,
        };
        return Ok(vec![vec![Value::Bits(u64::from(result))]; lanes.len()]);
    }
    if let Op::Redux { kind, signed } = inst.op {
        let mut inputs = lanes.iter().map(|&lane| input(lane, 0));
        let first = inputs
            .next()
            .ok_or_else(|| error("empty warp reduction"))??;
        let floating = inst.results[0].ty == Type::Scalar(Scalar::F32);
        let result = inputs.try_fold(first, |a, b| {
            let values = [a, b?];
            Ok(if floating {
                softfloat::arithmetic(Scalar::F32, kind, &values, Float::default())
            } else {
                integer_alu(kind, &values, 32, signed, false)
            })
        })?;
        return Ok(vec![vec![Value::Bits(result)]; lanes.len()]);
    }
    if inst.op == Op::MovMatrix {
        if lanes.len() != WARP {
            return Err(error("movmatrix requires a complete warp"));
        }
        // Each source lane holds two adjacent columns of one row. The destination
        // lane holds the same pair of rows from one source column.
        return (0..WARP)
            .map(|lane| {
                let col = lane / 4;
                let row = 2 * (lane % 4);
                let lo = input(lanes[4 * row + col / 2], 0)?;
                let hi = input(lanes[4 * (row + 1) + col / 2], 0)?;
                let shift = 16 * (col % 2);
                Ok(vec![Value::Bits(
                    ((lo >> shift) & 0xffff) | (((hi >> shift) & 0xffff) << 16),
                )])
            })
            .collect();
    }
    lanes
        .iter()
        .map(|&lane| {
            match inst.op {
                Op::Shuffle(mode) => {
                    let (source, valid) = shuffle_source(
                        mode,
                        (lane % WARP) as i32,
                        input(lane, 1)? as i32,
                        input(lane, 2)? as i32,
                    );
                    let source = lane / WARP * WARP + source;
                    // A shuffle transports the selected value, including undefined
                    // tuple padding. Its bounds predicate depends only on control.
                    let value = if lanes.contains(&source) {
                        registers.get(source, inst.args[0]).clone()
                    } else if valid && mode == Shuffle::DownZero {
                        Value::Bits(0)
                    } else {
                        registers.get(lane, inst.args[0]).clone()
                    };
                    Ok(vec![value, Value::Bits(u64::from(valid))])
                }
                Op::Match { all } => {
                    let key = input(lane, 0)?;
                    let mut matches = 0;
                    for &peer in lanes {
                        if key == input(peer, 0)? {
                            matches |= lane_bit(peer);
                        }
                    }
                    if all {
                        let uniform = matches == member_bits;
                        Ok(vec![
                            Value::Bits(if uniform { u64::from(matches) } else { 0 }),
                            Value::Bits(u64::from(uniform)),
                        ])
                    } else {
                        Ok(vec![Value::Bits(u64::from(matches))])
                    }
                }
                _ => Err(error("invalid warp operation")),
            }
        })
        .collect()
}

fn shuffle_source(mode: Shuffle, lane: i32, offset: i32, control: i32) -> (usize, bool) {
    let segment = (control >> 8) & 31;
    let base = lane & segment;
    let limit = base | (control & 31 & !segment);
    let offset = offset & 31;
    let candidate = match mode {
        Shuffle::Idx => base | (offset & !segment),
        Shuffle::Up => lane - offset,
        Shuffle::Down | Shuffle::DownZero => lane + offset,
        Shuffle::Bfly => lane ^ offset,
    };
    let valid = if mode == Shuffle::Up {
        candidate >= limit
    } else {
        candidate <= limit
    };
    (
        if valid {
            candidate as usize
        } else {
            lane as usize
        },
        valid,
    )
}

// Find the immediate postdominator of each block in the graph with a virtual exit.
fn postdominators(kernel: &Kernel) -> Vec<Option<usize>> {
    let exit = kernel.blocks.len();
    let edges: Vec<Vec<usize>> = kernel
        .blocks
        .iter()
        .map(|block| {
            let mut targets: Vec<_> = block.term.edges().map(|edge| edge.target.0).collect();
            if targets.is_empty() {
                targets.push(exit);
            }
            targets
        })
        .collect();
    let mut reaches_exit = vec![false; exit + 1];
    reaches_exit[exit] = true;
    loop {
        let mut changed = false;
        for (block, targets) in edges.iter().enumerate().rev() {
            if !reaches_exit[block] && targets.iter().any(|&target| reaches_exit[target]) {
                reaches_exit[block] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    let mut sets = vec![reaches_exit.clone(); exit + 1];
    sets[exit].fill(false);
    sets[exit][exit] = true;
    loop {
        let mut changed = false;
        for (block, targets) in edges.iter().enumerate().rev() {
            let mut new: Vec<_> = (0..=exit)
                .map(|node| {
                    node == block
                        || targets
                            .iter()
                            .all(|&target| reaches_exit[target] && sets[target][node])
                })
                .collect();
            new[block] = true;
            changed |= new != sets[block];
            sets[block] = new;
        }
        if !changed {
            break;
        }
    }
    (0..exit)
        .map(|block| {
            (0..exit).find(|&target| {
                target != block
                    && sets[block][target]
                    && (0..=exit)
                        .all(|other| other == block || !sets[block][other] || sets[target][other])
            })
        })
        .collect()
}

impl Cta<'_> {
    fn evaluate(
        &mut self,
        lane: usize,
        inst: &Inst,
        active: u32,
        args: &[Value],
        types: [Type; 2],
    ) -> Result<Option<Value>, Error> {
        let out = inst.results.first().map_or(Type::I32, |def| def.ty);
        let bits = |index: usize| args[index].bits();
        if let Op::Select = inst.op {
            let selected = match &args[0] {
                Value::Undef => Value::Undef,
                Value::Bits(0) => args[2].clone(),
                _ => args[1].clone(),
            };
            return Ok(Some(selected));
        }
        if let Op::OpaqueTexture(opcode) = &inst.op {
            return Err(error(format!(
                "texture lookup requires bound texture and sampler resources: {opcode}"
            )));
        }
        if let Op::Opaque { opcode, .. } = &inst.op {
            let warp_start = lane / WARP * WARP;
            if opcode.starts_with("mma.sync.aligned.")
                && self.threads[warp_start..]
                    .iter()
                    .take(WARP)
                    .filter(|thread| thread.pc.is_some())
                    .count()
                    != WARP
            {
                return Err(error(format!("MMA requires a complete warp: {opcode}")));
            }
            return Err(error(format!(
                "opaque PTX operation has no CPU semantics: {opcode}"
            )));
        }
        let has_undef = args.iter().any(|arg| matches!(arg, Value::Undef));
        if has_undef {
            // A short CUB tile can skip a flag load, then OR the flag
            // predicate with the out-of-range predicate. A known absorbing
            // operand determines the result for either value of the other bit.
            if out == Type::PRED
                && let Op::Alu { kind, .. } = inst.op
            {
                let known = match kind {
                    Alu::Or => Some(1),
                    Alu::And => Some(0),
                    _ => None,
                };
                if let Some(bit) = known
                    && args
                        .iter()
                        .any(|arg| matches!(arg, Value::Bits(v) if *v == bit))
                {
                    return Ok(Some(Value::Bits(bit)));
                }
            }
            if matches!(
                inst.op,
                Op::Load(_) | Op::Store(_) | Op::Atomic { .. } | Op::AsyncCopy { .. }
            ) {
                return Err(error("undefined memory operand"));
            }
            return Ok(inst.results.first().map(|_| Value::Undef));
        }
        let result = match inst.op {
            Op::Const(value) => Value::Bits(value),
            Op::Undef => Value::Undef,
            Op::Special(reg) => Value::Bits(self.special(lane, reg)?),
            Op::ActiveMask => Value::Bits(u64::from(active)),
            Op::EnvReg(_) => Value::Bits(0),
            Op::Trap => return Err(error("PTX trap")),
            Op::NanoSleep => return Ok(None),
            Op::Alu {
                kind,
                signed,
                signed_rhs,
                float,
            } => evaluate_alu(
                kind,
                out,
                types[0],
                signed,
                signed_rhs,
                args,
                |element, inputs| match self.float_mode {
                    FloatMode::Ptx => softfloat::arithmetic(element, kind, inputs, float),
                    FloatMode::G13 => softfloat::g13_arithmetic(element, kind, inputs, float),
                },
            )?,
            Op::Cmp {
                kind,
                signed: is_signed,
                ftz,
            } => {
                let scalar = types[0]
                    .scalar()
                    .ok_or_else(|| error("expected scalar comparison"))?;
                let a = bits(0)?;
                let b = bits(1)?;
                let cmp = if scalar.is_float() {
                    softfloat::compare(scalar, a, b, ftz)
                } else if is_signed {
                    Some(signed(a, scalar.bits()).cmp(&signed(b, scalar.bits())))
                } else {
                    Some(a.cmp(&b))
                };
                Value::Bits(u64::from(compare(kind, cmp)))
            }
            Op::Convert {
                from_signed,
                to_signed,
                integral,
                float,
            } => {
                let src = types[0]
                    .scalar()
                    .ok_or_else(|| error("expected scalar source"))?;
                let dst = out
                    .scalar()
                    .ok_or_else(|| error("expected scalar destination"))?;
                Value::Bits(softfloat::convert(
                    bits(0)?,
                    src,
                    dst,
                    from_signed,
                    to_signed,
                    integral,
                    float,
                ))
            }
            Op::Tf32(round) => Value::Bits(softfloat::tf32(bits(0)?, round)),
            Op::UnpackE4m3 | Op::UnpackE5m2 => {
                let b = bits(0)?;
                let widen = if inst.op == Op::UnpackE4m3 {
                    softfloat::widen_e4m3
                } else {
                    softfloat::widen_e5m2
                };
                Value::Aggregate(vec![widen(b as u8), widen((b >> 8) as u8)])
            }
            Op::PackE4m3 | Op::PackE5m2 => {
                let narrow = if inst.op == Op::PackE4m3 {
                    softfloat::narrow_e4m3
                } else {
                    softfloat::narrow_e5m2
                };
                let low = narrow(bits(0)?);
                let high = narrow(bits(1)?);
                Value::Bits(u64::from(low) | (u64::from(high) << 8))
            }
            Op::Bitcast => {
                if out.scalar().is_some() && types[0].scalar().is_some() {
                    args[0].clone()
                } else {
                    decode(out, &encode(types[0], &args[0])?)
                }
            }
            Op::SurfaceAddress(n) => {
                let base = bits(0)?;
                let data = self
                    .resource(base)
                    .ok_or_else(|| error("invalid surface binding"))?;
                let offset = crate::texture::surface_offset(
                    data,
                    bits(1)? as u32,
                    bits(2)? as u32,
                    bits(3)? as u32,
                    n,
                )?;
                Value::Bits(base + u64::from(offset))
            }
            Op::Sample(kind) => {
                let data = self
                    .resource(bits(0)?)
                    .ok_or_else(|| error("unbound texture"))?;
                let mut coords = [0; 3];
                for (i, c) in coords
                    .iter_mut()
                    .take(kind.dimensions() + usize::from(kind == crate::ir::Sample::Level2))
                    .enumerate()
                {
                    *c = bits(i + 1)? as u32;
                }
                let pixel = crate::texture::sample(kind, data, coords, self.float_mode)?;
                Value::Aggregate(pixel.map(u64::from).to_vec())
            }
            Op::Pack => Value::Aggregate(args.iter().map(Value::bits).collect::<Result<_, _>>()?),
            Op::Extract(index) => Value::Bits(args[0].elements()?[usize::from(index)]),
            Op::Address => Value::Bits(bits(0)?),
            Op::AddrBits => {
                let bits = bits(0)?;
                if bits & !mask(out.bits()) != 0 && types[0] == Type::Ptr(Space::Generic) {
                    return Err(error("generic address does not fit destination width"));
                }
                Value::Bits(bits & mask(out.bits()))
            }
            Op::SpaceCast => Value::Bits(cast_address(types[0], out, bits(0)?)?),
            Op::IsSpace(space) => {
                Value::Bits(u64::from(resolve_address(types[0], bits(0)?)?.0 == space))
            }
            Op::Load(_) => self.load(lane, types[0], bits(0)?, out)?,
            Op::Store(_) => {
                self.store(lane, types[0], bits(0)?, types[1], &args[1])?;
                return Ok(None);
            }
            Op::AsyncCopy { bytes, source } => {
                let bytes = usize::from(bytes);
                let read = match source {
                    CopySource::Full => bytes,
                    CopySource::Size => usize::try_from(bits(2)?)
                        .map_err(|_| error("async copy source size overflow"))?,
                    CopySource::Ignore if bits(2)? != 0 => 0,
                    CopySource::Ignore => bytes,
                };
                self.async_copy(lane, bits(0)?, bits(1)?, bytes, read)?;
                return Ok(None);
            }
            Op::AsyncCommit => {
                self.threads[lane].copies.commit();
                return Ok(None);
            }
            Op::AsyncWait(keep) => {
                self.threads[lane].copies.wait(&mut self.shared, keep);
                return Ok(None);
            }
            Op::Fence(_) => return Ok(None),
            Op::Atomic { kind, signed, .. } => {
                let addr = bits(0)?;
                let data_type = types[1];
                let (space, _) = resolve_address(types[0], addr)?;
                if !matches!(space, Space::Global | Space::Shared) {
                    return Err(error("atomics require global or shared memory"));
                }
                let old = self.load(lane, types[0], addr, data_type)?;
                let operand = &args[1];
                let swap = args.get(2).map(Value::bits).transpose()?.unwrap_or(0);
                let next = atomic_result(kind, signed, space, data_type, &old, operand, swap)?;
                self.store(lane, types[0], addr, data_type, &next)?;
                if inst.results.is_empty() {
                    return Ok(None);
                }
                old
            }
            _ => return Err(error("operation must execute in the scheduler")),
        };
        Ok(Some(result))
    }

    fn async_copy(
        &mut self,
        lane: usize,
        dest: u64,
        src: u64,
        bytes: usize,
        read: usize,
    ) -> Result<(), Error> {
        if read > bytes {
            return Err(error("async copy source size exceeds copy size"));
        }
        let dest = checked_range(dest, bytes, bytes)?;
        if dest.end > self.shared.len() {
            return Err(error("async copy destination is outside shared memory"));
        }
        let mut data = [0; 16];
        if read != 0 {
            let src = checked_range(src, read, bytes)?;
            let source = self
                .global
                .get(src)
                .ok_or_else(|| error("async copy source is outside global memory"))?;
            data[..read].copy_from_slice(source);
        }
        self.threads[lane].copies.open.push(Copy { dest, data });
        Ok(())
    }

    fn special(&self, tid: usize, reg: Special) -> Result<u64, Error> {
        let [nx, ny, _] = self.launch.block;
        let lane = (tid % WARP) as u32;
        let bit = 1u32 << lane;
        let low = match reg {
            Special::TidX => tid as u32 % nx,
            Special::TidY => tid as u32 / nx % ny,
            Special::TidZ => tid as u32 / nx / ny,
            Special::NtidX => nx,
            Special::NtidY => ny,
            Special::NtidZ => self.launch.block[2],
            Special::CtaidX => self.group[0],
            Special::CtaidY => self.group[1],
            Special::CtaidZ => self.group[2],
            Special::NctaidX => self.launch.grid[0],
            Special::NctaidY => self.launch.grid[1],
            Special::NctaidZ => self.launch.grid[2],
            Special::LaneId => lane,
            Special::WarpId => (tid / WARP) as u32,
            Special::NWarpId => self.threads.len().div_ceil(WARP) as u32,
            Special::WarpSize => WARP as u32,
            Special::LaneMaskEq => bit,
            Special::LaneMaskLe => bit | (bit - 1),
            Special::LaneMaskLt => bit - 1,
            Special::LaneMaskGe => !(bit - 1),
            Special::LaneMaskGt => !(bit | (bit - 1)),
            Special::Clock | Special::GlobalTimerLo => self.clock as u32,
            Special::ClockHi | Special::GlobalTimerHi => (self.clock >> 32) as u32,
            Special::Clock64 | Special::GlobalTimer => return Ok(self.clock),
            Special::GridId | Special::SmId => 0,
            Special::NSmId => 1,
            Special::ReservedShared1 => crate::ir::RESERVED_SHARED_1 as u32,
            Special::ReservedSharedBegin
            | Special::ReservedSharedEnd
            | Special::ReservedSharedCap
            | Special::ReservedShared0 => {
                return Err(error(format!("no CPU value for reserved register %{reg}")));
            }
        };
        Ok(u64::from(low))
    }

    fn load(&self, lane: usize, ptr: Type, address: u64, ty: Type) -> Result<Value, Error> {
        let (space, offset) = resolve_address(ptr, address)?;
        let bytes = match space {
            Space::Global => &*self.global,
            Space::Shared => &self.shared,
            Space::Local => &self.threads[lane].local,
            Space::Const => self.constant,
            Space::Param => self.params,
            Space::Generic => return Err(error("unresolved generic address")),
        };
        let range = access_range(offset, ty)?;
        let data = bytes
            .get(range)
            .ok_or_else(|| error(format!("out-of-bounds {space} load at {offset}")))?;
        Ok(decode(ty, data))
    }

    fn store(
        &mut self,
        lane: usize,
        ptr: Type,
        address: u64,
        ty: Type,
        value: &Value,
    ) -> Result<(), Error> {
        let (space, offset) = resolve_address(ptr, address)?;
        let bytes = match space {
            Space::Global => &mut *self.global,
            Space::Shared => &mut self.shared,
            Space::Local => &mut self.threads[lane].local,
            _ => return Err(error(format!("store to {space} memory"))),
        };
        let range = access_range(offset, ty)?;
        let target = bytes
            .get_mut(range)
            .ok_or_else(|| error(format!("out-of-bounds {space} store at {offset}")))?;
        if let Value::Bits(bits) = value {
            target.copy_from_slice(&bits.to_le_bytes()[..target.len()]);
        } else {
            target.copy_from_slice(&encode(ty, value)?);
        }
        Ok(())
    }
}

fn access_range(offset: u64, ty: Type) -> Result<std::ops::Range<usize>, Error> {
    let count = ty.bits().div_ceil(8) as usize;
    checked_range(offset, count, count)
}

fn checked_range(offset: u64, count: usize, align: usize) -> Result<std::ops::Range<usize>, Error> {
    let offset = usize::try_from(offset).map_err(|_| error("address does not fit host index"))?;
    if !offset.is_multiple_of(align) {
        return Err(error(format!(
            "misaligned access at {offset}, requires {align}-byte alignment"
        )));
    }
    let end = offset
        .checked_add(count)
        .ok_or_else(|| error("address overflow"))?;
    Ok(offset..end)
}

// Generic addresses use interpreter-local tags. Global pointers retain their raw byte offsets.
const TAG_SHIFT: u32 = 61;
const OFFSET_BITS: u64 = (1 << TAG_SHIFT) - 1;

/// Check a KIR address-space cast on an explicit integer address.
pub fn cast_address(from: Type, to: Type, raw: u64) -> Result<u64, Error> {
    let (space, offset) = resolve_address(from, raw)?;
    if to == Type::Ptr(Space::Generic) {
        let tag = match space {
            Space::Global => 0,
            Space::Shared => 1,
            Space::Local => 2,
            Space::Const => 3,
            _ => return Err(error(format!("cannot make a generic {space} pointer"))),
        };
        if offset > OFFSET_BITS {
            return Err(error("generic pointer offset overflow"));
        }
        Ok(offset | (tag << TAG_SHIFT))
    } else if to == Type::Ptr(space) {
        Ok(offset)
    } else {
        Err(error(format!(
            "generic address resolves to {space}, cannot cast to {to}"
        )))
    }
}

fn resolve_address(ptr: Type, raw: u64) -> Result<(Space, u64), Error> {
    match ptr {
        Type::Ptr(Space::Generic) => {
            let space = match raw >> TAG_SHIFT {
                0 => Space::Global,
                1 => Space::Shared,
                2 => Space::Local,
                3 => Space::Const,
                _ => return Err(error("invalid generic pointer tag")),
            };
            Ok((space, raw & OFFSET_BITS))
        }
        Type::Ptr(space) => Ok((space, raw)),
        _ => Err(error("expected a pointer")),
    }
}

fn encode(ty: Type, value: &Value) -> Result<Vec<u8>, Error> {
    let element_size = match ty {
        Type::Vector(_, element) | Type::Fragment(_, element) => element.bits().div_ceil(8),
        _ => ty.bits().div_ceil(8),
    } as usize;
    Ok(value
        .elements()?
        .iter()
        .flat_map(|bits| bits.to_le_bytes().into_iter().take(element_size))
        .collect())
}

fn decode(ty: Type, bytes: &[u8]) -> Value {
    let word = |bytes: &[u8]| {
        let mut bits = [0; 8];
        bits[..bytes.len()].copy_from_slice(bytes);
        u64::from_le_bytes(bits)
    };
    match ty {
        Type::Vector(_, element) | Type::Fragment(_, element) => Value::Aggregate(
            bytes
                .chunks_exact(element.bits().div_ceil(8) as usize)
                .map(word)
                .collect(),
        ),
        _ => Value::Bits(word(bytes)),
    }
}

fn compare(kind: Cmp, ordering: Option<Compare>) -> bool {
    use Compare::{Equal, Greater, Less};
    match kind {
        Cmp::Eq => ordering == Some(Equal),
        Cmp::Ne => matches!(ordering, Some(Less | Greater)),
        Cmp::Lt => ordering == Some(Less),
        Cmp::Le => matches!(ordering, Some(Less | Equal)),
        Cmp::Gt => ordering == Some(Greater),
        Cmp::Ge => matches!(ordering, Some(Greater | Equal)),
        Cmp::Equ => matches!(ordering, None | Some(Equal)),
        Cmp::Neu => ordering != Some(Equal),
        Cmp::Ltu => matches!(ordering, None | Some(Less)),
        Cmp::Leu => ordering != Some(Greater),
        Cmp::Gtu => matches!(ordering, None | Some(Greater)),
        Cmp::Geu => ordering != Some(Less),
        Cmp::Num => ordering.is_some(),
        Cmp::Nan => ordering.is_none(),
    }
}

/// Fold one pure, scalar instruction over known bits. The compiler supplies
/// the operand types from SSA. Memory, control flow and special registers
/// are deliberately outside this operation.
pub fn fold_scalar(inst: &Inst, types: &[Type], raw: &[u64]) -> Option<u64> {
    let [result] = inst.results.as_slice() else {
        return None;
    };
    let dst = result.ty.scalar()?;
    let src = types.first()?.scalar()?;
    if raw.len() != types.len()
        || raw.len() > 4
        || !matches!(
            inst.op,
            Op::Alu { .. } | Op::Cmp { .. } | Op::Convert { .. }
        )
        || !crate::verify::signature(inst, types)
    {
        return None;
    }
    let mut args = [0u64; 4];
    for ((slot, &value), ty) in args.iter_mut().zip(raw).zip(types) {
        *slot = value & mask(ty.scalar()?.bits());
    }
    let [a, b, ..] = args;
    let inputs = &args[..raw.len()];
    let value = match inst.op {
        Op::Alu {
            kind,
            signed,
            signed_rhs,
            float,
        } => {
            if dst.is_float() {
                softfloat::arithmetic(dst, kind, inputs, float)
            } else {
                integer_alu(kind, inputs, src.bits(), signed, signed_rhs)
            }
        }
        Op::Cmp {
            kind,
            signed: is_signed,
            ftz,
        } => {
            let ordering = if src.is_float() {
                softfloat::compare(src, a, b, ftz)
            } else if is_signed {
                Some(signed(a, src.bits()).cmp(&signed(b, src.bits())))
            } else {
                Some(a.cmp(&b))
            };
            u64::from(compare(kind, ordering))
        }
        Op::Convert {
            from_signed,
            to_signed,
            integral,
            float,
        } => softfloat::convert(a, src, dst, from_signed, to_signed, integral, float),
        _ => return None,
    };
    Some(value & mask(dst.bits()))
}

fn evaluate_alu(
    kind: Alu,
    dst: Type,
    src: Type,
    is_signed: bool,
    signed_rhs: bool,
    args: &[Value],
    float_alu: impl Fn(Scalar, &[u64]) -> u64,
) -> Result<Value, Error> {
    match dst {
        Type::Vector(width, element) => {
            let elements = args
                .iter()
                .map(Value::elements)
                .collect::<Result<Vec<_>, _>>()?;
            Ok(Value::Aggregate(
                (0..usize::from(width))
                    .map(|i| {
                        let inputs: Vec<_> = elements.iter().map(|operand| operand[i]).collect();
                        float_alu(element, &inputs)
                    })
                    .collect(),
            ))
        }
        Type::Scalar(element) => {
            // The widest scalar operation is the four-operand bit-field insert.
            let mut words = [0; 4];
            let inputs = &mut words[..args.len()];
            for (word, arg) in inputs.iter_mut().zip(args) {
                *word = arg.bits()?;
            }
            let result = if element.is_float() {
                float_alu(element, inputs)
            } else {
                integer_alu(kind, inputs, src.bits(), is_signed, signed_rhs)
            };
            Ok(Value::Bits(result & mask(dst.bits())))
        }
        _ => Err(error("invalid ALU result type")),
    }
}

fn integer_alu(kind: Alu, args: &[u64], width: u32, is_signed: bool, signed_rhs: bool) -> u64 {
    let a = args[0];
    let b = args.get(1).copied().unwrap_or(0);
    let s = |raw| signed(raw, width);
    let compare = || {
        if is_signed {
            s(a).cmp(&s(b))
        } else {
            a.cmp(&b)
        }
    };
    let value = match kind {
        Alu::Add => a.wrapping_add(b),
        Alu::Sub => a.wrapping_sub(b),
        Alu::Mul => a.wrapping_mul(b),
        Alu::Mad => a.wrapping_mul(b).wrapping_add(args[2]),
        Alu::MulHi => {
            if is_signed {
                ((i128::from(s(a)) * i128::from(s(b))) >> width) as u64
            } else {
                ((u128::from(a) * u128::from(b)) >> width) as u64
            }
        }
        Alu::Min => {
            if compare().is_gt() {
                b
            } else {
                a
            }
        }
        Alu::Max => {
            if compare().is_lt() {
                b
            } else {
                a
            }
        }
        Alu::Div if is_signed && b != 0 => s(a).wrapping_div(s(b)) as u64,
        Alu::Div => a.checked_div(b).unwrap_or(u64::MAX),
        Alu::Rem if is_signed && b != 0 => s(a).wrapping_rem(s(b)) as u64,
        Alu::Rem => a.checked_rem(b).unwrap_or(u64::MAX),
        Alu::Neg => a.wrapping_neg(),
        Alu::Abs => s(a).unsigned_abs(),
        Alu::And => a & b,
        Alu::Or => a | b,
        Alu::Xor => a ^ b,
        Alu::Not => !a,
        Alu::Shl => {
            if b >= u64::from(width) {
                0
            } else {
                a << b
            }
        }
        Alu::Shr if is_signed => (s(a) >> b.min(u64::from(width - 1))) as u64,
        Alu::Shr => {
            if b >= u64::from(width) {
                0
            } else {
                a >> b
            }
        }
        Alu::Popc => u64::from(a.count_ones()),
        Alu::Clz => u64::from(a.leading_zeros() - (64 - width)),
        Alu::Brev => a.reverse_bits() >> (64 - width),
        Alu::Bfi => {
            let start = (args[2] & 255) as u32;
            let len = (args[3] & 255) as u32;
            let field = shifted_mask(start, len, width);
            (b & !field) | (a.checked_shl(start).unwrap_or(0) & field)
        }
        Alu::Bfind | Alu::BfindShift => {
            let bits = if is_signed && s(a) < 0 {
                !a & mask(width)
            } else {
                a
            };
            if bits == 0 {
                u64::from(u32::MAX)
            } else if kind == Alu::BfindShift {
                u64::from(bits.leading_zeros() - (64 - width))
            } else {
                u64::from(bits.ilog2())
            }
        }
        Alu::BmskClamp => shifted_mask(a as u32, b as u32, width),
        Alu::BmskWrap => shifted_mask((a & 31) as u32, (b & 31) as u32, width),
        Alu::Prmt => {
            let data = a | (b << 32);
            (0..4)
                .map(|i| {
                    let select = (args[2] >> (i * 4)) & 15;
                    let byte = (data >> ((select & 7) * 8)) & 255;
                    let output = if select & 8 == 0 {
                        byte
                    } else {
                        (byte >> 7) * 255
                    };
                    output << (i * 8)
                })
                .fold(0, |acc, byte| acc | byte)
        }
        Alu::Dp4a => {
            let byte = |raw: u64, i, signed: bool| {
                let value = (raw >> (i * 8)) as u8;
                if signed {
                    i64::from(value as i8)
                } else {
                    i64::from(value)
                }
            };
            let sum: i64 = (0..4)
                .map(|i| byte(a, i, is_signed) * byte(b, i, signed_rhs))
                .sum();
            args[2].wrapping_add(sum as u64)
        }
        _ => unreachable!("verified integer operation"),
    };
    if matches!(kind, Alu::Clz | Alu::Popc | Alu::Bfind | Alu::BfindShift) {
        value
    } else {
        value & mask(width)
    }
}

fn shifted_mask(start: u32, len: u32, width: u32) -> u64 {
    let len = len.min(width.saturating_sub(start));
    if len == 0 { 0 } else { mask(len) << start }
}

fn atomic_result(
    kind: Atomic,
    is_signed: bool,
    space: Space,
    ty: Type,
    old: &Value,
    operand: &Value,
    swap: u64,
) -> Result<Value, Error> {
    let controls = Float {
        ftz: space == Space::Global && ty == Type::Scalar(Scalar::F32),
        ..Float::default()
    };
    if kind == Atomic::Add {
        return evaluate_alu(
            Alu::Add,
            ty,
            ty,
            is_signed,
            false,
            &[old.clone(), operand.clone()],
            |element, inputs| softfloat::arithmetic(element, Alu::Add, inputs, controls),
        );
    }
    let a = old.bits()?;
    let b = operand.bits()?;
    let value = match kind {
        Atomic::Add => unreachable!("handled above"),
        Atomic::Min => integer_alu(Alu::Min, &[a, b], ty.bits(), is_signed, false),
        Atomic::Max => integer_alu(Alu::Max, &[a, b], ty.bits(), is_signed, false),
        Atomic::Inc => {
            if a >= b {
                0
            } else {
                a + 1
            }
        }
        Atomic::Dec => {
            if a == 0 || a > b {
                b
            } else {
                a - 1
            }
        }
        Atomic::And => a & b,
        Atomic::Or => a | b,
        Atomic::Xor => a ^ b,
        Atomic::Exch => b,
        Atomic::Cas => {
            if a == b {
                swap
            } else {
                a
            }
        }
    };
    Ok(Value::Bits(value))
}

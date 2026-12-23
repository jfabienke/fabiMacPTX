// SPDX-License-Identifier: MIT OR Apache-2.0
//! Bounded launch specialization. Evaluate control and address expressions
//! over the logical launch. Buffer payloads always remain machine registers.
use super::{Builder, Kind, Program, Reg, Result, compile_impl, sg};
use amd_isa::AmdTarget;
use kir::interp::Launch;
use kir::ir::{
    Alu, Barrier, Cmp, Float, Inst, Kernel, Memory, Op, Scalar, Scope, Shuffle, Space, Special,
    Terminator, Type, ValueId, Vote,
};
use std::collections::{BTreeMap, HashMap};

mod atomic;
mod control;
mod double;
mod indirect;
mod integer;
pub(super) use indirect::Check;
mod numeric;
pub(super) mod runtime;
mod sample;
mod subgroups;
mod ticket;
mod tiles;
mod timer;

#[derive(Debug, Clone)]
pub(super) struct Binding {
    runtime: bool,
    multidimensional: bool,
    pub(super) tile_groups: Option<u32>,
    pub(super) paired: bool,
    pub(super) serial: bool,
    affine_grid: bool,
    pub(super) log: Option<usize>,
    profile: Option<Box<kir::interp::BranchProfile>>,
    step_limit: u64,
    pub(super) grid: [u32; 3],
    params: Vec<u8>,
    descriptors: BTreeMap<usize, [u32; 4]>,
    mip_tables: BTreeMap<usize, Vec<u32>>,
    // The device ABI contains one pointer per distinct allocation. Aliases
    // share both an SGPR pair and the cross-lane memory access checks.
    pub(super) regions: Vec<(usize, usize)>,
    pub(super) images: Vec<(Space, usize)>,
    pointers: BTreeMap<usize, Cell>,
    shared: usize,
}

fn volume(shape: [u32; 3]) -> Result<u32> {
    shape
        .into_iter()
        .try_fold(1u32, u32::checked_mul)
        .filter(|&v| v > 0)
        .ok_or("invalid launch volume".into())
}
impl Binding {
    fn image(&self, space: Space, offset: u64) -> Result<Cell> {
        let idx = self
            .images
            .iter()
            .position(|&(s, _)| s == space)
            .ok_or("unbound static image")?;
        Ok(Global(sg(((self.regions.len() + idx) * 8) as u64), offset))
    }
    // A scalar can hold an absolute KIR arena address. Resolve it only
    // when it is used as a global pointer. Never infer a new allocation
    // or a relocation from the scalar parameter's numeric value alone.
    fn global_address(&self, raw: u64) -> Result<Cell> {
        if self.images.iter().any(|pair| pair.0 == Space::Global) {
            return self.image(Space::Global, raw);
        }
        let addr = usize::try_from(raw).map_err(|_| "arena address overflow")?;
        let (slot, &(start, _)) = self
            .regions
            .iter()
            .enumerate()
            .find(|&(_, &(base, n))| addr >= base && addr - base < n)
            .ok_or("unbound global arena address")?;
        Ok(Global(sg(slot as u64 * 8), (addr - start) as u64))
    }
    fn environment_word(&self, ptr: Cell) -> Option<Cell> {
        let Num(raw) = ptr else { return None };
        if self.grid != [1; 3] {
            return None;
        }
        let base = self
            .images
            .iter()
            .find(|pair| pair.0 == Space::Global)
            .map_or(0, |p| p.1)
            .checked_next_multiple_of(256)?;
        let offset = usize::try_from(raw)
            .ok()?
            .checked_sub(base)?
            .checked_sub(4)?;
        let slot = self.regions.iter().position(|&r| r == (offset, 8))?;
        Some(Global(sg(slot as u64 * 8), 4))
    }
    pub(super) fn groups(&self) -> u32 {
        if let Some(n) = self.tile_groups {
            n
        } else if self.serial || self.paired {
            1
        } else {
            self.grid.iter().product()
        }
    }
    pub(super) fn validate(
        &self,
        grid: [u32; 3],
        params: &[u8],
        buffers: &[(usize, usize)],
        arena: &[u8],
    ) -> Result<()> {
        for (&base, levels) in &self.mip_tables {
            for (i, &offset) in levels.iter().enumerate() {
                let at = base + 16 + 4 * i;
                if arena.get(at..at + 4) != Some(offset.to_le_bytes().as_slice()) {
                    return Err("specialized mip table changed".into());
                }
            }
        }
        for (&base, h) in &self.descriptors {
            if arena.get(base..base + 16) != Some(h.map(u32::to_le_bytes).as_flattened()) {
                return Err("specialized image descriptor changed".into());
            }
        }
        if self.grid != grid || self.params != params {
            return Err("specialized grid or arguments changed".into());
        }
        for &(start, len) in &self.regions {
            if buffers.iter().find(|&&(base, _)| base == start) != Some(&(start, len)) {
                return Err("specialized array layout changed".into());
            }
        }
        Ok(())
    }
}

/// Compile a kernel for one exact launch and parameter layout. Only scalar
/// arguments and array extents are visible here. No array contents are needed.
pub fn compile_for_launch(
    k: &Kernel,
    target: AmdTarget,
    launch: Launch,
    params: &[u8],
    buffers: &[(usize, usize)],
) -> Result<Program> {
    let pointers = k
        .params
        .iter()
        .filter(|p| p.ty == Type::I64)
        .map(|p| p.offset as usize)
        .collect::<Vec<_>>();
    compile_with_relocations(k, target, launch, params, buffers, &pointers)
}

/// Use explicit pointer fields when parameters contain 64-bit integers,
/// aggregate arguments or multiple views into one allocation.
pub fn compile_with_relocations(
    k: &Kernel,
    target: AmdTarget,
    launch: Launch,
    params: &[u8],
    buffers: &[(usize, usize)],
    offsets: &[usize],
) -> Result<Program> {
    compile_with_descriptors(
        k,
        target,
        launch,
        params,
        buffers,
        offsets,
        &BTreeMap::new(),
    )
}

/// Specialize image geometry without accessing runtime pixels.
pub fn compile_with_descriptors(
    k: &Kernel,
    target: AmdTarget,
    launch: Launch,
    params: &[u8],
    buffers: &[(usize, usize)],
    offsets: &[usize],
    descriptors: &BTreeMap<usize, [u32; 4]>,
) -> Result<Program> {
    specialize_launch(
        k,
        target,
        launch,
        params,
        buffers,
        offsets,
        (descriptors, None),
    )
}

/// Compile one logical warp from branch directions only. Every dynamic
/// decision is recomputed on the device and disagreement faults the launch.
pub fn compile_profiled(
    k: &Kernel,
    target: AmdTarget,
    launch: Launch,
    params: &[u8],
    buffers: &[(usize, usize)],
    offsets: &[usize],
    profile: kir::interp::BranchProfile,
) -> Result<Program> {
    if launch.grid != [1; 3] || volume(launch.block)? > 32 || profile.is_empty() {
        return Err("profile requires one branching warp".into());
    }
    specialize_launch(
        k,
        target,
        launch,
        params,
        buffers,
        offsets,
        (&BTreeMap::new(), Some(profile)),
    )
}
fn specialize_launch(
    k: &Kernel,
    target: AmdTarget,
    launch: Launch,
    params: &[u8],
    buffers: &[(usize, usize)],
    offsets: &[usize],
    options: (
        &BTreeMap<usize, [u32; 4]>,
        Option<kir::interp::BranchProfile>,
    ),
) -> Result<Program> {
    let (descriptors, profile) = options;
    k.verify().map_err(|e| e.to_string())?;
    let n = volume(launch.block)?;
    let total = u64::from(n) * u64::from(volume(launch.grid)?);
    let affine_grid = total > 4096;
    if n > 1024
        || total > 65536
        || (affine_grid
            && (launch.grid[1..] != [1, 1]
                || !k.data.is_empty()
                || !descriptors.is_empty()
                || k.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i.op, Op::Atomic { .. } | Op::Trap | Op::AsyncCopy { .. }))))
        || params.len() != k.layout.param
        || params.len() > 65536
    {
        return Err("specialization requires a bounded launch".into());
    }
    let shared = k
        .shared_allocation(launch.dynamic_shared)
        .filter(|&n| {
            n <= 65536
                || n <= 98304
                    && total == 256
                    && launch.grid == [1; 3]
                    && k.blocks
                        .iter()
                        .flat_map(|b| &b.insts)
                        .any(|i| matches!(i.op, Op::Matrix(..)))
        })
        .ok_or("unsupported shared allocation")?;
    let mut pointers = BTreeMap::new();
    let mut regions = Vec::new();
    for &offset in offsets {
        if !offset.is_multiple_of(8) || offset >= params.len() {
            return Err("invalid pointer offset".into());
        }
        let raw = params
            .get(offset..offset + 8)
            .ok_or("short pointer argument")?;
        let addr = usize::try_from(u64::from_le_bytes(
            raw.try_into().map_err(|_| "pointer size")?,
        ))
        .map_err(|_| "address overflow")?;
        let &(start, len) = buffers
            .iter()
            .find(|&&(base, n)| addr >= base && addr - base < n)
            .ok_or("missing array binding")?;
        let index = if let Some(index) = regions.iter().position(|&region| region == (start, len)) {
            index
        } else {
            let end = start.checked_add(len).ok_or("array extent overflow")?;
            if !start.is_multiple_of(4)
                || regions.len() >= 44
                || regions.iter().any(|&(a, n)| a < end && start < a + n)
            {
                return Err(
                    "expected disjoint aligned allocations within the pointer budget".into(),
                );
            }
            regions.push((start, len));
            regions.len() - 1
        };
        let ptr = Global(sg(index as u64 * 8), (addr - start) as u64);
        if pointers.insert(offset, ptr).is_some() {
            return Err("duplicate pointer offset".into());
        }
    }
    let mut images = vec![];
    for space in [Space::Const, Space::Global] {
        let mut extent = 0;
        for data in k.data.iter().filter(|d| d.space == space) {
            let base = usize::try_from(data.offset).map_err(|_| "static image overflow")?;
            extent = extent.max(base.checked_add(data.size).ok_or("static image overflow")?);
        }
        if extent > 0 {
            images.push((space, extent));
        }
    }
    // Single-CTA cooperative launches can reference a synchronization
    // word through the CUDA environment, independently of parameter fields.
    if launch.grid == [1; 3]
        && k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.op,
                Op::Atomic {
                    memory: Memory {
                        scope: Scope::Gpu,
                        order: kir::ir::Ordering::Release
                    },
                    ..
                }
            )
        })
    {
        for &(start, len) in buffers {
            if len != 8 || regions.contains(&(start, len)) {
                continue;
            }
            let end = start
                .checked_add(len)
                .ok_or("environment address overflow")?;
            if !start.is_multiple_of(4) || regions.iter().any(|&(a, n)| a < end && start < a + n) {
                return Err("overlapping environment buffer".into());
            }
            regions.push((start, len));
        }
    }
    let mip_tables = sample::bind_levels(descriptors, &mut regions, buffers)?;
    if regions.len() + images.len() > 44 {
        return Err("too many device arguments".into());
    }
    for &base in descriptors.keys() {
        if !regions.iter().any(|&(a, n)| a == base && n >= 16)
            && !mip_tables
                .iter()
                .any(|(&root, levels)| levels.iter().any(|&off| root + off as usize == base))
        {
            return Err("unbound image descriptor".into());
        }
    }
    let serial = launch.grid == [2, 1, 1]
        && images == [(Space::Global, 4)]
        && (4..=4096).contains(&shared)
        && shared.is_multiple_of(4)
        && k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(
                i.op,
                Op::Atomic {
                    kind: kir::ir::Atomic::Inc,
                    ..
                }
            )
        });
    let mut binding = Binding {
        runtime: false,
        multidimensional: false,
        tile_groups: None,
        profile: profile.map(Box::new),
        step_limit: launch.step_limit,
        paired: false,
        serial,
        affine_grid,
        log: k
            .data
            .iter()
            .find(|d| {
                d.space == Space::Global && d.name == "__kir_printf_records" && d.size == 16388
            })
            .map(|d| d.offset as usize),
        grid: launch.grid,
        params: params.to_vec(),
        descriptors: descriptors.clone(),
        mip_tables,
        regions,
        images,
        pointers,
        shared,
    };
    // Two independent 32-thread CTAs can occupy one physical wave. Only
    // use this schedule for a terminal conditional reduction. No CTA-local
    // storage, warp operations or external synchronization may be present.
    if n == 32
        && total == 64
        && shared == 0
        && k.layout.local == 0
        && k.data.is_empty()
        && k.blocks.iter().flat_map(|b| &b.insts).all(|i| {
            matches!(
                i.op,
                Op::Alu { .. }
                    | Op::Cmp { .. }
                    | Op::Select
                    | Op::Bitcast
                    | Op::Convert { .. }
                    | Op::Load(_)
                    | Op::Store(_)
                    | Op::Atomic {
                        kind: kir::ir::Atomic::Add,
                        ..
                    }
                    | Op::Const(_)
                    | Op::Address
                    | Op::SpaceCast
                    | Op::AddrBits
                    | Op::Special(
                        Special::TidX
                            | Special::TidY
                            | Special::TidZ
                            | Special::CtaidX
                            | Special::CtaidY
                            | Special::CtaidZ
                            | Special::NtidX
                            | Special::NtidY
                            | Special::NtidZ
                            | Special::NctaidX
                            | Special::NctaidY
                            | Special::NctaidZ
                    )
            )
        })
    {
        let result = compile_impl(k, target, launch.block, true, Some(binding.clone()));
        if !matches!(&result,Err(e) if e=="unsynchronized cross-lane memory access") {
            return result;
        }
        binding.paired = true;
    }
    compile_impl(k, target, launch.block, true, Some(binding))
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Cell {
    Plane(u8, u64, u64, u64),
    Stride,
    NextTile,
    GridTest(bool),
    GridExit(bool),
    Factor(u8),
    Tile(usize, Option<u8>),
    Missing,
    Undef,
    MaybeWord(Reg, Reg),
    Transfer(u8, u32, Option<u8>),
    Num(u64),
    Global(u8, u64),
    // base + stride * ctaid.x. Only non-wrapping address expressions.
    Group(u32, u32),
    GroupPtr(u8, u32, u32),
    Scaled(Reg),
    Indirect(u8, Reg, u32),
    BytePtr(u8, Reg, Reg),
    Data(Reg, Option<Reg>),
    Quad([Reg; 4]),
}
use Cell::{Data, Global, Missing, Num, Undef};
impl Cell {
    fn affine(base: u64, stride: u64, groups: u32) -> Result<Self> {
        let base = u32::try_from(base).map_err(|_| "group base overflow")?;
        let stride = u32::try_from(stride).map_err(|_| "group stride overflow")?;
        stride
            .checked_mul(groups - 1)
            .and_then(|v| v.checked_add(base))
            .ok_or("group offset overflow")?;
        Ok(Self::Group(base, stride))
    }
    fn from_words(regs: [Reg; 4], width: usize) -> Self {
        if width == 4 {
            Self::Quad(regs)
        } else {
            Data(regs[0], (width == 2).then_some(regs[1]))
        }
    }
    fn component(self, index: usize) -> Result<Self> {
        match self {
            Self::Quad(v) => Ok(Data(*v.get(index).ok_or("invalid component")?, None)),
            _ if index < 2 => self.part(index == 1),
            _ => Err("invalid vector component".into()),
        }
    }
    fn number(self) -> Result<u64> {
        if let Num(n) = self {
            Ok(n)
        } else {
            Err("runtime-dependent control or addressing".into())
        }
    }
    fn part(self, high: bool) -> Result<Self> {
        match self {
            Num(n) => Ok(Num(if high { n >> 32 } else { n & 0xffffffff })),
            Data(a, b) => Ok(Data(
                if high {
                    b.ok_or("missing high word")?
                } else {
                    a
                },
                None,
            )),
            _ => Err("expected scalar data".into()),
        }
    }
}

/// Accesses to one aligned word since the last synchronizing barrier.
#[derive(Default)]
struct Access {
    writer: Option<usize>,
    reader: Option<usize>,
    many: bool,
}

#[derive(Default)]
struct CopyGroups {
    open: Vec<(usize, Cell)>,
    pending: std::collections::VecDeque<Vec<(usize, Cell)>>,
}

// The same machine register often represents all lanes. Track which lanes
// actually defined the value, expanding only when lane mappings disagree.
struct Column {
    defined: Vec<u64>,
    cells: Vec<Cell>,
}
struct State<'a> {
    phase: runtime::rendezvous::Phase,
    partial_size: usize,
    taps: sample::TapCache,
    tiles: tiles::Graph,
    runtime_fragments: Vec<Vec<Cell>>,
    nullable: std::collections::HashSet<ValueId>,
    b: &'a mut Builder,
    spec: &'a Binding,
    width: usize,
    count: usize,
    ranges: HashMap<Reg, atomic::Range>,
    atomic_phase: bool,
    final_bins: std::collections::HashSet<u8>,
    acquired: HashMap<usize, (Cell, Cell)>,
    sources: indirect::Sources,
    values: HashMap<ValueId, Column>,
    remaining_cells: usize,
    types: HashMap<ValueId, Type>,
    shared: HashMap<(usize, usize), (Cell, usize)>,
    local: HashMap<(usize, usize), Cell>,
    private_bytes: usize,
    // Region zero denotes per-CTA shared memory. Other regions are buffer SGPRs.
    access: HashMap<(u8, usize, usize), Access>,
    warp_access: HashMap<(usize, usize, usize), control::WarpAccess>,
    direct: bool,
    fault: Option<Reg>,
    depth: usize,
    condition: Option<Reg>,
    ticket: ticket::Ticket,
    records: usize,
    pending_words: std::collections::HashSet<(usize, usize)>,
    copies: Vec<CopyGroups>,
    global_id: Reg,
    tid: Reg,
}
fn words(t: Type) -> Result<usize> {
    match t {
        Type::I32 | Type::Scalar(Scalar::F32) | Type::PRED => Ok(1),
        Type::I64 | Type::Scalar(Scalar::F64) | Type::Vector(2, Scalar::I32 | Scalar::F32) => Ok(2),
        Type::Vector(4, Scalar::I32 | Scalar::F32) | Type::Vector(2, Scalar::I64 | Scalar::F64) => {
            Ok(4)
        }
        _ => Err(format!("unsupported data width {t:?}")),
    }
}
impl State<'_> {
    fn put(&mut self, id: ValueId, lane: usize, v: Cell) -> Result<()> {
        let col = match self.values.entry(id) {
            std::collections::hash_map::Entry::Occupied(e) => e.into_mut(),
            std::collections::hash_map::Entry::Vacant(e) => {
                let words = self.count.div_ceil(64);
                self.remaining_cells = self
                    .remaining_cells
                    .checked_sub(1 + words)
                    .ok_or("specialization state budget")?;
                e.insert(Column {
                    defined: vec![0; words],
                    cells: vec![v],
                })
            }
        };
        col.defined[lane / 64] |= 1 << (lane % 64);
        if col.cells.len() == 1 {
            if col.cells[0] == v {
                return Ok(());
            }
            self.remaining_cells = self
                .remaining_cells
                .checked_sub(self.count - 1)
                .ok_or("specialization state budget")?;
            col.cells.resize(self.count, col.cells[0]);
        }
        col.cells[lane] = v;
        Ok(())
    }
    fn get(&self, id: ValueId, lane: usize) -> Result<Cell> {
        self.values
            .get(&id)
            .filter(|col| col.defined[lane / 64] & (1 << (lane % 64)) != 0)
            .map(|col| col.cells[if col.cells.len() == 1 { 0 } else { lane }])
            .filter(|v| *v != Missing)
            .ok_or("undefined lane value".into())
    }
    // Short launches can afford more straight-line code than a full grid.
    // Charge for at least one wave, including masked-off physical lanes.
    fn step_limit(&self) -> usize {
        let physical = self.width.next_multiple_of(64) * self.spec.groups() as usize;
        // Bound both emitted IR size and aggregate lane work. Small image
        // filters can afford longer straight-line programs than large grids.
        (33_554_432 / physical).clamp(16_384, 196_608)
    }
    fn imm(&mut self, v: u32) -> Reg {
        self.b.push(Kind::Literal(v), &[])
    }
    fn alu(&mut self, op: Alu, x: Reg, y: Reg) -> Reg {
        self.b.push(Kind::Binary(op, false), &[x, y])
    }
    fn cmp(&mut self, op: Cmp, x: Reg, y: Reg) -> Reg {
        self.b.push(Kind::Compare(op, false), &[x, y])
    }
    fn select(&mut self, p: Reg, x: Reg, y: Reg) -> Reg {
        self.b.push(Kind::Select, &[p, x, y])
    }

    // Reconstruct a known lane map with piecewise affine arithmetic. Values
    // outside the consumer mask are don't-cares. Bound code size even for
    // irregular mappings. No table of launch values enters the kernel ABI.
    fn table(&mut self, lanes: &[usize], vals: &[u32]) -> Result<Reg> {
        if vals.iter().all(|&x| x == vals[0]) {
            return Ok(self.imm(vals[0]));
        }
        let mut per_thread = BTreeMap::new();
        let repeated = lanes.iter().zip(vals).all(|(&i, &v)| {
            per_thread
                .insert(i % self.width, v)
                .is_none_or(|old| old == v)
        });
        let (mut index, mut points) = if repeated {
            (self.tid, per_thread.into_iter().collect::<Vec<_>>())
        } else {
            (
                self.global_id,
                lanes.iter().copied().zip(vals.iter().copied()).collect(),
            )
        };
        // Reuse a short lane pattern instead of repeating it for every warp.
        if repeated && points.len() == self.width {
            for bits in 1..self.width.next_power_of_two().trailing_zeros() {
                let period = 1usize << bits;
                if points.iter().all(|&(i, v)| points[i % period].1 == v) {
                    points.truncate(period);
                    let low = self.imm((period - 1) as u32);
                    index = self.alu(Alu::And, index, low);
                    break;
                }
            }
        }
        // Tiled and strided arrays often have one affine map for each
        // coordinate. Verify every point before replacing a table of rows
        // with row and column arithmetic, including wrapping strides.
        if points.len() >= 8 && points[0].0 == 0 && points[1].0 == 1 {
            let base = points[0].1;
            let col = points[1].1.wrapping_sub(base);
            for shift in 1..self.count.next_power_of_two().trailing_zeros() {
                let pitch = 1usize << shift;
                let Ok(pos) = points.binary_search_by_key(&pitch, |&(i, _)| i) else {
                    continue;
                };
                let row = points[pos].1.wrapping_sub(base);
                if row == col.wrapping_mul(pitch as u32) {
                    continue;
                }
                if points.iter().all(|&(i, v)| {
                    base.wrapping_add(col.wrapping_mul((i % pitch) as u32))
                        .wrapping_add(row.wrapping_mul((i >> shift) as u32))
                        == v
                }) {
                    let mut r = self.imm(base);
                    for (op, mask, scale) in
                        [(Alu::And, pitch as u32 - 1, col), (Alu::Shr, shift, row)]
                    {
                        if scale == 0 {
                            continue;
                        }
                        let mask = self.imm(mask);
                        let part = self.alu(op, index, mask);
                        let factor = self.imm(scale);
                        let value = self.alu(Alu::Mul, part, factor);
                        r = self.alu(Alu::Add, r, value);
                    }
                    return Ok(r);
                }
            }
        }
        // Clamp and wrap addressing can break the affine pattern at
        // image edges. Split a rectangular table into independent row
        // and column lookups only after proving separability everywhere.
        let n = points.len();
        if (32..=64).contains(&n)
            && n.is_power_of_two()
            && points.iter().any(|&(i, v)| {
                v != points[0]
                    .1
                    .wrapping_add((i as u32).wrapping_mul(points[1].1.wrapping_sub(points[0].1)))
            })
            && points.iter().enumerate().all(|(i, p)| p.0 == i)
        {
            let bits = n.trailing_zeros();
            for shift in (2..bits - 1).rev() {
                let w = 1 << shift;
                let origin = points[0].1;
                if !points.iter().all(|&(i, v)| {
                    points[i % w]
                        .1
                        .wrapping_add(points[i - i % w].1.wrapping_sub(origin))
                        == v
                }) {
                    continue;
                }
                let rows = (0..n / w)
                    .map(|i| (i, points[i * w].1.wrapping_sub(origin)))
                    .collect::<Vec<_>>();
                let mask = self.imm((w - 1) as u32);
                let col = self.alu(Alu::And, index, mask);
                let bits = self.imm(shift);
                let row = self.alu(Alu::Shr, index, bits);
                let a = self.piecewise(col, &points[..w])?;
                let b = self.piecewise(row, &rows)?;
                return Ok(self.alu(Alu::Add, a, b));
            }
        }
        self.piecewise(index, &points)
    }
    fn piecewise(&mut self, index: Reg, points: &[(usize, u32)]) -> Result<Reg> {
        let mut cursor = 0;
        let mut result = None;
        while cursor < points.len() {
            let (i, value) = points[cursor];
            let mut end = cursor + 1;
            let slope = if end < points.len() && points[end].1 != value {
                points[end].1.wrapping_sub(value) / ((points[end].0 - i) as u32)
            } else {
                0
            };
            while end < points.len()
                && value.wrapping_add(slope.wrapping_mul((points[end].0 - i) as u32))
                    == points[end].1
            {
                end += 1;
            }
            let offset = value.wrapping_sub(slope.wrapping_mul(i as u32));
            let x = if slope == 0 {
                self.imm(value)
            } else {
                let base = if slope == 1 {
                    index
                } else {
                    let s = self.imm(slope);
                    self.alu(Alu::Mul, index, s)
                };
                if offset == 0 {
                    base
                } else {
                    let c = self.imm(offset);
                    self.alu(Alu::Add, base, c)
                }
            };
            result = Some(if let Some(prev) = result {
                let start = self.imm(i as u32);
                let before = self.cmp(Cmp::Lt, index, start);
                self.select(before, prev, x)
            } else {
                x
            });
            if self.b.steps.len() > self.step_limit() {
                return Err("specialized instruction budget".into());
            }
            cursor = end;
        }
        result.ok_or("empty lane map".into())
    }
    fn sync_mask(&self, lanes: &[usize]) -> Result<u64> {
        if self.count == lanes.len() {
            return Ok(u64::MAX);
        }
        if self.count / self.width > 64 {
            return Err("partial CTA mask exceeds 64 groups".into());
        }
        Ok(lanes
            .iter()
            .fold(0, |groups, lane| groups | 1u64 << (lane / self.width)))
    }

    fn predicate(&mut self, lanes: &[usize]) -> Result<Reg> {
        let mut bits = vec![0; self.count];
        for &i in lanes {
            bits[i] = 1;
        }
        if bits.iter().all(|&x| x == 1) {
            return Ok(self.imm(1));
        }
        let ids = (0..self.count).collect::<Vec<_>>();
        self.table(&ids, &bits)
    }
    // Wide register tiles in triangular loops retire a few lanes
    // per iteration. Merge their SSA columns at reconvergence so
    // the next iteration holds one register per word, rather than
    // keeping a history of all values from retired lanes.
    fn merge_tiles(&mut self, defs: &[kir::ir::Def]) -> Result<()> {
        let mut predicates = BTreeMap::new();
        for def in defs {
            if def.ty != Type::Scalar(Scalar::F32) {
                continue;
            }
            let Some(col) = self.values.get(&def.id) else {
                continue;
            };
            if col.cells.len() == 1 || !col.cells.iter().all(|v| matches!(v, Data(_, None))) {
                continue;
            }
            let mut groups = BTreeMap::<Reg, Vec<usize>>::new();
            for (idx, v) in col.cells.iter().enumerate() {
                if let Data(r, None) = v {
                    groups.entry(*r).or_default().push(idx);
                }
            }
            let mut values = groups.into_iter();
            let (mut value, _) = values.next().ok_or("missing join register")?;
            for (reg, ids) in values {
                let p = if let Some(&p) = predicates.get(&ids) {
                    p
                } else {
                    let p = self.predicate(&ids)?;
                    predicates.insert(ids, p);
                    p
                };
                value = self.select(p, reg, value);
            }
            if let Some(col) = self.values.get_mut(&def.id) {
                col.cells.fill(Data(value, None));
            }
        }

        Ok(())
    }

    fn word(&mut self, lanes: &[usize], values: &[Cell], high: bool) -> Result<Reg> {
        let mut constants = vec![];
        let mut indices = vec![];
        let mut groups = BTreeMap::<Reg, Vec<usize>>::new();
        for (&i, &v) in lanes.iter().zip(values) {
            match v.part(high)? {
                Data(r, _) => groups.entry(r).or_default().push(i),
                Num(n) => {
                    indices.push(i);
                    constants.push(n as u32);
                }
                _ => return Err("non-scalar lane value".into()),
            }
        }
        let mut value = if constants.is_empty() {
            None
        } else {
            Some(self.table(&indices, &constants)?)
        };
        for (reg, ids) in groups {
            value = Some(if let Some(other) = value {
                let p = self.predicate(&ids)?;
                self.select(p, reg, other)
            } else {
                reg
            });
        }
        value.ok_or("empty lane set".into())
    }
    fn access(&mut self, key: (u8, usize, usize), lane: usize, write: bool) -> Result<()> {
        // Track the two synchronization scopes independently. A logical
        // warp rendezvous never clears dependencies between different warps.
        if key.0 == 0 {
            if self.atomic_phase {
                return Err("ordinary access in LDS atomic phase".into());
            }
            let warp = lane % self.width / 32;
            self.warp_access
                .entry((key.1, warp, key.2))
                .or_default()
                .record(lane % self.width % 32, write)?;
            Self::record(self.access.entry(key).or_default(), warp, write)
        } else {
            Self::record(
                self.access.entry(key).or_default(),
                lane + self.ticket.group * self.width,
                write,
            )
        }
    }
    fn record(entry: &mut Access, lane: usize, write: bool) -> Result<()> {
        let Access {
            writer,
            reader,
            many,
        } = entry;
        if writer.is_some_and(|other| other != lane)
            || write && (*many || reader.is_some_and(|other| other != lane))
        {
            return Err("unsynchronized cross-lane memory access".into());
        }
        if write {
            *writer = Some(lane)
        } else {
            *many |= reader.is_some_and(|other| other != lane);
            *reader = Some(lane)
        }
        Ok(())
    }

    // An if-converted loop may enumerate addresses past a tail.
    // Exclude the lane from EXEC and reject the entire launch if the
    // invalid address was actually reached.
    fn reject_access(&mut self, lane: usize, reason: &str) -> Result<()> {
        if self.condition.is_none()
            || self.spec.serial
            || self.spec.affine_grid
            || self.spec.log.is_some()
        {
            return Err(reason.into());
        }
        let failed = self.mem_predicate(&[lane])?.ok_or("missing address mask")?;
        self.fault = Some(if let Some(prev) = self.fault {
            self.alu(Alu::Or, prev, failed)
        } else {
            failed
        });
        Ok(())
    }

    fn global(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        width: usize,
    ) -> Result<Cell> {
        self.global_bytes(lanes, ptr, data, width * 4)
    }
    fn global_bytes(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        bytes: usize,
    ) -> Result<Cell> {
        if data.is_some() {
            self.acquired.clear();
        }
        if matches!(ptr[0], Cell::BytePtr(..)) {
            return self.byte_address(lanes, ptr, data, bytes);
        }
        if self.spec.affine_grid && matches!(ptr[0], Cell::Indirect(..)) {
            return Err("unbounded indirect grid access".into());
        }
        if matches!(ptr[0], Cell::Indirect(..)) {
            return self.indirect(lanes, ptr, data, bytes);
        }
        let width = bytes.div_ceil(4);
        // Lane-wise selects may straddle a main array and its padding
        // buffer. Keep each allocation's own provenance and EXEC mask.
        if let Global(first, _) = ptr[0]
            && ptr.iter().any(|&v| matches!(v,Global(s,_) if s!=first))
        {
            let mut buckets = BTreeMap::<u8, Vec<usize>>::new();
            for (j, p) in ptr.iter().enumerate() {
                let Global(slot, _) = *p else {
                    return Err("mixed pointer representations".into());
                };
                buckets.entry(slot).or_default().push(j);
            }
            let mut cells = vec![Missing; lanes.len()];
            for ids in buckets.values() {
                let active = ids.iter().map(|&j| lanes[j]).collect::<Vec<_>>();
                let addr = ids.iter().map(|&j| ptr[j]).collect::<Vec<_>>();
                let values = data.map(|v| ids.iter().map(|&j| v[j]).collect::<Vec<_>>());
                let part = self.global_bytes(&active, &addr, values.as_deref(), bytes)?;
                for &j in ids {
                    cells[j] = part;
                }
            }
            if data.is_some() {
                return Ok(Missing);
            }
            let mut regs = [0; 4];
            for (j, r) in regs.iter_mut().enumerate().take(width) {
                let parts = cells
                    .iter()
                    .map(|v| v.component(j))
                    .collect::<Result<Vec<_>>>()?;
                *r = self.word(lanes, &parts, false)?;
            }
            return Ok(Cell::from_words(regs, width));
        }
        let (s, stride) = match ptr[0] {
            Global(s, _) => (s, 0),
            Cell::GroupPtr(s, _, stride) if self.spec.affine_grid => (s, stride),
            _ => return Err("unknown global provenance".into()),
        };
        let groups = if self.spec.affine_grid {
            self.spec.groups() as usize
        } else {
            1
        };
        if !stride.is_multiple_of(bytes as u32) || (groups > 1 && data.is_some() && stride == 0) {
            return Err("misaligned or conflicting grid access".into());
        }
        if self.final_bins.contains(&s) {
            return Err("access after final atomic reduction".into());
        }
        if self.spec.serial && self.ticket.between_phases() {
            return Err("unsupported global access during ticket publication".into());
        }
        if self.spec.counter() == Some(Global(s, 0)) {
            return Err("unsupported module counter alias".into());
        }
        // Runtime election can give every lane the same output address.
        // Reuse the active scatter audit to require at most one writer.
        if self.condition.is_some()
            && self.count == 64
            && lanes.len() == self.count
            && data.is_some()
            && bytes == 8
            && self.spec.groups() == 1
            && usize::from(s - 4) / 2 < self.spec.regions.len()
            && !self.sources.direct.contains(&s)
            && ptr.iter().all(|v| *v == ptr[0])
            && let Global(_, off) = ptr[0]
        {
            let lo = self.imm(off as u32);
            let hi = self.imm((off >> 32) as u32);
            return self.byte_address(lanes, &[Cell::BytePtr(s, lo, hi)], data, bytes);
        }
        // Uniform module words are sometimes published by every lane.
        // On one logical warp check agreement in registers and issue
        // just one physical store. A later load drains the store first.
        if let Some(values) = data
            && self.spec.groups() == 1
            && self.width <= 32
            && lanes.len() == self.count
            && self.count > 1
            && self.condition.is_none()
            && self.fault.is_none()
            && !self.spec.serial
            && self.spec.log.is_none()
            && self.spec.image(Space::Global, 0) == Ok(Global(s, 0))
            && ptr.iter().all(|p| *p == ptr[0])
            && bytes == 8
            && let Global(_, at) = ptr[0]
        {
            let at = usize::try_from(at).map_err(|_| "invalid module address")?;
            let first = self.imm(0);
            let mut failed = first;
            for high in [false, true] {
                let v = self.word(lanes, values, high)?;
                let peer = self.b.push(Kind::Permute, &[first, v]);
                let diff = self.cmp(Cmp::Ne, peer, v);
                failed = self.alu(Alu::Or, failed, diff);
            }
            self.fault = Some(failed);
            self.b.exclusive = true;
            self.global_bytes(&[0], &ptr[..1], Some(&values[..1]), bytes)?;
            for i in 0..bytes {
                self.access.remove(&(s, 0, at + i));
            }
            return Ok(Missing);
        }
        self.sources.direct.insert(s);
        if data.is_none() {
            self.sources.direct_reads.insert(s);
        }
        if data.is_some() {
            self.sources.phase_writes.insert(s);
            if self.sources.phase_reads.contains(&s) {
                self.sources.overlap.insert(s);
            }
        }
        if data.is_none() && self.b.written.contains(&s) {
            self.sources.read_after_write.insert(s);
        }
        let idx = usize::from(s - 4) / 2;
        let len = if let Some(&(_, len)) = self.spec.regions.get(idx) {
            len
        } else {
            let &(space, len) = self
                .spec
                .images
                .get(idx - self.spec.regions.len())
                .ok_or("unknown image")?;
            if data.is_some() && space != Space::Global {
                return Err("write to constant image".into());
            }
            if space==Space::Global && let Some(base)=self.spec.log && ptr.iter().any(|p|matches!(*p, Global(_,off) if off<base as u64+4 && off.saturating_add(bytes as u64)>base as u64)){
                return Err("unexpected access to printf counter".into())
            }
            len
        };
        let mut offsets = vec![];
        for (&lane, &p) in lanes.iter().zip(ptr) {
            let (arg, off) = match p {
                Global(arg, off) if stride == 0 => (arg, off),
                Cell::GroupPtr(arg, off, step) if step == stride => (arg, u64::from(off)),
                _ => return Err("expected uniform global stride".into()),
            };
            let last = off.saturating_add(u64::from(stride) * (groups - 1) as u64);
            if arg != s
                || !off.is_multiple_of(bytes as u64)
                || last > i32::MAX as u64
                || last as usize + bytes > len
            {
                self.reject_access(lane, "global array offset outside contract")?;
                offsets.push(0);
                continue;
            }
            if data.is_some()
                && let Some(&(base, _)) = self.spec.regions.get(idx)
                && let Some(h) = self.spec.descriptors.get(&base)
                && (off < 16 || h[3] != kir::texture::SURFACE_TAG)
            {
                return Err("write to image descriptor or read-only texture".into());
            }
            offsets.push(off as u32);
            for group in 0..groups {
                let at = off as usize + group * stride as usize;
                for j in 0..bytes {
                    self.access((s, 0, at + j), lane + group * self.width, data.is_some())?;
                }
            }
        }
        let mut base = self.table(lanes, &offsets)?;
        if stride != 0 {
            let group = self.b.push(Kind::Scalar(2), &[]);
            let step = self.imm(stride);
            let delta = self.alu(Alu::Mul, group, step);
            base = self.alu(Alu::Add, base, delta);
        }
        let pred = self.mem_predicate(lanes)?;
        let mut out = [0; 4];
        for (j, slot) in out.iter_mut().enumerate().take(width) {
            let addr = if j == 0 {
                base
            } else {
                let four = self.imm(4 * j as u32);
                self.alu(Alu::Add, base, four)
            };
            let mut args = vec![addr];
            let kind = if let Some(values) = data {
                let parts = values
                    .iter()
                    .map(|&v| v.component(j))
                    .collect::<Result<Vec<_>>>()?;
                args.push(self.word(lanes, &parts, false)?);
                self.b.written.insert(s);
                Kind::Store(s, bytes.min(4) as u8)
            } else {
                Kind::Load(s, bytes.min(4) as u8)
            };
            args.extend(pred);
            *slot = self.b.push(kind, &args);
        }
        if bytes == 4 && data.is_none() {
            self.remember(out[0], s, lanes, &offsets);
        }
        Ok(Cell::from_words(out, width))
    }

    fn known_shared(&self, lanes: &[usize], ptr: &[Cell], bytes: usize) -> Option<Vec<Cell>> {
        lanes
            .iter()
            .zip(ptr)
            .map(|(&lane, p)| {
                let at = p.number().ok()? as usize;
                let mut value = 0;
                for j in 0..bytes {
                    let (Num(byte), _) =
                        *self.shared.get(&(lane / self.width, at.checked_add(j)?))?
                    else {
                        return None;
                    };
                    value |= byte << (j * 8);
                }
                Some(Num(value))
            })
            .collect()
    }
    // Volatile shared accesses stay explicit in the machine program.
    // Record a byte only when its reaching store is unconditionally known.
    // The generated code still performs every volatile load and store.
    fn direct_shared(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        t: Type,
    ) -> Result<Cell> {
        let bytes = match t {
            Type::Scalar(Scalar::I8) => 1,
            Type::Scalar(Scalar::I16 | Scalar::F16) => 2,
            Type::Vector(4, Scalar::I8) | Type::Vector(2, Scalar::I16 | Scalar::F16) => 4,
            _ => words(t)? * 4,
        };
        if ptr.iter().any(|v| matches!(v, Data(_, None))) {
            if self.spec.serial
                || self.spec.affine_grid
                || self.spec.log.is_some()
                || self.spec.shared < bytes
                || (self.width < 64
                    && self.width != 1
                    && self.spec.profile.is_none()
                    && !self.spec.runtime)
                || !self.pending_words.is_empty()
            {
                return Err("unsupported indirect LDS layout".into());
            }
            self.b.audit_lds = true;
            self.shared.clear();
            self.b.zero_lds = self.spec.shared;
            let address = self.word(lanes, ptr, false)?;
            let limit = self.imm((self.spec.shared - bytes) as u32);
            let outside = self.cmp(Cmp::Gt, address, limit);
            let mask = self.imm((bytes - 1) as u32);
            let low = self.alu(Alu::And, address, mask);
            let zero = self.imm(0);
            let unaligned = self.cmp(Cmp::Ne, low, zero);
            let mut failed = self.alu(Alu::Or, outside, unaligned);
            if let Some(active) = self.mem_predicate(lanes)? {
                failed = self.alu(Alu::And, failed, active);
            }
            self.fault = Some(if let Some(prev) = self.fault {
                self.alu(Alu::Or, prev, failed)
            } else {
                failed
            });
            return self.lds_words(lanes, address, data, bytes);
        }
        if self.spec.shared > 8192 {
            self.b.zero_lds = self.spec.shared;
        }
        let mut offsets = vec![];
        for (pos, (&lane, p)) in lanes.iter().zip(ptr).enumerate() {
            let off = p.number()?;
            if !off.is_multiple_of(bytes as u64)
                || off >= self.spec.shared as u64
                || off + bytes as u64 > self.spec.shared as u64
            {
                self.reject_access(lane, "LDS access outside allocation")?;
                offsets.push(0);
                continue;
            }
            if self.spec.serial && off < 4 {
                return Err("unsupported ticket flag alias".into());
            }
            let group = lane / self.width;
            for at in off as usize..off as usize + bytes {
                if self.pending_words.contains(&(group, at & !3)) {
                    return Err("unwaited shared copy".into());
                }
                if data.is_some()
                    && self.condition.is_none()
                    && self.width == 64
                    && self.spec.groups() == 1
                    && !self.spec.serial
                    && let Some(word) =
                        self.warp_access
                            .get_mut(&(group, lane % self.width / 32, at))
                {
                    word.complete_reads(lanes, lane);
                }
                self.access((0, group, at), lane, data.is_some())?;
                if let Some(vals) = data {
                    if self.condition.is_none() {
                        let value = match vals[pos] {
                            Num(n) if bytes <= 8 => Num((n >> ((at - off as usize) * 8)) & 255),
                            _ => Missing,
                        };
                        self.shared.insert((group, at), (value, lane));
                    } else if let Some(old) = self.shared.get_mut(&(group, at)) {
                        old.0 = Missing;
                    }
                } else if !self.shared.contains_key(&(group, at)) {
                    self.b.zero_lds = self.spec.shared * (1 + self.ticket.group)
                }
            }
            offsets.push((off as usize + self.ticket.group * self.spec.shared) as u32);
        }
        let addr = self.table(lanes, &offsets)?;
        self.lds_words(lanes, addr, data, bytes)
    }

    // Large, dynamically indexed thread arrays use disjoint slices above
    // the CTA allocation. Check the original offset before narrowing it.
    fn private_access(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        t: Type,
    ) -> Result<Cell> {
        let bytes = 4 * words(t)?;
        let begin = self.spec.shared.next_multiple_of(16);
        let stride = self.private_bytes.next_multiple_of(16);
        if bytes > self.private_bytes {
            return Err("invalid private word size".into());
        }
        let offset = if ptr.iter().all(|v| matches!(v, Num(_))) {
            let offsets = ptr
                .iter()
                .map(|p| {
                    let v = p.number()?;
                    if !v.is_multiple_of(bytes as u64) || v > (self.private_bytes - bytes) as u64 {
                        return Err("invalid private offset".to_string());
                    }
                    Ok(v as u32)
                })
                .collect::<Result<Vec<_>>>()?;
            self.table(lanes, &offsets)?
        } else {
            let [lo, hi] = self.pair_words(lanes, ptr)?;
            let align = self.imm((bytes - 1) as u32);
            let low = self.alu(Alu::And, lo, align);
            let invalid = self.alu(Alu::Or, hi, low);
            let zero = self.imm(0);
            let bad = self.cmp(Cmp::Ne, invalid, zero);
            let limit = self.imm((self.private_bytes - bytes) as u32);
            let outside = self.cmp(Cmp::Gt, lo, limit);
            let mut failed = self.alu(Alu::Or, bad, outside);
            if let Some(active) = self.mem_predicate(lanes)? {
                failed = self.alu(Alu::And, failed, active);
            }
            self.fault = Some(if let Some(prev) = self.fault {
                self.alu(Alu::Or, prev, failed)
            } else {
                failed
            });
            lo
        };
        let pitch = self.imm(stride as u32);
        let start = self.imm(begin as u32);
        let lane = self.alu(Alu::Mul, self.tid, pitch);
        let base = self.alu(Alu::Add, start, lane);
        let addr = self.alu(Alu::Add, base, offset);
        self.lds_words(lanes, addr, data, bytes)
    }

    fn lds_words(
        &mut self,
        lanes: &[usize],
        addr: Reg,
        data: Option<&[Cell]>,
        bytes: usize,
    ) -> Result<Cell> {
        let pred = self.mem_predicate(lanes)?;
        let mut out = [0; 4];
        let width = bytes.div_ceil(4);
        for (j, slot) in out.iter_mut().enumerate().take(width) {
            let mut args = vec![if j == 0 {
                addr
            } else {
                let delta = self.imm(4 * j as u32);
                self.alu(Alu::Add, addr, delta)
            }];
            if let Some(v) = data {
                let parts = v
                    .iter()
                    .map(|x| x.component(j))
                    .collect::<Result<Vec<_>>>()?;
                args.push(self.word(lanes, &parts, false)?)
            }
            args.extend(pred);
            *slot = self
                .b
                .push(Kind::SharedWord(data.is_some(), bytes.min(4) as u8), &args);
        }
        Ok(Cell::from_words(out, width))
    }

    fn shared_access(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        width: usize,
    ) -> Result<Cell> {
        let mut reads = vec![];
        for (pos, (&lane, p)) in lanes.iter().zip(ptr).enumerate() {
            let off = p.number()?;
            if !off.is_multiple_of((4 * width) as u64)
                || off > self.spec.shared as u64
                || off + 4 * width as u64 > self.spec.shared as u64
            {
                return Err("shared access outside allocation".into());
            }
            let group = lane / self.width;
            for j in 0..width {
                let addr = off as usize + 4 * j;
                if self.pending_words.contains(&(group, addr)) {
                    return Err("unwaited shared copy".into());
                }
                self.access((0, group, addr), lane, data.is_some())?;
                if let Some(values) = data {
                    self.shared
                        .insert((group, addr), (values[pos].component(j)?, lane));
                } else {
                    reads.push(
                        *self
                            .shared
                            .get(&(group, addr))
                            .ok_or("uninitialized shared read")?,
                    );
                }
            }
        }
        if data.is_some() {
            return Ok(Missing);
        }
        let mut result = [0; 4];
        for (j, dst) in result.iter_mut().enumerate().take(width) {
            let (values, from): (Vec<_>, Vec<_>) =
                reads.iter().skip(j).step_by(width).copied().unzip();
            *dst = self.gather(lanes, &from, &values)?;
        }
        Ok(Cell::from_words(result, width))
    }

    fn gather(&mut self, lanes: &[usize], from: &[usize], values: &[Cell]) -> Result<Reg> {
        // One wave exchange can supply one word per producer. Schedule
        // additional rounds only for conflicting reads from that producer.
        let mut sources = BTreeMap::<usize, Vec<Cell>>::new();
        let mut rounds = Vec::<Vec<usize>>::new();
        for (i, (&lane, &v)) in from.iter().zip(values).enumerate() {
            let cells = sources.entry(lane).or_default();
            let round = cells.iter().position(|&x| x == v).unwrap_or_else(|| {
                cells.push(v);
                cells.len() - 1
            });
            if round >= 64 {
                return Err("shared exchange round limit".into());
            }
            if round == rounds.len() {
                rounds.push(vec![])
            }
            rounds[round].push(i);
        }
        if rounds.len() == 1 {
            return self.exchange(lanes, from, values);
        }
        let mut result = None;
        for indices in rounds {
            let receivers = indices.iter().map(|&i| lanes[i]).collect::<Vec<_>>();
            let senders = indices.iter().map(|&i| from[i]).collect::<Vec<_>>();
            let data = indices.iter().map(|&i| values[i]).collect::<Vec<_>>();
            let r = self.exchange(&receivers, &senders, &data)?;
            result = Some(if let Some(prev) = result {
                let p = self.predicate(&receivers)?;
                self.select(p, r, prev)
            } else {
                r
            });
        }
        result.ok_or("empty exchange".into())
    }

    fn exchange(&mut self, lanes: &[usize], from: &[usize], values: &[Cell]) -> Result<Reg> {
        // Assemble one source vector at the producing lanes. Broadcast
        // repeated reads of a single producer through the same exchange.
        let mut src = BTreeMap::new();
        for (&lane, &value) in from.iter().zip(values) {
            if src.insert(lane, value).is_some_and(|v| v != value) {
                return Err("multiple payloads per source lane".into());
            }
        }
        let (producer, cells): (Vec<_>, Vec<_>) = src.into_iter().unzip();
        let data = self.word(&producer, &cells, false)?;
        if lanes == from {
            return Ok(data);
        }
        let local = lanes.iter().zip(from).all(|(&i, &j)| {
            i / self.width == j / self.width && (i % self.width) / 64 == (j % self.width) / 64
        });
        if !local && (self.width > 1024 || !self.width.is_multiple_of(64)) {
            return Err("unsupported cross-wave exchange".into());
        }
        let modulo = if local { 64 } else { self.width };
        let addr = from
            .iter()
            .map(|&v| ((v % self.width) % modulo) as u32)
            .collect::<Vec<_>>();
        let mut idx = self.table(lanes, &addr)?;
        if lanes.len() != self.count && self.width.is_power_of_two() {
            let bound = self.imm((modulo.min(self.width) - 1) as u32);
            idx = self.alu(Alu::And, idx, bound);
        } else if lanes.len() != self.count {
            let flag = self.predicate(lanes)?;
            let zero = self.imm(0);
            idx = self.select(flag, idx, zero);
        }
        Ok(self.b.push(
            if local { Kind::Permute } else { Kind::Exchange },
            &[idx, data],
        ))
    }

    fn collective(
        &mut self,
        lanes: &[usize],
        op: &Op,
        args: &[Vec<Cell>],
    ) -> Result<Vec<Vec<Cell>>> {
        let mut positions = vec![None; self.count];
        let mut masks = HashMap::<usize, u32>::new();
        for (pos, &i) in lanes.iter().enumerate() {
            positions[i] = Some(pos);
            let bit = (i % self.width) % 32;
            *masks.entry(i - bit).or_default() |= 1 << bit;
        }
        // Dynamic idx with the full-warp control word selects one
        // physical half-wave. No source index may cross the 32-lane seam.
        if matches!(op, Op::Shuffle(Shuffle::Idx))
            && self.width.is_multiple_of(32)
            && self.condition.is_none()
            && args[1].iter().any(|v| matches!(v, Data(..)))
            && args[2].iter().all(|v| *v == Num(31))
            && args[3].iter().all(|v| *v == Num(u32::MAX.into()))
            && masks.values().all(|&m| m == u32::MAX)
        {
            let input = self.word(lanes, &args[0], false)?;
            let index = self.word(lanes, &args[1], false)?;
            let low = self.imm(31);
            let half = self.imm(32);
            let peer = self.alu(Alu::And, index, low);
            let base = self.alu(Alu::And, self.tid, half);
            let address = self.alu(Alu::Or, base, peer);
            let r = self.b.push(Kind::Permute, &[address, input]);
            return Ok(vec![
                vec![Data(r, None); lanes.len()],
                vec![Num(1); lanes.len()],
            ]);
        }
        let static_inputs = args[0].iter().all(|v| matches!(v, Num(_)));
        let mut member_masks = Vec::new();
        let mut flags = Vec::new();
        let mut zeros = Vec::new();
        let mut from = Vec::new();
        let mut input = Vec::new();
        let mut result = Vec::new();
        for (pos, &i) in lanes.iter().enumerate() {
            let lane = i % self.width % 32;
            let base = i - lane;
            let active = masks[&base];
            let mask = args.last().ok_or("missing participation mask")?[pos].number()? as u32;
            let physical = u32::MAX >> (32 - (self.width - base % self.width).min(32));
            if mask & physical != active {
                return Err("nonconverged collective".into());
            }
            match op {
                Op::Vote(_) if !static_inputs => member_masks.push(active),
                Op::Match { all } if static_inputs => {
                    let mut equal = 0u32;
                    for bit in 0..32 {
                        if active & (1 << bit) != 0
                            && args[0][positions[base + bit].ok_or("missing match participant")?]
                                == args[0][pos]
                        {
                            equal |= 1 << bit;
                        }
                    }
                    if *all {
                        flags.push(Num(u64::from(equal == active)));
                        if equal != active {
                            equal = 0;
                        }
                    }
                    result.push(Num(equal.into()));
                }
                Op::Vote(mode) => {
                    let mut ballot = 0u32;
                    for bit in 0..32 {
                        if active & (1 << bit) != 0
                            && args[0][positions[base + bit].ok_or("missing voter")?].number()? != 0
                        {
                            ballot |= 1 << bit;
                        }
                    }
                    result.push(Num(match mode {
                        Vote::Ballot => ballot.into(),
                        Vote::All => u64::from(ballot == active),
                        Vote::Any => u64::from(ballot != 0),
                        Vote::Uni => u64::from(ballot == active || ballot == 0),
                    }));
                }
                Op::Shuffle(mode) => {
                    let offset = (args[1][pos].number()? & 31) as i32;
                    let ctrl = args[2][pos].number()? as i32;
                    let segment = (ctrl >> 8) & 31;
                    let start = lane as i32 & segment;
                    let limit = start | (ctrl & 31 & !segment);
                    let candidate = match mode {
                        Shuffle::Idx => start | (offset & !segment),
                        Shuffle::Up => lane as i32 - offset,
                        Shuffle::Down | Shuffle::DownZero => lane as i32 + offset,
                        Shuffle::Bfly => lane as i32 ^ offset,
                    };
                    let valid = if *mode == Shuffle::Up {
                        candidate >= limit
                    } else {
                        candidate <= limit
                    };
                    flags.push(Num(valid.into()));
                    let peer = if valid { base + candidate as usize } else { i };
                    // An absent in-segment source selects the caller unless
                    // the case explicitly requested KIR's down_zero policy.
                    if peer / self.width == i / self.width
                        && let Some(peer_pos) = positions[peer]
                    {
                        from.push(peer);
                        input.push(args[0][peer_pos]);
                    } else {
                        from.push(i);
                        input.push(args[0][pos]);
                        if valid && *mode == Shuffle::DownZero {
                            zeros.push(i);
                        }
                    }
                }
                Op::Redux { kind: Alu::Add, .. }
                    if self.width.is_multiple_of(32) || self.width.is_power_of_two() => {}
                _ => return Err("unsupported specialized collective".into()),
            }
        }
        if matches!(op, Op::Match { all: true }) {
            return Ok(vec![result, flags]);
        }
        if let Op::Vote(mode) = op
            && !static_inputs
        {
            // VCC contains two logical ballots. Keep only participating lanes,
            // including for the final partial warp of a block.
            let p = self.word(lanes, &args[0], false)?;
            let raw = self.b.push(Kind::Ballot, &[p]);
            let members = self.table(lanes, &member_masks)?;
            let ballot = self.alu(Alu::And, raw, members);
            let zero = self.imm(0);
            let r = match mode {
                Vote::Ballot => ballot,
                Vote::Any => self.cmp(Cmp::Ne, ballot, zero),
                Vote::All => self.cmp(Cmp::Eq, ballot, members),
                Vote::Uni => {
                    let all = self.cmp(Cmp::Eq, ballot, members);
                    let none = self.cmp(Cmp::Eq, ballot, zero);
                    self.alu(Alu::Or, all, none)
                }
            };
            result = vec![Data(r, None); lanes.len()];
        }
        if matches!(op, Op::Shuffle(_)) {
            if input.iter().all(|v| matches!(v, Num(_) | Undef)) {
                for lane in zeros {
                    input[positions[lane].ok_or("invalid shuffle lane")?] = Num(0);
                }
                return Ok(vec![input, flags]);
            }
            // Undefined senders do not require a machine value. Drop
            // those exchanges and preserve poison on the receiving lanes.
            let mut dst = vec![];
            let mut src = vec![];
            let mut vals = vec![];
            for ((&i, &j), &v) in lanes.iter().zip(&from).zip(&input) {
                if v != Undef {
                    dst.push(i);
                    src.push(j);
                    vals.push(v);
                }
            }
            let mut r = self.gather(&dst, &src, &vals)?;
            if !zeros.is_empty() {
                let flag = self.predicate(&zeros)?;
                let zero = self.imm(0);
                r = self.select(flag, zero, r);
            }
            for v in &mut input {
                if *v != Undef {
                    *v = Data(r, None);
                }
            }
            for i in zeros {
                input[positions[i].ok_or("invalid shuffle lane")?] = Num(0);
            }
            return Ok(vec![input, flags]);
        }
        if matches!(op, Op::Redux { .. }) {
            let mut r = self.word(lanes, &args[0], false)?;
            if self.count != lanes.len() {
                let mask = self.predicate(lanes)?;
                let zero = self.imm(0);
                r = self.select(mask, r, zero);
            }
            let low = self.imm(63);
            let wave = self.alu(Alu::And, self.tid, low);
            for bit in [1, 2, 4, 8, 16] {
                if bit as usize >= self.width {
                    break;
                }
                let b = self.imm(bit);
                let idx = self.alu(Alu::Xor, wave, b);
                let other = self.b.push(Kind::Permute, &[idx, r]);
                r = self.alu(Alu::Add, r, other);
            }
            result = vec![Data(r, None); lanes.len()];
        }
        Ok(vec![result])
    }

    fn dynamic_alu(
        &mut self,
        lanes: &[usize],
        args: &[Vec<Cell>],
        op: Alu,
        t: Type,
        signed: bool,
    ) -> Result<Cell> {
        if t == Type::I32 && op == Alu::MulHi {
            let x = self.word(lanes, &args[0], false)?;
            let y = self.word(lanes, &args[1], false)?;
            return Ok(Data(self.mul_high(x, y, signed), None));
        }
        if t == Type::I32 && matches!(op, Alu::Div | Alu::Rem) {
            let x = self.word(lanes, &args[0], false)?;
            let y = self.word(lanes, &args[1], false)?;
            return Ok(Data(self.div_rem(op, x, y, signed), None));
        }
        if op == Alu::Bfi && matches!(t, Type::I32 | Type::I64) {
            return self.insert_field(lanes, args, t == Type::I64);
        }
        if t == Type::I32 && matches!(op, Alu::BmskClamp | Alu::BmskWrap) {
            let mut start = self.word(lanes, &args[0], false)?;
            let mut n = self.word(lanes, &args[1], false)?;
            if op == Alu::BmskWrap {
                let bits = self.imm(31);
                start = self.alu(Alu::And, start, bits);
                n = self.alu(Alu::And, n, bits);
            }
            let one = self.imm(1);
            let pow = self.shift_word(Alu::Shl, one, n, false, 32);
            let mask = self.alu(Alu::Sub, pow, one);
            return Ok(Data(
                self.shift_word(Alu::Shl, mask, start, false, 32),
                None,
            ));
        }
        if t == Type::I64 && op == Alu::Neg {
            return self.dynamic_alu(
                lanes,
                &[vec![Num(0); lanes.len()], args[0].clone()],
                Alu::Sub,
                t,
                false,
            );
        }
        if t == Type::I64 && op == Alu::Mad {
            let m = self.dynamic_alu(lanes, &args[..2], Alu::Mul, t, signed)?;
            return self.dynamic_alu(
                lanes,
                &[vec![m; lanes.len()], args[2].clone()],
                Alu::Add,
                t,
                signed,
            );
        }
        if t == Type::I64 && !signed && matches!(op, Alu::Div | Alu::Rem) {
            let x = self.pair_words(lanes, &args[0])?;
            let y = self.pair_words(lanes, &args[1])?;
            return self.div_rem_pair(op, x, y);
        }
        if t == Type::I32 && op == Alu::Brev {
            let v = self.word(lanes, &args[0], false)?;
            return Ok(Data(self.reverse(v), None));
        }
        if matches!(op, Alu::Shl | Alu::Shr)
            && let Type::Scalar(s @ (Scalar::I8 | Scalar::I16 | Scalar::I32)) = t
        {
            let v = self.word(lanes, &args[0], false)?;
            let n = self.word(lanes, &args[1], false)?;
            return Ok(Data(self.shift_word(op, v, n, signed, s.bits()), None));
        }
        if t == Type::I64
            && matches!(op, Alu::Shl | Alu::Shr)
            && args[1].iter().all(|&v| v == args[1][0])
        {
            let a = self.pair_words(lanes, &args[0])?;
            return Ok(self.shift_pair(op, a, args[1][0].number()?, signed));
        }
        if t == Type::I64 && op == Alu::Not {
            let [x, y] = self.pair_words(lanes, &args[0])?;
            let bits = self.imm(u32::MAX);
            return Ok(Data(
                self.alu(Alu::Xor, x, bits),
                Some(self.alu(Alu::Xor, y, bits)),
            ));
        }
        if t == Type::I64 && matches!(op, Alu::Min | Alu::Max) {
            let x = self.pair_words(lanes, &args[0])?;
            let y = self.pair_words(lanes, &args[1])?;
            let p = self.pair_cmp(if op == Alu::Min { Cmp::Lt } else { Cmp::Gt }, signed, x, y)?;
            return Ok(Data(
                self.select(p, x[0], y[0]),
                Some(self.select(p, x[1], y[1])),
            ));
        }
        if let Type::Scalar(s @ (Scalar::I8 | Scalar::I16)) = t
            && matches!(
                op,
                Alu::And
                    | Alu::Or
                    | Alu::Xor
                    | Alu::Add
                    | Alu::Sub
                    | Alu::Mul
                    | Alu::Min
                    | Alu::Max
                    | Alu::Abs
                    | Alu::Neg
                    | Alu::Not
            )
        {
            let a = self.word(lanes, &args[0], false)?;
            let a = self.extend(a, s.bits(), signed);
            let reg = if op == Alu::Not {
                let bits = self.imm(u32::MAX);
                self.alu(Alu::Xor, a, bits)
            } else if matches!(op, Alu::Abs | Alu::Neg) {
                let z = self.imm(0);
                let n = self.alu(Alu::Sub, z, a);
                if op == Alu::Neg {
                    n
                } else {
                    let p = self.b.push(Kind::Compare(Cmp::Lt, true), &[a, z]);
                    self.select(p, n, a)
                }
            } else {
                let b = self.word(lanes, &args[1], false)?;
                let b = self.extend(b, s.bits(), signed);
                if matches!(op, Alu::Min | Alu::Max) {
                    let cmp = if op == Alu::Min { Cmp::Lt } else { Cmp::Gt };
                    let p = self.b.push(Kind::Compare(cmp, signed), &[a, b]);
                    self.select(p, a, b)
                } else {
                    self.alu(op, a, b)
                }
            };
            return Ok(Data(self.extend(reg, s.bits(), false), None));
        }
        if t == Type::I64 && op == Alu::Mul {
            for (x, y) in [(0, 1), (1, 0)] {
                if !self.spec.runtime
                    && args[y].iter().all(|v| *v == Num(4))
                    && let Data(r, Some(hi)) = args[x][0]
                    && args[x].iter().all(|&v| v == args[x][0])
                    && matches!(self.b.steps[hi].kind, Kind::Literal(0))
                {
                    return Ok(Cell::Scaled(r));
                }
            }
            // Only a proven constant across the whole operand qualifies.
            // A register initialized to a literal can change at a loop latch.
            if self.b.operands == super::OperandPolicy::Words {
                for (value, factor) in [(0, 1), (1, 0)] {
                    if let Some(&Num(n)) = args[factor].first()
                        && n.is_power_of_two()
                        && args[factor].iter().all(|v| *v == Num(n))
                    {
                        let pair = self.pair_words(lanes, &args[value])?;
                        return Ok(self.shift_pair(
                            Alu::Shl,
                            pair,
                            u64::from(n.trailing_zeros()),
                            false,
                        ));
                    }
                }
            }
            let [x, xh] = self.pair_words(lanes, &args[0])?;
            let [y, yh] = self.pair_words(lanes, &args[1])?;
            let lo = self.alu(Alu::Mul, x, y);
            let carry = self.mul_high(x, y, false);
            let first = self.alu(Alu::Mul, xh, y);
            let second = self.alu(Alu::Mul, x, yh);
            let cross = self.alu(Alu::Add, first, second);
            let hi = self.alu(Alu::Add, carry, cross);
            return Ok(Data(lo, Some(hi)));
        }
        if t == Type::I64 && op == Alu::Add {
            for (p, x) in [(0, 1), (1, 0)] {
                if let Cell::BytePtr(slot, lo, hi) = args[p][0]
                    && args[p].iter().all(|v| *v == args[p][0])
                    && args[x]
                        .iter()
                        .all(|v| matches!(v, Num(_) | Data(_, Some(_))))
                {
                    let Data(l, Some(h)) = self.dynamic_alu(
                        lanes,
                        &[vec![Data(lo, Some(hi)); lanes.len()], args[x].clone()],
                        Alu::Add,
                        Type::I64,
                        false,
                    )?
                    else {
                        return Err("invalid offset displacement".into());
                    };
                    return Ok(Cell::BytePtr(slot, l, h));
                }
                if let Global(slot, _) = args[p][0]
                    && args[x]
                        .iter()
                        .all(|v| matches!(v, Num(_) | Data(_, Some(_))))
                {
                    let bias = args[p]
                        .iter()
                        .map(|v| match v {
                            Global(s, off) if *s == slot => Ok(Num(*off)),
                            _ => Err("mixed pointer provenance"),
                        })
                        .collect::<std::result::Result<Vec<_>, _>>()?;
                    let Data(lo, Some(hi)) = self.dynamic_alu(
                        lanes,
                        &[bias, args[x].clone()],
                        Alu::Add,
                        Type::I64,
                        false,
                    )?
                    else {
                        return Err("invalid offset pair".into());
                    };
                    return Ok(Cell::BytePtr(slot, lo, hi));
                }
            }
        }
        if t == Type::I64 && matches!(op, Alu::Add | Alu::Sub | Alu::Xor | Alu::Or | Alu::And) {
            let x = self.word(lanes, &args[0], false)?;
            let y = self.word(lanes, &args[1], false)?;
            let lo = self.alu(op, x, y);
            let xh = self.word(lanes, &args[0], true)?;
            let yh = self.word(lanes, &args[1], true)?;
            let high = self.alu(op, xh, yh);
            let hi = match op {
                Alu::Add => {
                    let carry = self.cmp(Cmp::Lt, lo, x);
                    self.alu(op, high, carry)
                }
                Alu::Sub => {
                    let borrow = self.cmp(Cmp::Lt, x, y);
                    self.alu(op, high, borrow)
                }
                _ => high,
            };
            return Ok(Data(lo, Some(hi)));
        }
        if t == Type::Scalar(Scalar::F32)
            && matches!(op, Alu::Min | Alu::Max | Alu::MinNan | Alu::MaxNan)
        {
            let x = self.word(lanes, &args[0], false)?;
            let y = self.word(lanes, &args[1], false)?;
            return Ok(Data(self.float_minmax(op, x, y), None));
        }
        if t == Type::I32 && op == Alu::Abs {
            let x = self.word(lanes, &args[0], false)?;
            if !signed {
                return Ok(Data(x, None));
            }
            let z = self.imm(0);
            let n = self.alu(Alu::Sub, z, x);
            let p = self.b.push(Kind::Compare(Cmp::Lt, true), &[x, z]);
            return Ok(Data(self.select(p, n, x), None));
        }
        if t == Type::Scalar(Scalar::F32)
            && matches!(op, Alu::Abs | Alu::Sqrt | Alu::Rsqrt | Alu::Ex2 | Alu::Lg2)
        {
            let x = self.word(lanes, &args[0], false)?;
            return self.float_unary(op, x);
        }
        if t == Type::Scalar(Scalar::F32) && matches!(op, Alu::Sin | Alu::Cos) {
            let x = self.word(lanes, &args[0], false)?;
            return self.trig(lanes, x, op);
        }
        if t == Type::Scalar(Scalar::F32) && op == Alu::CopySign {
            let sign = self.word(lanes, &args[0], false)?;
            let value = self.word(lanes, &args[1], false)?;
            let mask = self.imm(1 << 31);
            let low = self.imm(0x7fff_ffff);
            let sign = self.alu(Alu::And, sign, mask);
            let value = self.alu(Alu::And, value, low);
            return Ok(Data(self.alu(Alu::Or, value, sign), None));
        }
        if t == Type::Scalar(Scalar::F32) && op == Alu::Div {
            let x = self.word(lanes, &args[0], false)?;
            let y = self.word(lanes, &args[1], false)?;
            return Ok(Data(self.div_f32(x, y), None));
        }
        if t == Type::Scalar(Scalar::F32) && op == Alu::Sub {
            let x = self.word(lanes, &args[0], false)?;
            let y = self.word(lanes, &args[1], false)?;
            let sign = self.imm(1 << 31);
            let neg = self.alu(Alu::Xor, y, sign);
            return Ok(Data(
                self.b.push(Kind::Binary(Alu::Add, true), &[x, neg]),
                None,
            ));
        }
        if t == Type::Scalar(Scalar::F64)
            && matches!(
                op,
                Alu::Div | Alu::Min | Alu::Max | Alu::MinNan | Alu::MaxNan
            )
        {
            let a = self.pair_words(lanes, &args[0])?;
            let b = self.pair_words(lanes, &args[1])?;
            return if op == Alu::Div {
                self.div_f64(a, b)
            } else {
                self.double_minmax(op, a, b)
            };
        }
        if t == Type::Scalar(Scalar::F64) && matches!(op, Alu::Abs | Alu::Neg | Alu::Sub) {
            let j = usize::from(op == Alu::Sub);
            let low = self.word(lanes, &args[j], false)?;
            let high = self.word(lanes, &args[j], true)?;
            let hi = if op == Alu::Abs {
                let mask = self.imm(0x7fff_ffff);
                self.alu(Alu::And, high, mask)
            } else {
                let sign = self.imm(1 << 31);
                self.alu(Alu::Xor, high, sign)
            };
            if op != Alu::Sub {
                return Ok(Data(low, Some(hi)));
            }
            let x = self.word(lanes, &args[0], false)?;
            let xh = self.word(lanes, &args[0], true)?;
            let a = self.b.push(Kind::Pair, &[x, xh]);
            let b = self.b.push(Kind::Pair, &[low, hi]);
            let r = self.b.push(Kind::Double(Alu::Add), &[a, b]);
            return Ok(Data(r, Some(self.b.push(Kind::High, &[r]))));
        }
        if t == Type::Scalar(Scalar::F64) && matches!(op, Alu::Add | Alu::Mul | Alu::Fma) {
            let mut regs = vec![];
            for v in args {
                let lo = self.word(lanes, v, false)?;
                let hi = self.word(lanes, v, true)?;
                regs.push(self.b.push(Kind::Pair, &[lo, hi]));
            }
            let low = self.b.push(Kind::Double(op), &regs);
            let high = self.b.push(Kind::High, &[low]);
            return Ok(Data(low, Some(high)));
        }
        if t == Type::Scalar(Scalar::F64) && matches!(op, Alu::Sqrt | Alu::Rsqrt) {
            let pair = self.pair_words(lanes, &args[0])?;
            if op == Alu::Sqrt {
                return self.sqrt_f64(pair);
            }
            let src = self.b.push(Kind::Pair, &pair);
            let lo = self.b.push(Kind::Unary(amd_isa::UnaryOp::RsqrtF64), &[src]);
            let hi = self.b.push(Kind::High, &[lo]);
            return Ok(Data(lo, Some(hi)));
        }
        if !super::word(t) {
            return Err("unsupported wide ALU".into());
        }
        let mut values = vec![];
        for v in args {
            let value = if let Num(n) = v[0]
                && v.iter().all(|c| *c == v[0])
            {
                super::Value::Constant(n)
            } else {
                super::Value::Word(self.word(lanes, v, false)?, super::Index::Other)
            };
            values.push(value);
        }
        let r = self.b.arithmetic(op, signed, t, &values)?;
        Ok(Data(self.b.reg(r)?, None))
    }

    // Load each word at the issue point. Only the matching wait publishes
    // it to the shared address map. Group order belongs to each logical lane.
    fn copy(
        &mut self,
        lanes: &[usize],
        args: &[Vec<Cell>],
        size: usize,
        source: kir::ir::CopySource,
    ) -> Result<()> {
        use kir::ir::CopySource;
        let mut reads = vec![];
        for (pos, dst) in args[0].iter().enumerate() {
            let dest = dst.number()?;
            let n = match source {
                CopySource::Full => size as u64,
                CopySource::Size => args[2][pos].number()?,
                CopySource::Ignore => {
                    if args[2][pos].number()? != 0 {
                        0
                    } else {
                        size as u64
                    }
                }
            };
            if n > size as u64
                || n % 4 != 0
                || !dest.is_multiple_of(size as u64)
                || dest > self.spec.shared as u64
                || dest as usize + size > self.spec.shared
            {
                return Err("invalid async copy range".into());
            }
            if n > 0 && !matches!(args[1][pos],Global(_,off) if off.is_multiple_of(size as u64)) {
                return Err("invalid async copy source".into());
            }
            reads.push((dest as usize, n as usize));
        }
        for word in (0..size).step_by(4) {
            let mut active = vec![];
            let mut pointers = vec![];
            for (p, &lane) in lanes.iter().enumerate() {
                if word < reads[p].1 {
                    let Global(s, off) = args[1][p] else {
                        return Err("invalid copy address".into());
                    };
                    pointers.push(Global(
                        s,
                        off.checked_add(word as u64).ok_or("copy overflow")?,
                    ));
                    active.push(lane)
                }
            }
            let v = if active.is_empty() {
                Num(0)
            } else {
                self.global(&active, &pointers, None, 1)?
            };
            for (&lane, &(dest, n)) in lanes.iter().zip(&reads) {
                if !self.pending_words.insert((lane / self.width, dest + word)) {
                    return Err("overlapping async copies".into());
                }
                self.copies[lane]
                    .open
                    .push((dest + word, if word < n { v } else { Num(0) }));
            }
        }
        Ok(())
    }

    fn issue(&mut self, k: &Kernel, lanes: &[usize], i: &Inst) -> Result<()> {
        let mut args = i
            .args
            .iter()
            .map(|&id| {
                lanes
                    .iter()
                    .map(|&lane| self.get(id, lane))
                    .collect::<Result<Vec<_>>>()
            })
            .collect::<Result<Vec<_>>>()?;
        // A tail lane can compare a missing element, then discard the
        // resulting predicate with a valid absorbing true/false operand.
        if self.spec.runtime
            && args.len() == 2
            && args
                .iter()
                .flatten()
                .any(|v| matches!(v, Cell::MaybeWord(..)))
        {
            if let Op::Cmp {
                kind: kind @ (Cmp::Eq | Cmp::Ne),
                ..
            } = i.op
                && self.types[&i.args[0]] == Type::I32
                && k.blocks.iter().all(|block| {
                    let id = i.results[0].id;
                    match &block.term {
                        Terminator::Cond { pred, yes, no }
                            if *pred == id || yes.args.contains(&id) || no.args.contains(&id) =>
                        {
                            false
                        }
                        Terminator::Branch(e) if e.args.contains(&id) => false,
                        _ => true,
                    }
                })
            {
                let [x, xf] = self.nullable_word(lanes, &args[0])?;
                let [y, yf] = self.nullable_word(lanes, &args[1])?;
                let result = self.cmp(kind, x, y);
                let invalid = self.alu(Alu::Or, xf, yf);
                for &l in lanes {
                    self.put(i.results[0].id, l, Cell::MaybeWord(result, invalid))?;
                }
                return Ok(());
            }
            if let Op::Alu {
                kind: kind @ (Alu::Or | Alu::And),
                ..
            } = i.op
                && i.results[0].ty == Type::PRED
            {
                let [x, xf] = self.nullable_word(lanes, &args[0])?;
                let [y, yf] = self.nullable_word(lanes, &args[1])?;
                let absorb = self.imm(u32::from(kind == Alu::Or));
                let x_needed = self.cmp(Cmp::Ne, y, absorb);
                let y_needed = self.cmp(Cmp::Ne, x, absorb);
                let a = self.alu(Alu::And, x_needed, xf);
                let b = self.alu(Alu::And, y_needed, yf);
                let missing = self.alu(Alu::And, xf, yf);
                let bad = self.alu(Alu::Or, a, b);
                let bad = self.alu(Alu::Or, bad, missing);
                self.runtime_fault(lanes, bad)?;
                let result = self.alu(kind, x, y);
                for &l in lanes {
                    self.put(i.results[0].id, l, Data(result, None))?;
                }
                return Ok(());
            }
        }
        // A best-so-far result may stay undefined on some loop
        // iterations. Check validity only on lanes consuming it.
        for col in &mut args {
            if col.iter().any(|v| matches!(v, Cell::MaybeWord(..))) {
                let flags = col
                    .iter_mut()
                    .map(|v| {
                        if let Cell::MaybeWord(r, invalid) = *v {
                            *v = Data(r, None);
                            Data(invalid, None)
                        } else {
                            Num(0)
                        }
                    })
                    .collect::<Vec<_>>();
                let mut failed = self.word(lanes, &flags, false)?;
                if let Some(active) = self.mem_predicate(lanes)? {
                    failed = self.alu(Alu::And, failed, active);
                }
                self.fault = Some(if let Some(prev) = self.fault {
                    self.alu(Alu::Or, prev, failed)
                } else {
                    failed
                });
            }
        }
        let source = i.args.first().map(|id| self.types[id]);
        let ty = i.results.first().map(|r| r.ty);
        if self.b.panel.is_some() {
            if self.panel_issue(lanes, i, &mut args, source)? {
                return Ok(());
            }
        } else if self.spec.runtime && self.runtime_issue(k, lanes, i, &args, source)? {
            return Ok(());
        }
        if self.spec.shared > 65536 && self.stage_transfer(lanes, i, &args, source)? {
            return Ok(());
        }
        if matches!(i.op, Op::Matrix(..))
            || matches!(ty, Some(Type::Fragment(..)))
            || args.iter().flatten().any(|v| matches!(v, Cell::Tile(..)))
        {
            return self.fragment(lanes, i, &args);
        }
        // Pure operations on undefined lane values stay undefined. Select
        // and absorbing predicates may discard a provably unused operand.
        if args.iter().any(|a| a.contains(&Undef))
            && matches!(
                i.op,
                Op::Alu { .. }
                    | Op::Cmp { .. }
                    | Op::Convert { .. }
                    | Op::Bitcast
                    | Op::Pack
                    | Op::Extract(_)
                    | Op::Select
            )
        {
            let mut active = vec![];
            for (p, &lane) in lanes.iter().enumerate() {
                if !args.iter().any(|a| a[p] == Undef) {
                    active.push(lane);
                    continue;
                }
                let value = match i.op {
                    Op::Select => match args[0][p] {
                        Num(0) => args[2][p],
                        Num(_) => args[1][p],
                        Undef => Undef,
                        _ => return Err("unsupported conditional undefined value".into()),
                    },
                    Op::Alu { kind: Alu::Or, .. }
                        if ty == Some(Type::PRED) && args.iter().any(|a| a[p] == Num(1)) =>
                    {
                        Num(1)
                    }
                    Op::Alu { kind: Alu::And, .. }
                        if ty == Some(Type::PRED) && args.iter().any(|a| a[p] == Num(0)) =>
                    {
                        Num(0)
                    }
                    _ => Undef,
                };
                self.put(i.results[0].id, lane, value)?;
            }
            if !active.is_empty() {
                self.issue(k, &active, i)?;
            }
            return Ok(());
        }
        let all_known = args.iter().flatten().all(|v| matches!(v, Num(_)));
        // Equality operates on KIR arena addresses, before relocation to
        // physical GPU VAs. Static module storage changes the arena base.
        if let Op::Cmp {
            kind: cmp @ (Cmp::Eq | Cmp::Ne),
            ..
        } = i.op
            && source == Some(Type::I64)
            && k.data.is_empty()
            && args.iter().flatten().any(|v| matches!(v, Global(..)))
            && args
                .iter()
                .flatten()
                .all(|v| matches!(v, Global(..) | Num(_)))
        {
            let raw = |v: Cell| -> Result<u64> {
                if let Global(s, off) = v {
                    let &(base, _) = self
                        .spec
                        .regions
                        .get(usize::from(s - 4) / 2)
                        .ok_or("missing pointer binding")?;
                    Ok((base as u64).wrapping_add(off))
                } else {
                    v.number()
                }
            };
            let flags = args[0]
                .iter()
                .zip(&args[1])
                .map(|(&x, &y)| Ok(Num(u64::from((raw(x)? == raw(y)?) == (cmp == Cmp::Eq)))))
                .collect::<Result<Vec<_>>>()?;
            for (&lane, flag) in lanes.iter().zip(flags) {
                self.put(i.results[0].id, lane, flag)?;
            }
            return Ok(());
        }
        // Only values derived entirely from launch geometry, scalar arguments
        // and constants may participate. A global load always yields Data.
        if all_known
            && matches!(i.op, Op::Alu { .. } | Op::Convert { .. } | Op::Cmp { .. })
            && matches!(ty, Some(Type::Scalar(_)))
            && args.len() <= 4
        {
            let types = i.args.iter().map(|id| self.types[id]).collect::<Vec<_>>();
            let mut raw = [0; 4];
            for (pos, &lane) in lanes.iter().enumerate() {
                for (slot, arg) in raw.iter_mut().zip(&args) {
                    *slot = arg[pos].number()?;
                }
                let n = kir::interp::fold_scalar(i, &types, &raw[..args.len()])
                    .ok_or("unsupported constant expression")?;
                self.put(i.results[0].id, lane, Num(n))?;
            }
            return Ok(());
        }
        if self.spec.paired && self.merge_conditional(k, i, lanes, &args)? {
            return Ok(());
        }
        let mut output = vec![];
        match (&i.op, ty) {
            (
                Op::Alu {
                    kind: kind @ (Alu::Clz | Alu::Popc | Alu::Bfind | Alu::BfindShift),
                    signed,
                    ..
                },
                Some(Type::I32),
            ) if source == Some(Type::I32) => {
                let x = self.word(lanes, &args[0], false)?;
                let v = self.bit_count(*kind, x, *signed);
                output.push(vec![Data(v, None); lanes.len()]);
            }
            (
                Op::Alu {
                    kind: kind @ (Alu::Clz | Alu::Popc),
                    ..
                },
                Some(Type::I32),
            ) if source == Some(Type::I64) => {
                let [lo, hi] = self.pair_words(lanes, &args[0])?;
                let lower = self.bit_count(*kind, lo, false);
                let upper = self.bit_count(*kind, hi, false);
                let total = self.alu(Alu::Add, lower, upper);
                let result = if *kind == Alu::Clz {
                    let zero = self.imm(0);
                    let empty = self.cmp(Cmp::Eq, hi, zero);
                    self.select(empty, total, upper)
                } else {
                    total
                };
                output.push(vec![Data(result, None); lanes.len()]);
            }
            (
                Op::Alu {
                    kind: Alu::Add,
                    float:
                        Float {
                            round: kir::ir::Rounding::Rz,
                            ftz: false,
                            sat: false,
                        },
                    ..
                },
                Some(Type::Scalar(Scalar::F32)),
            ) => {
                let x = self.word(lanes, &args[0], false)?;
                let y = self.word(lanes, &args[1], false)?;
                let v = self.add_rz(x, y);
                output.push(vec![Data(v, None); lanes.len()]);
            }
            (
                Op::Alu {
                    kind: kind @ (Alu::Div | Alu::Ex2),
                    float:
                        Float {
                            round: kir::ir::Rounding::Rne,
                            ftz: true,
                            sat: false,
                        },
                    ..
                },
                Some(Type::Scalar(s)),
            ) if s.is_float() => {
                let v = self.ftz_alu(*kind, s, lanes, &args)?;
                output.push(vec![v; lanes.len()]);
            }
            (
                Op::Alu {
                    kind: kind @ (Alu::Fma | Alu::Add | Alu::Mul),
                    float,
                    ..
                },
                Some(Type::Vector(2, Scalar::F16)),
            ) if *float == Float::default() => {
                let v = self.packed_half(*kind, lanes, &args)?;
                output.push(vec![v; lanes.len()]);
            }
            (
                Op::Alu {
                    kind: Alu::Fma,
                    float:
                        Float {
                            round: kir::ir::Rounding::Rm,
                            ftz: false,
                            sat: false,
                        },
                    ..
                },
                Some(Type::Scalar(Scalar::F32)),
            ) => {
                let x = self.word(lanes, &args[0], false)?;
                let y = self.word(lanes, &args[1], false)?;
                let z = self.word(lanes, &args[2], false)?;
                let v = self.fma_down(x, y, z)?;
                output.push(vec![Data(v, None); lanes.len()]);
            }
            (Op::Trap, None)
                if !self.spec.serial && self.spec.log.is_none() && self.condition.is_some() =>
            {
                let active = self.mem_predicate(lanes)?.ok_or("unconditional trap")?;
                self.fault = Some(if let Some(prev) = self.fault {
                    self.alu(Alu::Or, prev, active)
                } else {
                    active
                });
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    signed: false,
                    memory,
                },
                Some(Type::I32),
            ) if self.spec.log.is_some() && *memory == Memory::default() => {
                let base = self.spec.log.ok_or("missing log")?;
                let ptr = self.spec.image(Space::Global, base as u64)?;
                if args[0].iter().any(|&v| v != ptr)
                    || args[1].iter().any(|&v| v != Num(1))
                    || self.records + lanes.len() > 1024
                {
                    return Err("unsupported printf reservation".into());
                }
                // Assign disjoint record slots in issue order. Only the
                // isolated host observes the count after the launch.
                output.push(
                    (self.records..self.records + lanes.len())
                        .map(|r| Num(r as u64))
                        .collect(),
                );
                self.records += lanes.len();
            }
            (Op::Convert { .. }, Some(Type::Scalar(dest)))
                if args[0].iter().any(|v| matches!(v, Data(..))) =>
            {
                let val = self.convert(
                    lanes,
                    &args[0],
                    &i.op,
                    source.ok_or("conversion source")?,
                    dest,
                )?;
                output.push(vec![val; lanes.len()]);
            }
            (Op::Sample(kind), Some(_)) => {
                let v = self.sample(lanes, *kind, &args)?;
                output.push(vec![v; lanes.len()]);
            }
            (Op::SurfaceAddress(bytes), Some(_)) => {
                output.push(self.surface(lanes, *bytes, &args)?);
            }
            (
                Op::Fence(Memory {
                    scope: Scope::Gpu,
                    order: kir::ir::Ordering::Sc,
                }),
                None,
            ) if self.spec.serial => self.fence(lanes)?,
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Inc,
                    signed: false,
                    memory,
                },
                Some(Type::I32),
            ) if self.spec.serial && *memory == Memory::default() => {
                output.push(vec![self.issue_ticket(&args)?]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order: kir::ir::Ordering::Relaxed | kir::ir::Ordering::Acquire,
                        },
                    ..
                },
                Some(Type::I32),
            ) if source == Some(Type::Ptr(Space::Generic))
                && self.direct
                && all_known
                && self.spec.groups() == 1
                && !self.spec.serial
                && self.condition.is_none()
                && args[0].iter().all(|v| *v == args[0][0]) =>
            {
                // Serialize a batch of constant increments in lane order.
                // All participants must name the same initialized LDS word.
                // Keep one physical owner between complete CTA barriers.
                let offset = kir::interp::cast_address(
                    Type::Ptr(Space::Generic),
                    Type::Ptr(Space::Shared),
                    args[0][0].number()?,
                )
                .map_err(|e| e.to_string())?;
                let ptr = [Num(offset)];
                let owner = &lanes[..1];
                let mut next = self
                    .known_shared(owner, &ptr, 4)
                    .ok_or("missing shared counter initializer")?[0]
                    .number()? as u32;
                let mut prior = Vec::with_capacity(lanes.len());
                for delta in &args[1] {
                    prior.push(Num(u64::from(next)));
                    next = next.wrapping_add(delta.number()? as u32);
                }
                self.direct_shared(owner, &ptr, None, Type::I32)?;
                self.direct_shared(owner, &ptr, Some(&[Num(u64::from(next))]), Type::I32)?;
                self.b.push(Kind::SharedSync, &[]);
                output.push(prior);
            }
            (
                Op::Fence(Memory {
                    scope: Scope::Cta,
                    order: kir::ir::Ordering::Sc,
                }),
                None,
            ) if self.direct
                && self.spec.groups() == 1
                && !self.spec.serial
                && self.condition.is_none() =>
            {
                // The linearized physical CTA can issue a stronger full
                // barrier. Do not clear any logical ownership records.
                self.b.exclusive = true;
                self.b.push(Kind::SharedSync, &[]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order: kir::ir::Ordering::Relaxed,
                        },
                    ..
                },
                Some(Type::I32),
            ) if source == Some(Type::Ptr(Space::Shared)) => {
                if self.width == 1
                    && !self.spec.serial
                    && self.condition.is_none()
                    && all_known
                    && let Some(old) = self.known_shared(lanes, &args[0], 4)
                {
                    // Single-thread CTA. The previous bytes and increment are
                    // launch constants, and no peer can observe the update.
                    let next = old
                        .iter()
                        .zip(&args[1])
                        .map(|(x, y)| {
                            Ok(Num(u64::from(
                                (x.number()? as u32).wrapping_add(y.number()? as u32),
                            )))
                        })
                        .collect::<Result<Vec<_>>>()?;
                    self.direct_shared(lanes, &args[0], None, Type::I32)?;
                    self.direct_shared(lanes, &args[0], Some(&next), Type::I32)?;
                    for (&lane, v) in lanes.iter().zip(old) {
                        self.put(i.results[0].id, lane, v)?;
                    }
                    return Ok(());
                }
                let old = self.shared_add(lanes, &args)?;
                output.push(vec![old; lanes.len()]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Exch,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order: kir::ir::Ordering::Relaxed,
                        },
                    ..
                },
                Some(Type::I32),
            ) if source == Some(Type::Ptr(Space::Shared)) && self.direct && !self.spec.serial => {
                if self.spec.profile.is_some()
                    && self.condition.is_none()
                    && all_known
                    && args[0].iter().all(|v| *v == args[0][0])
                    && args[1].iter().all(|v| *v == args[1][0])
                {
                    let id = i.results[0].id;
                    if k.blocks.iter().all(|b| {
                        !b.insts.iter().any(|op| op.args.contains(&id))
                            && match &b.term {
                                Terminator::Branch(e) => !e.args.contains(&id),
                                Terminator::Cond { pred, yes, no } => {
                                    *pred != id && !yes.args.contains(&id) && !no.args.contains(&id)
                                }
                                _ => true,
                            }
                    }) {
                        self.direct_shared(
                            &lanes[..1],
                            &args[0][..1],
                            Some(&args[1][..1]),
                            Type::I32,
                        )?;
                        return Ok(());
                    }
                }
                // Byte-level ownership is checked by both transfers. Reject
                // conflicting peers even if they store identical values.
                let old = self.direct_shared(lanes, &args[0], None, Type::I32)?;
                self.direct_shared(lanes, &args[0], Some(&args[1]), Type::I32)?;
                output.push(vec![old; lanes.len()]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    memory:
                        Memory {
                            scope: Scope::Cta,
                            order: kir::ir::Ordering::Relaxed,
                        },
                    ..
                },
                Some(t @ Type::Scalar(Scalar::F64)),
            ) if source == Some(Type::Ptr(Space::Shared)) && self.direct && !self.spec.serial => {
                let old = self.direct_shared(lanes, &args[0], None, t)?;
                let prior = vec![old; lanes.len()];
                let sum =
                    self.dynamic_alu(lanes, &[prior.clone(), args[1].clone()], Alu::Add, t, false)?;
                self.direct_shared(lanes, &args[0], Some(&vec![sum; lanes.len()]), t)?;
                output.push(prior);
            }
            // Only isolated launches with lane-private global writes qualify.
            // global() tracks ownership for the entire grid, even across CTA
            // barriers. No device or host observer may race the dispatch.
            (
                Op::Fence(Memory {
                    scope: Scope::Sys,
                    order: kir::ir::Ordering::Sc,
                }),
                None,
            ) if !self.spec.serial => {
                self.b.exclusive = true;
            }
            (
                Op::Load(Memory {
                    scope: Scope::Gpu,
                    order: kir::ir::Ordering::Acquire,
                })
                | Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    memory:
                        Memory {
                            scope: Scope::Gpu,
                            order: kir::ir::Ordering::Release,
                        },
                    ..
                },
                Some(Type::I32),
            ) if source == Some(Type::Ptr(Space::Generic))
                && lanes == [0]
                && !self.spec.serial
                && self.spec.environment_word(args[0][0]).is_some() =>
            {
                let p = [self
                    .spec
                    .environment_word(args[0][0])
                    .ok_or("unbound sync word")?];
                self.b.exclusive = true;
                let old = self.global(lanes, &p, None, 1)?;
                if let Some(increment) = args.get(1) {
                    let add = self.dynamic_alu(
                        lanes,
                        &[vec![old], increment.clone()],
                        Alu::Add,
                        Type::I32,
                        false,
                    )?;
                    self.global(lanes, &p, Some(&[add]), 1)?;
                }
                output.push(vec![old]);
            }
            (
                Op::Load(Memory {
                    scope: Scope::Sys,
                    order: kir::ir::Ordering::Acquire,
                }),
                Some(Type::I32),
            ) if !self.spec.serial
                && self.condition.is_none()
                && args[0].iter().all(|v| matches!(v, Global(..))) =>
            {
                self.b.exclusive = true;
                let old = self.global(lanes, &args[0], None, 1)?;
                for (&lane, &p) in lanes.iter().zip(&args[0]) {
                    self.acquired.insert(lane, (p, old));
                }
                output.push(vec![old; lanes.len()]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Cas,
                    memory:
                        Memory {
                            scope: Scope::Sys | Scope::Gpu,
                            order: kir::ir::Ordering::Acquire | kir::ir::Ordering::Relaxed,
                        },
                    ..
                },
                Some(Type::I32),
            ) if !self.spec.serial
                && lanes.iter().enumerate().all(|(j, lane)| {
                    self.acquired.get(lane) == Some(&(args[0][j], args[1][j]))
                }) =>
            {
                // A stale expected value would require the real retry loop.
                // No intervening store, alias or peer writer is permitted.
                self.b.exclusive = true;
                self.global(lanes, &args[0], Some(&args[2]), 1)?;
                output.push(args[1].clone());
            }
            (
                Op::Atomic {
                    kind: kind @ (kir::ir::Atomic::Add | kir::ir::Atomic::Max),
                    signed,
                    memory,
                },
                Some(Type::I32),
            ) if self.masked_warp(lanes)
                && *memory == Memory::default()
                && source == Some(Type::Ptr(Space::Global)) =>
            {
                let old = self.elected_update(lanes, args, *kind, *signed)?;
                output.push(vec![old; lanes.len()]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    memory,
                    ..
                },
                Some(t @ (Type::I32 | Type::I64 | Type::Scalar(Scalar::F32 | Scalar::F64))),
            ) if !self.spec.serial
                && args[0].iter().all(|v| matches!(v, Global(..)))
                && (*memory == Memory::default()
                    || matches!(
                        memory,
                        Memory {
                            scope: Scope::Sys,
                            order: kir::ir::Ordering::Acquire | kir::ir::Ordering::Relaxed
                        }
                    )) =>
            {
                self.b.exclusive = true;
                if *memory == Memory::default() && self.combine_final_add(k, i, t, lanes, &args)? {
                    return Ok(());
                }
                let old = self.global(lanes, &args[0], None, words(t)?)?;
                let prior = vec![old; lanes.len()];
                let sum =
                    self.dynamic_alu(lanes, &[prior.clone(), args[1].clone()], Alu::Add, t, false)?;
                self.global(lanes, &args[0], Some(&vec![sum; lanes.len()]), words(t)?)?;
                // In a single CTA the first ticket must be zero. Check the
                // observed word before using it as a static tile number.
                if lanes == [0]
                    && t == Type::I32
                    && self.condition.is_none()
                    && self.fault.is_none()
                    && self.spec.groups() == 1
                    && self.width > 1
                    && args[1] == [Num(1)]
                    && matches!(args[0][0],Global(s,0) if self.spec.regions.get(usize::from(s-4)/2).is_some_and(|&(_,len)|len==4))
                    && k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                        matches!(
                            i.op,
                            Op::Barrier {
                                kind: Barrier::Or,
                                ..
                            }
                        )
                    })
                {
                    let r = self.word(lanes, &prior, false)?;
                    let zero = self.imm(0);
                    let neq = self.cmp(Cmp::Ne, r, zero);
                    let lane0 = self.predicate(lanes)?;
                    self.fault = Some(self.alu(Alu::And, neq, lane0));
                    output.push(vec![Num(0)]);
                } else {
                    output.push(prior);
                }
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Cas,
                    signed,
                    memory:
                        Memory {
                            scope: Scope::Gpu,
                            order: kir::ir::Ordering::Acquire | kir::ir::Ordering::Release,
                        },
                },
                Some(Type::I32),
            ) if self.count == 1
                && !self.spec.serial
                && (matches!(args[0][0], Global(..)) || self.module_pointer(args[0][0])) =>
            {
                let old = self.isolated_rmw(lanes, &args, kir::ir::Atomic::Cas, *signed)?;
                output.push(vec![old]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    memory:
                        Memory {
                            scope: Scope::Gpu,
                            order: kir::ir::Ordering::Relaxed,
                        },
                    ..
                },
                Some(Type::I32),
            ) if self.count == 1
                && !self.spec.serial
                && self.direct
                && source == Some(Type::Ptr(Space::Generic))
                && matches!(args[0][0], Data(_, Some(_))) =>
            {
                let old = self.generic_object(lanes, args[0][0], None, Type::I32)?;
                let sum = self.dynamic_alu(
                    lanes,
                    &[vec![old], args[1].clone()],
                    Alu::Add,
                    Type::I32,
                    false,
                )?;
                self.generic_object(lanes, args[0][0], Some(&[sum]), Type::I32)?;
                output.push(vec![old]);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    memory:
                        Memory {
                            scope: Scope::Gpu,
                            order: kir::ir::Ordering::Relaxed,
                        },
                    ..
                },
                Some(Type::I32),
            ) if self.count == 1
                && !self.spec.serial
                && self.direct
                && source == Some(Type::Ptr(Space::Generic))
                && matches!(args[0][0], Num(_)) =>
            {
                let offset = kir::interp::cast_address(
                    Type::Ptr(Space::Generic),
                    Type::Ptr(Space::Shared),
                    args[0][0].number()?,
                )
                .map_err(|e| e.to_string())?;
                let ptr = [Num(offset)];
                let old = self.direct_shared(lanes, &ptr, None, Type::I32)?;
                let sum = self.dynamic_alu(
                    lanes,
                    &[vec![old], args[1].clone()],
                    Alu::Add,
                    Type::I32,
                    false,
                )?;
                self.direct_shared(lanes, &ptr, Some(&[sum]), Type::I32)?;
                output.push(vec![old]);
            }
            (
                Op::Atomic {
                    kind,
                    signed,
                    memory:
                        Memory {
                            scope: Scope::Gpu | Scope::Sys,
                            order: kir::ir::Ordering::Relaxed,
                        },
                },
                Some(Type::I32),
            ) if !self.spec.serial
                && args[0]
                    .iter()
                    .all(|v| matches!(v, Global(..)) || self.module_pointer(*v)) =>
            {
                let old = self.isolated_rmw(lanes, &args, *kind, *signed)?;
                output.push(vec![old; lanes.len()]);
            }
            (
                Op::Cmp {
                    kind,
                    signed,
                    ftz: false,
                },
                Some(Type::PRED),
            ) if matches!(source, Some(Type::I64 | Type::Scalar(Scalar::F64))) => {
                let x = self.pair_words(lanes, &args[0])?;
                let y = self.pair_words(lanes, &args[1])?;
                let p = if source == Some(Type::I64) {
                    self.pair_cmp(*kind, *signed, x, y)?
                } else {
                    self.double_cmp(*kind, x, y)?
                };
                output.push(vec![Data(p, None); lanes.len()]);
            }
            (Op::Cmp { kind: Cmp::Ne, .. }, Some(Type::PRED))
                if source == Some(Type::I32)
                    && args[0] == args[1]
                    && args[0].iter().all(|v| matches!(v, Data(..) | Num(_))) =>
            {
                output.push(vec![Num(0); lanes.len()]);
            }
            (Op::Alu { kind: Alu::And, .. }, Some(Type::PRED))
                if args.iter().any(|a| a.iter().all(|v| *v == Num(0))) =>
            {
                output.push(vec![Num(0); lanes.len()]);
            }
            (Op::AsyncCopy { bytes, source }, None) if !self.spec.serial => {
                self.copy(lanes, &args, usize::from(*bytes), *source)?
            }
            (Op::AsyncCommit | Op::AsyncWait(_), None) => {
                let mut rounds = Vec::<(Vec<usize>, Vec<Cell>, Vec<Cell>)>::new();
                for &lane in lanes {
                    let c = &mut self.copies[lane];
                    if !matches!(i.op, Op::AsyncWait(Some(_))) {
                        c.pending.push_back(std::mem::take(&mut c.open))
                    }
                    if let Op::AsyncWait(keep) = i.op {
                        let done = c
                            .pending
                            .len()
                            .saturating_sub(usize::from(keep.unwrap_or(0)));
                        let ready = c.pending.drain(..done).flatten().collect::<Vec<_>>();
                        for (j, (addr, v)) in ready.into_iter().enumerate() {
                            self.pending_words.remove(&(lane / self.width, addr));
                            if self.direct {
                                if rounds.len() == j {
                                    rounds.push(Default::default());
                                }
                                let (ids, dst, src) = &mut rounds[j];
                                ids.push(lane);
                                dst.push(Num(addr as u64));
                                src.push(v);
                                continue;
                            }
                            let group = lane / self.width;
                            self.access((0, group, addr), lane, true)?;
                            self.shared.insert((group, addr), (v, lane));
                        }
                    }
                }
                for (ids, dst, src) in rounds {
                    self.direct_shared(&ids, &dst, Some(&src), Type::I32)?;
                }
            }
            (Op::Load(m) | Op::Store(m), out)
                if *m == Memory::default()
                    || (matches!(i.op, Op::Store(_))
                        && source == Some(Type::Ptr(Space::Global))
                        && m.scope == Scope::Gpu
                        && m.order == kir::ir::Ordering::Volatile
                        && !self.spec.serial
                        && self.spec.groups() == 1
                        && self.condition.is_none()
                        && self.spec.log.is_none()
                        && args[0].iter().all(|v| matches!(v, Global(..))))
                    || (source == Some(Type::Ptr(Space::Shared))
                        && m.scope == Scope::Cta
                        && m.order == kir::ir::Ordering::Volatile)
                    || *m
                        == (Memory {
                            scope: Scope::Cta,
                            ..Memory::default()
                        }) =>
            {
                if m.order == kir::ir::Ordering::Volatile && m.scope == Scope::Gpu {
                    self.b.exclusive = true;
                }
                let data = args.get(1).map(Vec::as_slice);
                let t = out.unwrap_or_else(|| self.types[&i.args[1]]);
                if t == Type::PRED {
                    return Err("predicate memory".into());
                }
                let mut local_offsets = Vec::new();
                let source=if source==Some(Type::Ptr(Space::Generic)) && args[0].iter().all(|v|matches!(v,Num(n) if kir::interp::cast_address(Type::Ptr(Space::Generic),Type::Ptr(Space::Local),*n).is_ok())){
                    for v in &args[0]{local_offsets.push(Num(kir::interp::cast_address(Type::Ptr(Space::Generic),Type::Ptr(Space::Local),v.number()?).map_err(|e|e.to_string())?));}
                    Some(Type::Ptr(Space::Local))
                }else{source};
                let value = match source {
                    Some(Type::Ptr(Space::Param)) if data.is_none() && *m == Memory::default() => {
                        let size = match t {
                            Type::Vector(2, Scalar::I32 | Scalar::F32) => 8,
                            Type::Vector(2, Scalar::I8) => 2,
                            Type::Vector(4, Scalar::I8)
                            | Type::Vector(2, Scalar::I16 | Scalar::F16) => 4,
                            Type::Scalar(v) => v.bits() as usize / 8,
                            Type::Ptr(Space::Global) => 8,
                            _ => return Err("unsupported parameter load".into()),
                        };
                        let mut result = Vec::with_capacity(lanes.len());
                        for ptr in &args[0] {
                            let off =
                                usize::try_from(ptr.number()?).map_err(|_| "parameter offset")?;
                            let end = off.checked_add(size).ok_or("parameter offset overflow")?;
                            if size == 0
                                || size > 8
                                || !k.params.iter().any(|p| {
                                    off >= p.offset as usize && end <= p.offset as usize + p.size
                                })
                            {
                                return Err("unsupported parameter access".into());
                            }
                            if let Some(&v) = self.spec.pointers.get(&off)
                                && size == 8
                                && matches!(t, Type::I64 | Type::Ptr(Space::Global))
                            {
                                result.push(v);
                            } else {
                                if self
                                    .spec
                                    .pointers
                                    .range(off.saturating_sub(7)..end)
                                    .next()
                                    .is_some()
                                {
                                    return Err("partial pointer access".into());
                                }
                                let mut bytes = [0u8; 8];
                                bytes[..size].copy_from_slice(
                                    self.spec.params.get(off..end).ok_or("short parameter")?,
                                );
                                result.push(Num(u64::from_le_bytes(bytes)));
                            }
                        }
                        for (&lane, v) in lanes.iter().zip(result) {
                            self.put(i.results[0].id, lane, v)?;
                        }
                        return Ok(());
                    }
                    Some(Type::Ptr(Space::Local)) if self.private_bytes != 0 => {
                        let ptr = if local_offsets.is_empty() {
                            &args[0]
                        } else {
                            &local_offsets
                        };
                        self.private_access(lanes, ptr, data, t)?
                    }
                    Some(Type::Ptr(Space::Local))
                        if data.is_none()
                            && matches!(
                                t,
                                Type::Scalar(Scalar::I8 | Scalar::I16 | Scalar::F16)
                            ) =>
                    {
                        let bits = if t == Type::Scalar(Scalar::I8) { 8 } else { 16 };
                        let mut parts = Vec::new();
                        let mut shifts = Vec::new();
                        for (p, &lane) in lanes.iter().enumerate() {
                            let off = local_offsets.get(p).unwrap_or(&args[0][p]).number()?;
                            if !off.is_multiple_of(u64::from(bits / 8))
                                || off >= k.layout.local as u64
                            {
                                return Err("invalid subword local read".into());
                            }
                            let key = (lane, off as usize & !3);
                            parts.push(*self.local.get(&key).ok_or("uninitialized local subword")?);
                            shifts.push(8 * (off as u32 & 3));
                        }
                        let mut r = self.word(lanes, &parts, false)?;
                        if shifts.iter().any(|&v| v != 0) {
                            let shift = self.table(lanes, &shifts)?;
                            r = self.alu(Alu::Shr, r, shift);
                        }
                        Data(self.extend(r, bits, false), None)
                    }
                    Some(Type::Ptr(Space::Local)) => {
                        let width = words(t)?;
                        let mut out = Vec::new();
                        for (p, &lane) in lanes.iter().enumerate() {
                            let off = local_offsets.get(p).unwrap_or(&args[0][p]).number()?;
                            if !off.is_multiple_of(4 * width as u64)
                                || off > k.layout.local as u64
                                || off as usize + 4 * width > k.layout.local
                            {
                                return Err("local access outside allocation".into());
                            }
                            if let Some(vals) = data
                                && width == 2
                                && matches!(vals[p], Global(..))
                            {
                                self.local.insert((lane, off as usize), vals[p]);
                                self.local.insert((lane, off as usize + 4), Missing);
                                continue;
                            }
                            for j in 0..width {
                                let key = (lane, off as usize + 4 * j);
                                if let Some(vals) = data {
                                    self.local.insert(key, vals[p].component(j)?);
                                } else {
                                    out.push(
                                        *self.local.get(&key).ok_or("uninitialized local read")?,
                                    );
                                }
                            }
                        }
                        if data.is_some() {
                            return Ok(());
                        }
                        if width == 2
                            && out
                                .as_chunks::<2>()
                                .0
                                .iter()
                                .all(|pair| matches!(pair, [Global(..), Missing]))
                        {
                            for (&lane, pair) in lanes.iter().zip(out.as_chunks::<2>().0) {
                                self.put(i.results[0].id, lane, pair[0])?;
                            }
                            return Ok(());
                        }
                        if width <= 2 && out.iter().all(|v| matches!(v, Num(_))) {
                            for (&lane, words) in lanes.iter().zip(out.chunks_exact(width)) {
                                let n = words[0].number()?
                                    | (words.get(1).copied().unwrap_or(Num(0)).number()? << 32);
                                self.put(i.results[0].id, lane, Num(n))?;
                            }
                            return Ok(());
                        }
                        let mut regs = [0; 4];
                        for (j, reg) in regs.iter_mut().enumerate().take(width) {
                            let column = out
                                .iter()
                                .skip(j)
                                .step_by(width)
                                .copied()
                                .collect::<Vec<_>>();
                            *reg = self.word(lanes, &column, false)?;
                        }
                        Cell::from_words(regs, width)
                    }
                    Some(Type::Ptr(Space::Global)) if self.spec.counter() == Some(args[0][0]) => {
                        self.reset_counter(&args[0], data, t)?;
                        return Ok(());
                    }
                    Some(Type::Ptr(Space::Shared))
                        if self.spec.serial
                            && t == Type::Scalar(Scalar::I8)
                            && m.order == kir::ir::Ordering::Relaxed =>
                    {
                        self.flag_access(lanes, &args[0], data)?
                    }
                    Some(Type::Ptr(Space::Generic))
                        if args[0].iter().all(|v| matches!(v,Num(n) if kir::interp::cast_address(Type::Ptr(Space::Generic),Type::Ptr(Space::Global),*n).is_ok())) =>{
                            let ptr=args[0].iter().map(|p|self.spec.image(Space::Global,p.number()?)).collect::<Result<Vec<_>>>()?;
                            self.global(lanes,&ptr,data,words(t)?)?
                        }
                    Some(Type::Ptr(Space::Generic))
                        if args[0].iter().all(|v| matches!(v, Num(_))) =>
                    {
                        let ptr = args[0]
                            .iter()
                            .map(|p| {
                                kir::interp::cast_address(
                                    Type::Ptr(Space::Generic),
                                    Type::Ptr(Space::Shared),
                                    p.number()?,
                                )
                                .map(Num)
                                .map_err(|e| e.to_string())
                            })
                            .collect::<Result<Vec<_>>>()?;
                        if self.direct {
                            let cell=self.direct_shared(lanes,&ptr,data,t)?;
                            if data.is_none() && matches!(t,Type::I32|Type::I64) && self.condition.is_none() && let Some(known)=self.known_shared(lanes,&ptr,words(t)?*4) {
                                for (&lane,n) in lanes.iter().zip(known){ self.put(i.results[0].id,lane,n)?;}
                                return Ok(());
                            }
                            cell
                        } else {
                            self.shared_access(lanes, &ptr, data, words(t)?)?
                        }
                    }
                    Some(Type::Ptr(Space::Generic)) if self.count==1 && self.direct && matches!(args[0][0],Data(_,Some(_))) => self.generic_object(lanes,args[0][0],data,t)?,
                    Some(Type::Ptr(Space::Global | Space::Generic | Space::Const)) => {
                        let bytes = match t {
                            Type::Scalar(Scalar::I8) => 1,
                            Type::Scalar(Scalar::I16 | Scalar::F16)
                            | Type::Vector(2, Scalar::I8) => 2,
                            Type::Vector(4, Scalar::I8)
                            | Type::Vector(2, Scalar::I16 | Scalar::F16) => 4,
                            _ => words(t)? * 4,
                        };
                        let cell = self.global_bytes(lanes, &args[0], data, bytes)?;
                        if t == Type::I32
                            && data.is_none()
                            && self.condition.is_none()
                            && !self.spec.serial
                            && args[0].iter().all(|v| matches!(v, Global(..)))
                        {
                            for (&lane, &p) in lanes.iter().zip(&args[0]) {
                                self.acquired.insert(lane, (p, cell));
                            }
                        }
                        cell
                    }
                    Some(Type::Ptr(Space::Shared)) if self.direct => {
                        let v = self.direct_shared(lanes, &args[0], data, t)?;
                        if data.is_none() && matches!(t,Type::I32|Type::I64) && self.condition.is_none() {
                            let known = self.known_shared(lanes, &args[0],words(t)?*4);
                            if let Some(known) = known {
                                for (&lane, n) in lanes.iter().zip(known) {
                                    self.put(i.results[0].id, lane, n)?;
                                }
                                return Ok(());
                            }
                        }
                        v
                    }
                    Some(Type::Ptr(Space::Shared)) => {
                        self.shared_access(lanes, &args[0], data, words(t)?)?
                    }
                    _ => return Err("unsupported address space".into()),
                };
                if out.is_some() {
                    output.push(vec![value; lanes.len()])
                }
            }
            (
                Op::Barrier {
                    kind: kind @ (Barrier::Sync | Barrier::And | Barrier::Or | Barrier::Popc),
                    counted: false,
                    ..
                },
                _,
            ) if args[0].iter().all(|v| *v == Num(0)) => {
                if *kind != Barrier::Sync {
                    let mut votes = vec![0; self.count / self.width];
                    if *kind == Barrier::Or
                        && !all_known
                        && lanes.len() == self.count
                        && self.width == self.count
                        && self.condition.is_none()
                        && self.spec.log.is_none()
                    {
                        let failed = self.word(lanes, &args[1], false)?;
                        self.fault = Some(if let Some(prev) = self.fault {
                            self.alu(Alu::Or, prev, failed)
                        } else {
                            failed
                        });
                    } else {
                        for (&lane, pred) in lanes.iter().zip(&args[1]) {
                            votes[lane / self.width] += usize::from(pred.number()? != 0);
                        }
                    }
                    output.push(
                        lanes
                            .iter()
                            .map(|lane| {
                                let n = votes[lane / self.width];
                                Num(match kind {
                                    Barrier::Or => u64::from(n != 0),
                                    Barrier::And => u64::from(n == self.width),
                                    _ => n as u64,
                                })
                            })
                            .collect(),
                    );
                }

                // A branch on blockIdx can skip entire CTAs. All physical
                // groups still issue S_BARRIER, while only participating
                // logical groups acquire a new memory epoch.
                let mut active = vec![0usize; self.count / self.width];
                for &lane in lanes {
                    active[lane / self.width] += 1;
                }
                if active.iter().any(|&n| n != 0 && n != self.width) {
                    return Err("unsupported partial CTA barrier".into());
                }
                if lanes.len() == self.count {
                    self.atomic_phase = false;
                }
                self.publish_ticket();
                if self.spec.groups() == 1
                    && self.width <= 64
                    && lanes.len() == self.count
                    && !self.spec.serial
                    && self.condition.is_none()
                {
                    // A single wave drains every VMEM operation before
                    // issuing the next. No other group can still own data.
                    self.acquired.clear();
                    self.access.retain(|&(s, _, _), _| s == 0);
                    self.sources.phase_writes.clear();
                    self.sources.phase_reads.clear();
                }
                self.access
                    .retain(|&(s, group, _), _| s != 0 || active[group] == 0);
                self.warp_access
                    .retain(|&(group, _, _), _| active[group] == 0);
                if self.direct
                    && (self.width >= 64 || self.spec.profile.is_some() || self.spec.runtime)
                {
                    let kind = if lanes.len() == self.count {
                        Kind::SharedSync
                    } else {
                        Kind::ScopedSync(self.sync_mask(lanes)?, false)
                    };
                    self.b.push(kind, &[]);
                }
            }
            (
                Op::ActiveMask | Op::Vote(_) | Op::Redux { .. } | Op::Shuffle(_) | Op::Match { .. },
                Some(Type::I32 | Type::PRED),
            ) if self.masked_warp(lanes) => {
                output = self.subgroup(lanes, &i.op, &args)?;
            }
            (Op::ActiveMask, Some(Type::I32)) if self.condition.is_none() => {
                let warp = |i: usize| (i / self.width, i % self.width / 32);
                let mut masks = HashMap::new();
                for &i in lanes {
                    *masks.entry(warp(i)).or_insert(0u32) |= 1 << (i % self.width % 32);
                }
                output.push(lanes.iter().map(|&i| Num(masks[&warp(i)] as u64)).collect());
            }
            (Op::WarpBarrier, None) => {
                self.warp_barrier(lanes, &args[0])?;
                if self.direct
                    && lanes.chunks(self.width).all(|g| {
                        g.len() == self.width && g[0] / self.width == g[self.width - 1] / self.width
                    })
                    && (self.width.is_multiple_of(32) || (self.spec.runtime && self.width < 32))
                    && args[0].iter().all(|v| *v == Num(0xffffffff))
                {
                    // Every wave reaches this point, but only accesses
                    // within a logical warp acquire visibility.
                    if self.atomic_phase && lanes.len() == self.count {
                        self.b.audit_lds = true;
                        self.atomic_phase = false;
                    }
                    let groups = self.sync_mask(lanes)?;
                    self.b.push(Kind::ScopedSync(groups, true), &[]);
                } else if self.direct
                    && self.width == 64
                    && self.count == 64
                    && !self.spec.serial
                    && self.spec.groups() == 1
                    && lanes[0] / 32 == lanes[lanes.len() - 1] / 32
                    && args[0].iter().all(|v| *v == args[0][0])
                {
                    let mask = lanes.iter().fold(0u64, |m, &l| m | (1u64 << l));
                    self.b.push(Kind::SegmentSync(mask), &[]);
                }
            }
            (Op::Vote(_) | Op::Match { .. } | Op::Shuffle(_) | Op::Redux { .. }, Some(t))
                if words(t)? == 1 =>
            {
                output = self.collective(lanes, &i.op, &args)?;
            }
            (
                Op::Alu {
                    kind,
                    signed,
                    float,
                    ..
                },
                Some(t),
            ) if *kind == Alu::Add
                && t == Type::I64
                && *float == Float::default()
                && args.iter().any(|a| matches!(a[0], Cell::Scaled(_)))
                && args.iter().any(|a| a.iter().all(|v| matches!(v, Num(_)))) =>
            {
                let x = usize::from(!matches!(args[0][0], Cell::Scaled(_)));
                let Cell::Scaled(r) = args[x][0] else {
                    return Err("missing scaled index".into());
                };
                if !args[x].iter().all(|v| *v == args[x][0]) {
                    return Err("mixed scaled indices".into());
                }
                let two = self.imm(2);
                let top = self.imm(30);
                let lo = self.alu(Alu::Shl, r, two);
                let hi = self.alu(Alu::Shr, r, top);
                let v = self.dynamic_alu(
                    lanes,
                    &[vec![Data(lo, Some(hi)); lanes.len()], args[1 - x].clone()],
                    *kind,
                    t,
                    *signed,
                )?;
                output.push(vec![v; lanes.len()]);
            }
            (
                Op::Alu {
                    kind,
                    signed,
                    float,
                    ..
                },
                Some(t),
            ) if *float == Float::default()
                && (matches!(t,Type::Scalar(s) if s.is_float())
                    || args
                        .iter()
                        .flatten()
                        .any(|v| matches!(v, Data(..) | Cell::BytePtr(..)))) =>
            {
                let v = self.dynamic_alu(lanes, &args, *kind, t, *signed)?;
                if t == Type::I32 {
                    self.note_range(v, *kind, *signed, &args);
                }
                output.push(vec![v; lanes.len()]);
            }
            (
                Op::Cmp {
                    kind,
                    signed,
                    ftz: false,
                },
                Some(Type::PRED),
            ) if matches!(
                source,
                Some(Type::Scalar(
                    Scalar::I32 | Scalar::I8 | Scalar::I16 | Scalar::F32
                ))
            ) && !all_known =>
            {
                let a = self.word(lanes, &args[0], false)?;
                let b = self.word(lanes, &args[1], false)?;
                let r = match source {
                    Some(Type::Scalar(Scalar::F32)) => self.float_cmp(*kind, a, b),
                    Some(Type::Scalar(s @ (Scalar::I8 | Scalar::I16))) => {
                        let a = self.extend(a, s.bits(), *signed);
                        let b = self.extend(b, s.bits(), *signed);
                        self.b.push(Kind::Compare(*kind, *signed), &[a, b])
                    }
                    _ => self.b.push(Kind::Compare(*kind, *signed), &[a, b]),
                };
                output.push(vec![Data(r, None); lanes.len()]);
            }
            (
                Op::Pack,
                Some(Type::Vector(2 | 4, Scalar::I8) | Type::Vector(2, Scalar::I16 | Scalar::F16)),
            ) => {
                let Some(Type::Scalar(s)) = source else {
                    return Err("expected scalar elements".into());
                };
                let bits = s.bits();
                let mut packed = self.imm(0);
                for (j, arg) in args.iter().enumerate() {
                    let r = self.word(lanes, arg, false)?;
                    let part = self.extend(r, bits, false);
                    let shift = self.imm(bits * j as u32);
                    let aligned = self.alu(Alu::Shl, part, shift);
                    packed = self.alu(Alu::Or, packed, aligned);
                }
                output.push(vec![Data(packed, None); lanes.len()]);
            }
            (Op::Extract(j), Some(Type::Scalar(Scalar::I64 | Scalar::F64)))
                if matches!(source, Some(Type::Vector(2, Scalar::I64 | Scalar::F64))) =>
            {
                let start = 2 * usize::from(*j);
                let mut values = Vec::with_capacity(lanes.len());
                for &v in &args[0] {
                    let Cell::Quad(data) = v else {
                        return Err("expected two register pairs".into());
                    };
                    values.push(Data(data[start], Some(data[start + 1])));
                }
                output.push(values);
            }
            (Op::Extract(j), Some(Type::Scalar(s)))
                if matches!(
                    source,
                    Some(
                        Type::Vector(2 | 4, Scalar::I8)
                            | Type::Vector(2, Scalar::I16 | Scalar::F16)
                    )
                ) =>
            {
                if all_known {
                    let shift = s.bits() * u32::from(*j);
                    let mask = (1u64 << s.bits()) - 1;
                    for (&lane, v) in lanes.iter().zip(&args[0]) {
                        self.put(i.results[0].id, lane, Num((v.number()? >> shift) & mask))?;
                    }
                    return Ok(());
                }
                let x = self.word(lanes, &args[0], false)?;
                let shift = self.imm(s.bits() * u32::from(*j));
                let aligned = self.alu(Alu::Shr, x, shift);
                let r = self.extend(aligned, s.bits(), false);
                output.push(vec![Data(r, None); lanes.len()]);
            }
            (Op::Pack, Some(Type::Vector(2, Scalar::I64 | Scalar::F64))) => {
                let [a, b] = self.pair_words(lanes, &args[0])?;
                let [c, d] = self.pair_words(lanes, &args[1])?;
                output.push(vec![Cell::Quad([a, b, c, d]); lanes.len()]);
            }
            (Op::Pack, Some(Type::Vector(2, Scalar::I32 | Scalar::F32))) if all_known => {
                output.push(
                    args[0]
                        .iter()
                        .zip(&args[1])
                        .map(|(x, y)| Ok(Num(x.number()? | (y.number()? << 32))))
                        .collect::<Result<Vec<_>>>()?,
                );
            }
            (Op::Pack, Some(t @ Type::Vector(_, Scalar::I32 | Scalar::F32))) => {
                let width = words(t)?;
                let mut regs = [0; 4];
                for (reg, arg) in regs.iter_mut().zip(&args) {
                    *reg = self.word(lanes, arg, false)?;
                }
                output.push(vec![Cell::from_words(regs, width); lanes.len()]);
            }
            (Op::Select, Some(t)) if args[0].iter().any(|v| matches!(v, Data(..))) => {
                let flag = self.word(lanes, &args[0], false)?;
                let width = match t {
                    Type::Scalar(Scalar::I8 | Scalar::I16 | Scalar::F16) => 1,
                    _ => words(t)?,
                };
                let mut regs = [0; 4];
                for (j, reg) in regs.iter_mut().enumerate().take(width) {
                    let mut parts = |values: &[Cell]| -> Result<Reg> {
                        let v = values
                            .iter()
                            .map(|x| x.component(j))
                            .collect::<Result<Vec<_>>>()?;
                        self.word(lanes, &v, false)
                    };
                    let x = parts(&args[1])?;
                    let y = parts(&args[2])?;
                    *reg = self.select(flag, x, y);
                }
                output.push(vec![Cell::from_words(regs, width); lanes.len()]);
            }
            (_, Some(t)) => {
                let mut out = Vec::with_capacity(lanes.len());
                for (pos, &lane) in lanes.iter().enumerate() {
                    let mut v = [Missing; 3];
                    if args.len() > v.len() {
                        return Err("unsupported operation arity".into());
                    }
                    for (dst, arg) in v.iter_mut().zip(&args) {
                        *dst = arg[pos];
                    }
                    let value = match &i.op {
                        Op::Const(x) => Num(*x),
                        Op::Undef => Undef,
                        Op::Special(Special::CtaidX) if self.spec.affine_grid => Cell::Group(0, 1),
                        Op::Convert {
                            from_signed: false,
                            float: Float { sat: false, .. },
                            ..
                        } if source == Some(Type::I32)
                            && t == Type::I64
                            && matches!(v[0], Cell::Group(..)) =>
                        {
                            v[0]
                        }
                        Op::Alu {
                            kind: Alu::Add | Alu::Mul,
                            float,
                            ..
                        } if matches!(t, Type::I32 | Type::I64)
                            && *float == Float::default()
                            && matches!(v[0], Cell::Group(..)) =>
                        {
                            let Cell::Group(base, stride) = v[0] else {
                                return Err("group expression".into());
                            };
                            let n = v[1].number()?;
                            let (a, b) = if matches!(i.op, Op::Alu { kind: Alu::Mul, .. }) {
                                (
                                    n.saturating_mul(base.into()),
                                    n.saturating_mul(stride.into()),
                                )
                            } else {
                                (n.saturating_add(base.into()), stride.into())
                            };
                            Cell::affine(a, b, self.spec.groups())?
                        }
                        Op::Alu { kind: Alu::Add, .. }
                            if t == Type::I64
                                && matches!((v[0], v[1]), (Global(..), Cell::Group(..))) =>
                        {
                            let (Global(s, off), Cell::Group(base, stride)) = (v[0], v[1]) else {
                                return Err("group pointer".into());
                            };
                            Cell::GroupPtr(
                                s,
                                u32::try_from(off.saturating_add(base.into()))
                                    .map_err(|_| "group pointer overflow")?,
                                stride,
                            )
                        }
                        Op::Special(s) => Num(match s {
                            Special::TidX | Special::TidY | Special::TidZ => coord(
                                lane % if self.spec.paired { 32 } else { self.width },
                                self.b.block,
                                *s,
                            ),
                            Special::CtaidX | Special::CtaidY | Special::CtaidZ => coord(
                                self.ticket.group
                                    + lane / if self.spec.paired { 32 } else { self.width },
                                self.spec.grid,
                                *s,
                            ),
                            Special::NtidX => self.b.block[0].into(),
                            Special::NtidY => self.b.block[1].into(),
                            Special::NtidZ => self.b.block[2].into(),
                            Special::NctaidX => self.spec.grid[0].into(),
                            Special::NctaidY => self.spec.grid[1].into(),
                            Special::NctaidZ => self.spec.grid[2].into(),
                            Special::NWarpId => self.width.div_ceil(32) as u64,
                            Special::LaneMaskEq => 1 << (lane % self.width % 32),
                            Special::LaneMaskLt => (1 << (lane % self.width % 32)) - 1,
                            Special::LaneMaskLe => (2 << (lane % self.width % 32)) - 1,
                            Special::LaneMaskGe => (u32::MAX << (lane % self.width % 32)).into(),
                            Special::LaneMaskGt => {
                                (0xfffffffeu32 << (lane % self.width % 32)).into()
                            }
                            Special::ReservedShared1 => kir::ir::RESERVED_SHARED_1 as u64,
                            Special::LaneId => (lane % self.width % 32) as u64,
                            Special::WarpId => (lane % self.width / 32) as u64,
                            Special::WarpSize => 32,
                            _ => return Err("unsupported special register".into()),
                        }),
                        Op::Address
                            if t == Type::Ptr(Space::Local) && matches!(v[0], Data(_, Some(_))) =>
                        {
                            if self.private_bytes == 0 {
                                self.b.needs_private_lds = true;
                                return Err("dynamic private array exceeds LDS limits".into());
                            }
                            v[0]
                        }
                        Op::Address
                            if t == Type::Ptr(Space::Shared)
                                && source == Some(Type::I32)
                                && matches!(v[0], Data(_, None)) =>
                        {
                            v[0]
                        }
                        Op::Address
                            if matches!(
                                t,
                                Type::Ptr(Space::Param | Space::Shared | Space::Local)
                            ) =>
                        {
                            Num(v[0].number()?)
                        }
                        Op::Address
                            if t == Type::Ptr(Space::Const) && matches!(v[0], Data(_, Some(_))) =>
                        {
                            let Global(slot, _) = self.spec.image(Space::Const, 0)? else {
                                return Err("missing constant image".into());
                            };
                            let Data(lo, Some(hi)) = v[0] else {
                                return Err("missing constant offset".into());
                            };
                            Cell::BytePtr(slot, lo, hi)
                        }
                        Op::Address
                            if matches!(t, Type::Ptr(Space::Const | Space::Global))
                                && matches!(v[0], Num(_)) =>
                        {
                            let Type::Ptr(space) = t else {
                                return Err("invalid static address".into());
                            };
                            if space == Space::Global {
                                self.spec.global_address(v[0].number()?)?
                            } else {
                                self.spec.image(space, v[0].number()?)?
                            }
                        }
                        Op::Address | Op::SpaceCast
                            if matches!(t, Type::Ptr(Space::Global | Space::Generic))
                                && matches!(
                                    v[0],
                                    Global(..)
                                        | Cell::Indirect(..)
                                        | Cell::BytePtr(..)
                                        | Cell::GroupPtr(..)
                                ) =>
                        {
                            v[0]
                        }
                        Op::SpaceCast if matches!(v[0], Num(_)) => Num(kir::interp::cast_address(
                            source.ok_or("invalid cast")?,
                            t,
                            v[0].number()?,
                        )
                        .map_err(|e| e.to_string())?),
                        Op::Address
                            if t == Type::Ptr(Space::Generic)
                                && self.count == 1
                                && self.direct
                                && self.spec.shared >= 4
                                && !self.spec.serial
                                && matches!(v[0], Data(_, Some(_))) =>
                        {
                            v[0]
                        }
                        Op::Address
                            if matches!(t, Type::Ptr(Space::Generic | Space::Global))
                                && self.count == 1
                                && !self.spec.serial
                                && matches!(v[0], Data(_, Some(_))) =>
                        {
                            let Global(slot, _) = self.spec.image(Space::Global, 0)? else {
                                return Err("missing object image".into());
                            };
                            let Data(lo, Some(hi)) = v[0] else {
                                return Err("missing object pointer".into());
                            };
                            Cell::BytePtr(slot, lo, hi)
                        }
                        Op::Address if t == Type::Ptr(Space::Generic) && matches!(v[0], Num(_)) => {
                            v[0]
                        }
                        Op::AddrBits
                            if matches!(v[0], Num(_))
                                && (t == Type::I64 || v[0].number()? <= u64::from(u32::MAX)) =>
                        {
                            v[0]
                        }
                        Op::AddrBits if matches!(v[0], Global(..)) => {
                            if let Global(s, off) = v[0]
                                && self.spec.image(Space::Global, off) == Ok(Global(s, off))
                            {
                                Num(off)
                            } else {
                                v[0]
                            }
                        }
                        Op::Bitcast
                            if matches!(
                                source,
                                Some(
                                    Type::Vector(4, Scalar::I8)
                                        | Type::Vector(2, Scalar::I16 | Scalar::F16)
                                )
                            ) && matches!(t, Type::I32 | Type::Scalar(Scalar::F32)) =>
                        {
                            v[0]
                        }
                        Op::Bitcast
                            if matches!(
                                t,
                                Type::Vector(2, Scalar::I16 | Scalar::F16)
                                    | Type::Vector(4, Scalar::I8)
                            ) && matches!(
                                source,
                                Some(
                                    Type::I32
                                        | Type::Scalar(Scalar::F32)
                                        | Type::Vector(2, Scalar::I16 | Scalar::F16)
                                )
                            ) =>
                        {
                            v[0]
                        }
                        Op::Bitcast
                            if matches!(source, Some(Type::Scalar(Scalar::I16 | Scalar::F16)))
                                && matches!(t, Type::Scalar(Scalar::I16 | Scalar::F16)) =>
                        {
                            v[0]
                        }
                        Op::Bitcast if words(source.ok_or("bitcast source")?)? == words(t)? => v[0],
                        Op::Extract(index)
                            if matches!(
                                source,
                                Some(Type::Vector(2 | 4, Scalar::I32 | Scalar::F32))
                            ) =>
                        {
                            v[0].component(usize::from(*index))?
                        }
                        Op::Alu { kind: Alu::Add, .. }
                            if t == Type::I64
                                && matches!(
                                    (v[0], v[1]),
                                    (Global(..), Cell::Scaled(_)) | (Cell::Scaled(_), Global(..))
                                ) =>
                        {
                            let (Global(s, off), Cell::Scaled(r)) = (if matches!(v[0], Global(..)) {
                                (v[0], v[1])
                            } else {
                                (v[1], v[0])
                            }) else {
                                return Err("invalid scaled index".into());
                            };
                            Cell::Indirect(
                                s,
                                r,
                                u32::try_from(off).map_err(|_| "index bias overflow")?,
                            )
                        }
                        Op::Alu {
                            kind: Alu::Add,
                            float,
                            ..
                        } if t == Type::I64
                            && *float == Float::default()
                            && matches!(v[0], Global(..)) =>
                        {
                            let Global(s, offset) = v[0] else {
                                return Err("invalid pointer".into());
                            };
                            Global(s, offset.wrapping_add(v[1].number()?))
                        }
                        Op::Alu { kind: Alu::Add, .. }
                            if t == Type::I64 && matches!(v[1], Global(..)) =>
                        {
                            let Global(s, offset) = v[1] else {
                                return Err("invalid pointer".into());
                            };
                            Global(s, offset.wrapping_add(v[0].number()?))
                        }
                        Op::Alu { kind: Alu::Sub, .. }
                            if t == Type::I64 && matches!(v[0], Global(..)) =>
                        {
                            let Global(s, offset) = v[0] else {
                                return Err("invalid pointer".into());
                            };
                            Global(s, offset.wrapping_sub(v[1].number()?))
                        }
                        Op::Select => {
                            if v[0].number()? != 0 {
                                v[1]
                            } else {
                                v[2]
                            }
                        }
                        _ => return Err(format!("unsupported specialized {:?}", i.op)),
                    };
                    out.push(value);
                }
                output.push(out);
            }
            _ => return Err(format!("unsupported specialized {:?}", i.op)),
        }
        if output.len() != i.results.len() {
            return Err("unexpected result arity".into());
        }
        for (dst, values) in i.results.iter().zip(output) {
            for (&lane, value) in lanes.iter().zip(values) {
                self.put(dst.id, lane, value)?;
            }
        }
        Ok(())
    }
}

// KIR enumerates threads and CTAs in x-major order.
fn coord(i: usize, shape: [u32; 3], s: Special) -> u64 {
    let [x, y, _] = shape.map(|n| n as usize);
    match s {
        Special::TidX | Special::CtaidX => (i % x) as u64,
        Special::TidY | Special::CtaidY => (i / x % y) as u64,
        _ => (i / x / y) as u64,
    }
}
pub(super) fn lower(k: &Kernel, b: &mut Builder, spec: &Binding) -> Result<()> {
    // Prefer registers. Discover dynamic addresses before reserving LDS,
    // then lower the whole kernel with one consistent private layout.
    let first = lower_group(k, b, spec, 0, HashMap::new());
    let effects = if first.is_err() && b.needs_private_lds && !spec.serial {
        // Retain the requested arithmetic policy across the layout retry.
        *b = Builder {
            operands: b.operands,
            spans: b.spans.as_ref().map(|_| Vec::new()),
            needs_private_lds: true,
            ..Builder::new(b.block, b.parallel)
        };
        lower_group(k, b, spec, 0, HashMap::new())?
    } else {
        first?
    };
    if spec.serial {
        if volume(b.block)? > 64 {
            b.push(Kind::SharedSync, &[]);
        }
        lower_group(k, b, spec, 1, effects)?;
    }
    Ok(())
}

type AccessLog = HashMap<(u8, usize, usize), Access>;
fn lower_group(
    k: &Kernel,
    b: &mut Builder,
    spec: &Binding,
    group: usize,
    effects: AccessLog,
) -> Result<AccessLog> {
    let width = if spec.paired {
        64
    } else {
        volume(b.block)? as usize
    };
    let count = if spec.affine_grid || spec.runtime {
        width
    } else {
        width * spec.groups() as usize
    };
    let types = k
        .blocks
        .iter()
        .flat_map(|bl| {
            bl.args
                .iter()
                .chain(bl.insts.iter().flat_map(|i| &i.results))
        })
        .map(|d| (d.id, d.ty))
        .collect::<HashMap<_, _>>();
    let tid = b.push(Kind::Thread, &[]);
    let cta = b.push(Kind::Scalar(2), &[]);
    let size = b.push(Kind::Literal(width as u32), &[]);
    let first = b.push(Kind::Binary(Alu::Mul, false), &[cta, size]);
    let global_id = b.push(Kind::Binary(Alu::Add, false), &[first, tid]);
    let direct = k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Load(Memory {
                order: kir::ir::Ordering::Volatile,
                scope: Scope::Cta
            }) | Op::Store(Memory {
                order: kir::ir::Ordering::Volatile,
                scope: Scope::Cta
            })
        )
    });
    // Real LDS keeps conditionally swapped data visible on both paths.
    let scalar = spec.runtime
        && count == 1
        && k.layout.local > 0
        && spec.shared == 0
        && k.blocks.len() > 128;
    let regional = b.panel.is_none()
        && spec.runtime
        && spec.log.is_none()
        && !runtime::uses_clock(k)
        && control::regions::use_regions(k);
    if regional
        || scalar
        || spec.runtime
            && k.layout.local > 0
            && k.layout.shared > 0
            && k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(i.op, Op::SpaceCast)
                    && i.results
                        .first()
                        .is_some_and(|d| d.ty == Type::Ptr(Space::Generic))
            })
    {
        b.needs_private_lds = true;
    }
    let direct = b.panel.is_none()
        && spec.runtime
        && (b.needs_private_lds
            || k.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, Op::AsyncCopy { .. })))
        || spec.serial
        || (spec.shared > 0 && width == 1)
        || k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i.op, Op::Atomic { .. }) && types[&i.args[0]] == Type::Ptr(Space::Shared)
                || matches!(
                    i.op,
                    Op::Atomic {
                        memory: Memory {
                            scope: Scope::Cta,
                            ..
                        },
                        ..
                    }
                ) && types[&i.args[0]] == Type::Ptr(Space::Generic)
        })
        || direct
        || (spec.shared > 0
            && k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(i.op, Op::Load(_) | Op::Store(_))
                    && types[&i.args[0]] == Type::Ptr(Space::Shared)
                    && matches!(
                        i.results
                            .first()
                            .map_or_else(|| types[&i.args[1]], |def| def.ty),
                        Type::Scalar(Scalar::I8 | Scalar::I16 | Scalar::F16) | Type::Vector(..)
                    )
            }))
        || (spec.shared > 0
            && k.blocks.iter().any(|b| {
                let Terminator::Cond { yes, no, .. } = &b.term else {
                    return false;
                };
                [yes, no].iter().any(|e| {
            let arm = &k.blocks[e.target.0];
            matches!(&arm.term,Terminator::Branch(x) if x.target==yes.target || x.target==no.target)
                && arm.insts.iter().any(|i| {
                    matches!(i.op, Op::Store(_)) && types[&i.args[0]] == Type::Ptr(Space::Shared)
                })
        })
            })
            && !k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
                matches!(i.op, Op::AsyncCopy { .. })
                    || (matches!(i.op, Op::Load(_) | Op::Store(_))
                        && types[&i.args[0]] == Type::Ptr(Space::Shared)
                        && !super::word(
                            i.results
                                .first()
                                .map_or_else(|| types[&i.args[1]], |def| def.ty),
                        ))
            }));
    let private_bytes = if b.needs_private_lds
        && width <= 64
        && !spec.serial
        && spec.log.is_none()
        && !spec.affine_grid
        && (1..=65536).contains(&k.layout.local)
        && spec.shared.next_multiple_of(16) + k.layout.local.next_multiple_of(16) * width <= 65536
    {
        k.layout.local
    } else {
        0
    };
    let mut state = State {
        phase: Default::default(),
        partial_size: 0,
        tiles: tiles::Graph::default(),
        runtime_fragments: Vec::new(),
        nullable: Default::default(),
        private_bytes,
        ticket: ticket::Ticket::new(group),
        records: 0,
        fault: None,
        depth: 0,
        condition: None,
        direct,
        warp_access: HashMap::new(),
        b,
        spec,
        width,
        count,
        types,
        taps: Default::default(),
        ranges: HashMap::new(),
        atomic_phase: false,
        final_bins: Default::default(),
        acquired: HashMap::new(),
        sources: indirect::Sources::default(),
        values: HashMap::new(),
        remaining_cells: if regional || spec.shared > 65536 {
            16_000_000
        } else {
            2_000_000
        },
        access: effects,
        pending_words: Default::default(),
        copies: (0..count).map(|_| CopyGroups::default()).collect(),
        shared: HashMap::new(),
        local: HashMap::new(),
        tid,
        global_id,
    };
    // Forward successors reconverge after lower-numbered predecessors.
    // Backedges run only the remaining lanes, with simultaneous SSA copies.
    let mut pending = BTreeMap::from([(0usize, (0..count).collect::<Vec<_>>())]);
    if scalar {
        pending.clear();
        state.scalar_blocks(k)?;
    } else if regional {
        pending.clear();
        state.regions(k)?;
    } else if spec.runtime && (runtime::uses_clock(k) || runtime::irregular(k)) {
        pending.clear();
        state.predicated_graph(k, runtime::uses_clock(k))?;
    }
    let mut profile = spec.profile.as_deref().cloned();
    let mut timer = if spec.runtime {
        None
    } else {
        timer::Timer::new(k, &mut state)?
    };
    if profile.is_some() && timer.is_some() {
        return Err("incompatible virtual time profile".into());
    }
    let mut budget = if spec.shared > 65536 {
        state.begin_staging()?;
        128_000_000usize
    } else {
        12_000_000usize
    };
    let mut visits = vec![0u32; k.blocks.len()];
    let mut latch = None;
    while let Some((&next, _)) = pending.first_key_value() {
        let pc = if profile.is_some() && pending.len() > 1 {
            // Complete longer latch paths before entering a CTA barrier.
            // Every lane still has to arrive at the very same block.
            pending
                .iter()
                .find(|(pc, waiting)| {
                    waiting.len() == count
                        || !k.blocks[**pc]
                            .insts
                            .iter()
                            .any(|i| matches!(i.op, Op::Barrier { .. }))
                })
                .map(|(&pc, _)| pc)
                .ok_or("incompatible profiled barriers")?
        } else {
            latch.take().unwrap_or(next)
        };
        let mut lanes = pending.remove(&pc).ok_or("missing scheduled block")?;
        let block = &k.blocks[pc];
        visits[pc] += 1;
        if visits[pc] > if count <= 64 { 512 } else { 128 }
            || state.b.steps.len() > state.step_limit()
        {
            return Err("specialization unroll limit".into());
        }
        budget = budget
            .checked_sub((1 + block.insts.len()).saturating_mul(lanes.len()))
            .ok_or("specialization work budget")?;
        lanes.sort_unstable();
        if lanes.len() == count && block.args.len() >= 8 && visits[pc] > 1 {
            state.merge_tiles(&block.args)?;
        }
        // An isolated polling loop can only finish if its first load
        // already satisfies the exit condition. Execute the volatile read
        // and reject a non-ready launch via the checked fault buffer.
        if let Terminator::Cond { pred, yes, no } = &block.term
            && timer.is_none()
            && yes.target.0 == pc
            && no.args.is_empty()
            && k.blocks[no.target.0].insts.is_empty()
            && matches!(k.blocks[no.target.0].term, Terminator::Return)
            && let [address, load, zero, compare] = block.insts.as_slice()
            && address.op == Op::Address
            && address.results[0].ty == Type::Ptr(Space::Global)
            && matches!(
                load.op,
                Op::Load(Memory {
                    scope: Scope::Gpu,
                    order: kir::ir::Ordering::Volatile
                })
            )
            && load.results[0].ty == Type::I32
            && load.args == [address.results[0].id]
            && zero.op == Op::Const(0)
            && matches!(compare.op, Op::Cmp { kind: Cmp::Eq, .. })
            && compare.args == [load.results[0].id, zero.results[0].id]
            && compare.results[0].id == *pred
            && lanes.len() == count
            && state.fault.is_none()
            && !spec.serial
            && !spec.affine_grid
            && spec.log.is_none()
            && state.b.written.is_empty()
        {
            state.issue(k, &lanes, address)?;
            if spec.runtime {
                state.issue(k, &lanes, load)?;
                let loaded = lanes
                    .iter()
                    .map(|&l| state.get(load.results[0].id, l))
                    .collect::<Result<Vec<_>>>()?;
                let value = state.word(&lanes, &loaded, false)?;
                let zero = state.imm(0);
                let failed = state.cmp(Cmp::Eq, value, zero);
                state.runtime_fault(&lanes, failed)?;
                state.b.ready_poll = true;
                continue;
            }
            let ptr = lanes
                .iter()
                .map(|&l| state.get(load.args[0], l))
                .collect::<Result<Vec<_>>>()?;
            let Data(value, None) = state.global(&lanes, &ptr, None, 1)? else {
                return Err("invalid ready flag".into());
            };
            let zero = state.imm(0);
            state.fault = Some(state.cmp(Cmp::Eq, value, zero));
            state.b.exclusive = true;
            state.b.ready_poll = true;
            continue;
        }
        for i in &block.insts {
            if let Some(t) = &mut timer {
                t.tick(&mut state, &lanes)?;
                if t.handle(&mut state, &lanes, i)? {
                    continue;
                }
            }
            state.issue(k, &lanes, i).map_err(|e| {
                if state.b.panel.is_some() {
                    format!(
                        "{e} pc={pc} {:?} {:?}",
                        i.results.first().map(|d| d.id),
                        i.op
                    )
                } else {
                    e
                }
            })?;
            if state.b.steps.len() > state.step_limit() {
                return Err("specialized instruction budget".into());
            }
        }
        if let Some(t) = &mut timer {
            t.tick(&mut state, &lanes)?;
        }
        if let Some(history) = &mut profile
            && let Terminator::Cond { pred, yes, no } = &block.term
        {
            let path = lanes
                .iter()
                .map(|&l| history.next_edge(l, pc).ok_or("branch profile diverged"))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            let actual = lanes
                .iter()
                .map(|&l| state.get(*pred, l))
                .collect::<Result<Vec<_>>>()?;
            if actual.iter().all(|v| matches!(v, Num(_))) {
                if actual
                    .iter()
                    .zip(&path)
                    .any(|(v, t)| *v != Num(u64::from(*t)))
                {
                    return Err("static branch disagrees with profile".into());
                }
            } else {
                let bits = path.iter().map(|b| u32::from(*b)).collect::<Vec<_>>();
                let want = state.table(&lanes, &bits)?;
                let got = state.word(&lanes, &actual, false)?;
                let mut bad = state.cmp(Cmp::Ne, got, want);
                if lanes.len() != count {
                    let active = state.predicate(&lanes)?;
                    bad = state.alu(Alu::And, active, bad);
                }
                state.fault = Some(if let Some(prev) = state.fault {
                    state.alu(Alu::Or, prev, bad)
                } else {
                    bad
                });
            }
            for (lane, taken) in lanes.into_iter().zip(path) {
                let e = if taken { yes } else { no };
                let args = e
                    .args
                    .iter()
                    .map(|&id| state.get(id, lane))
                    .collect::<Result<Vec<_>>>()?;
                for (d, v) in k.blocks[e.target.0].args.iter().zip(args) {
                    state.put(d.id, lane, v)?;
                }
                pending.entry(e.target.0).or_default().push(lane);
            }
            continue;
        }
        let mut guarded_edge = if state.b.panel.is_some() {
            state.panel_edge(k, pc, &lanes)?
        } else {
            None
        };
        if let Terminator::Cond { pred, .. } = &block.term
            && timer.is_none()
            && lanes
                .iter()
                .any(|&lane| matches!(state.get(*pred, lane), Ok(Data(..))))
        {
            // A whole CTA can take a guarded fast path through barriers.
            // Admit one pass through a converging loop with a common return.
            if let Terminator::Cond { yes, no, .. } = &block.term
                && lanes.len() == count
                && state.spec.groups() == 1
                && !spec.serial
                && spec.log.is_none()
            {
                let (y, n) = (yes.target.0, no.target.0);
                let ret = |b: usize| {
                    k.blocks[b].insts.is_empty() && matches!(k.blocks[b].term, Terminator::Return)
                };
                let barrier = |b: usize| {
                    k.blocks[b]
                        .insts
                        .iter()
                        .any(|i| matches!(i.op, Op::Barrier { .. }))
                };
                let entry = y > n
                    && n == pc + 1
                    && ret(y)
                    && y > n + 1
                    && matches!(&k.blocks[y-1].term,Terminator::Cond{yes,no,..} if yes.target.0>=n && yes.target.0<y-1 && no.target.0==y)
                    && (n..y).any(barrier);
                let latch = y < pc && n == pc + 1 && ret(n) && (y..pc).any(barrier);
                let full_tile = y == pc + 2
                    && n == pc + 1
                    && barrier(pc)
                    && barrier(y)
                    && matches!(&k.blocks[n].term,Terminator::Branch(e) if e.target.0>y+1)
                    && k.blocks[n].insts.is_empty();
                if entry || latch || full_tile {
                    let taken = full_tile;
                    let col = lanes
                        .iter()
                        .map(|&l| state.get(*pred, l))
                        .collect::<Result<Vec<_>>>()?;
                    let actual = state.word(&lanes, &col, false)?;
                    let expected = state.imm(u32::from(taken));
                    let failed = state.cmp(Cmp::Ne, actual, expected);
                    state.fault = Some(if let Some(prev) = state.fault {
                        state.alu(Alu::Or, prev, failed)
                    } else {
                        failed
                    });
                    guarded_edge = Some(taken);
                }
            }
        }
        if let Terminator::Cond { pred, .. } = &block.term
            && guarded_edge.is_none()
            && lanes
                .iter()
                .any(|&lane| matches!(state.get(*pred, lane), Ok(Data(..))))
        {
            if timer.is_some() {
                return Err("data-dependent virtual clock path".into());
            }
            let join = if matches!(&block.term,Terminator::Cond{yes,no,..} if yes.target.0<=pc && no.target.0>pc)
            {
                state.masked_loop(k, pc, &lanes, &mut budget)?
            } else {
                state.diamond(k, pc, &lanes, *pred, &mut budget)?
            };
            pending.entry(join).or_default().extend(lanes);
            continue;
        }
        for lane in lanes {
            let e = match &block.term {
                Terminator::Return => continue,
                Terminator::Branch(e) => e,
                Terminator::Cond { pred, yes, no } => {
                    if let Some(taken) = guarded_edge {
                        if taken { yes } else { no }
                    } else if state.get(*pred, lane)?.number()? != 0 {
                        yes
                    } else {
                        no
                    }
                }
                _ => return Err("unreachable specialized path".into()),
            };
            let args = e
                .args
                .iter()
                .map(|&id| state.get(id, lane))
                .collect::<Result<Vec<_>>>()?;
            for (dst, v) in k.blocks[e.target.0].args.iter().zip(args) {
                state.put(dst.id, lane, v)?;
            }
            pending.entry(e.target.0).or_default().push(lane);
        }
        // Some loops branch directly to the header on one side and
        // through a straight-line latch on the other. Finish the latch
        // before any lanes start another iteration at the smaller ID.
        if let Terminator::Cond { yes, no, .. } = &block.term {
            for (head, tail) in [(yes, no), (no, yes)] {
                let h = head.target.0;
                let t = tail.target.0;
                if h <= pc
                    && t > pc
                    && pending.contains_key(&t)
                    && pending
                        .first_key_value()
                        .is_some_and(|(&first, _)| first == h)
                    && matches!(&k.blocks[t].term,Terminator::Branch(e) if e.target.0==h)
                {
                    latch = Some(t);
                }
            }
        }
    }
    if let Some(history) = profile
        && (!history.is_empty() || state.fault.is_none())
    {
        return Err("incomplete or static profile".into());
    }
    if spec.shared > 65536 {
        state.finish_staging()?;
    }
    if state.phase != runtime::rendezvous::Phase::Idle
        && state.phase != runtime::rendezvous::Phase::Complete
    {
        return Err("incomplete reserved protocol".into());
    }
    if state.b.audit_lds
        && (state
            .b
            .steps
            .iter()
            .any(|s| matches!(s.kind, Kind::Exchange))
            || !spec.runtime
                && k.blocks
                    .iter()
                    .flat_map(|b| &b.insts)
                    .any(|i| matches!(i.op, Op::AsyncCopy { .. })))
    {
        return Err("incompatible indirect LDS synchronization".into());
    }
    if state.private_bytes != 0 && !scalar {
        state.b.zero_lds =
            spec.shared.next_multiple_of(16) + private_bytes.next_multiple_of(16) * width;
    }
    if let Some(timer) = timer {
        timer.finish(&mut state);
    }
    if let Some(fault) = state.fault {
        let n = spec.images.len() + spec.regions.len();
        if n >= 44
            || (!spec.runtime
                && state.b.written.is_empty()
                && !state.b.ready_poll
                && state.b.ticks.is_none())
        {
            return Err("unsupported trap ABI".into());
        }
        let buffer = if spec.runtime { 10 } else { sg(8 * n as u64) };
        state.b.fault_bytes = 4 * state.count;
        let four = state.imm(4);
        let at = state.alu(Alu::Mul, state.global_id, four);
        state.b.push(Kind::Store(buffer, 4), &[at, fault]);
        state.b.written.insert(buffer);
    }
    if state.records > 0 && spec.runtime {
        state.finish_runtime_log()?;
    } else if state.records > 0 {
        let base = spec.log.ok_or("missing printf storage")?;
        let Global(s, offset) = spec.image(Space::Global, base as u64)? else {
            return Err("invalid printf binding".into());
        };
        let addr = state.imm(offset as u32);
        let count = state.imm(state.records as u32);
        let enabled = state.predicate(&[0])?;
        state.b.push(Kind::Store(s, 4), &[addr, count, enabled]);
        state.b.written.insert(s);
    }
    state.finish_ticket()?;
    state.check_aliases()?;
    state.access.retain(|&(s, _, _), _| s != 0);
    Ok(state.access)
}

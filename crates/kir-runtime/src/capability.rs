// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in, pre-lowering checks for a small Core compute subset. A positive
//! report is neither a code generation result nor permission to dispatch.
use kir::interp::{FloatMode, Launch};
use kir::ir::{
    Alu, Barrier, Float, Op, Ordering, Scalar, Scope, Shuffle, Space, Special, Terminator, Type,
    Vote,
};
use kir::requirements::{KernelRequirements, LOGICAL_WARP_SIZE, Operation, Requirement};

pub const G13_DIRECT_PARAMETER_BYTES: usize = 112;
/// Software budget for the largest CTA storage requested by the pinned cases.
/// This says nothing about physical LDS capacity on a particular GPU.
pub const WAVE64_SIM_SHARED_BYTES: usize = 96 * 1024;
pub const MAX_WORKGROUP_THREADS: u32 = 1024;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum WarpBarriers {
    Unavailable,
    SameSite,
    AcrossSites,
}

/// A capability declaration, independent of the requested arithmetic and launch.
/// The built-in profiles use 64-bit global addresses and a single, fixed
/// workgroup schedule. Only the software simulator binds module storage.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct TargetEnvironment {
    pub name: &'static str,
    pub physical_width: u32,
    pub partition_wave64: bool,
    /// Software execution supplies KIR scalar operations and checks active
    /// masks and convergence at each collective and workgroup barrier.
    pub software_wave64: bool,
    pub warp_barriers: WarpBarriers,
    /// Budget for additional, reusable 32-bit emulation temporaries per lane.
    pub emulation_words: u32,
    pub fp32: FloatMode,
    pub fused_f32: bool,
    pub device_scope: bool,
    pub workgroup_barrier: bool,
    pub max_parameter_bytes: usize,
    /// Additional bytes in the direct parameter area if any grid axis is read.
    pub grid_size_bytes: usize,
    pub max_shared_bytes: usize,
    pub max_threads: u32,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Emulation {
    LaneModulo32,
    SelectBallotHalf,
    RebaseBroadcast,
    LogicalWarpRegister,
    MaskedShuffle,
    MaskedReduction,
    MaskedMatch,
    CheckedWarpBarrier,
    /// One serial execution, with program order and no external observers.
    SerializedMemory,
}

impl Emulation {
    /// Temporary 32-bit words per lane, reused after each operation.
    /// These strategies require no shared storage or extra barriers.
    pub fn temporary_words(self) -> u32 {
        match self {
            Self::LaneModulo32
            | Self::LogicalWarpRegister
            | Self::CheckedWarpBarrier
            | Self::SerializedMemory => 0,
            Self::SelectBallotHalf
            | Self::MaskedShuffle
            | Self::MaskedReduction
            | Self::MaskedMatch => 2,
            Self::RebaseBroadcast => 1,
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Support {
    Native,
    Emulated(Emulation),
    Unsupported(&'static str),
}

#[derive(Debug)]
pub struct Decision<'a> {
    pub requirement: &'a Requirement<'a>,
    pub support: Support,
}

#[derive(Debug)]
pub struct Assessment<'a> {
    pub target: TargetEnvironment,
    pub requirements: &'a KernelRequirements<'a>,
    pub launch: Option<Launch>,
    pub grid_size_bytes: usize,
    pub shared_bytes: Option<usize>,
    pub peak_emulation_words: u32,
    pub issues: Vec<&'static str>,
    pub decisions: Vec<Decision<'a>>,
}

impl Assessment<'_> {
    pub fn supported(&self) -> bool {
        self.issues.is_empty()
            && self
                .decisions
                .iter()
                .all(|d| !matches!(d.support, Support::Unsupported(_)))
    }
}

impl TargetEnvironment {
    pub const fn g13() -> Self {
        Self {
            name: "g13",
            physical_width: 32,
            partition_wave64: false,
            software_wave64: false,
            warp_barriers: WarpBarriers::SameSite,
            emulation_words: 0,
            fp32: FloatMode::G13,
            fused_f32: true,
            device_scope: true,
            workgroup_barrier: true,
            max_parameter_bytes: G13_DIRECT_PARAMETER_BYTES,
            grid_size_bytes: 3 * size_of::<u32>(),
            max_shared_bytes: 32 * 1024,
            max_threads: MAX_WORKGROUP_THREADS,
        }
    }

    /// Hypothetical profile for two logical warps on a single physical wave.
    pub const fn wave64_model() -> Self {
        Self {
            name: "wave64-model",
            physical_width: 64,
            partition_wave64: true,
            warp_barriers: WarpBarriers::Unavailable,
            emulation_words: 2,
            grid_size_bytes: 0,
            fp32: FloatMode::Ptx,
            ..Self::g13()
        }
    }

    /// Functional software target. Participation and convergence are checked
    /// at execution, including the final partial physical wave in each CTA.
    pub const fn wave64_simulator(mode: FloatMode) -> Self {
        Self {
            name: "wave64-sim",
            software_wave64: true,
            max_shared_bytes: WAVE64_SIM_SHARED_BYTES,
            warp_barriers: WarpBarriers::SameSite,
            fp32: mode,
            ..Self::wave64_model()
        }
    }

    /// Reassess every supplied launch, even when reusing the same verified IR.
    pub fn assess<'a>(
        self,
        req: &'a KernelRequirements<'a>,
        launch: Option<Launch>,
    ) -> Assessment<'a> {
        let k = req.kernel();
        let mut issues = Vec::new();
        let grid_size_bytes = if req.operations().iter().any(|r| {
            matches!(
                r.operation.op,
                Op::Special(Special::NctaidX | Special::NctaidY | Special::NctaidZ)
            )
        }) {
            self.grid_size_bytes
        } else {
            0
        };
        if k.layout
            .param
            .checked_add(grid_size_bytes)
            .is_none_or(|n| n > self.max_parameter_bytes)
        {
            issues.push("parameters plus grid dimensions exceed the direct ABI limit");
        }
        if !self.software_wave64 && (k.layout.local != 0 || !k.data.is_empty()) {
            issues.push("private storage or static module data requires a different ABI");
        }
        if k.blocks.iter().any(|b| b.term == Terminator::Unreachable) {
            issues.push("unreachable terminator requires proof that the path cannot execute");
        }
        let dynamic = launch.map_or(0, |l| l.dynamic_shared);
        let shared_bytes = if self.software_wave64 {
            // Match execute_grid, including the reserved cooperative scratch
            // and the reduction word used by the standalone ABI.
            k.shared_allocation(dynamic)
        } else {
            k.layout.shared.checked_add(dynamic)
        };
        match shared_bytes {
            None if self.software_wave64 && k.layout.shared.checked_add(dynamic).is_some() => {
                issues.push("shared memory overlaps reserved workgroup storage")
            }
            Some(n) if n <= self.max_shared_bytes => {}
            _ => issues.push("static plus dynamic shared memory exceeds target limit"),
        }
        let threads = launch.and_then(|l| {
            let count = l.block.into_iter().try_fold(1_u32, u32::checked_mul);
            if l.grid.contains(&0) || count.is_none_or(|n| n == 0 || n > self.max_threads) {
                issues.push("invalid grid or workgroup size");
                None
            } else {
                count
            }
        });
        let decisions: Vec<_> = req
            .operations()
            .iter()
            .map(|requirement| Decision {
                requirement,
                support: self.resolve(req, &requirement.operation, threads),
            })
            .collect();
        let peak_emulation_words = decisions
            .iter()
            .map(|d| match d.support {
                Support::Emulated(e) => e.temporary_words(),
                _ => 0,
            })
            .max()
            .unwrap_or_default();
        if peak_emulation_words > self.emulation_words {
            issues.push("subgroup emulation exceeds the per-lane temporary budget");
        }
        Assessment {
            target: self,
            requirements: req,
            launch,
            grid_size_bytes,
            shared_bytes,
            peak_emulation_words,
            issues,
            decisions,
        }
    }

    fn resolve(
        self,
        req: &KernelRequirements<'_>,
        op: &Operation<'_>,
        threads: Option<u32>,
    ) -> Support {
        use Support::{Native, Unsupported};
        if matches!(op.op, Op::Opaque { .. } | Op::OpaqueTexture(_)) {
            return Unsupported("opaque operation has no portable semantics");
        }
        if op.observes_subgroup() {
            return self.subgroup(req, op, threads);
        }
        let accepts_type = |ty| {
            if self.software_wave64 {
                // Private bytes belong to one invocation. Constants and
                // globals come from the case's initialized module image.
                return !matches!(ty, Type::Fragment(..));
            }
            matches!(
                ty,
                Type::I32
                    | Type::I64
                    | Type::PRED
                    | Type::Scalar(Scalar::F32 | Scalar::I16)
                    | Type::Ptr(Space::Global | Space::Shared | Space::Param | Space::Generic)
            )
        };
        if !op.inputs.iter().all(|i| accepts_type(i.ty))
            || !op.outputs.iter().copied().all(accepts_type)
        {
            return Unsupported("type or address space outside the profile");
        }
        match op.op {
            // These pure scalar operations go through the interpreter, after
            // type checks. Hardware profiles still need specific lowering rules.
            Op::Alu { .. } | Op::Cmp { .. } | Op::Convert { .. } | Op::Undef
                if self.software_wave64 && self.fp32 == req.mode() && self.fused_f32 =>
            {
                Native
            }
            Op::Const(_) | Op::Address | Op::Bitcast | Op::Select => Native,
            Op::Sample(_) if self.software_wave64 && self.fp32 == req.mode() => Native,
            Op::SurfaceAddress(_) if self.software_wave64 => Native,
            Op::Special(Special::ReservedShared1) if self.software_wave64 => Native,
            Op::Pack | Op::Extract(_) | Op::AddrBits | Op::IsSpace(_) if self.software_wave64 => {
                Native
            }
            Op::SpaceCast if self.software_wave64 => {
                if op.inputs[0].ty == Type::Ptr(Space::Param)
                    || op.outputs == [Type::Ptr(Space::Param)]
                {
                    Unsupported("parameter memory has no generic address tag")
                } else {
                    Native
                }
            }
            Op::SpaceCast
                if op.inputs[0].ty == Type::Ptr(Space::Generic)
                    && op.outputs == [Type::Ptr(Space::Global)] =>
            {
                Native
            }
            Op::AddrBits
                if op.inputs[0].ty == Type::Ptr(Space::Global) && op.outputs == [Type::I64] =>
            {
                Native
            }
            Op::Special(
                Special::TidX
                | Special::TidY
                | Special::TidZ
                | Special::NtidX
                | Special::NtidY
                | Special::NtidZ
                | Special::CtaidX
                | Special::CtaidY
                | Special::CtaidZ
                | Special::NctaidX
                | Special::NctaidY
                | Special::NctaidZ,
            ) => Native,
            Op::Cmp { .. } if matches!(op.inputs[0].ty, Type::I32 | Type::Scalar(Scalar::I16)) => {
                Native
            }
            Op::Convert {
                float,
                integral: false,
                ..
            } if *float == Float::default()
                && matches!(
                    (op.inputs[0].ty, op.outputs.as_slice()),
                    (Type::I32, [Type::I64]) | (Type::Scalar(Scalar::I16), [Type::I32])
                ) =>
            {
                Native
            }
            Op::Alu {
                kind: Alu::Shr,
                signed: false,
                ..
            } if op.outputs == [Type::Scalar(Scalar::I16)] => Native,
            Op::Alu { kind, float, .. } if op.outputs == [Type::Scalar(Scalar::F32)] => {
                if !matches!(kind, Alu::Add | Alu::Sub | Alu::Mul | Alu::Fma)
                    || *float != Float::default()
                {
                    Unsupported(
                        "FP32 operation or rounding, FTZ or saturation controls outside the profile",
                    )
                } else if req.mode() != self.fp32 {
                    Unsupported("requested FP32 semantics differ from target mode")
                } else if *kind == Alu::Fma && !self.fused_f32 {
                    Unsupported("explicit FP32 FMA requires a single rounding")
                } else {
                    Native
                }
            }
            Op::Alu {
                kind: Alu::Add | Alu::Mul,
                ..
            } if op.outputs == [Type::I64] => Native,
            Op::Alu {
                kind:
                    Alu::Add
                    | Alu::Sub
                    | Alu::Mul
                    | Alu::Mad
                    | Alu::And
                    | Alu::Or
                    | Alu::Xor
                    | Alu::Shl
                    | Alu::Shr,
                ..
            } if op.outputs == [Type::I32] => Native,
            // Every ordinary memory operation completes in program order.
            // Do not infer host visibility or cluster semantics from this.
            Op::Load(m) | Op::Store(m) | Op::Atomic { memory: m, .. } | Op::Fence(m)
                if self.software_wave64 =>
            {
                if !(m.scope == Scope::Cta || self.device_scope && m.scope == Scope::Gpu) {
                    Unsupported("memory scope unavailable")
                } else if m.order == Ordering::Relaxed {
                    Native
                } else {
                    Support::Emulated(Emulation::SerializedMemory)
                }
            }
            Op::AsyncCopy { .. } | Op::AsyncCommit | Op::AsyncWait(_) if self.software_wave64 => {
                Native
            }
            Op::Load(m) | Op::Store(m) => {
                let value = match op.op {
                    Op::Load(_) => op.outputs[0],
                    _ => op.inputs[1].ty,
                };
                if op.inputs[0].ty == Type::Ptr(Space::Generic) {
                    Unsupported("generic access needs a resolved address space")
                } else if !matches!(value, Type::I32 | Type::I64 | Type::Scalar(Scalar::F32)) {
                    Unsupported("memory access width outside the profile")
                } else if m.order != Ordering::Relaxed {
                    Unsupported("only relaxed memory accesses are modeled")
                } else if !(m.scope == Scope::Cta || self.device_scope && m.scope == Scope::Gpu) {
                    Unsupported("memory scope unavailable")
                } else if value == Type::I64 && op.inputs[0].ty != Type::Ptr(Space::Param) {
                    Unsupported("64-bit accesses require parameter memory")
                } else {
                    Native
                }
            }
            Op::Barrier {
                kind: Barrier::Sync | Barrier::Popc | Barrier::And | Barrier::Or,
                counted: false,
                ..
            } if self.workgroup_barrier
                && self.software_wave64
                && op.inputs[0].literal.is_none_or(|id| id < 16) =>
            {
                Native
            }
            Op::Barrier {
                kind: Barrier::Sync,
                counted: false,
                aligned: true,
            } if self.workgroup_barrier && op.inputs[0].literal == Some(0) => Native,
            Op::Barrier { .. } => Unsupported("workgroup barrier variant unavailable"),
            _ => Unsupported("operation variant outside the profile"),
        }
    }

    fn subgroup(
        self,
        req: &KernelRequirements<'_>,
        op: &Operation<'_>,
        threads: Option<u32>,
    ) -> Support {
        use Support::{Emulated, Native, Unsupported};
        if self.physical_width == LOGICAL_WARP_SIZE {
            return match op.op {
                Op::WarpBarrier if self.warp_barriers == WarpBarriers::Unavailable => {
                    Unsupported("warp barriers unavailable")
                }
                Op::WarpBarrier
                    if self.warp_barriers == WarpBarriers::SameSite
                        && req.possible_split_barrier().is_some() =>
                {
                    Unsupported("same-site warp barrier cannot guarantee a divergent rendezvous")
                }
                Op::Special(Special::LaneId | Special::WarpSize)
                | Op::Vote(Vote::Ballot)
                | Op::Shuffle(Shuffle::Idx | Shuffle::Bfly)
                | Op::WarpBarrier => Native,
                _ => Unsupported("subgroup operation outside the profile"),
            };
        }
        if self.physical_width != 64 || !self.partition_wave64 {
            return Unsupported("no implementation for logical groups of 32");
        }
        match op.op {
            Op::Special(Special::LaneId) => Emulated(Emulation::LaneModulo32),
            Op::Special(_) | Op::ActiveMask if self.software_wave64 => {
                Emulated(Emulation::LogicalWarpRegister)
            }
            Op::Vote(_) if self.software_wave64 => Emulated(Emulation::SelectBallotHalf),
            Op::Shuffle(_) if self.software_wave64 => Emulated(Emulation::MaskedShuffle),
            Op::Redux { .. } if self.software_wave64 => Emulated(Emulation::MaskedReduction),
            Op::Match { .. } if self.software_wave64 => Emulated(Emulation::MaskedMatch),
            Op::WarpBarrier
                if self.software_wave64 && self.warp_barriers == WarpBarriers::SameSite =>
            {
                Emulated(Emulation::CheckedWarpBarrier)
            }
            Op::Vote(Vote::Ballot) | Op::Shuffle(Shuffle::Idx) => {
                if req.kernel().blocks.len() != 1 || threads.is_none_or(|n| !n.is_multiple_of(64)) {
                    return Unsupported(
                        "partitioning requires a straight-line entry and complete physical waves",
                    );
                }
                if op.inputs.last().and_then(|i| i.literal) != Some(u64::from(u32::MAX)) {
                    return Unsupported("partitioning requires a literal full member mask");
                }
                if matches!(op.op, Op::Vote(_)) {
                    Emulated(Emulation::SelectBallotHalf)
                } else if matches!(op.inputs[1].literal, Some(0..=31))
                    && op.inputs[2].literal == Some(31)
                {
                    Emulated(Emulation::RebaseBroadcast)
                } else {
                    Unsupported("partitioning requires a literal source lane and full-width clamp")
                }
            }
            _ => Unsupported("no partitioned implementation of this subgroup operation"),
        }
    }
}

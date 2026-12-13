// SPDX-License-Identifier: MIT OR Apache-2.0
//! Pure-Rust optimizing backend passes for `agx-codegen`:
//! 1. Counted loop unrolling ([`unroll`])
//! 2. Peepholes, FMA fusion, copy propagation, and DCE ([`peephole`])
//! 3. Latency-aware per-block list scheduling ([`schedule`])
//! 4. Chaitin-Briggs graph-coloring register allocation with move coalescing ([`regalloc`])

pub mod peephole;
pub mod regalloc;
pub mod schedule;
pub mod unroll;

pub use peephole::{FpPolicy, PeepholeStats, run_peepholes, run_peepholes_with_policy};
pub use regalloc::{
    RegAllocError, RegAllocStats, ScoreboardPolicy, allocate_and_emit,
    allocate_and_emit_with_options, color_vregs, color_vregs_with_options,
};
pub use schedule::{SchedulePolicy, ScheduleStats, schedule_program, schedule_program_with_policy};
pub use unroll::{UnrollStats, unroll_loops};

use crate::mir::VProgram;
use crate::usc::UscDescriptor;
use crate::verify::VerifyLimits;
use crate::{AgxBinary, CodegenError};

/// Fine-grained compiler optimization knobs exposed for evolutionary / autotuning search.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct OptTune {
    pub unroll_factor: usize,
    pub peephole: bool,
    pub fp_policy: FpPolicy,
    pub schedule: SchedulePolicy,
    pub scoreboard: ScoreboardPolicy,
    pub coalesce_moves: bool,
}

impl Default for OptTune {
    fn default() -> Self {
        Self {
            unroll_factor: 4,
            peephole: true,
            fp_policy: FpPolicy::Contract,
            schedule: SchedulePolicy::CriticalPath,
            scoreboard: ScoreboardPolicy::RoundRobin,
            coalesce_moves: true,
        }
    }
}

impl OptTune {
    /// Select backend defaults without changing the caller's numerical policy.
    #[must_use]
    pub fn for_tier(tier: kir::OptimizationTier, fp_policy: FpPolicy) -> Self {
        let mut tune = Self {
            fp_policy,
            ..Self::default()
        };
        if tier == kir::OptimizationTier::O1 {
            tune.unroll_factor = 1;
            tune.schedule = SchedulePolicy::ProgramOrder;
            tune.coalesce_moves = false;
        }
        tune
    }
}

/// Optimization level for [`compile_vprogram`].
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum OptLevel {
    /// No unrolling, no peepholes, no scheduling; naive monotonic GPR assignment (for `-O0`
    /// equivalence comparison).
    O0,
    /// Full optimizing pipeline: counted loop unrolling (4x), peephole/FMA-fusion/DCE,
    /// latency-aware list scheduling, and Chaitin-Briggs graph-coloring register allocation.
    O2 { unroll_factor: usize },
    /// Compare three schedules under one arithmetic and wait policy.
    O3 {
        schedule: Option<SchedulePolicy>,
        fp_policy: FpPolicy,
        scoreboard: ScoreboardPolicy,
    },
    /// Explicitly tuned optimization pipeline (used by `fabimacptx evolve` and `--sched`/`--sb`).
    Custom(OptTune),
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum ScheduleTrial {
    Duplicate,
    RegisterLimit,
    Scored {
        cycles: u64,
        groups: u8,
        bytes: usize,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ScheduleSearch {
    pub selected: SchedulePolicy,
    /// Critical path, minimum register pressure, then load hoisting.
    pub trials: [ScheduleTrial; 3],
}

pub(crate) struct CompiledProgram {
    pub binary: AgxBinary,
    pub report: OptReport,
    pub silicon: Option<crate::SiliconBinary>,
}

/// Combined statistics from [`compile_vprogram`].
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct OptReport {
    pub unroll: UnrollStats,
    pub peephole: PeepholeStats,
    pub schedule: ScheduleStats,
    pub regalloc: RegAllocStats,
    pub search: Option<ScheduleSearch>,
    pub loads_reused: usize,
    pub stores_forwarded: usize,
    pub stores_removed: usize,
}

/// Compiles a [`VProgram`] into a statically verified [`AgxBinary`] at `opt_level`.
///
/// # Errors
/// Returns [`CodegenError`] if register allocation, static verification, encoding, or USC
/// descriptor packing fails.
pub fn compile_vprogram(
    prog: &VProgram,
    opt_level: OptLevel,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<(AgxBinary, OptReport), CodegenError> {
    let compiled = compile_candidates(prog, opt_level, uniform_gpu_va, shader_pc_offset)?;
    Ok((compiled.binary, compiled.report))
}

pub(crate) fn compile_candidates(
    prog: &VProgram,
    opt_level: OptLevel,
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<CompiledProgram, CodegenError> {
    let mut report = OptReport::default();
    let tune = match opt_level {
        OptLevel::O0 => {
            let (insts, stats) = allocate_naive_o0(prog)?;
            report.regalloc = stats;
            let binary = assemble(prog, &insts, uniform_gpu_va, shader_pc_offset)?;
            return Ok(CompiledProgram {
                binary,
                report,
                silicon: None,
            });
        }
        OptLevel::O2 { unroll_factor } => OptTune {
            unroll_factor,
            ..Default::default()
        },
        OptLevel::O3 {
            schedule,
            fp_policy,
            scoreboard,
        } => OptTune {
            schedule: schedule.unwrap_or_default(),
            fp_policy,
            scoreboard,
            ..Default::default()
        },
        OptLevel::Custom(tune) => tune,
    };
    let mut work = prog.clone();
    if tune.unroll_factor > 1 {
        report.unroll = unroll_loops(&mut work, tune.unroll_factor);
    }
    if tune.peephole {
        report.peephole = run_peepholes_with_policy(&mut work, tune.fp_policy);
    }
    let exhausted = || CodegenError::Codec(crate::CodecError::RegisterOutOfRange(128));
    let emit = |scheduled: &VProgram, mut stats: OptReport| {
        let (insts, ra) =
            match allocate_and_emit_with_options(scheduled, tune.coalesce_moves, tune.scoreboard) {
                Ok(out) => out,
                Err(RegAllocError::SpillRequired { .. }) => return Ok::<_, CodegenError>(None),
            };
        stats.regalloc = ra;
        let binary = assemble(scheduled, &insts, uniform_gpu_va, shader_pc_offset)?;
        Ok(Some(CompiledProgram {
            binary,
            report: stats,
            silicon: None,
        }))
    };
    if !matches!(opt_level, OptLevel::O3 { schedule: None, .. }) {
        report.schedule = schedule_program_with_policy(&mut work, tune.schedule);
        return emit(&work, report)?.ok_or_else(exhausted);
    }
    let mut seen = Vec::with_capacity(3);
    let mut search = ScheduleSearch {
        selected: SchedulePolicy::CriticalPath,
        trials: [ScheduleTrial::Duplicate; 3],
    };
    let mut winner = None;
    let mut baseline = (0, 0);
    let mut best = (0, 0, 0);
    for (i, policy) in [
        SchedulePolicy::CriticalPath,
        SchedulePolicy::MinRegPressure,
        SchedulePolicy::LoadHoist,
    ]
    .into_iter()
    .enumerate()
    {
        let mut scheduled = work.clone();
        let mut stats = report;
        stats.schedule = schedule_program_with_policy(&mut scheduled, policy);
        if seen.contains(&scheduled.blocks) {
            continue;
        }
        let candidate = emit(&scheduled, stats)?;
        seen.push(scheduled.blocks);
        let Some(mut compiled) = candidate else {
            if i == 0 {
                return Err(exhausted());
            }
            search.trials[i] = ScheduleTrial::RegisterLimit;
            continue;
        };
        let decoded = crate::decode::decode_program(&compiled.binary.code)?;
        let silicon = crate::lower_kir::encode_silicon(&compiled.binary, &decoded)?;
        let cycles = crate::sim::estimate_g13_cycles(&decoded).total_cycles;
        let groups = silicon.reg_groups;
        let bytes = silicon.code.len();
        search.trials[i] = ScheduleTrial::Scored {
            cycles,
            groups,
            bytes,
        };
        let score = (cycles, groups, bytes);
        if i == 0 {
            baseline = (cycles, groups);
        }
        // Shared memory is fixed by the common MIR. Ties stay with the baseline.
        if i == 0 || (cycles < baseline.0 && groups <= baseline.1 && score < best) {
            best = score;
            search.selected = policy;
            compiled.silicon = Some(silicon);
            winner = Some(compiled);
        }
    }
    let mut winner = winner.ok_or_else(exhausted)?;
    winner.report.search = Some(search);
    Ok(winner)
}

fn assemble(
    work: &VProgram,
    insts: &[crate::AgxInst],
    uniform_gpu_va: u64,
    shader_pc_offset: u32,
) -> Result<AgxBinary, CodegenError> {
    let limits = VerifyLimits {
        uniform_regs: work.uniform_regs,
        shared_memory_bytes: work.shared_bytes,
    };
    let uniform_half_u16 = work.uniform_regs.saturating_mul(2);
    if uniform_half_u16 > 63 {
        return Err(CodegenError::Usc(crate::UscError::InvalidUniformSize(
            u8::try_from(uniform_half_u16).unwrap_or(u8::MAX),
        )));
    }
    let uniform_half_regs = (uniform_half_u16 as u8).max(2);
    AgxBinary::assemble(
        work.name.clone(),
        insts,
        limits,
        UscDescriptor {
            uniform_gpu_va,
            uniform_start_half: 0,
            uniform_half_regs,
            shared_bytes: work.shared_bytes,
            shader_pc_offset,
            register_count: 2,
        },
    )
}

/// Naive `-O0` allocator: maps each distinct `VReg(i)` directly to physical `r(i)` without
/// graph coloring or move coalescing, for apples-to-apples `-O0` vs `-O2` measurement.
fn allocate_naive_o0(
    prog: &VProgram,
) -> Result<(Vec<crate::AgxInst>, RegAllocStats), CodegenError> {
    use crate::isa::{AgxInst, BaseAddr, MAX_GPR, Reg, Src};
    use crate::mir::{VBase, VInst, VReg, VSrc, VTerm};

    let map_r = |v: VReg| -> Result<Reg, CodegenError> {
        let idx = u8::try_from(v.0).map_err(|_| crate::CodecError::RegisterOutOfRange(255))?;
        if idx > MAX_GPR {
            return Err(crate::CodecError::RegisterOutOfRange(idx).into());
        }
        Ok(Reg::r32(idx))
    };
    let map_src = |s: VSrc| -> Result<Src, CodegenError> {
        match s {
            VSrc::Reg(v) => Ok(Src::Reg(map_r(v)?)),
            VSrc::Uniform(u) => Ok(Src::Uniform(u)),
            VSrc::Imm16(i) => Ok(Src::Imm16(i)),
        }
    };
    let map_base = |b: VBase| -> BaseAddr {
        match b {
            VBase::UniformPair(u) => BaseAddr::UniformPair(u),
        }
    };

    enum Item {
        Real(AgxInst),
        Jump(usize),
        BranchGe { a: Reg, b: Reg, target: usize },
    }
    impl Item {
        const fn byte_len(&self) -> usize {
            match self {
                Self::Real(i) => i.byte_len(),
                Self::Jump(_) => 6,
                Self::BranchGe { .. } => 8,
            }
        }
    }

    let mut items: Vec<Item> = Vec::new();
    let mut block_starts: Vec<usize> = Vec::with_capacity(prog.blocks.len());
    let mut max_gpr = 0u8;

    for (bi, block) in prog.blocks.iter().enumerate() {
        let cur_pc: usize = items.iter().map(Item::byte_len).sum();
        block_starts.push(cur_pc);

        for &vinst in &block.insts {
            if let Some(d) = vinst.def() {
                max_gpr = max_gpr.max(map_r(d)?.index);
            }
            match vinst {
                VInst::Nop => items.push(Item::Real(AgxInst::Nop)),
                VInst::ThreadgroupBarrier => items.push(Item::Real(AgxInst::ThreadgroupBarrier)),
                VInst::MemoryBarrier { scope } => {
                    items.push(Item::Real(AgxInst::MemoryBarrier { scope }));
                }
                VInst::MovImm32 { dst, imm } => {
                    items.push(Item::Real(AgxInst::MovImm32 {
                        dst: map_r(dst)?,
                        imm,
                    }));
                }
                VInst::Mov { dst, src } => {
                    items.push(Item::Real(AgxInst::Mov {
                        dst: map_r(dst)?,
                        src: map_src(src)?,
                    }));
                }
                VInst::GetSr { dst, sr } => {
                    items.push(Item::Real(AgxInst::GetSr {
                        dst: map_r(dst)?,
                        sr,
                    }));
                }
                VInst::IAdd { dst, a, b } => {
                    items.push(Item::Real(AgxInst::IAdd {
                        dst: map_r(dst)?,
                        a: map_src(a)?,
                        b: map_src(b)?,
                    }));
                }
                VInst::IShl { dst, a, shift } => {
                    items.push(Item::Real(AgxInst::IShl {
                        dst: map_r(dst)?,
                        a: map_r(a)?,
                        shift,
                    }));
                }
                VInst::Word { op, dst, a, b, c } => {
                    items.push(Item::Real(AgxInst::Word {
                        op,
                        dst: map_r(dst)?,
                        a: map_r(a)?,
                        b: map_r(b)?,
                        c: map_r(c)?,
                    }));
                }
                VInst::IMad { dst, a, b, c } => {
                    items.push(Item::Real(AgxInst::IMad {
                        dst: map_r(dst)?,
                        a: map_r(a)?,
                        b: map_r(b)?,
                        c: map_r(c)?,
                    }));
                }
                VInst::FAdd { dst, a, b } => {
                    items.push(Item::Real(AgxInst::FAdd {
                        dst: map_r(dst)?,
                        a: map_r(a)?,
                        b: map_r(b)?,
                    }));
                }
                VInst::FMul { dst, a, b } => {
                    items.push(Item::Real(AgxInst::FMul {
                        dst: map_r(dst)?,
                        a: map_r(a)?,
                        b: map_r(b)?,
                    }));
                }
                VInst::FFma { dst, a, b, c } => {
                    items.push(Item::Real(AgxInst::FFma {
                        dst: map_r(dst)?,
                        a: map_r(a)?,
                        b: map_r(b)?,
                        c: map_r(c)?,
                    }));
                }
                VInst::DeviceLoad {
                    dst,
                    base,
                    index,
                    shift,
                    format,
                } => {
                    // Naive O0: wait immediately after every load (zero latency hiding!).
                    items.push(Item::Real(AgxInst::DeviceLoad {
                        dst: map_r(dst)?,
                        base: map_base(base),
                        index: map_r(index)?,
                        shift,
                        format,
                        scoreboard: 0,
                    }));
                    items.push(Item::Real(AgxInst::Wait { slot: 0 }));
                }
                VInst::DeviceStore {
                    src,
                    base,
                    index,
                    shift,
                    format,
                } => {
                    items.push(Item::Real(AgxInst::DeviceStore {
                        src: map_r(src)?,
                        base: map_base(base),
                        index: map_r(index)?,
                        shift,
                        format,
                        scoreboard: 0,
                    }));
                    items.push(Item::Real(AgxInst::Wait { slot: 0 }));
                }
                VInst::LocalLoad {
                    dst,
                    offset,
                    format,
                } => {
                    items.push(Item::Real(AgxInst::LocalLoad {
                        dst: map_r(dst)?,
                        offset: map_r(offset)?,
                        format,
                    }));
                }
                VInst::LocalStore {
                    src,
                    offset,
                    format,
                } => {
                    items.push(Item::Real(AgxInst::LocalStore {
                        src: map_r(src)?,
                        offset: map_r(offset)?,
                        format,
                    }));
                }
            }
        }

        match block.term {
            VTerm::Stop => items.push(Item::Real(AgxInst::Stop)),
            VTerm::Jump(target) => {
                if target != bi + 1 {
                    items.push(Item::Jump(target));
                }
            }
            VTerm::BranchGe { a, b, yes, no } => {
                items.push(Item::BranchGe {
                    a: map_r(a)?,
                    b: map_r(b)?,
                    target: yes,
                });
                if no != bi + 1 {
                    items.push(Item::Jump(no));
                }
            }
        }
    }

    let mut out = Vec::with_capacity(items.len());
    let mut pc = 0usize;
    for item in &items {
        let len = item.byte_len();
        match *item {
            Item::Real(inst) => out.push(inst),
            Item::Jump(target) => {
                let target_pc = block_starts.get(target).copied().unwrap_or(0);
                out.push(AgxInst::JmpExecAny {
                    rel_bytes: (target_pc as i64 - pc as i64) as i32,
                });
            }
            Item::BranchGe { a, b, target } => {
                let target_pc = block_starts.get(target).copied().unwrap_or(0);
                out.push(AgxInst::ICmpGeBranch {
                    a,
                    b,
                    rel_bytes: (target_pc as i64 - pc as i64) as i32,
                });
            }
        }
        pc += len;
    }

    let stats = RegAllocStats {
        vregs_allocated: prog.next_vreg as usize,
        physical_gprs_used: max_gpr.saturating_add(1),
        moves_coalesced: 0,
    };
    Ok((out, stats))
}

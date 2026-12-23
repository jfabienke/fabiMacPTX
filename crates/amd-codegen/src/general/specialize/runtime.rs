// SPDX-License-Identifier: MIT OR Apache-2.0
//! Reusable block compiler. Keep the logical thread coordinates static,
//! while all parameter bytes, grid IDs and arena addresses remain dynamic.
use super::{
    Alu, Binding, Builder, Cell, Cmp, Data, Inst, Kernel, Kind, Launch, Memory, Missing, Num, Op,
    Reg, Result, Scalar, Space, Special, State, Type, volume, words,
};
use crate::general::{OperandPolicy, RuntimeEmit, SyncScope, bad, emit};
use crate::{
    AbiArg, AbiLayout, AmdArtifact, SimMemory, SimReport, execute_decoded,
    verify_hsaco_against_contract,
};
use amd_isa::AmdTarget;
use std::collections::HashMap;
use std::time::Instant;

mod image;
mod matrix;
pub(in crate::general) mod panel;
pub(super) mod rendezvous;
mod scalar;
const GLOBAL: u8 = 4;
const PARAM: u8 = 6;
const CONSTANT: u8 = 8;
const FAULT: u8 = 10;
const GRID: u8 = 12;
const LENGTH: u8 = 15;

// Re-lowering a kernel is expensive. Only offline comparison can use
// the larger limit, with a single alternate from the shared SSA body.
pub(crate) const RECOMPILE_LIMIT: usize = 512 * 1024;
const PAIRED_LIMIT: usize = 1024 * 1024;

fn comparison_window(large: bool, steps: &[crate::general::Step]) -> usize {
    // Longer reuse helped address calculations but raised pressure
    // across accumulator chains. Keep the usual window for FMA.
    if large && !steps.iter().any(|s| matches!(s.kind, Kind::Fma)) {
        96
    } else {
        48
    }
}

/// A verified native object with a fixed workgroup shape and runtime arguments.
/// Dispatch through the checked simulator, which enforces the arena contract.
#[derive(Debug)]
pub struct ReusableProgram {
    artifact: AmdArtifact,
    panel: Option<panel::Plan>,
    block: [u32; 3],
    params: usize,
    shared: usize,
    required: usize,
    sync: HashMap<usize, SyncScope>,
    audit_lds: bool,
    needs_private_lds: bool,
    log: Option<(usize, u32)>,
    faults: bool,
    frame: usize,
    multidimensional: bool,
    ordered: bool,
    clock: bool,
}

pub(super) fn irregular(k: &Kernel) -> bool {
    use kir::ir::Terminator;
    if k.layout.local != 0 || k.uses_reserved_shared() {
        return false;
    }
    let mut headers = std::collections::BTreeSet::new();
    k.blocks.iter().enumerate().any(|(i, b)| {
        matches!(&b.term,Terminator::Branch(e) if e.target.0<=i &&
        (!headers.insert(e.target.0) || matches!(k.blocks[e.target.0].term,Terminator::Cond{..})))
    })
}

// Software arrival counters use the timer for polling backoff. Charge
// per-lane issue time in the cyclic lowering instead of requiring a
// dispatch-wide clock result across divergent paths.
pub(super) fn timed_poll(k: &Kernel) -> bool {
    let instructions = || k.blocks.iter().flat_map(|b| &b.insts);
    instructions().any(|i| matches!(i.op, Op::Special(Special::GlobalTimer)))
        && instructions().any(|i| matches!(i.op, Op::NanoSleep))
        && instructions().any(|i| {
            matches!(
                i.op,
                Op::Atomic {
                    kind: kir::ir::Atomic::Inc,
                    memory: Memory {
                        scope: kir::ir::Scope::Cta,
                        order: kir::ir::Ordering::Release
                    },
                    ..
                }
            )
        })
        && !instructions().any(|i| matches!(i.op, Op::Special(Special::Clock64)))
}
pub(super) fn uses_clock(k: &Kernel) -> bool {
    if timed_poll(k) {
        return false;
    }
    k.blocks
        .iter()
        .flat_map(|b| &b.insts)
        .any(|i| matches!(i.op, Op::Special(Special::Clock64 | Special::GlobalTimer)))
}

pub(crate) fn abi() -> AbiLayout {
    let mut args = Vec::new();
    for (n, (name, pointer, read_only)) in [
        ("arena", true, false),
        ("params", true, true),
        ("constants", true, true),
        ("faults", true, false),
        ("grid_x", false, false),
        ("grid_y", false, false),
        ("grid_z", false, false),
        ("arena_len", false, false),
        ("shared_len", false, false),
        ("logical_cta", false, false),
        ("sync_offset", false, false),
    ]
    .into_iter()
    .enumerate()
    {
        args.push(AbiArg {
            name: name.into(),
            offset: if pointer {
                n as u32 * 8
            } else {
                32 + (n as u32 - 4) * 4
            },
            size: if pointer { 8 } else { 4 },
            is_global_buffer: pointer,
            is_const: read_only,
            type_name: if pointer { "uint*" } else { "uint" }.into(),
        });
    }
    args.push(AbiArg {
        name: "spill".into(),
        offset: 64,
        size: 8,
        is_global_buffer: true,
        is_const: false,
        type_name: "uint*".into(),
    });
    AbiLayout {
        args,
        kernarg_size: 72,
        kernarg_align: 8,
        enable_kernarg_ptr: true,
        enable_workgroup_id_x: true,
        enable_workitem_id_x: true,
    }
}

/// Compile without a case, grid, buffer map, argument values or training run.
pub fn compile_reusable(k: &Kernel, target: AmdTarget, block: [u32; 3]) -> Result<ReusableProgram> {
    compile_with_policy(k, target, block, OperandPolicy::Default, None, None)?
        .ok_or("missing incumbent".into())
}

// A paired comparison shares the verified lowering. Keep operand
// selection, scheduling, register allocation and verification independent.
pub(crate) fn compile_comparison_control(
    k: &Kernel,
    target: AmdTarget,
    block: [u32; 3],
) -> Result<(ReusableProgram, Option<ReusableProgram>)> {
    let mut alternative = None;
    let control = compile_with_policy(
        k,
        target,
        block,
        OperandPolicy::Default,
        None,
        Some(&mut alternative),
    )?
    .ok_or("missing incumbent")?;
    Ok((control, alternative))
}

/// Bound speculative recompilation of large unrolled programs. The limit
/// applies only to optional alternatives and never to the primary compiler.
pub(crate) fn compile_alternative(
    k: &Kernel,
    control: &ReusableProgram,
    policy: OperandPolicy,
) -> Result<Option<ReusableProgram>> {
    if control.uses_panel_dispatch()
        || control.artifact.report().code_bytes > RECOMPILE_LIMIT
        || super::super::opt::level() >= 28
        || uses_clock(k)
        // Regional polling advances logical time per active KIR instruction.
        // Keep the original bounds and dispatch reads on this path.
        || (policy != OperandPolicy::Words && timed_poll(k))
    {
        return Ok(None);
    }
    compile_with_policy(
        k,
        control.artifact.target(),
        control.block,
        policy,
        Some(control),
        None,
    )
}

fn compile_with_policy(
    k: &Kernel,
    target: AmdTarget,
    block: [u32; 3],
    policy: OperandPolicy,
    control: Option<&ReusableProgram>,
    paired: Option<&mut Option<ReusableProgram>>,
) -> Result<Option<ReusableProgram>> {
    let now = Instant::now();
    k.verify().map_err(bad)?;
    let width = volume(block)?;
    if width > 1024 || !target.arch().is_cdna() || k.layout.param > 65536 || k.layout.shared > 65536
    {
        return Err("unsupported reusable kernel dimensions".into());
    }
    let mut b = Builder::new(block, true);
    b.operands = policy;
    // The control has already discovered dynamic private addressing.
    // Avoid repeating a register-only layout that had to be discarded.
    b.needs_private_lds = control.is_some_and(|p| p.needs_private_lds);
    let multidimensional = k.blocks.iter().flat_map(|bl| &bl.insts).any(|i| {
        matches!(
            i.op,
            Op::Special(Special::CtaidY | Special::CtaidZ | Special::NctaidY | Special::NctaidZ)
        )
    });
    let needs_shared = k
        .blocks
        .iter()
        .flat_map(|bl| &bl.insts)
        .any(|i| i.results.iter().any(|d| d.ty == Type::Ptr(Space::Shared)));
    let log = k
        .data
        .iter()
        .find(|d| d.space == Space::Global && d.name == "__kir_printf_records" && d.size == 16388)
        .map(|d| d.offset as usize);
    if needs_shared
        && k.blocks
            .iter()
            .flat_map(|bl| &bl.insts)
            .any(|i| matches!(i.op, Op::Matrix(..)))
    {
        b.panel = Some(panel::Plan::new(k, block)?);
    }
    // Describe just a single workgroup's lane topology. No concrete launch
    // arguments, allocations, CTA IDs or payloads are passed to lowering.
    let mut spec = Binding {
        runtime: true,
        multidimensional,
        paired: false,
        serial: false,
        affine_grid: false,
        tile_groups: None,
        log,
        profile: None,
        step_limit: 0,
        grid: [1; 3],
        params: vec![],
        descriptors: Default::default(),
        mip_tables: Default::default(),
        regions: vec![],
        images: vec![],
        pointers: Default::default(),
        shared: if k.uses_reserved_shared() {
            32768
        } else if needs_shared {
            8192.max(k.layout.shared)
        } else {
            0
        },
    };
    if b.panel.is_some() {
        if paired.is_some() && target == AmdTarget::mi350x() && super::super::opt::level() < 28 {
            b.compact_tile = Some(Vec::new());
        }
        spec.shared = panel::MAX_STAGING;
        super::lower(k, &mut b, &spec)?;
        let program = panel::finish(k, b, target, now, paired)?;
        return Ok(Some(program));
    }
    if policy == OperandPolicy::Bounds
        || (paired.is_some()
            && target == AmdTarget::mi350x()
            && super::super::opt::level() < 28
            && !uses_clock(k)
            && !timed_poll(k))
    {
        b.spans = Some(Vec::new());
    }
    super::lower(k, &mut b, &spec)?;
    if k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Barrier {
                kind: kir::ir::Barrier::Or,
                ..
            }
        )
    }) {
        b.zero_lds = b.zero_lds.max(spec.shared.next_multiple_of(4) + 4);
    }
    if !(uses_clock(k)
        || b.written.contains(&GLOBAL)
        || (b.ready_poll && b.written.contains(&FAULT))
        || (b.written.contains(&FAULT)
            && k.blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, Op::Trap))))
        || b.written.iter().any(|s| !matches!(*s, GLOBAL | FAULT))
        || !b.checks.is_empty()
        || b.exclusive
        || !b.tile_code.is_empty()
        || b.ticks.is_some()
    {
        return Err("missing reusable output or unsupported schedule".into());
    }
    let log = if let Some(stride) = b.log_stride {
        let Kind::Literal(n) = b.steps[stride].kind else {
            return Err("missing record stride".into());
        };
        Some((log.ok_or("missing log")?, n))
    } else {
        None
    };
    // A dispatch-wide fence needs an execution order across CTAs. Submit
    // one physical group at a time in one stream, with a runtime group ID.
    let ordered = k.blocks.iter().flat_map(|b| &b.insts).any(|i| {
        matches!(
            i.op,
            Op::Fence(Memory {
                scope: kir::ir::Scope::Gpu | kir::ir::Scope::Sys,
                ..
            }) | Op::Store(Memory {
                order: kir::ir::Ordering::Release,
                ..
            }) | Op::Load(Memory {
                order: kir::ir::Ordering::Acquire,
                ..
            }) | Op::Atomic {
                memory: Memory {
                    order: kir::ir::Ordering::Acquire
                        | kir::ir::Ordering::Release
                        | kir::ir::Ordering::AcqRel
                        | kir::ir::Ordering::Sc,
                    ..
                },
                ..
            }
        )
    });
    if ordered {
        for step in &mut b.steps {
            if matches!(step.kind, Kind::Scalar(2)) {
                step.kind = Kind::Scalar(17);
            }
        }
    }

    // The physical stream does not retain volatile/ordered qualifiers.
    // Keep individual drains for the entire kernel in their presence.
    let serial = ordered
        || uses_clock(k)
        || k.blocks
            .iter()
            .flat_map(|b| &b.insts)
            .any(|i| matches!(i.op, Op::Load(m) if m.order != kir::ir::Ordering::Relaxed));
    let finish = |mut steps: Vec<crate::general::Step>,
                  policy: OperandPolicy,
                  control: Option<&ReusableProgram>,
                  now: Instant|
     -> Result<Option<ReusableProgram>> {
        let group = control.is_some()
            && target == AmdTarget::mi350x()
            && !serial
            && super::super::opt::level() >= 20;
        let masked_stores = group
            && !k
                .blocks
                .iter()
                .flat_map(|b| &b.insts)
                .any(|i| matches!(i.op, Op::Store(m) if m.order!=kir::ir::Ordering::Relaxed));
        // A tagged upper half either uses the original computed address
        // or folds the four-byte displacement into its memory instruction.
        for i in 0..steps.len() {
            if steps[i].kind != Kind::StoreHigh {
                continue;
            }
            if !masked_stores {
                steps[i].kind = Kind::Store(GLOBAL, 4);
            } else {
                if i == 0 || steps[i - 1].kind != Kind::Store(GLOBAL, 4) {
                    return Err("missing low store".into());
                }
                steps[i].inputs[0] = steps[i - 1].inputs[0];
            }
        }
        let compact_bounds = policy == OperandPolicy::Bounds;
        let large = control.is_some_and(|p| p.artifact.report().code_bytes > RECOMPILE_LIMIT);
        let scalarize = compact_bounds || super::super::opt::level() >= 28;
        super::super::opt::select_operands(&mut steps);
        // Compact arithmetic can shrink the IR below the ordinary CSE threshold.
        // Keep sharing nearby pure expressions even then. Avoid extending live
        // ranges across loop-carried register updates.
        if super::super::opt::level() >= 8
            && (steps.len() >= 1024 || policy == OperandPolicy::Words)
            && !steps.iter().any(|s| matches!(s.kind, Kind::Latch))
        {
            let window = comparison_window(large, &steps);
            super::super::number_expressions(&mut steps, window);
        }
        // First canonicalize address expressions and predicates, then compare
        // the exact operands for loads in the same memory epoch.
        if super::super::opt::level() >= 21 && !serial {
            super::super::schedule::reuse_loads(&mut steps);
        }
        // Select VALU operands first. Converting a frequently used argument
        // into an SGPR too early can displace an inline constant from SRC0.
        let prefetch = if super::super::opt::level() >= 22 && !serial {
            super::super::schedule::scalar_params(&mut steps, k.layout.param)
        } else {
            Vec::new()
        };
        if super::super::opt::level() >= 24 && (!uses_clock(k) || policy == OperandPolicy::Clock) {
            super::super::combine::select(&mut steps, super::super::opt::level());
        }
        if scalarize && !prefetch.is_empty() {
            super::super::schedule::uniform_operands(&mut steps);
        }
        // Ordered and volatile kernels can shorten the pure address check.
        // Keep individual waits, the CTA submission order and all memory
        // operations intact. Never forward the mutable ordered group ID.
        if compact_bounds && !serial {
            super::super::schedule::dispatch_operands(&mut steps);
        }
        let abi = abi();
        let near_boundary = !serial
            && control.is_some_and(|p| {
                let vgprs = p.artifact.report().vgpr_count;
                vgprs > 32 && matches!(vgprs % 8, 1 | 2)
            });
        let assemble = |steps: &[super::super::Step], pack: bool| -> Result<_> {
            let mut sync = HashMap::new();
            let mut branches = Vec::new();
            let (mut code, allocation) = emit(
                target,
                steps,
                &abi,
                width,
                b.zero_lds,
                &mut sync,
                Some(RuntimeEmit {
                    global_spills: true,
                    group_stores: control.is_some()
                        && target == AmdTarget::mi350x()
                        && !uses_clock(k),
                    branches: group.then_some(&mut branches),
                    pressure_limit: control
                        .map(|p| p.artifact.report())
                        .filter(|r| r.spill_count > 0 || r.rematerializations > 0)
                        .map(|r| r.spill_count),
                    prefetch: &prefetch,
                    pack,
                    direct_tid: pack
                        || matches!(policy, OperandPolicy::Words | OperandPolicy::Clock)
                        || large,
                }),
            )?;
            let saved = if group {
                super::super::schedule::group_load_waits(&mut code, &branches, &mut sync)?
            } else {
                if super::super::opt::level() >= 20 && !serial {
                    super::super::schedule::defer_load_waits(&mut code, sync.is_empty());
                }
                0
            };
            Ok((code, allocation, sync, saved))
        };
        let mut selected = match assemble(&steps, false) {
            Err(msg) if msg.starts_with("native backedge out of range") => {
                // Long-distance CSE increases register pressure. Use it only
                // when needed to fit the signed 16-bit SOPP displacement.
                super::super::number_expressions(&mut steps, 1400);
                assemble(&steps, false)?
            }
            other => other?,
        };
        // CDNA4 allocates eight VGPRs at a time. Try one local reschedule
        // near a boundary, and keep its sync offsets only if it saves a
        // whole group without adding instructions, waits or spill traffic.
        if near_boundary && selected.1.spills == 0 {
            use amd_isa::AmdInst;
            let groups = |code: &[AmdInst]| crate::hsaco::register_high_water(code).1.div_ceil(8);
            let waits = |code: &[AmdInst]| {
                code.iter()
                    .filter(|i| matches!(i, AmdInst::SWaitCnt(_)))
                    .count()
            };
            super::super::schedule::late_constants(&mut steps);
            if let Ok(trial) = assemble(&steps, true)
                && trial.1.spills == 0
                && trial.1.frame == selected.1.frame
                && groups(&trial.0) < groups(&selected.0)
                // Compare the schedules before the new drain grouping.
                // Otherwise a single saved wait can cost a full VGPR group.
                && trial.0.len()+trial.3 <= selected.0.len()+selected.3
                && waits(&trial.0)+trial.3 <= waits(&selected.0)+selected.3
            {
                selected = trial;
            }
        }
        let (code, allocation, sync, _) = selected;
        let artifact = crate::lower::finalize_artifact(
            target,
            "kir_main",
            width.next_multiple_of(64),
            abi,
            32,
            "reusable",
            true,
            &code,
            now.elapsed().as_micros() as u64,
        )
        .map_err(bad)?
        .with_allocation(allocation);
        if serial && let Some(base) = control {
            // Serial kernels retain every user memory drain. The control
            // drains each private spill word, while the alternative can
            // share a drain between stores to distinct private slots.
            let prior = base.artifact.report();
            let before = prior
                .wait_count
                .checked_sub(prior.spill_loads + prior.spill_stores);
            let after = artifact
                .report()
                .wait_count
                .checked_sub(allocation.loads + allocation.store_drains);
            if before.is_none() || before != after {
                return Ok(None);
            }
        }
        Ok(Some(ReusableProgram {
            panel: None,
            artifact,
            log,
            multidimensional,
            clock: uses_clock(k),
            ordered,
            block,
            params: k.layout.param,
            shared: k.layout.shared,
            required: b.required_shared,
            sync,
            audit_lds: b.audit_lds,
            needs_private_lds: b.needs_private_lds,
            faults: b.fault_bytes > 0,
            frame: allocation.frame,
        }))
    };
    // Direct and paired bounds comparisons use the same recorded spans.
    let alternate = if let Some(spans) = b.spans.take() {
        let steps = compact_spans(&b.steps, spans)?;
        if policy == OperandPolicy::Bounds {
            return finish(steps, policy, control, now);
        }
        Some((steps, OperandPolicy::Bounds))
    } else if paired.is_some()
        && target == AmdTarget::mi350x()
        && super::super::opt::level() < 28
        && uses_clock(k)
    {
        // Keep the entire original predicated graph for clock programs.
        Some((b.steps.clone(), OperandPolicy::Clock))
    } else {
        None
    };
    let incumbent = finish(b.steps, policy, control, now)?;
    if let (Some(out), Some((steps, policy)), Some(base)) = (paired, alternate, &incumbent)
        && base.artifact.report().code_bytes <= PAIRED_LIMIT
    {
        *out = finish(steps, policy, Some(base), Instant::now())?;
    }
    Ok(incumbent)
}

pub(in crate::general) struct Span {
    start: Reg,
    end: Reg,
    address: Reg,
    high: Reg,
    bytes: u32,
}

fn compact_span(b: &mut Builder, address: Reg, high: Reg, bytes: u32) -> Reg {
    debug_assert!(bytes.is_power_of_two());
    let zero = b.push(Kind::Literal(0), &[]);
    // Keep independently foldable comparisons when either word is a
    // literal. The final-byte expression cannot wrap for aligned offsets.
    if matches!(b.steps[address].kind, Kind::Literal(_))
        || matches!(b.steps[high].kind, Kind::Literal(_))
    {
        let failed = b.push(Kind::Compare(Cmp::Ne, false), &[high, zero]);
        let length = b.push(Kind::Scalar(LENGTH), &[]);
        let mask = b.push(Kind::Literal(bytes - 1), &[]);
        let last = b.push(Kind::Binary(Alu::Or, false), &[address, mask]);
        let outside = b.push(Kind::Compare(Cmp::Ge, false), &[last, length]);
        let mut fault = b.push(Kind::Binary(Alu::Or, false), &[failed, outside]);
        if bytes > 1 {
            let mask2 = b.push(Kind::Literal(bytes - 1), &[]);
            let low = b.push(Kind::Binary(Alu::And, false), &[address, mask2]);
            let odd = b.push(Kind::Compare(Cmp::Ne, false), &[low, zero]);
            fault = b.push(Kind::Binary(Alu::Or, false), &[fault, odd]);
        }
        return fault;
    }
    // A naturally aligned start fits iff it is below the length rounded
    // down to a whole access. This also handles length < bytes. Combine
    // all error bits before normalizing for the active-lane predicate.
    let mask = b.push(Kind::Literal(bytes - 1), &[]);
    let invalid = if bytes == 1 {
        high
    } else {
        let low = b.push(Kind::Binary(Alu::And, false), &[address, mask]);
        b.push(Kind::Binary(Alu::Or, false), &[high, low])
    };
    let length = b.push(Kind::Scalar(LENGTH), &[]);
    let align = b.push(Kind::Literal(bytes.wrapping_neg()), &[]);
    let limit = b.push(Kind::Binary(Alu::And, false), &[length, align]);
    let outside = b.push(Kind::Compare(Cmp::Ge, false), &[address, limit]);
    let any = b.push(Kind::Binary(Alu::Or, false), &[invalid, outside]);
    b.push(Kind::Compare(Cmp::Ne, false), &[any, zero])
}

// Replace only the explicitly recorded private SSA regions. A use of an
// internal temporary outside its span signals a lowering error.
fn compact_spans(
    steps: &[crate::general::Step],
    spans: Vec<Span>,
) -> Result<Vec<crate::general::Step>> {
    let mut out = Builder::new([1; 3], true);
    out.steps.reserve(steps.len());
    let mut regs = vec![None; steps.len()];
    // Reuse only the pure predicate. Each access still updates the fault
    // under its own lane mask. Bound the live range to the local CSE window
    // and forget the predicate at control and synchronization boundaries.
    let mut previous = None;
    let mut sites = spans.into_iter().peekable();
    let mut i = 0;
    while i < steps.len() {
        let remap = |r: Reg| {
            regs.get(r)
                .copied()
                .flatten()
                .ok_or("internal span value escaped")
        };
        if let Some(site) = sites.next_if(|s| s.start == i) {
            let key = (remap(site.address)?, remap(site.high)?, site.bytes);
            let r = match previous {
                Some((old, r)) if key == old && out.steps.len() - r <= 48 => r,
                _ => compact_span(&mut out, key.0, key.1, key.2),
            };
            previous = Some((key, r));
            regs[site.end] = Some(r);
            i = site.end + 1;
        } else {
            let step = &steps[i];
            if matches!(
                step.kind,
                Kind::Repeat(..)
                    | Kind::Latch
                    | Kind::Guard(..)
                    | Kind::GuardLt(..)
                    | Kind::SkipIf
                    | Kind::EndSkip
                    | Kind::SharedSync
                    | Kind::ConditionalSync
                    | Kind::ConditionalWarp
                    | Kind::ScopedSync(..)
                    | Kind::SegmentSync(..)
                    | Kind::Fence
            ) {
                previous = None;
            }
            let inputs = step
                .inputs
                .iter()
                .copied()
                .map(remap)
                .collect::<std::result::Result<Vec<_>, _>>()?;
            regs[i] = Some(out.steps.len());
            out.steps.push(crate::general::Step {
                kind: step.kind,
                inputs,
            });
            i += 1;
        }
    }
    if sites.next().is_some() {
        return Err("unmatched bounds span".into());
    }
    Ok(out.steps)
}

/// Dispatch-only values for CUDA grid services. The compiler never
/// receives a particular grid width or an arena pointer.
#[derive(Clone, Copy, Debug, Default)]
pub struct RuntimeGrid {
    pub logical_x: Option<u32>,
    pub sync_offset: Option<usize>,
}
impl ReusableProgram {
    pub fn artifact(&self) -> &AmdArtifact {
        &self.artifact
    }
    pub fn physical_groups(&self) -> Option<u32> {
        if self.panel.is_some() {
            Some(64)
        } else {
            self.ordered.then_some(1)
        }
    }
    pub fn uses_panel_dispatch(&self) -> bool {
        self.panel.is_some()
    }
    pub fn uses_virtual_clock(&self) -> bool {
        self.clock
    }
    pub fn ordered_dispatches(&self) -> bool {
        self.ordered
    }
    pub fn requires_lds_audit(&self) -> bool {
        self.audit_lds
    }
    pub fn fault_bytes_per_group(&self) -> usize {
        if self.faults {
            self.block.iter().product::<u32>() as usize * 4
        } else {
            0
        }
    }
    pub fn logical_block(&self) -> [u32; 3] {
        self.block
    }
    /// Same host-visible requirements, including runtime shared storage.
    /// Instruction-indexed synchronization metadata stays with each image.
    pub(crate) fn same_dispatch_contract(&self, other: &Self) -> bool {
        self.artifact.target() == other.artifact.target()
            && self.artifact.contract() == other.artifact.contract()
            && self.panel == other.panel
            && self.block == other.block
            && self.params == other.params
            && self.shared == other.shared
            && self.required == other.required
            && self.audit_lds == other.audit_lds
            && self.log == other.log
            && self.faults == other.faults
            && self.frame == other.frame
            && self.multidimensional == other.multidimensional
            && self.ordered == other.ordered
            && self.clock == other.clock
    }
    pub(crate) fn validate_launch(
        &self,
        launch: Launch,
        params: &[u8],
        arena: &[u8],
    ) -> Result<(u32, u32)> {
        let groups = volume(launch.grid)?;
        let threads = groups
            .checked_mul(volume(self.block)?)
            .ok_or("dispatch overflow")?;
        if (self.clock && groups != 1)
            || launch.block != self.block
            || (!self.multidimensional && launch.grid[1..] != [1, 1])
            || groups > self.artifact.contract().max_grid_x
            || threads > 16_777_216
            || params.len() != self.params
            || self
                .shared
                .checked_add(launch.dynamic_shared)
                .is_none_or(|s| s < self.required || s > 65536)
            || arena.len() > i32::MAX as usize
        {
            return Err("incompatible reusable dispatch".into());
        }
        if let Some((offset, n)) = self.log
            && (groups > 1024 / n || arena.get(offset..offset + 4) != Some(&[0; 4]))
        {
            return Err("printf requires an empty log with enough record slots".into());
        }
        Ok((groups, threads))
    }
    pub fn simulate(
        &self,
        launch: Launch,
        params: &[u8],
        arena: &mut [u8],
        constant: &[u8],
        ranges: &[(usize, usize)],
    ) -> Result<SimReport> {
        self.simulate_with_ticks(launch, params, arena, constant, ranges)
            .map(|(r, _)| r)
    }
    /// Return the decoded virtual issue count when the program reads a KIR clock.
    pub fn simulate_with_ticks(
        &self,
        launch: Launch,
        params: &[u8],
        arena: &mut [u8],
        constant: &[u8],
        ranges: &[(usize, usize)],
    ) -> Result<(SimReport, Option<u32>)> {
        self.simulate_grid(
            launch,
            params,
            arena,
            constant,
            ranges,
            RuntimeGrid::default(),
        )
    }
    pub fn simulate_grid(
        &self,
        launch: Launch,
        params: &[u8],
        arena: &mut [u8],
        constant: &[u8],
        ranges: &[(usize, usize)],
        grid: RuntimeGrid,
    ) -> Result<(SimReport, Option<u32>)> {
        if let Some(at) = grid.sync_offset
            && (grid.logical_x.is_some()
                || launch.grid != [1; 3]
                || at == 0
                || u32::try_from(at).is_err()
                || !at.is_multiple_of(4)
                || !ranges.contains(&(at, 8))
                || arena.get(at..at.saturating_add(8)) != Some(&[0; 8]))
        {
            return Err("invalid coordination buffer".into());
        }
        let mut logical = launch.grid;
        if let Some(x) = grid.logical_x {
            if launch.grid != [1; 3] || !(2..=i32::MAX as u32).contains(&x) {
                return Err("invalid logical replay width".into());
            }
            logical[0] = x;
        }
        if let Some(plan) = &self.panel {
            return plan.execute(self, launch, params, arena, ranges, logical);
        }
        let art = &self.artifact;
        let (groups, threads) = self.validate_launch(launch, params, arena)?;
        let info = verify_hsaco_against_contract(art.hsaco_bytes(), art.target(), art.contract())
            .map_err(bad)?;
        let code = &art.hsaco_bytes()[info.code_file_offset..][..info.code_bytes];
        let insts = amd_isa::decode_program(art.target().arch(), code).map_err(bad)?;
        let mut mem = SimMemory::new();
        mem.separate_word_arrays();
        if self.audit_lds {
            mem.audit_lds(info.descriptor.group_segment_fixed_size, &self.sync);
        }
        let base = mem.alloc("global", arena, true);
        mem.audit_arena(base, arena.len(), ranges)?;
        let args = mem.alloc("params", params, false);
        let ro = mem.alloc("constants", constant, false);
        let faults = mem.alloc(
            "faults",
            &vec![
                0;
                if self.faults {
                    threads as usize * if self.clock { 8 } else { 4 }
                } else {
                    4
                }
            ],
            true,
        );
        let mut bytes = [base, args, ro, faults].map(u64::to_le_bytes).concat();
        bytes.extend(logical.map(u32::to_le_bytes).as_flattened());
        bytes.extend((arena.len() as u32).to_le_bytes());
        bytes.extend(((self.shared + launch.dynamic_shared) as u32).to_le_bytes());
        bytes.resize(56, 0);
        let sync = u32::try_from(grid.sync_offset.unwrap_or_default())
            .map_err(|_| "coordination offset exceeds the ABI")?;
        bytes.extend(sync.to_le_bytes());
        bytes.resize(64, 0); // alignment padding before the spill pointer
        let scratch_bytes = self
            .frame
            .checked_mul(art.contract().block_x as usize)
            .and_then(|n| n.checked_mul(if self.ordered { 1 } else { groups as usize }))
            .filter(|&n| n <= 256 * 1024 * 1024)
            .ok_or("dispatch spill storage exceeds 256 MiB")?;
        let scratch = mem.alloc("spill", &vec![0; scratch_bytes.max(4)], true);
        bytes.extend(scratch.to_le_bytes());
        let ka = mem.alloc("kernarg", &bytes, false);
        let mut result = SimReport {
            workgroups: 0,
            waves_executed: 0,
            instructions_executed: 0,
        };
        let (submissions, physical) = if self.ordered {
            (groups, 1)
        } else {
            (1, groups)
        };
        for cta in 0..submissions {
            if cta > 0 {
                bytes[52..56].copy_from_slice(&cta.to_le_bytes());
                mem.next_dispatch(ka, &bytes)?;
            }
            let stats = execute_decoded(
                art.target(),
                &info.descriptor,
                &insts,
                physical,
                art.contract().block_x,
                ka,
                &mut mem,
            )
            .map_err(bad)?;
            result.workgroups += stats.workgroups;
            result.waves_executed += stats.waves_executed;
            result.instructions_executed += stats.instructions_executed;
        }
        let status = mem.payload_at(faults).ok_or("missing fault report")?;
        let (fault_words, ticks) = if self.clock {
            let (flags, clock) = status.split_at(threads as usize * 4);
            let ticks = u32::from_le_bytes(clock[..4].try_into().map_err(bad)?);
            if ticks == 0
                || u64::from(ticks) > launch.step_limit
                || clock
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .any(|x| *x != ticks.to_le_bytes())
            {
                return Err("invalid or divergent virtual time".into());
            }
            (flags, Some(ticks))
        } else {
            (status, None)
        };
        if fault_words.iter().any(|&v| v != 0) {
            return Err("reusable dispatch trapped".into());
        }
        arena.copy_from_slice(mem.payload_at(base).ok_or("missing output arena")?);
        Ok((result, ticks))
    }
}

fn static_generic_space(ptrs: &[Cell], space: Space) -> bool {
    ptrs.iter().all(|v| match v {
        Num(raw) => {
            kir::interp::cast_address(Type::Ptr(Space::Generic), Type::Ptr(space), *raw).is_ok()
        }
        _ => false,
    })
}

pub(super) fn bytes(t: Type) -> Result<usize> {
    Ok(match t {
        Type::Scalar(Scalar::I8) => 1,
        Type::Scalar(Scalar::I16 | Scalar::F16) | Type::Vector(2, Scalar::I8) => 2,
        Type::Vector(4, Scalar::I8) | Type::Vector(2, Scalar::I16 | Scalar::F16) => 4,
        Type::Ptr(Space::Global) => 8,
        _ => words(t)? * 4,
    })
}
impl State<'_> {
    pub(in crate::general::specialize) fn runtime_fault(
        &mut self,
        lanes: &[usize],
        mut failed: Reg,
    ) -> Result<()> {
        if let Some(active) = self.mem_predicate(lanes)? {
            failed = self.alu(Alu::And, active, failed);
        }
        self.fault = Some(if let Some(prev) = self.fault {
            self.alu(Alu::Or, prev, failed)
        } else {
            failed
        });
        Ok(())
    }
    fn checked_address(
        &mut self,
        lanes: &[usize],
        slot: u8,
        ptr: &[Cell],
        n: usize,
    ) -> Result<Reg> {
        let at = self.word(lanes, ptr, false)?;
        if slot != PARAM {
            let hi = self.word(lanes, ptr, true)?;
            let z = self.imm(0);
            // The high word and misalignment bits must both vanish.
            // Normalize after OR so the active-lane mask still sees 0 or 1.
            let combined = self.b.operands == OperandPolicy::Words && n > 1;
            let invalid = if combined {
                let mask = self.imm(n as u32 - 1);
                let low = self.alu(Alu::And, at, mask);
                self.alu(Alu::Or, hi, low)
            } else {
                hi
            };
            let mut failed = self.cmp(Cmp::Ne, invalid, z);
            if slot == GLOBAL {
                let len = self.b.push(Kind::Scalar(LENGTH), &[]);
                let size = self.imm(n as u32);
                let small = self.cmp(Cmp::Lt, len, size);
                let limit = self.alu(Alu::Sub, len, size);
                let outside = self.cmp(Cmp::Gt, at, limit);
                failed = self.alu(Alu::Or, failed, small);
                failed = self.alu(Alu::Or, failed, outside);
            }
            if n > 1 && !combined {
                let mask = self.imm(n as u32 - 1);
                let low = self.alu(Alu::And, at, mask);
                let odd = self.cmp(Cmp::Ne, low, z);
                failed = self.alu(Alu::Or, failed, odd);
            }
            if slot == GLOBAL
                && n.is_power_of_two()
                && let Some(sites) = &mut self.b.spans
            {
                sites.push(Span {
                    start: z,
                    end: failed,
                    address: at,
                    high: hi,
                    bytes: n as u32,
                });
            }
            self.runtime_fault(lanes, failed)?;
        }
        Ok(at)
    }
    fn transfer(
        &mut self,
        lanes: &[usize],
        slot: u8,
        ptr: &[Cell],
        data: Option<&[Cell]>,
        n: usize,
    ) -> Result<Cell> {
        let at = self.checked_address(lanes, slot, ptr, n)?;
        let active = self.mem_predicate(lanes)?;
        // A declared, naturally aligned 64-bit parameter can use one
        // contiguous transfer. Never widen beyond the source access or
        // speculate a predicated, dynamic or user-buffer load.
        if super::super::opt::level() >= 7
            && slot == PARAM
            && data.is_none()
            && n == 8
            && active.is_none()
            && matches!(self.b.steps[at].kind,Kind::Literal(off) if off.is_multiple_of(8))
        {
            let lo = self.b.push(Kind::LoadPair(slot), &[at]);
            let hi = self.b.push(Kind::High, &[lo]);
            return Ok(Cell::from_words([lo, hi, 0, 0], 2));
        }
        let mut regs = [0; 4];
        let width = n.div_ceil(4);
        // Keep the address arithmetic outside a shared EXEC region.
        let second = if super::super::opt::level() >= 13 && n == 8 && active.is_some() {
            let four = self.imm(4);
            Some(self.alu(Alu::Add, at, four))
        } else {
            None
        };
        let mut low_store = None;
        for (j, out) in regs.iter_mut().enumerate().take(width) {
            let address = if j == 0 {
                at
            } else if let Some(next) = second {
                next
            } else {
                let off = self.imm(j as u32 * 4);
                self.alu(Alu::Add, at, off)
            };
            let mut inputs = vec![address];
            let kind = if let Some(values) = data {
                let col = values
                    .iter()
                    .map(|v| v.component(j))
                    .collect::<Result<Vec<_>>>()?;
                inputs.push(self.word(lanes, &col, false)?);
                self.b.written.insert(slot);
                Kind::Store(slot, n.min(4) as u8)
            } else {
                Kind::Load(slot, n.min(4) as u8)
            };
            // A literal module address may be published by several
            // lanes (e.g. a function-table selector). Sequence small
            // single-wave stores by lane ID with a VMEM drain each time.
            if slot == GLOBAL
                && data.is_some()
                && self.count <= 32
                && self.count > 1
                && ptr.iter().all(|v| matches!(v, Num(_)) && *v == ptr[0])
            {
                for &lane in lanes {
                    let id = self.imm(lane as u32);
                    let mut pred = self.cmp(Cmp::Eq, self.tid, id);
                    if let Some(p) = active {
                        pred = self.alu(Alu::And, pred, p);
                    }
                    self.b.push(kind, &[address, inputs[1], pred]);
                }
            } else {
                inputs.extend(active);
                // Only tag the second half of a single checked 8-byte write.
                // Exclude the lane-serialized publication path above.
                let kind = if j == 1 && low_store == Some(self.b.steps.len()) {
                    Kind::StoreHigh
                } else {
                    kind
                };
                *out = self.b.push(kind, &inputs);
                if n == 8 && j == 0 && slot == GLOBAL && data.is_some() && active.is_some() {
                    low_store = Some(self.b.steps.len());
                }
            }
        }
        Ok(if data.is_some() {
            Missing
        } else {
            Cell::from_words(regs, width)
        })
    }
    pub(super) fn finish_runtime_log(&mut self) -> Result<()> {
        let stride = self.b.log_stride.ok_or("unreserved log")?;
        self.b.steps[stride].kind = Kind::Literal(self.records as u32);
        let x = self.b.push(Kind::Scalar(GRID), &[]);
        let y = self.b.push(Kind::Scalar(GRID + 1), &[]);
        let z = self.b.push(Kind::Scalar(GRID + 2), &[]);
        let xy = self.alu(Alu::Mul, x, y);
        let groups = self.alu(Alu::Mul, xy, z);
        let count = self.alu(Alu::Mul, groups, stride);
        let addr = self.imm(self.spec.log.ok_or("missing log")? as u32);
        let zero = self.imm(0);
        let first = self.cmp(Cmp::Eq, self.global_id, zero);
        self.b.push(Kind::Store(GLOBAL, 4), &[addr, count, first]);
        Ok(())
    }
    fn runtime_shared_address(&mut self, lanes: &[usize], ptr: &[Cell], n: usize) -> Result<Reg> {
        let at = self.word(lanes, ptr, false)?;
        let len = self.b.push(Kind::Scalar(16), &[]);
        let size = self.imm(n as u32);
        let small = self.cmp(Cmp::Lt, len, size);
        let limit = self.alu(Alu::Sub, len, size);
        let outside = self.cmp(Cmp::Gt, at, limit);
        let mut invalid = self.alu(Alu::Or, small, outside);
        let highs = ptr
            .iter()
            .map(|&v| {
                if matches!(v, Data(_, None)) {
                    Ok(Num(0))
                } else {
                    v.part(true)
                }
            })
            .collect::<Result<Vec<_>>>()?;
        let high = self.word(lanes, &highs, false)?;
        let zero = self.imm(0);
        let large = self.cmp(Cmp::Ne, high, zero);
        invalid = self.alu(Alu::Or, invalid, large);
        self.runtime_fault(lanes, invalid)?;
        Ok(at)
    }
    // Generic pointers in KIR encode the address space above bit 60.
    // Lower each available space under a disjoint EXEC mask. Do not
    // speculate a VMEM load from a tagged shared or private address.
    fn tagged_transfer(
        &mut self,
        lanes: &[usize],
        ptr: &[Cell],
        data: Option<&[Cell]>,
        ty: Type,
    ) -> Result<Cell> {
        let n = bytes(ty)?;
        let outer = self.condition;
        let [lo, hi] = self.pair_words(lanes, ptr)?;
        let zero = self.imm(0);
        let mut valid = zero;
        let mut out = [zero; 4];
        let raw = vec![Data(lo, Some(zero)); lanes.len()];
        for space in [Space::Global, Space::Shared, Space::Local] {
            if space == Space::Local && (self.private_bytes < n || n < 4) {
                continue;
            }
            if space == Space::Shared && self.spec.shared < n {
                continue;
            }
            let tag = kir::interp::cast_address(Type::Ptr(space), Type::Ptr(Space::Generic), 0)
                .map_err(bad)?;
            let tag = self.imm((tag >> 32) as u32);
            let take = self.cmp(Cmp::Eq, hi, tag);
            valid = self.alu(Alu::Or, valid, take);
            self.condition = Some(if let Some(p) = outer {
                self.alu(Alu::And, p, take)
            } else {
                take
            });
            let value = match space {
                Space::Global => self.transfer(lanes, GLOBAL, &raw, data, n)?,
                Space::Shared => {
                    self.runtime_shared_address(lanes, &raw, n)?;
                    self.direct_shared(lanes, &vec![Data(lo, None); lanes.len()], data, ty)?
                }
                _ => self.private_access(lanes, &raw, data, ty)?,
            };
            if data.is_none() {
                for (j, word) in out.iter_mut().enumerate().take(n.div_ceil(4)) {
                    let v = value.component(j)?;
                    let reg = self.word(lanes, &vec![v; lanes.len()], false)?;
                    *word = self.select(take, reg, *word);
                }
            }
        }
        self.condition = outer;
        let invalid = self.cmp(Cmp::Eq, valid, zero);
        self.runtime_fault(lanes, invalid)?;
        Ok(Cell::from_words(out, n.div_ceil(4)))
    }
    pub(super) fn runtime_issue(
        &mut self,
        k: &Kernel,
        lanes: &[usize],
        i: &Inst,
        args: &[Vec<Cell>],
        source: Option<Type>,
    ) -> Result<bool> {
        let ty = i.results.first().map(|d| d.ty);
        if !k.uses_reserved_shared()
            && source == Some(Type::Ptr(Space::Generic))
            && self.direct
            && self.spec.shared >= 4
            && matches!(
                i.op,
                Op::Load(Memory {
                    scope: kir::ir::Scope::Cta,
                    ..
                }) | Op::Store(Memory {
                    scope: kir::ir::Scope::Cta,
                    ..
                }) | Op::Atomic {
                    memory: Memory {
                        scope: kir::ir::Scope::Cta,
                        ..
                    },
                    ..
                }
            )
        {
            let [lo, hi] = self.pair_words(lanes, &args[0])?;
            let tag =
                kir::interp::cast_address(Type::Ptr(Space::Shared), Type::Ptr(Space::Generic), 0)
                    .map_err(bad)?;
            let tag = self.imm((tag >> 32) as u32);
            let invalid = self.cmp(Cmp::Ne, hi, tag);
            self.runtime_fault(lanes, invalid)?;
            let mut raw = args.to_vec();
            raw[0].fill(Data(lo, None));
            return self.runtime_issue(k, lanes, i, &raw, Some(Type::Ptr(Space::Shared)));
        }
        if let Op::Alu {
            kind: kind @ (Alu::Add | Alu::Mul | Alu::Div),
            float:
                kir::ir::Float {
                    round: round @ (kir::ir::Rounding::Rp | kir::ir::Rounding::Rm),
                    ftz: false,
                    sat: false,
                },
            ..
        } = i.op
            && ty == Some(Type::Scalar(Scalar::F64))
        {
            let mode = if round == kir::ir::Rounding::Rp { 1 } else { 2 };
            let a = self.pair_words(lanes, &args[0])?;
            let b = self.pair_words(lanes, &args[1])?;
            let value = if kind == Alu::Div {
                self.rounded_div_f64(a, b, mode)?
            } else {
                let x = self.b.push(Kind::Pair, &a);
                let y = self.b.push(Kind::Pair, &b);
                let lo = self.b.push(Kind::Directed(kind, mode), &[x, y]);
                Data(lo, Some(self.b.push(Kind::High, &[lo])))
            };
            for &l in lanes {
                self.put(i.results[0].id, l, value)?;
            }
            return Ok(true);
        }
        if matches!(i.op, Op::Matrix(..) | Op::Tf32(_))
            || matches!(ty, Some(Type::Fragment(..)))
            || matches!(source, Some(Type::Fragment(..)))
        {
            self.warp_matrix(lanes, i, args)?;
            return Ok(true);
        }
        if k.uses_reserved_shared()
            && matches!(i.op, Op::Load(_) | Op::Store(_) | Op::Atomic { .. })
        {
            if source == Some(Type::Ptr(Space::Generic))
                && args[0].iter().all(|v| matches!(v, Num(_)))
            {
                let offsets = args[0]
                    .iter()
                    .map(|v| {
                        kir::interp::cast_address(
                            Type::Ptr(Space::Generic),
                            Type::Ptr(Space::Shared),
                            v.number()?,
                        )
                        .map(|v| v as usize)
                        .map_err(bad)
                    })
                    .collect::<Result<Vec<_>>>();
                if let Ok(offsets) = offsets
                    && offsets.iter().any(|&v| v >= kir::ir::RESERVED_SHARED_1)
                {
                    self.reserved(lanes, i, args, &offsets)?;
                    return Ok(true);
                }
            }
            if source == Some(Type::Ptr(Space::Shared))
                && !args[0]
                    .iter()
                    .all(|v| matches!(*v,Num(n) if n<=kir::ir::RESERVED_SHARED_1 as u64-16))
            {
                return Err("possible reserved memory alias".into());
            }
        }
        let value = match (&i.op, source) {
            (
                Op::Barrier {
                    kind: kir::ir::Barrier::Or,
                    counted: false,
                    ..
                },
                _,
            ) if self.direct
                && lanes.len() == self.count
                && args[0].iter().all(|v| *v == Num(0)) =>
            {
                // Reserve one private CTA word above the logical LDS range.
                if self.private_bytes != 0 || self.spec.shared > 65532 {
                    return Err("no CTA vote storage".into());
                }
                self.b.audit_lds = true;
                let scratch = self.spec.shared.next_multiple_of(4);
                let at = self.imm(scratch as u32);
                let zero = self.imm(0);
                let leader = self.cmp(Cmp::Eq, self.tid, zero);
                let active = self.condition.unwrap_or_else(|| self.imm(1));
                let init = self.alu(Alu::And, leader, active);
                let vote = self.word(lanes, &args[1], false)?;
                self.b.push(Kind::SharedWord(true, 4), &[at, zero, init]);
                self.b.push(Kind::ConditionalSync, &[active]);
                self.b.push(
                    Kind::SharedAtomic(amd_isa::LdsAtomic::Or),
                    &[at, vote, active],
                );
                self.b.push(Kind::ConditionalSync, &[active]);
                let result = self.b.push(Kind::SharedWord(false, 4), &[at, active]);
                self.b.push(Kind::ConditionalSync, &[active]);
                Data(result, None)
            }
            (Op::AsyncCommit | Op::AsyncWait(_), _) => return Ok(true),
            (Op::AsyncCopy { bytes, source }, Some(Type::Ptr(Space::Shared))) => {
                // KIR permits eager completion. Drain the VMEM read and
                // all LDS writes under the same execution predicate.
                let n = usize::from(*bytes);
                if !self.direct
                    || !matches!(n, 4 | 8 | 16)
                    || !matches!(source, kir::ir::CopySource::Full)
                        && !(matches!(source, kir::ir::CopySource::Size)
                            && args[2].iter().all(|&x| x == Num(n as u64)))
                {
                    return Err("unsupported partial async transfer".into());
                }
                let loaded = self.transfer(lanes, GLOBAL, &args[1], None, n)?;
                let at = self.runtime_shared_address(lanes, &args[0], n)?;
                let t = match n {
                    4 => Type::I32,
                    8 => Type::I64,
                    _ => Type::Vector(4, Scalar::I32),
                };
                self.direct_shared(
                    lanes,
                    &vec![Data(at, None); lanes.len()],
                    Some(&vec![loaded; lanes.len()]),
                    t,
                )?;
                return Ok(true);
            }
            (
                Op::Atomic {
                    kind: kir::ir::Atomic::Add,
                    signed: false,
                    memory,
                },
                Some(Type::Ptr(Space::Global)),
            ) if self.spec.log.is_some() && *memory == Memory::default() => {
                let base = self.spec.log.ok_or("missing log")?;
                if !args[0].iter().all(|&v| v == Num(base as u64))
                    || !args[1].iter().all(|&v| v == Num(1))
                    || self.condition.is_some()
                    || self.records + lanes.len() > 1024
                {
                    return Err("runtime-dependent printf allocation".into());
                }
                // A fixed number of reservations per workgroup allows a
                // deterministic prefix without coordinating workgroups.
                let stride = if let Some(r) = self.b.log_stride {
                    r
                } else {
                    let r = self.imm(0);
                    self.b.log_stride = Some(r);
                    r
                };
                let cta = self.b.push(Kind::Scalar(2), &[]);
                let start = self.alu(Alu::Mul, cta, stride);
                let rank = self.table(
                    lanes,
                    &(self.records as u32..(self.records + lanes.len()) as u32).collect::<Vec<_>>(),
                )?;
                self.records += lanes.len();
                Data(self.alu(Alu::Add, start, rank), None)
            }
            (
                Op::Fence(Memory {
                    order: kir::ir::Ordering::Sc,
                    scope: kir::ir::Scope::Sys | kir::ir::Scope::Gpu | kir::ir::Scope::Cta,
                }),
                _,
            ) => {
                // Private dispatch. VMEM and LDS operations are individually
                // drained. The arena audit rejects ordinary cross-lane races.
                self.b.push(Kind::Fence, &[]);
                return Ok(true);
            }
            (Op::Atomic { kind, signed, .. }, Some(Type::Ptr(Space::Global | Space::Generic))) => {
                use amd_isa::GlobalAtomicOp as A;
                use kir::ir::Atomic as K;
                if source == Some(Type::Ptr(Space::Generic))
                    && static_generic_space(&args[0], Space::Shared)
                {
                    return Ok(false);
                }
                let t = self.types[&i.args[1]];
                let op = match (*kind, t) {
                    (K::Add, Type::Scalar(Scalar::F32)) => A::AddF32,
                    (K::Add, Type::I32) => A::Add,
                    (K::Add, Type::Scalar(Scalar::F64)) => A::AddF64,
                    (K::Add, Type::I64) => A::AddX2,
                    (K::Exch, Type::I32) => A::Swap,
                    (K::Min, Type::I32) => {
                        if *signed {
                            A::SMin
                        } else {
                            A::UMin
                        }
                    }
                    (K::Max, Type::I32) => {
                        if *signed {
                            A::SMax
                        } else {
                            A::UMax
                        }
                    }
                    (K::And, Type::I32) => A::And,
                    (K::Or, Type::I32) => A::Or,
                    (K::Xor, Type::I32) => A::Xor,
                    (K::Inc, Type::I32) => A::Inc,
                    (K::Dec, Type::I32) => A::Dec,
                    (K::Cas, Type::I32) => A::CmpSwap,
                    _ => return Err(format!("unsupported global atomic {kind:?} {t:?}")),
                };
                let outer = self.condition;
                let shared = if source == Some(Type::Ptr(Space::Generic))
                    && self.private_bytes > 0
                    && self.direct
                    && self.spec.shared >= 4
                    && op == A::Add
                {
                    let [lo, hi] = self.pair_words(lanes, &args[0])?;
                    let tag = kir::interp::cast_address(
                        Type::Ptr(Space::Shared),
                        Type::Ptr(Space::Generic),
                        0,
                    )
                    .map_err(bad)?;
                    let tag = self.imm((tag >> 32) as u32);
                    let take = self.cmp(Cmp::Eq, hi, tag);
                    self.condition = Some(if let Some(p) = outer {
                        self.alu(Alu::And, p, take)
                    } else {
                        take
                    });
                    self.runtime_shared_address(lanes, &vec![Data(lo, None); lanes.len()], 4)?;
                    let align = self.imm(3);
                    let low = self.alu(Alu::And, lo, align);
                    let zero = self.imm(0);
                    let invalid = self.cmp(Cmp::Ne, low, zero);
                    self.runtime_fault(lanes, invalid)?;
                    self.b.audit_lds = true;
                    self.shared.clear();
                    self.b.zero_lds = self.spec.shared;
                    let data = self.word(lanes, &args[1], false)?;
                    let mut inputs = vec![lo, data];
                    inputs.extend(self.mem_predicate(lanes)?);
                    let result = self.b.push(Kind::SharedAdd, &inputs);
                    let global = self.cmp(Cmp::Eq, take, zero);
                    self.condition = Some(if let Some(p) = outer {
                        self.alu(Alu::And, p, global)
                    } else {
                        global
                    });
                    Some((take, result))
                } else {
                    None
                };
                let addr =
                    self.checked_address(lanes, GLOBAL, &args[0], if op.wide() { 8 } else { 4 })?;
                let mut data = self.word(lanes, &args[1], false)?;
                if op.wide() {
                    let high = self.word(lanes, &args[1], true)?;
                    data = self.b.push(Kind::Pair, &[data, high]);
                }
                if op == A::CmpSwap {
                    let replacement = self.word(lanes, &args[2], false)?;
                    data = self.b.push(Kind::Pair, &[replacement, data]);
                }
                let mut inputs = vec![addr, data];
                inputs.extend(self.mem_predicate(lanes)?);
                self.b.written.insert(GLOBAL);
                let old = self.b.push(Kind::Atomic(GLOBAL, op), &inputs);
                self.condition = outer;
                let old = if let Some((take, result)) = shared {
                    self.select(take, result, old)
                } else {
                    old
                };
                Data(old, op.wide().then(|| self.b.push(Kind::High, &[old])))
            }
            (Op::Special(s @ (Special::CtaidX | Special::CtaidY | Special::CtaidZ)), _) => {
                let xyz = if let Some(ids) = self.b.grid_ids {
                    ids
                } else {
                    let flat = self.b.push(Kind::Scalar(2), &[]);
                    let ids = if self.spec.multidimensional {
                        let x = self.b.push(Kind::Scalar(GRID), &[]);
                        let y = self.b.push(Kind::Scalar(GRID + 1), &[]);
                        let yz = self.div_rem(Alu::Div, flat, x, false);
                        let z = self.div_rem(Alu::Div, yz, y, false);
                        let xbase = self.alu(Alu::Mul, yz, x);
                        let ybase = self.alu(Alu::Mul, z, y);
                        [
                            self.alu(Alu::Sub, flat, xbase),
                            self.alu(Alu::Sub, yz, ybase),
                            z,
                        ]
                    } else {
                        [flat; 3]
                    };
                    self.b.grid_ids = Some(ids);
                    ids
                };
                Data(
                    xyz[match s {
                        Special::CtaidX => 0,
                        Special::CtaidY => 1,
                        _ => 2,
                    }],
                    None,
                )
            }
            (Op::Special(s @ (Special::NctaidX | Special::NctaidY | Special::NctaidZ)), _) => Data(
                self.b.push(
                    Kind::Scalar(
                        GRID + match s {
                            Special::NctaidX => 0,
                            Special::NctaidY => 1,
                            _ => 2,
                        },
                    ),
                    &[],
                ),
                None,
            ),
            (Op::Address | Op::AddrBits | Op::SpaceCast, Some(src))
                if args[0].iter().all(|v| matches!(v, Data(..) | Num(_))) =>
            {
                let dst = ty.ok_or("missing pointer type")?;
                if i.op == Op::SpaceCast
                    && src == Type::Ptr(Space::Generic)
                    && dst == Type::Ptr(Space::Local)
                    && self.private_bytes > 0
                {
                    let [lo, hi] = self.pair_words(lanes, &args[0])?;
                    let expected = kir::interp::cast_address(dst, src, 0).map_err(bad)?;
                    let tag = self.imm((expected >> 32) as u32);
                    let invalid = self.cmp(Cmp::Ne, hi, tag);
                    self.runtime_fault(lanes, invalid)?;
                    let zero = self.imm(0);
                    for &lane in lanes {
                        self.put(i.results[0].id, lane, Data(lo, Some(zero)))?;
                    }
                    return Ok(true);
                }
                if matches!(i.op, Op::SpaceCast)
                    && !matches!(
                        (src, dst),
                        (Type::Ptr(Space::Global), Type::Ptr(Space::Generic))
                            | (Type::Ptr(Space::Generic), Type::Ptr(Space::Global))
                    )
                {
                    return Ok(false);
                }
                if matches!(i.op, Op::AddrBits)
                    && src != Type::Ptr(Space::Global)
                    && src != Type::Ptr(Space::Generic)
                    && src != Type::Ptr(Space::Shared)
                    && !(src == Type::Ptr(Space::Local) && self.private_bytes > 0)
                {
                    return Ok(false);
                }
                for (&lane, &v) in lanes.iter().zip(&args[0]) {
                    let v = match (v, dst) {
                        (
                            Data(lo, None),
                            Type::Ptr(Space::Global | Space::Generic | Space::Const),
                        ) => Data(lo, Some(self.imm(0))),
                        (Data(lo, None), Type::I64) => Data(lo, Some(self.imm(0))),
                        (Data(lo, _), Type::I32) => Data(lo, None),
                        _ => v,
                    };
                    self.put(i.results[0].id, lane, v)?;
                }
                return Ok(true);
            }
            (
                Op::Barrier {
                    kind: kir::ir::Barrier::Sync,
                    counted: false,
                    ..
                },
                _,
            ) if self.condition.is_some() && self.spec.shared > 0 => {
                if !self.direct {
                    self.b.needs_private_lds = true;
                    return Err("guarded barrier requires direct LDS".into());
                }
                if lanes.len() != self.count || !args[0].iter().all(|v| *v == Num(0)) {
                    return Err("unsupported partial conditional barrier".into());
                }
                self.b.audit_lds = true;
                self.shared.clear();
                self.access.retain(|&(s, _, _), _| s != 0);
                self.warp_access.clear();
                self.atomic_phase = false;
                self.b.push(
                    Kind::ConditionalSync,
                    &[self.condition.ok_or("missing barrier predicate")?],
                );
                return Ok(true);
            }
            (
                Op::Atomic {
                    kind:
                        kind @ (kir::ir::Atomic::Add
                        | kir::ir::Atomic::Exch
                        | kir::ir::Atomic::Inc
                        | kir::ir::Atomic::Or),
                    memory:
                        Memory {
                            scope: kir::ir::Scope::Cta,
                            order:
                                order @ (kir::ir::Ordering::Relaxed
                                | kir::ir::Ordering::Release
                                | kir::ir::Ordering::Acquire),
                        },
                    ..
                },
                Some(Type::Ptr(Space::Shared)),
            ) if self.types[&i.args[1]] == Type::I32 && self.direct && self.spec.shared >= 4 => {
                let at = self.word(lanes, &args[0], false)?;
                let high = args[0]
                    .iter()
                    .map(|&v| {
                        if matches!(v, Data(_, None)) {
                            Ok(Num(0))
                        } else {
                            v.part(true)
                        }
                    })
                    .collect::<Result<Vec<_>>>()?;
                let hi = self.word(lanes, &high, false)?;
                let zero = self.imm(0);
                let alignment = self.imm(3);
                let low = self.alu(Alu::And, at, alignment);
                let misaligned = self.alu(Alu::Or, hi, low);
                let mut invalid = self.cmp(Cmp::Ne, misaligned, zero);
                let size = self.imm(4);
                let len = self.b.push(Kind::Scalar(16), &[]);
                let short = self.cmp(Cmp::Lt, len, size);
                let limit = self.alu(Alu::Sub, len, size);
                let max = self.imm((self.spec.shared - 4) as u32);
                for bad in [
                    short,
                    self.cmp(Cmp::Gt, at, limit),
                    self.cmp(Cmp::Gt, at, max),
                ] {
                    invalid = self.alu(Alu::Or, invalid, bad);
                }
                self.runtime_fault(lanes, invalid)?;
                let value = self.word(lanes, &args[1], false)?;
                self.b.audit_lds = true;
                self.shared.clear();
                self.b.zero_lds = self.spec.shared;
                let mut inputs = vec![at, value];
                inputs.extend(self.mem_predicate(lanes)?);
                // Synchronize the physical waves even when the logical
                // producer and consumer masks differ. The counter and its
                // phase predicate still execute under the original mask.
                if *order != kir::ir::Ordering::Relaxed {
                    self.b.push(Kind::SharedSync, &[]);
                }
                let op = match *kind {
                    kir::ir::Atomic::Exch => Kind::SharedAtomic(amd_isa::LdsAtomic::Exchange),
                    kir::ir::Atomic::Inc => Kind::SharedAtomic(amd_isa::LdsAtomic::Increment),
                    kir::ir::Atomic::Or => Kind::SharedAtomic(amd_isa::LdsAtomic::Or),
                    _ => Kind::SharedAdd,
                };
                let result = if matches!(op, Kind::SharedAdd)
                    && *order == kir::ir::Ordering::Acquire
                    && self.count > 32
                {
                    // Two elected warp leaders may share one wave. Issue
                    // each half separately so a returned prior count has
                    // a well-defined order even for identical addresses.
                    let mask = self.imm(32);
                    let half = self.alu(Alu::And, self.tid, mask);
                    let mut old = zero;
                    for high in [zero, mask] {
                        let take = self.cmp(Cmp::Eq, half, high);
                        let pred = if let Some(&p) = inputs.get(2) {
                            self.alu(Alu::And, p, take)
                        } else {
                            take
                        };
                        let x = self.b.push(op, &[at, value, pred]);
                        old = self.select(take, x, old);
                    }
                    old
                } else {
                    self.b.push(op, &inputs)
                };
                if *order != kir::ir::Ordering::Relaxed {
                    self.b.push(Kind::SharedSync, &[]);
                }
                Data(result, None)
            }
            (
                Op::ActiveMask
                | Op::Vote(_)
                | Op::Shuffle(_)
                | Op::Redux { .. }
                | Op::Match { .. }
                | Op::WarpBarrier,
                _,
            ) if self.condition.is_some() => {
                let active = self.condition.ok_or("missing warp mask")?;
                let present = self.predicate(lanes)?;
                let active = self.alu(Alu::And, active, present);
                let ballot = self.b.push(Kind::Ballot, &[active]);
                if matches!(i.op, Op::ActiveMask) {
                    Data(ballot, None)
                } else {
                    let members = args.last().ok_or("missing warp members")?;
                    let partition = !members.iter().all(|v| *v == Num(u32::MAX.into()));
                    if partition
                        && !(matches!(i.op, Op::Match { all: false }) && !self.masked_warp(lanes))
                        && !(matches!(i.op, Op::Shuffle(_) | Op::Vote(kir::ir::Vote::Ballot))
                            && (self.count > 32
                                || !self.masked_warp(lanes)
                                || matches!(i.op, Op::Shuffle(kir::ir::Shuffle::Down))))
                    {
                        if !self.masked_warp(lanes) || matches!(i.op, Op::WarpBarrier) {
                            return Err("unsupported predicated warp mask".into());
                        }
                        return Ok(false);
                    }
                    let masks = lanes
                        .iter()
                        .map(|&i| u32::MAX >> (32 - (self.width - i / 32 * 32).min(32)))
                        .collect::<Vec<_>>();
                    let required = self.table(lanes, &masks)?;
                    let required = if partition {
                        let given = self.word(lanes, members, false)?;
                        self.alu(Alu::And, given, required)
                    } else {
                        required
                    };
                    let incomplete = if partition && self.masked_warp(lanes) {
                        // Distinct converged subgroups may issue together.
                        // Every named peer must be active and name the same set.
                        let present = self.alu(Alu::And, required, ballot);
                        let mut bad = self.cmp(Cmp::Ne, present, required);
                        let one = self.imm(1);
                        let zero = self.imm(0);
                        let me = self.alu(Alu::Shl, one, self.tid);
                        let self_bit = self.alu(Alu::And, required, me);
                        let absent = self.cmp(Cmp::Eq, self_bit, zero);
                        bad = self.alu(Alu::Or, bad, absent);
                        for lane in 0..32 {
                            let peer = self.imm(lane);
                            let other = self.b.push(Kind::Permute, &[peer, required]);
                            let mismatch = self.cmp(Cmp::Ne, other, required);
                            let bit = self.imm(1 << lane);
                            let named = self.alu(Alu::And, bit, required);
                            let fail = self.select(mismatch, named, zero);
                            bad = self.alu(Alu::Or, bad, fail);
                        }
                        self.cmp(Cmp::Ne, bad, zero)
                    } else {
                        self.cmp(Cmp::Ne, required, ballot)
                    };
                    self.runtime_fault(lanes, incomplete)?;
                    if matches!(i.op, Op::WarpBarrier) {
                        if self.spec.shared > 0 {
                            if !self.direct {
                                self.b.needs_private_lds = true;
                                return Err("warp barrier requires direct LDS".into());
                            }
                            self.b.audit_lds = true;
                            self.shared.clear();
                            self.b.push(Kind::ConditionalWarp, &[active]);
                        }
                        return Ok(true);
                    }
                    if partition
                        && matches!(i.op, Op::Match { all: false })
                        && !self.masked_warp(lanes)
                    {
                        // A common static key matches all members. Otherwise
                        // intersect one ballot per bit with the member mask.
                        let mut equal = required;
                        if !args[0]
                            .iter()
                            .all(|v| matches!(v, Num(_)) && *v == args[0][0])
                        {
                            for high in [false, true] {
                                if high && source == Some(Type::I32) {
                                    break;
                                }
                                let v = self.word(lanes, &args[0], high)?;
                                let zero = self.imm(0);
                                for j in 0..32 {
                                    let bit = self.imm(1 << j);
                                    let masked = self.alu(Alu::And, v, bit);
                                    let has = self.cmp(Cmp::Ne, masked, zero);
                                    let yes = self.b.push(Kind::Ballot, &[has]);
                                    let no = self.alu(Alu::Xor, yes, required);
                                    let peers = self.select(has, yes, no);
                                    equal = self.alu(Alu::And, equal, peers);
                                }
                            }
                        }
                        for &l in lanes {
                            self.put(i.results[0].id, l, Data(equal, None))?;
                        }
                        return Ok(true);
                    }
                    if partition && matches!(i.op, Op::Vote(kir::ir::Vote::Ballot)) {
                        let vote = self.word(lanes, &args[0], false)?;
                        let cast = self.alu(Alu::And, active, vote);
                        let result = self.b.push(Kind::Ballot, &[cast]);
                        for &l in lanes {
                            self.put(i.results[0].id, l, Data(result, None))?;
                        }
                        return Ok(true);
                    }
                    if let Op::Shuffle(mode) = i.op
                        && (partition || args[1..3].iter().flatten().any(|v| matches!(v, Data(..))))
                    {
                        use kir::ir::Shuffle;
                        let undef = args[0].iter().all(|v| matches!(v, Cell::Undef));
                        let val = if undef {
                            self.imm(0)
                        } else {
                            self.word(lanes, &args[0], false)?
                        };
                        let delta = self.word(lanes, &args[1], false)?;
                        let ctrl = self.word(lanes, &args[2], false)?;
                        let bits = self.imm(31);
                        let eight = self.imm(8);
                        let lane = self.alu(Alu::And, self.tid, bits);
                        let amount = self.alu(Alu::And, delta, bits);
                        let upper = self.alu(Alu::Shr, ctrl, eight);
                        let mask = self.alu(Alu::And, upper, bits);
                        let low = self.alu(Alu::Xor, mask, bits);
                        let first = self.alu(Alu::And, lane, mask);
                        let range = self.alu(Alu::And, ctrl, low);
                        let limit = self.alu(Alu::Or, first, range);
                        let index = match mode {
                            Shuffle::Idx => {
                                let pos = self.alu(Alu::And, amount, low);
                                self.alu(Alu::Or, first, pos)
                            }
                            Shuffle::Up => self.alu(Alu::Sub, lane, amount),
                            Shuffle::Down | Shuffle::DownZero => self.alu(Alu::Add, lane, amount),
                            Shuffle::Bfly => self.alu(Alu::Xor, lane, amount),
                        };
                        let valid = if mode == Shuffle::Up {
                            let ok = self.cmp(Cmp::Ge, index, limit);
                            let positive = self.cmp(Cmp::Ge, lane, amount);
                            self.alu(Alu::And, ok, positive)
                        } else {
                            self.cmp(Cmp::Le, index, limit)
                        };
                        let idx = self.select(valid, index, lane);
                        let half = self.imm(32);
                        let base = self.alu(Alu::And, self.tid, half);
                        let physical = self.alu(Alu::Or, base, idx);
                        let other = self.b.push(Kind::Permute, &[physical, val]);
                        let one = self.imm(1);
                        let zero = self.imm(0);
                        let bit = self.alu(Alu::Shl, one, idx);
                        let source = self.alu(Alu::And, bit, required);
                        let available = self.cmp(Cmp::Ne, source, zero);
                        let data = self.select(
                            available,
                            other,
                            if mode == Shuffle::DownZero { zero } else { val },
                        );
                        for &l in lanes {
                            self.put(
                                i.results[0].id,
                                l,
                                if undef { Cell::Undef } else { Data(data, None) },
                            )?;
                            if let Some(flag) = i.results.get(1) {
                                self.put(flag.id, l, Data(valid, None))?;
                            }
                        }
                        return Ok(true);
                    }
                    let out = self.collective(lanes, &i.op, args)?;
                    if out.len() != i.results.len() {
                        return Err("invalid subgroup results".into());
                    }
                    for (dst, col) in i.results.iter().zip(out) {
                        for (&lane, v) in lanes.iter().zip(col) {
                            self.put(dst.id, lane, v)?;
                        }
                    }
                    return Ok(true);
                }
            }
            // NanoSleep is a scheduling hint with no observable KIR result.
            (Op::NanoSleep, _) => return Ok(true),
            // The coordination buffer lives in the 32-bit arena. s19
            // contains ABI padding after sync_offset, which HIP need not clear.
            (Op::EnvReg(1), _) => Data(self.imm(0), None),
            (Op::EnvReg(2), _) => Data(self.b.push(Kind::Scalar(18), &[]), None),
            (Op::Sample(s), _) => self.runtime_sample_image(lanes, *s, args)?,
            (Op::SurfaceAddress(n), _) => self.runtime_surface(lanes, *n, args)?,
            (Op::Load(m) | Op::Store(m), Some(Type::Ptr(space))) => {
                let data = args.get(1).map(Vec::as_slice);
                let t = ty.unwrap_or_else(|| self.types[&i.args[1]]);
                let n = bytes(t)?;
                if space == Space::Generic
                    && self.private_bytes > 0
                    && self.direct
                    && *m == Memory::default()
                {
                    let result = self.tagged_transfer(lanes, &args[0], data, t)?;
                    if let Some(dst) = i.results.first() {
                        for &l in lanes {
                            self.put(dst.id, l, result)?;
                        }
                    }
                    return Ok(true);
                }
                let slot = match space {
                    Space::Generic if static_generic_space(&args[0], Space::Local) => {
                        return Ok(false);
                    }
                    Space::Global | Space::Generic => GLOBAL,
                    Space::Const if data.is_none() => CONSTANT,
                    Space::Param
                        if data.is_none() && args[0].iter().any(|v| matches!(v, Data(..))) =>
                    {
                        if n > k.layout.param {
                            return Err("invalid parameter width".into());
                        }
                        let at = self.word(lanes, &args[0], false)?;
                        let high = args[0]
                            .iter()
                            .map(|&v| {
                                if matches!(v, Data(_, None)) {
                                    Ok(Num(0))
                                } else {
                                    v.part(true)
                                }
                            })
                            .collect::<Result<Vec<_>>>()?;
                        let hi = self.word(lanes, &high, false)?;
                        let limit = self.imm((k.layout.param - n) as u32);
                        let mask = self.imm((n - 1) as u32);
                        let low = self.alu(Alu::And, at, mask);
                        let bits = self.alu(Alu::Or, hi, low);
                        let zero = self.imm(0);
                        let invalid = self.cmp(Cmp::Ne, bits, zero);
                        let outside = self.cmp(Cmp::Gt, at, limit);
                        let bad = self.alu(Alu::Or, invalid, outside);
                        self.runtime_fault(lanes, bad)?;
                        PARAM
                    }
                    Space::Param if data.is_none() => {
                        for p in &args[0] {
                            let off = p.number()?;
                            if !off.is_multiple_of(n as u64)
                                || off
                                    .checked_add(n as u64)
                                    .is_none_or(|e| e > k.layout.param as u64)
                            {
                                return Err("invalid parameter access".into());
                            }
                        }
                        PARAM
                    }
                    Space::Shared => {
                        if self.direct && self.condition.is_some()
                            || args[0].iter().any(|v| matches!(v, Data(..)))
                        {
                            if !self.direct {
                                self.b.needs_private_lds = true;
                                return Err("runtime LDS needs direct storage".into());
                            }
                            if !matches!(
                                m.order,
                                kir::ir::Ordering::Relaxed | kir::ir::Ordering::Volatile
                            ) || m.scope != kir::ir::Scope::Cta
                            {
                                return Err("unsupported LDS ordering".into());
                            }
                            let at = self.runtime_shared_address(lanes, &args[0], n)?;
                            // Identical initialization by multiple row leaders must
                            // not introduce a non-atomic LDS write race.
                            if let Some(values) = data
                                && t == Type::I32
                                && args[0]
                                    .iter()
                                    .all(|v| matches!(v,Num(n) if n%4==0) && *v == args[0][0])
                                && values
                                    .iter()
                                    .all(|v| matches!(v, Num(_)) && *v == values[0])
                            {
                                let val = self.word(lanes, values, false)?;
                                let mut inputs = vec![at, val];
                                inputs.extend(self.mem_predicate(lanes)?);
                                self.b.zero_lds = self.spec.shared;
                                self.b.audit_lds = true;
                                self.shared.clear();
                                self.b.push(
                                    Kind::SharedAtomic(amd_isa::LdsAtomic::Exchange),
                                    &inputs,
                                );
                                return Ok(true);
                            }
                            let result = self.direct_shared(
                                lanes,
                                &vec![Data(at, None); lanes.len()],
                                data,
                                t,
                            )?;
                            if let Some(dst) = i.results.first() {
                                for &lane in lanes {
                                    self.put(dst.id, lane, result)?;
                                }
                            }
                            return Ok(true);
                        }
                        for p in &args[0] {
                            let end = p.number()?.checked_add(n as u64).ok_or("shared extent")?;
                            self.b.required_shared = self
                                .b
                                .required_shared
                                .max(usize::try_from(end).map_err(bad)?);
                        }
                        return Ok(false);
                    }
                    Space::Local => {
                        if args[0].iter().any(|v| matches!(v, Data(..))) && self.private_bytes == 0
                        {
                            self.b.needs_private_lds = true;
                            return Err("dynamic private access needs LDS".into());
                        }
                        return Ok(false);
                    }
                    _ => return Err("unsupported reusable memory space".into()),
                };
                let acquire = slot == GLOBAL
                    && data.is_none()
                    && m.order == kir::ir::Ordering::Acquire
                    && matches!(m.scope, kir::ir::Scope::Sys | kir::ir::Scope::Gpu);
                // For volatile kernels every VMEM operation is individually drained,
                // including repeated reads of the same volatile word.
                let volatile = slot == GLOBAL
                    && m.order == kir::ir::Ordering::Volatile
                    && m.scope == kir::ir::Scope::Gpu;
                let release = slot == GLOBAL
                    && data.is_some()
                    && m.order == kir::ir::Ordering::Release
                    && matches!(m.scope, kir::ir::Scope::Gpu | kir::ir::Scope::Sys);
                if release {
                    self.b.push(Kind::Fence, &[]);
                }
                if *m != Memory::default() && !acquire && !volatile && !release {
                    return Err("unsupported reusable memory ordering".into());
                }
                let value = self.transfer(lanes, slot, &args[0], data, n)?;
                if acquire {
                    self.b.push(Kind::Fence, &[]);
                }
                value
            }
            _ => return Ok(false),
        };
        if let Some(dst) = i.results.first() {
            for &lane in lanes {
                self.put(dst.id, lane, value)?;
            }
        }
        Ok(true)
    }
}

#[cfg(all(test, not(feature = "scalarize")))]
mod tests {
    use super::{AmdTarget, Launch, OperandPolicy, compile_alternative, compile_reusable};
    use kir::interp::{pack_params, run};

    #[test]
    fn span_reuse_requires_identical_inputs_and_straight_line_execution() -> super::Result<()> {
        use super::{Builder, Kind, Span, compact_spans};

        // Model two private checks and distinct consumers. The input
        // placeholders disappear when compact_spans rebuilds the checks.
        let shared = |address, high, bytes, between: &[Kind]| -> super::Result<bool> {
            let mut b = Builder::new([1; 3], true);
            for _ in 0..3 {
                b.push(Kind::Thread, &[]);
            }
            let mut spans = Vec::new();
            for (lo, hi, width, gap) in [(0, 1, 4, between), (address, high, bytes, &[][..])] {
                let r = b.push(Kind::Literal(0), &[]);
                spans.push(Span {
                    start: r,
                    end: r,
                    address: lo,
                    high: hi,
                    bytes: width,
                });
                b.push(Kind::Copy, &[r]);
                for &kind in gap {
                    b.push(kind, &[]);
                }
            }
            let steps = compact_spans(&b.steps, spans)?;
            let uses: Vec<_> = steps
                .iter()
                .filter(|s| matches!(s.kind, Kind::Copy))
                .map(|s| s.inputs[0])
                .collect();
            assert_eq!(uses.len(), 2);
            Ok(uses[0] == uses[1])
        };
        assert!(shared(0, 1, 4, &[])?);
        assert!(!shared(2, 1, 4, &[])?);
        assert!(!shared(0, 2, 4, &[])?);
        assert!(!shared(0, 1, 8, &[])?);
        assert!(!shared(0, 1, 4, &[Kind::Thread; 48])?);
        for boundary in [
            Kind::Guard(false),
            Kind::Latch,
            Kind::Repeat(2),
            Kind::SkipIf,
            Kind::EndSkip,
            Kind::SharedSync,
            Kind::Fence,
        ] {
            assert!(!shared(0, 1, 4, &[boundary])?);
        }
        Ok(())
    }

    #[test]
    fn only_large_comparisons_without_fma_get_extended_reuse() {
        use super::{Kind, comparison_window};
        use crate::general::Step;

        let mut steps = vec![Step {
            kind: Kind::Thread,
            inputs: vec![],
        }];
        assert_eq!(comparison_window(false, &steps), 48);
        assert_eq!(comparison_window(true, &steps), 96);
        steps.push(Step {
            kind: Kind::Fma,
            inputs: vec![0, 0, 0],
        });
        assert_eq!(comparison_window(true, &steps), 48);
    }

    #[test]
    fn word_policy_preserves_products_and_checked_addresses()
    -> Result<(), Box<dyn std::error::Error>> {
        let launch = Launch {
            block: [7, 1, 1],
            ..Launch::default()
        };
        for factor in [1_u64, 4, 17, 1 << 31, 1 << 32, 1 << 63] {
            let m: kir::ir::Module = format!(
                r#"kir 1
kernel product 0 0 16
param output i64 0 8
param seed i64 8 8
block ^0
  %0:i64 = const 0x0
  %1:ptr.param = address %0
  %2:i64 = load gpu relaxed %1
  %3:i64 = const 0x8
  %4:ptr.param = address %3
  %5:i64 = load gpu relaxed %4
  %6:i32 = special tid.x
  %7:i64 = cvt false false false rne false false %6
  %8:i64 = alu mul false false rne false false %7 %3
  %9:i64 = alu add false false rne false false %2 %8
  %10:ptr.global = address %9
  %11:i64 = const 0x{factor:x}
  %12:i64 = alu add false false rne false false %5 %7
  %13:i64 = alu mul false false rne false false %11 %12
  = store gpu relaxed %10 %13
  ret
end
"#
            )
            .parse()?;
            let k = &m.kernels[0];
            let control = compile_reusable(k, AmdTarget::mi350x(), launch.block)?;
            let other =
                compile_alternative(k, &control, OperandPolicy::Words)?.ok_or("missing words")?;
            assert!(other.same_dispatch_contract(&control));
            for seed in [0_u64, 0x1234_5678_89ab_cdef, u64::MAX - 2] {
                let args = pack_params(k, &[8, seed])?;
                let mut expected = [0xa5; 64];
                let mut got = expected;
                run(k, launch, &args, &mut expected, &[])?;
                other.simulate(launch, &args, &mut got, &[], &[(0, 64)])?;
                assert_eq!(got, expected, "factor={factor} seed={seed}");
            }
            for bad in [2_u64, 16, 1 << 32, (1 << 32) + 1] {
                let args = pack_params(k, &[bad, 3])?;
                for program in [&control, &other] {
                    assert!(
                        program
                            .simulate(launch, &args, &mut [0; 64], &[], &[(0, 64)])
                            .is_err()
                    );
                }
            }
        }
        Ok(())
    }
}

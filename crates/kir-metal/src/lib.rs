//! Synchronous, opt-in compute adapter. No Metal linkage or global device hooks.
//! Libraries own verified KIR and a bounded launch-specialized compiler cache.

mod input;
#[cfg(target_os = "macos")]
pub use input::preimport_metallib;
#[cfg(target_os = "macos")]
mod mac;

use agx_codegen::{FpPolicy, OptLevel, ScoreboardPolicy};
use kir::ir::{Module, Type};
use kir_eval::{ArenaArg, Compiler, Launch};
use std::cell::RefCell;
use std::ffi::{CStr, CString, c_char};
use std::panic::{AssertUnwindSafe, catch_unwind};

pub struct Library {
    module: Module,
    compiler: Compiler,
    #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
    replay: std::sync::Mutex<Option<mac::Replay>>,
}

const LIMIT: usize = 256 << 20;
const MAX_ARGS: usize = 31;

/// A null bytes pointer denotes a buffer offset. Other arguments are snapshots.
#[repr(C)]
pub struct Slot {
    bytes: *const u8,
    length: usize,
    offset: usize,
}

#[derive(Default)]
#[repr(C)]
pub struct Timing {
    start_ns: u64,
    end_ns: u64,
    compile_ns: u64,
    uploaded: u64,
    published: u64,
    // Non-null only on a successful capture. ARC takes ownership immediately.
    plan: *mut ReplayPlan,
    // Read-only, valid until the next use or release of the resident plan.
    mapped: *const u8,
    mapped_len: usize,
    filled: u64,
    dispatches: u64,
    gpu_ns: u64,
}

/// An exact, already qualified launch independent of the library cache.
pub struct ReplayPlan {
    #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
    mapped: bool,
    #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
    replay: std::sync::Mutex<Option<mac::Replay>>,
}

thread_local! {
    static ERROR: RefCell<CString> = RefCell::default();
}

fn boundary<T: Default>(f: impl FnOnce() -> Result<T, String>) -> T {
    match catch_unwind(AssertUnwindSafe(f)).unwrap_or_else(|_| Err("adapter panic".into())) {
        Ok(v) => v,
        Err(message) => {
            ERROR.with(|e| {
                *e.borrow_mut() = CString::new(message.replace('\0', "?")).unwrap_or_default()
            });
            T::default()
        }
    }
}

/// Valid until the next adapter error on this thread.
#[unsafe(no_mangle)]
pub extern "C" fn kir_air_error() -> *const c_char {
    ERROR.with(|e| e.borrow().as_ptr())
}

/// # Safety
/// The caller supplies length readable bytes of trusted input for this call.
/// Each successful handle must be released once with kir_air_release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kir_air_open(bytes: *const u8, length: usize, kind: u32) -> *mut Library {
    boundary(|| {
        if bytes.is_null() || !(1..=64 << 20).contains(&length) {
            return Err("invalid library length".into());
        }
        // SAFETY: The caller guarantees a readable slice and the size is bounded.
        let data = unsafe { std::slice::from_raw_parts(bytes, length) };
        let module = input::load(data, kind)?;
        Ok(Box::into_raw(Box::new(Library {
            module,
            compiler: Compiler::new(32),
            #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
            replay: Default::default(),
        })))
    })
}

#[cfg(test)]
mod tests;

/// # Safety
/// Pass a live kir_air_open result, exactly once, after all users finish.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kir_air_release(library: *mut Library) {
    if !library.is_null() {
        // SAFETY: This returns exclusive ownership of the original allocation.
        drop(unsafe { Box::from_raw(library) });
    }
}

/// Return a one-based function index. Zero denotes failure.
///
/// # Safety
/// Both pointers must remain valid, with a NUL-terminated UTF-8 entry name.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kir_air_function(library: *const Library, name: *const c_char) -> usize {
    boundary(|| {
        if library.is_null() || name.is_null() {
            return Err("missing library or entry".into());
        }
        // SAFETY: The library owner holds a strong reference for this call.
        let lib = unsafe { &*library };
        // SAFETY: Name is a live NUL-terminated string for this call.
        let entry = unsafe { CStr::from_ptr(name) }
            .to_str()
            .map_err(|e| e.to_string())?;
        lib.module
            .kernels
            .iter()
            .position(|k| k.name == entry)
            .map(|i| i + 1)
            .ok_or_else(|| format!("unknown AIR entry {entry}"))
    })
}

enum Arg<'a> {
    Offset(usize),
    Bytes(&'a [u8]),
}

impl Library {
    fn execute(
        &self,
        index: usize,
        launch: Launch,
        arena: &mut [u8],
        slots: &[Arg<'_>],
        mode: u32,
    ) -> Result<Timing, String> {
        let kernel = self
            .module
            .kernels
            .get(index.wrapping_sub(1))
            .ok_or("invalid function index")?;
        if slots.len() != kernel.params.len() {
            return Err(format!(
                "{} expects {} bindings",
                kernel.name,
                kernel.params.len()
            ));
        }
        let mut memory = std::borrow::Cow::Borrowed(&arena[..]);
        let mut args = Vec::with_capacity(slots.len());
        for (param, slot) in kernel.params.iter().zip(slots) {
            args.push(match (param.ty, slot) {
                (Type::I64, Arg::Offset(offset)) if *offset < arena.len() => {
                    ArenaArg::Offset(*offset)
                }
                (Type::I64, Arg::Bytes(data))
                    if !data.is_empty() && data.len().is_multiple_of(4) =>
                {
                    let offset = memory.len().next_multiple_of(256);
                    memory.to_mut().resize(offset, 0);
                    memory.to_mut().extend_from_slice(data);
                    ArenaArg::Offset(offset)
                }
                (Type::I32 | Type::Scalar(kir::ir::Scalar::F32), Arg::Bytes(data))
                    if data.len() == 4 =>
                {
                    ArenaArg::Word(u32::from_le_bytes(
                        (*data).try_into().map_err(|_| "invalid word")?,
                    ))
                }
                _ => return Err(format!("invalid binding for {}", param.name)),
            });
        }
        let opt = OptLevel::O3 {
            schedule: None,
            fp_policy: FpPolicy::Strict,
            scoreboard: ScoreboardPolicy::BatchSlotZero,
        };
        let evaluate = || -> Result<kir_eval::Evaluation, String> {
            let result = self
                .compiler
                .evaluate_arena(
                    &self.module,
                    &kernel.name,
                    launch,
                    memory.to_vec(),
                    &args,
                    opt,
                )
                .map_err(|e| e.to_string())?;
            if !result.simulation.ok
                || result.simulation.max_ulp != 0
                || result.cpu.output.len() != memory.len()
                || result.cpu.output[arena.len()..] != memory[arena.len()..]
            {
                return Err("arena mismatch or write to inline data".into());
            }
            Ok(result)
        };
        let (output, timing) = match mode {
            0 => (evaluate()?.cpu.output, Timing::default()),
            #[cfg(target_os = "macos")]
            1 | 2 => mac::checked_dispatch(&kernel.name, launch, &memory, evaluate()?, mode == 2)?,
            #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
            3..=9 | 18..=24 if memory.len() == arena.len() => {
                let mut slot = self.replay.lock().map_err(|_| "replay session failed")?;
                let mut compile_ns = 0;
                let mapped = mode >= 5;
                let cached = if mapped { None } else { slot.take() };
                let (mut replay, proof_ns) = match cached {
                    Some(r) if r.matches(index, launch, &args, &memory) => (r, 0),
                    previous => {
                        if let Some(old) = previous {
                            old.close()?;
                        }
                        mac::Replay::new(index, &kernel.name, launch, &args, &memory, mode, || {
                            let start = std::time::Instant::now();
                            let fixed = || {
                                self.compiler
                                    .compile_arena(
                                        &self.module,
                                        &kernel.name,
                                        launch,
                                        memory.len(),
                                        &args,
                                        opt,
                                    )
                                    .map(|(metrics, bindings)| (metrics, bindings, launch))
                            };
                            #[cfg(feature = "o3-canonical")]
                            // Both M1 Ultra trials favored the original GPU
                            // interval at 64 rows. Keep small grids fixed.
                            let result = if mode >= 18 && launch.grid[0] > 64 {
                                self.compiler
                                    .plan_arena(
                                        &self.module,
                                        &kernel.name,
                                        launch,
                                        memory.len(),
                                        &args,
                                        opt,
                                    )
                                    .map(|plan| (plan.metrics, plan.bindings, plan.launch))
                            } else {
                                fixed()
                            };
                            #[cfg(not(feature = "o3-canonical"))]
                            let result = fixed();
                            let compilation = result.map_err(|e| e.to_string())?;
                            compile_ns = start.elapsed().as_nanos() as u64;
                            Ok(compilation)
                        })?
                    }
                };
                let mut timing = if mapped {
                    replay.run_mapped(if mode >= 18 { (mode - 16) as usize } else { 1 })?
                } else {
                    replay.run(Some(arena))?
                };
                timing.compile_ns = compile_ns + proof_ns;
                if mode != 3 {
                    timing.plan = Box::into_raw(Box::new(ReplayPlan {
                        mapped,
                        replay: std::sync::Mutex::new(Some(replay)),
                    }));
                } else {
                    *slot = Some(replay);
                }
                return Ok(timing);
            }
            _ => return Err("unsupported adapter mode".into()),
        };
        arena.copy_from_slice(&output[..arena.len()]);
        Ok(timing)
    }
}

/// Execute a 1D dispatch. Writes only on success. Mode 0 simulates, 1 also
/// validates hardware eligibility offline, 2 requests gated hardware, and
/// 3 retains an exact qualification in the library. Private mode 4 transfers
/// that qualification to the caller in Timing.plan after a successful launch.
/// Modes 5..=9 create resident plans. Modes 16 + N for N in 2..=8
/// commit a native fixed-width group with a borrowed final output.
///
/// # Safety
/// The library and count slots must be live. Each non-null slot pointer must
/// describe length readable bytes. The two outputs must be writable and may
/// not alias one another or any input during this call. Each returned plan
/// must be released once with kir_air_plan_release. A non-null mapped result
/// is read-only for size bytes and expires at the next plan call or release.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kir_air_dispatch(
    library: *const Library,
    index: usize,
    groups: u32,
    lanes: u32,
    data: *mut u8,
    size: usize,
    slots: *const Slot,
    count: usize,
    mode: u32,
    timing: *mut Timing,
) -> bool {
    boundary(|| {
        if library.is_null()
            || timing.is_null()
            || !timing.is_aligned()
            || data.is_null()
            || slots.is_null()
            || !slots.is_aligned()
            || !(1..=LIMIT).contains(&size)
            || !size.is_multiple_of(4)
            || !(1..=MAX_ARGS).contains(&count)
            || !(1..=65536).contains(&groups)
            || !(1..=256).contains(&lanes)
        {
            return Err("invalid dispatch dimensions, arena or bindings".into());
        }
        // SAFETY: Caller owns the library for the duration of this call.
        let lib = unsafe { &*library };
        // SAFETY: The caller provides count initialized slot records.
        let bindings = unsafe { std::slice::from_raw_parts(slots, count) };
        let mut args = Vec::with_capacity(count);
        for slot in bindings {
            if slot.bytes.is_null() && slot.length == 0 {
                args.push(Arg::Offset(slot.offset));
            } else if !slot.bytes.is_null() && (1..=4096).contains(&slot.length) {
                // SAFETY: Caller keeps the inline byte snapshot alive and immutable.
                args.push(Arg::Bytes(unsafe {
                    std::slice::from_raw_parts(slot.bytes, slot.length)
                }));
            } else {
                return Err("invalid inline byte count".into());
            }
        }
        // SAFETY: Caller provides a nonaliasing writable arena of size bytes.
        let memory = unsafe { std::slice::from_raw_parts_mut(data, size) };
        let launch = Launch {
            grid: [groups, 1, 1],
            block: [lanes, 1, 1],
            ..Default::default()
        };
        let interval = lib.execute(index, launch, memory, &args, mode)?;
        // SAFETY: Caller supplied separate writable storage for the interval.
        unsafe { timing.write(interval) };
        Ok(true)
    })
}

/// Submit one captured launch, or 1..=128 mapped launches. The worker
/// checks every completed mapping before moving on to the next command.
///
/// # Safety
/// Pass a live capture handle or null, and separate aligned writable Timing storage.
/// End all previous reads before calling. The same mapping lifetime and
/// read-only restrictions as kir_air_dispatch apply to the returned view.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kir_air_plan_run(
    plan: *const ReplayPlan,
    count: usize,
    timing: *mut Timing,
) -> bool {
    boundary(|| {
        if !(1..=128).contains(&count) || plan.is_null() || timing.is_null() || !timing.is_aligned()
        {
            return Err("invalid replay plan or timing".into());
        }
        #[cfg(all(target_os = "macos", feature = "live-iogpu"))]
        {
            // SAFETY: The caller holds the plan for the duration of this call.
            let plan = unsafe { &*plan };
            if count != 1 && !plan.mapped {
                return Err("grouped dispatch requires a resident buffer".into());
            }
            let mut slot = plan.replay.lock().map_err(|_| "replay plan failed")?;
            // An error or unwind retires the session. No stale result can pass.
            let mut replay = slot.take().ok_or("replay plan retired")?;
            let result = if plan.mapped {
                replay.run_mapped(count)?
            } else {
                replay.run(None)?
            };
            *slot = Some(replay);
            // SAFETY: The caller supplied separate, aligned, writable storage.
            unsafe { timing.write(result) };
            Ok(true)
        }
        #[cfg(not(all(target_os = "macos", feature = "live-iogpu")))]
        Err("live-iogpu build required".into())
    })
}

/// # Safety
/// Pass null or release a successful capture once after all uses have ended.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn kir_air_plan_release(plan: *mut ReplayPlan) {
    if !plan.is_null() {
        // SAFETY: This returns exclusive ownership of the captured allocation.
        drop(unsafe { Box::from_raw(plan) });
    }
}

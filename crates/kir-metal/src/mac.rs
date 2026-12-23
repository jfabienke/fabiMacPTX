use super::Timing;
use kir_eval::json::hex_encode;
use kir_eval::{Evaluation, Launch, LaunchBindings};

mod hash;
pub(super) use hash::sha256;

#[cfg(any(test, feature = "live-iogpu"))]
mod digest;

fn review(
    name: &str,
    logical: Launch,
    launch: Launch,
    input_hash: &[u8; 32],
    binary: &agx_codegen::SiliconBinary,
    bindings: &LaunchBindings,
) -> Result<&'static str, String> {
    let LaunchBindings(uniforms, offsets, arena) = bindings;
    if launch.block != [256, 1, 1]
        || launch.grid[1..] != [1, 1]
        || launch.dynamic_shared != 0
        || offsets.as_slice() != [0, 8, 16]
        || arena.is_some()
        || binary.requires_module_arena
        || binary.contains_trap
        || binary.scratch_stride != 0
        || binary.cta_stride != 0
    {
        return Err("not a reviewed AIR launch layout".into());
    }
    // Same fields and ordering as benchmarks/metal/adapter_pins.py. The source
    // of truth is the recorded O3 evidence, never bytes from this invocation.
    let prefix = format!("{name} {} {}", launch.grid[0], hex_encode(input_hash));
    let suffix = format!(
        "{} {} {}",
        hex_encode(&sha256(&binary.code)?),
        hex_encode(&binary.usc_descriptor),
        hex_encode(uniforms)
    );
    let pins = include_str!("pins.txt");
    // Only the opt-in build substitutes the four independently replayed
    // pointwise images. It must still match the exact input and output.
    #[cfg(feature = "o3-canonical")]
    let pins = if name == "VecAdd_kernel" {
        include_str!("pins-canonical-pointwise.txt")
    } else {
        pins
    };
    // A native batch may regroup rows. Pin both grids so that a request
    // using the physical grid as its logical input cannot reuse this review.
    let (pins, prefix) = if logical == launch {
        (pins, prefix)
    } else {
        #[cfg(not(feature = "o3-canonical"))]
        return Err("unreviewed grid change".into());
        #[cfg(feature = "o3-canonical")]
        {
            if name != "row_sum"
                || launch.grid[0].checked_mul(8) != Some(logical.grid[0])
                || (Launch {
                    grid: [logical.grid[0], 1, 1],
                    ..launch
                }) != logical
            {
                return Err("unexpected row regrouping".into());
            }
            (
                include_str!("pins-canonical-rows.txt"),
                format!(
                    "{name} {} {} {}",
                    logical.grid[0],
                    launch.grid[0],
                    hex_encode(input_hash)
                ),
            )
        }
    };
    for row in pins.lines() {
        let (_, hashes) = row.split_once(' ').ok_or("invalid AIR pin")?;
        let (pin, expected) = hashes.split_once(' ').ok_or("missing output digest")?;
        let fields = format!("{prefix} {expected} {suffix}");
        if hex_encode(&sha256(fields.as_bytes())?) == pin {
            return Ok(expected);
        }
    }
    Err(format!("unreviewed AIR launch {name}"))
}

#[cfg(feature = "live-iogpu")]
fn prepare(
    name: &str,
    logical: Launch,
    launch: Launch,
    input_hash: &[u8; 32],
    binary: agx_codegen::SiliconBinary,
    bindings: LaunchBindings,
) -> Result<(agx_iogpu::transport::LiveKernelInput, &'static str), String> {
    let expected = review(name, logical, launch, input_hash, &binary, &bindings)?;
    if std::env::var("FABIMACPTX_HOST_ALLOW").as_deref() != Ok("Mac13,2") {
        return Err("AIR pins require the approved Mac13,2 host".into());
    }
    let job = agx_iogpu::transport::LiveKernelInput {
        id: name.into(),
        binary,
        grid: launch.grid,
        block: launch.block,
        uniform_template: bindings.0,
        rebase_offsets: bindings.1,
        module_arena: None,
    };
    Ok((job, expected))
}

pub(super) fn checked_dispatch(
    name: &str,
    launch: Launch,
    initial: &[u8],
    evaluation: Evaluation,
    live: bool,
) -> Result<(Vec<u8>, Timing), String> {
    let expected = evaluation.cpu.output;
    let binary = evaluation.metrics.silicon;
    let bindings = evaluation.uniforms;
    let output_hash = hex_encode(&sha256(&expected)?);
    let input_hash = sha256(initial)?;
    if !live {
        if review(name, launch, launch, &input_hash, &binary, &bindings)? != output_hash {
            return Err("unreviewed AIR reference result".into());
        }
        return Ok((expected, Timing::default()));
    }
    #[cfg(not(feature = "live-iogpu"))]
    {
        Err("live-iogpu build required".into())
    }
    #[cfg(feature = "live-iogpu")]
    {
        use agx_iogpu::transport::run_live_kir_batch;
        let (job, digest) = prepare(name, launch, launch, &input_hash, binary, bindings)?;
        if digest != output_hash {
            return Err("unreviewed AIR reference result".into());
        }
        let report = run_live_kir_batch(initial, &[job], 1, |slot, bytes| {
            slot == 0 && bytes == expected
        })
        .map_err(|e| e.to_string())?;
        let mut results = report.results.into_iter();
        let metrics = results.next().ok_or("missing hardware result")?;
        let (start_ns, end_ns) = metrics.verification_interval_ns;
        if results.next().is_some()
            || report.pre_recovery_count != report.post_recovery_count
            || metrics.timed_samples != 1
            || !metrics.guards_ok
            || metrics.output_global != expected
            || start_ns >= end_ns
        {
            return Err("hardware result, guards, health or timing mismatch".into());
        }
        Ok((
            metrics.output_global,
            Timing {
                start_ns,
                end_ns,
                ..Timing::default()
            },
        ))
    }
}

/// Bound to one immutable Library. The kernel index identifies its code and
/// the scalar and pointer slots identify the exact launch specialization.
#[cfg(feature = "live-iogpu")]
pub(super) struct Replay {
    key: ReplayKey,
    session: agx_iogpu::resident::ResidentSession,
    output_only: bool,
}

#[cfg(feature = "live-iogpu")]
struct ReplayKey {
    index: usize,
    launch: Launch,
    args: Vec<kir_eval::ArenaArg>,
    initial: std::sync::Arc<[u8]>,
}

#[cfg(feature = "live-iogpu")]
impl ReplayKey {
    fn matches(
        &self,
        index: usize,
        launch: Launch,
        args: &[kir_eval::ArenaArg],
        initial: &[u8],
    ) -> bool {
        self.index == index
            && self.launch == launch
            && self.args == args
            && agx_iogpu::resident::matches_bytes(&self.initial, initial)
    }
}

#[cfg(feature = "live-iogpu")]
impl Replay {
    pub fn matches(
        &self,
        index: usize,
        launch: Launch,
        args: &[kir_eval::ArenaArg],
        initial: &[u8],
    ) -> bool {
        if initial.len() >= 128 * 1024 {
            self.session.prepare();
        }
        self.key.matches(index, launch, args, initial)
    }

    pub fn new(
        index: usize,
        name: &str,
        launch: Launch,
        args: &[kir_eval::ArenaArg],
        initial: &[u8],
        mode: u32,
        compile: impl FnOnce() -> Result<(kir_eval::CompileMetrics, LaunchBindings, Launch), String>,
    ) -> Result<(Self, u64), String> {
        let (input, compilation) = digest::InputDigest::capture(initial, compile)?;
        let key = ReplayKey {
            index,
            launch,
            args: args.to_vec(),
            initial: input.input.clone(),
        };
        let (job, expected_hash) = prepare(
            name,
            launch,
            compilation.2,
            &input.hash,
            compilation.0.silicon,
            compilation.1,
        )?;
        use agx_iogpu::resident::{PipelineMode, ResidentSession};
        let pipeline = match mode {
            7 => Some(PipelineMode::Prefetch),
            8 => Some(PipelineMode::Overlap),
            9 => Some(PipelineMode::Batch),
            _ => None,
        };
        let output_only = mode >= 6;
        let prefix = if output_only {
            match args {
                [_, _, kir_eval::ArenaArg::Offset(z), ..] => {
                    z.checked_sub(256).ok_or("missing output guard")?
                }
                _ => return Err("expected guarded output".into()),
            }
        } else {
            0
        };
        // Validate the completed mapping before retaining any runs.
        // On repeats the worker checks every byte against the same result.
        let input = std::sync::Arc::new(input);
        let qualify = move |output: &[u8]| {
            use agx_iogpu::transport::TransportError;
            let digest = input
                .verified_tail_hash(prefix, output)
                .map_err(TransportError::VerificationFailed)?;
            if hex_encode(&digest) != expected_hash {
                return Err(TransportError::VerificationFailed(
                    "replay output disagrees with approved digest".into(),
                ));
            }
            Ok(())
        };
        let (session, proof_ns) = if output_only {
            let tier1 = &compilation.0.tier1_binary;
            let (session, time) = match pipeline {
                Some(policy) => ResidentSession::pipeline(
                    job,
                    tier1,
                    key.initial.clone(),
                    prefix,
                    qualify,
                    policy,
                ),
                None if mode >= 18 => ResidentSession::native_batch(
                    job,
                    tier1,
                    key.initial.clone(),
                    prefix,
                    qualify,
                    (mode - 16) as usize,
                ),
                None => ResidentSession::split(job, tier1, key.initial.clone(), prefix, qualify),
            }
            .map_err(|e| e.to_string())?;
            (session, time.as_nanos() as u64)
        } else {
            (
                ResidentSession::new(job, key.initial.clone(), qualify)
                    .map_err(|e| e.to_string())?,
                0,
            )
        };
        Ok((
            Self {
                key,
                session,
                output_only,
            },
            proof_ns,
        ))
    }

    pub fn run(&mut self, arena: Option<&mut [u8]>) -> Result<Timing, String> {
        let result = self.session.dispatch().map_err(|e| e.to_string())?;
        let (start_ns, end_ns) = result.interval_ns;
        if start_ns >= end_ns {
            return Err("replay GPU interval mismatch".into());
        }
        // Captured runs have no mutable bindings. Their owner already holds
        // the immutable, byte-identical result from the capture dispatch.
        let published = match arena {
            Some(bytes) => result.publish(bytes).map_err(|e| e.to_string())?,
            None => 0,
        };
        Ok(Timing {
            start_ns,
            end_ns,
            uploaded: result.uploaded as u64,
            published: published as u64,
            ..Timing::default()
        })
    }

    pub fn run_mapped(&mut self, count: usize) -> Result<Timing, String> {
        let (result, bytes) = self
            .session
            .dispatch_mapped(count)
            .map_err(|e| e.to_string())?;
        let (start_ns, end_ns) = result.interval_ns;
        // Z is the last binding, bracketed by the two pinned red zones.
        let bytes = if self.output_only {
            bytes
                .get(256..bytes.len().saturating_sub(256))
                .filter(|s| !s.is_empty())
                .ok_or("invalid output mapping")?
        } else {
            bytes
        };
        // The private ABI restricts the view to the idle interval. The
        // owning plan excludes another call or teardown while it is read.
        Ok(Timing {
            start_ns,
            end_ns,
            uploaded: result.uploaded as u64,
            mapped: bytes.as_ptr(),
            mapped_len: bytes.len(),
            filled: result.filled as u64,
            dispatches: result.dispatches as u64,
            gpu_ns: result.gpu_ns,
            ..Timing::default()
        })
    }

    pub fn close(mut self) -> Result<(), String> {
        self.session.close().map_err(|e| e.to_string())
    }
}

#[cfg(all(test, feature = "live-iogpu"))]
#[test]
fn replay_identity_includes_kernel_geometry_arguments_and_all_input_bytes() {
    use kir_eval::ArenaArg::{Offset, Word};
    let launch = Launch {
        block: [32, 1, 1],
        ..Default::default()
    };
    let args = [Offset(0), Offset(256), Word(8)];
    let initial = vec![0; 512];
    let replay = ReplayKey {
        index: 1,
        launch,
        args: args.to_vec(),
        initial: initial.as_slice().into(),
    };
    assert!(replay.matches(1, launch, &args, &initial));
    assert!(!replay.matches(2, launch, &args, &initial));
    assert!(!replay.matches(
        1,
        Launch {
            grid: [2, 1, 1],
            ..launch
        },
        &args,
        &initial
    ));
    assert!(!replay.matches(1, launch, &[Offset(0), Offset(128), Word(8)], &initial));
    assert!(!replay.matches(1, launch, &[Offset(0), Offset(256), Word(9)], &initial));
    let mut changed = initial.clone();
    changed[511] = 1;
    assert!(!replay.matches(1, launch, &args, &changed));
    assert!(!replay.matches(1, launch, &args, &initial[..508]));
}

#[cfg(all(test, feature = "o3-canonical"))]
#[test]
fn row_pins_bind_both_grids_and_the_original_input() {
    use agx_codegen::{FpPolicy, OptLevel, ScoreboardPolicy};
    use kir_eval::{
        ArenaArg::{Offset, Word},
        Compiler,
    };

    let compiler = Compiler::default();
    let module = compiler
        .parse(include_str!(
            "../../../benchmarks/cuda/workloads/scaling.ll"
        ))
        .expect("AIR");
    let opt = OptLevel::O3 {
        schedule: None,
        fp_policy: FpPolicy::Strict,
        scoreboard: ScoreboardPolicy::BatchSlotZero,
    };
    for (n, hex) in [
        (
            16384,
            "f9c20a8e133ae803b37453d152eb93ca4876a9fd9a0d334d0c98fd4d3260e218",
        ),
        (
            262144,
            "291a20832945caf0a63739e5f42d668fbabee84f13be0edff09104a10c2ad7a0",
        ),
    ] {
        let hash: [u8; 32] = std::array::from_fn(|i| {
            u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).expect("digest")
        });
        let logical = Launch {
            grid: [n / 256, 1, 1],
            block: [256, 1, 1],
            ..Default::default()
        };
        let bytes = n as usize * 4;
        let z = 1280 + 2 * bytes;
        let args = [Offset(256), Offset(768 + bytes), Offset(z), Word(256)];
        let plan = compiler
            .plan_arena(
                &module,
                "row_sum",
                logical,
                z + 256 + bytes / 256,
                &args,
                opt,
            )
            .expect("plan");
        let check =
            |a, b, h: &[u8; 32]| review("row_sum", a, b, h, &plan.metrics.silicon, &plan.bindings);
        assert_eq!(logical.grid[0], 8 * plan.launch.grid[0]);
        assert!(check(logical, plan.launch, &hash).is_ok());
        assert!(check(logical, logical, &hash).is_err());
        assert!(check(plan.launch, plan.launch, &hash).is_err());
        assert!(check(logical, plan.launch, &[0; 32]).is_err());
    }
}

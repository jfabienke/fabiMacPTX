use super::Timing;
use kir_eval::json::hex_encode;
use kir_eval::{Evaluation, Launch};

pub(super) fn sha256(bytes: &[u8]) -> Result<[u8; 32], String> {
    unsafe extern "C" {
        fn CC_SHA256(data: *const u8, len: u32, digest: *mut u8) -> *mut u8;
    }
    let len = bytes
        .len()
        .try_into()
        .map_err(|_| "oversized digest input")?;
    let mut digest = [0; 32];
    // SAFETY: CommonCrypto reads len bytes, writes 32 bytes and retains neither pointer.
    let result = unsafe { CC_SHA256(bytes.as_ptr(), len, digest.as_mut_ptr()) };
    if result.is_null() {
        return Err("SHA-256 failed".into());
    }
    Ok(digest)
}

pub(super) fn checked_dispatch(
    name: &str,
    launch: Launch,
    initial: &[u8],
    evaluation: Evaluation,
    live: bool,
) -> Result<(Vec<u8>, Timing), String> {
    let binary = evaluation.metrics.silicon;
    let (uniforms, offsets, arena) = (
        evaluation.uniforms.0,
        evaluation.uniforms.1,
        evaluation.uniforms.2,
    );
    let expected = evaluation.cpu.output;
    if launch.block != [256, 1, 1]
        || launch.grid[1..] != [1, 1]
        || offsets != [0, 8, 16]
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
    let fields = format!(
        "{} {} {} {} {} {} {}",
        name,
        launch.grid[0],
        hex_encode(&sha256(initial)?),
        hex_encode(&sha256(&expected)?),
        hex_encode(&sha256(&binary.code)?),
        hex_encode(&binary.usc_descriptor),
        hex_encode(&uniforms)
    );
    let hash = hex_encode(&sha256(fields.as_bytes())?);
    if !include_str!("pins.txt")
        .lines()
        .any(|row| row.split_once(' ').is_some_and(|(_, h)| h == hash))
    {
        return Err(format!("unreviewed AIR launch {name} ({hash})"));
    }
    if !live {
        return Ok((expected, Timing::default()));
    }
    #[cfg(not(feature = "live-iogpu"))]
    {
        Err("live-iogpu build required".into())
    }
    #[cfg(feature = "live-iogpu")]
    {
        use agx_iogpu::transport::{LiveKernelInput, run_live_kir_batch};
        if std::env::var("FABIMACPTX_HOST_ALLOW").as_deref() != Ok("Mac13,2") {
            return Err("AIR pins require the approved Mac13,2 host".into());
        }
        let job = LiveKernelInput {
            id: name.into(),
            binary,
            grid: launch.grid,
            block: launch.block,
            uniform_template: uniforms,
            rebase_offsets: offsets,
            module_arena: None,
        };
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
        Ok((metrics.output_global, Timing { start_ns, end_ns }))
    }
}

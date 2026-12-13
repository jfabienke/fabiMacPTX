// SPDX-License-Identifier: MIT OR Apache-2.0
//! Isolated supervisor/worker direct IOGPU compute probe (`agx-iogpu-probe`).
//!
//! Spawns a child `--worker` under a watchdog timeout so the supervisor never holds an IOKit
//! user-client connection directly. Requires explicit compile-time opt-in (`--features live-iogpu`),
//! `FABIMACPTX_LIVE_GO=1`, `FABIMACPTX_HOST_ALLOW=<hw.model>`, and an allow-listed macOS build +
//! kext UUID pair.

use std::process::{Command, ExitCode};
use std::time::{Duration, Instant};
use std::{env, thread};

use agx_iogpu::transport::{
    ResourceAllocReport, run_d1_vecadd_soak, run_d2_ptx_and_shared, run_s1_readonly,
    run_s2_objects_only, run_s2b_hd_layout, run_s2b_resources_only, run_s3_write_magic,
};

fn print_resource(r: &ResourceAllocReport) {
    println!(
        "  res[{:<13}] : id={} gpu_va={:#012x} cpu_va={:#x} resident={:#x} map_len={:#x} gid={:#x}",
        r.label,
        r.resource_id,
        r.gpu_va,
        r.cpu_va,
        r.resident_size,
        r.gpu_mapping_size,
        r.resource_gid
    );
}

fn run_worker(stage: &str) -> ExitCode {
    match stage {
        "s1" => match run_s1_readonly() {
            Ok(rep) => {
                println!("S1 PASS:");
                println!("  device_name        : {}", rep.device_name);
                println!("  config[0..16]      : {:02x?}", &rep.config_bytes[..16]);
                println!(
                    "  device_info[0..16] : {:02x?}",
                    &rep.device_info_bytes[..16]
                );
                println!(
                    "  recoveryCount      : {} -> {}",
                    rep.pre_recovery_count, rep.post_recovery_count
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("S1 REFUSED/FAILED: {e}");
                ExitCode::FAILURE
            }
        },
        "s2" => match run_s2_objects_only() {
            Ok(rep) => {
                println!("S2 PASS (clean create + reverse-order teardown, zero GPU work):");
                println!("  device_name        : {}", rep.s1.device_name);
                println!(
                    "  gid_group          : {:#x}..{:#x}",
                    rep.gid_start, rep.gid_end
                );
                println!(
                    "  queue_id / gid     : {} / {:#x}",
                    rep.queue_id, rep.queue_gid
                );
                println!(
                    "  nq_id / ring_va    : {} / {:#x}",
                    rep.nq_id, rep.ring_cpu_va
                );
                println!(
                    "  shmem_id / len / va: {} / {:#x} / {:#x}",
                    rep.shmem_id, rep.shmem_length, rep.shmem_cpu_va
                );
                println!(
                    "  recoveryCount      : {} -> {}",
                    rep.s1.pre_recovery_count, rep.post_recovery_count
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("S2 REFUSED/FAILED: {e}");
                ExitCode::FAILURE
            }
        },
        "s2b" | "s2b-hd" | "s2b-hd-legacy" => match if stage != "s2b" {
            run_s2b_hd_layout(stage == "s2b-hd-legacy")
        } else {
            run_s2b_resources_only().map(|rep| (rep, vec![]))
        } {
            Ok((rep, controls)) => {
                println!(
                    "S2b PASS (sel 9/10 resources + full kernel-order teardown, zero GPU work):"
                );
                println!("  device_name        : {}", rep.s2.s1.device_name);
                println!(
                    "  gid_group          : {:#x}..{:#x}",
                    rep.s2.gid_start, rep.s2.gid_end
                );
                println!(
                    "  queue_id / gid     : {} / {:#x}",
                    rep.s2.queue_id, rep.s2.queue_gid
                );
                println!(
                    "  nq_id / ring_va    : {} / {:#x}",
                    rep.s2.nq_id, rep.s2.ring_cpu_va
                );
                println!(
                    "  shmem_id / len / va: {} / {:#x} / {:#x}",
                    rep.s2.shmem_id, rep.s2.shmem_length, rep.s2.shmem_cpu_va
                );
                print_resource(&rep.data_buffer);
                for control in &controls {
                    print_resource(control);
                }
                print_resource(&rep.usc_code_heap);
                print_resource(&rep.pipeline_heap);
                println!(
                    "  recoveryCount      : {} -> {}",
                    rep.s2.s1.pre_recovery_count, rep.post_recovery_count
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("S2b REFUSED/FAILED: {e}");
                ExitCode::FAILURE
            }
        },
        "s3" => match run_s3_write_magic(0xcafe_f00d) {
            Ok(rep) => {
                println!(
                    "S3 PASS (direct IOGPU compute dispatch — clean-room G13 ISA, zero Metal):"
                );
                println!("  device_name        : {}", rep.device_name);
                println!(
                    "  queue / nq / shmems: q={} nq={} seg={} cmd={}",
                    rep.queue_id, rep.nq_id, rep.seg_shmem_id, rep.cmd_shmem_id
                );
                println!(
                    "  out / code / pipe  : out={:#x} code_off={:#x} pipe_off={:#x}",
                    rep.out_gpu_va, rep.code_gpu_offset, rep.pipeline_gpu_offset
                );
                println!(
                    "  trap0 / ring       : out_status={} scheduled={} completed_status={} gpu_ns={}",
                    rep.trap_out_status,
                    rep.scheduled_seen,
                    rep.completed_status,
                    rep.gpu_elapsed_ns
                );
                println!(
                    "  out[0]             : {:#010x} -> {:#010x} (guards={:#010x?})",
                    rep.out_before, rep.out_after, rep.guard_words
                );
                println!(
                    "  recoveryCount      : {} -> {}",
                    rep.pre_recovery_count, rep.post_recovery_count
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("S3 REFUSED/FAILED: {e}");
                ExitCode::FAILURE
            }
        },
        "d1" => match run_d1_vecadd_soak(16) {
            Ok(rep) => {
                println!(
                    "D1 PASS (multi-thread vec_add + sel 0x110 invalidateICache + soak, zero Metal):"
                );
                println!("  device_name        : {}", rep.device_name);
                println!(
                    "  dispatch           : {} f32s, grid={:?}, threadgroup={:?}",
                    rep.element_count, rep.grid_size, rep.threadgroup_size
                );
                println!(
                    "  D1-A vec_add       : bit-exact (0 ULP), gpu_ns={}",
                    rep.vec_add_gpu_ns
                );
                println!(
                    "  D1-B vec_mul reuse : bit-exact (0 ULP) after sel 0x110, gpu_ns={}",
                    rep.vec_mul_gpu_ns
                );
                println!(
                    "  D1-C soak ({} runs): min={} ns, median={} ns, max={} ns (icache_inval={})",
                    rep.soak_dispatches,
                    rep.soak_min_gpu_ns,
                    rep.soak_median_gpu_ns,
                    rep.soak_max_gpu_ns,
                    rep.icache_invalidations
                );
                println!("  guards             : {:#010x?}", rep.guard_words);
                println!(
                    "  recoveryCount      : {} -> {}",
                    rep.pre_recovery_count, rep.post_recovery_count
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("D1 REFUSED/FAILED: {e}");
                ExitCode::FAILURE
            }
        },
        "d2" => match run_d2_ptx_and_shared() {
            Ok(rep) => {
                let bytes_per_bw = (rep.bw_elems as f64) * 12.0; // read X + read Y + write Y
                let bw_gbs = if rep.bw_median_gpu_ns > 0 {
                    bytes_per_bw / (rep.bw_median_gpu_ns as f64)
                } else {
                    0.0
                };
                println!(
                    "D2 PASS (PTX -> KIR -> O2 -> Silicon G13 + shared memory + bench, zero Metal):"
                );
                println!("  device_name        : {}", rep.device_name);
                println!(
                    "  PTX->G13 compile   : {} us ({} B native G13 code, {} GPRs)",
                    rep.ptx_compile_us, rep.saxpy_code_bytes, rep.saxpy_gprs
                );
                println!(
                    "  D2-A PTX saxpy     : {}/{} threads bit-exact (24 tail predicated off!), gpu_ns={}",
                    rep.saxpy_n_active, rep.saxpy_n_threads, rep.saxpy_gpu_ns
                );
                println!(
                    "  D2-B shared reverse: 1024/1024 bit-exact ({} B shared, 2 SIMD-groups/TG), gpu_ns={}",
                    rep.shared_rev_bytes, rep.shared_rev_gpu_ns
                );
                println!(
                    "  D2-C latency ({}x) : gpu min={} ns, median={} ns, max={} ns | wall median={} us",
                    rep.lat_iters,
                    rep.lat_min_gpu_ns,
                    rep.lat_median_gpu_ns,
                    rep.lat_max_gpu_ns,
                    rep.lat_median_wall_us
                );
                println!(
                    "  D2-C bw ({}x{}): gpu min={} ns, median={} ns ({:.2} GB/s effective)",
                    rep.bw_iters, rep.bw_elems, rep.bw_min_gpu_ns, rep.bw_median_gpu_ns, bw_gbs
                );
                println!("  guards             : {:#010x?}", rep.guard_words);
                println!(
                    "  recoveryCount      : {} -> {}",
                    rep.pre_recovery_count, rep.post_recovery_count
                );
                ExitCode::SUCCESS
            }
            Err(e) => {
                eprintln!("D2 REFUSED/FAILED: {e}");
                ExitCode::FAILURE
            }
        },
        other => {
            eprintln!(
                "usage: agx-iogpu-probe <s1|s2|s2b|s2b-hd|s2b-hd-legacy|s3|d1|d2> (unknown stage `{other}`)"
            );
            ExitCode::FAILURE
        }
    }
}

fn main() -> ExitCode {
    let args: Vec<String> = env::args().collect();
    if args.get(1).map(String::as_str) == Some("--worker") {
        let stage = args.get(2).map_or("s1", String::as_str);
        return run_worker(stage);
    }

    let stage = args.get(1).map_or("s1", String::as_str);
    let Ok(exe) = env::current_exe() else {
        eprintln!("failed to locate current_exe");
        return ExitCode::FAILURE;
    };
    let Ok(mut child) = Command::new(exe).args(["--worker", stage]).spawn() else {
        eprintln!("failed to spawn isolated worker");
        return ExitCode::FAILURE;
    };

    let timeout_secs = match stage {
        "d1" => 10,
        "d2" => 15,
        _ => 5,
    };
    let deadline = Instant::now() + Duration::from_secs(timeout_secs);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                return if status.success() {
                    ExitCode::SUCCESS
                } else {
                    ExitCode::FAILURE
                };
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    eprintln!("WATCHDOG TIMEOUT ({timeout_secs}s): killing isolated worker");
                    let _ = child.kill();
                    let _ = child.wait();
                    return ExitCode::FAILURE;
                }
                thread::sleep(Duration::from_millis(20));
            }
            Err(e) => {
                eprintln!("wait error: {e}");
                let _ = child.kill();
                return ExitCode::FAILURE;
            }
        }
    }
}

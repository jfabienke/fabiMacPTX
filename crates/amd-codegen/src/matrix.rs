// SPDX-License-Identifier: MIT OR Apache-2.0
//! Cooperative GEMM. All register indices and K loops are bounded at compile time.
use crate::fp64::{bump, counted, fp, invalid, load, mov, shift, store, vm};
use crate::lower::{emit_global_id, finalize_artifact};
use crate::{
    AbiLayout, AmdArtifact, CodegenError, SimError, SimMemory, SimReport, execute_decoded,
    verify_hsaco_against_contract,
};
use amd_isa::{
    AmdInst as I, AmdTarget, Cdna3WaitCnt, Fp64Op, Mfma, ScalarSrc, Sgpr, SgprPair, VecSrc,
    Vgpr as V, decode_program,
};
use kir::builder::{MatrixInput, MatrixPlan};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum MatrixSchedule {
    /// Cooperative FP64 VALU reference. Two waves share an eight-deep K panel.
    Shared { padded: bool },
    /// Four waves, 64x64 shared tile, 4x4 register tile per work item.
    SharedBlocked { panels: u8, overlap_reads: bool },
    /// Four waves exchange halves of each 32x32 MFMA panel through LDS.
    SharedMfma,
    /// Load a burst of K fragments per register bank, then interleave
    /// math with the next burst. Two banks avoid a wait per fragment.
    Burst { tiles: u8, fragments: u8 },
    /// CDNA4 packed K32 input on a square of four waves with optional LDS staging.
    PanelK32 { tiles: u8, transfer: PanelTransfer },
    /// CDNA4 FP16/BF16 inputs. Use MatrixProgram::pack_inputs for groups of eight.
    /// Each fragment consumes 32 K values across four groups of 16 lanes.
    WaveK32 {
        tiles: u8,
        depth: u8,
        prefetch: bool,
    },
    /// A wave computes tiles × tiles independent 16×16 accumulators.
    /// Depth counts K fragments per loop. Prefetch alternates register banks.
    Wave {
        tiles: u8,
        depth: u8,
        prefetch: bool,
    },
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PanelTransfer {
    /// Wave-local control with matching tile placement and loop depth.
    Wave,
    /// Each wave writes its own operands through VGPRs.
    Registers,
    /// Stream directly into each wave's own LDS slots.
    Direct,
    /// Two wave rows share B and two wave columns share A.
    Cooperative,
    /// Two contiguous row-major matrices, using transposed B reads from LDS.
    RowMajor,
    /// Two K32 banks per loop. Prefetch the second while computing the first.
    Pipelined { row_major: bool },
    /// Row-major K32 pipeline with up to four adjacent workgroup rows.
    Grouped,
    /// Grouped rows with a reversible XOR permutation of A in LDS.
    GroupedXor,
}

impl PanelTransfer {
    fn pipelined(self) -> bool {
        matches!(
            self,
            Self::Pipelined { .. } | Self::Grouped | Self::GroupedXor
        )
    }

    fn row_major(self) -> bool {
        matches!(
            self,
            Self::RowMajor | Self::Pipelined { row_major: true } | Self::Grouped | Self::GroupedXor
        )
    }
}

#[derive(Clone, Debug)]
pub struct MatrixProgram {
    artifact: AmdArtifact,
    plan: MatrixPlan,
    schedule: MatrixSchedule,
    groups: u32,
}
impl MatrixProgram {
    pub fn artifact(&self) -> &AmdArtifact {
        &self.artifact
    }
    pub fn plan(&self) -> MatrixPlan {
        self.plan
    }
    pub fn schedule(&self) -> MatrixSchedule {
        self.schedule
    }
    /// Pack row-major inputs for this compiled schedule. K16 and K32 have equal
    /// byte lengths but different layouts. Repack whenever the K grouping changes.
    pub fn pack_inputs<T: Copy>(&self, a: &[T], b: &[T]) -> Result<Vec<T>, CodegenError> {
        if matches!(
            self.schedule,
            MatrixSchedule::PanelK32 {
                transfer, ..
            } if transfer.row_major()
        ) {
            if a.len() != (self.plan.n as usize).pow(2)
                || b.len() != a.len()
                || std::mem::size_of::<T>() != 2
            {
                return Err(invalid("expected two row-major 16-bit matrices"));
            }
            return Ok([a, b].concat());
        }
        if matches!(
            self.schedule,
            MatrixSchedule::WaveK32 { .. } | MatrixSchedule::PanelK32 { .. }
        ) {
            self.plan.pack_inputs_k8(a, b)
        } else {
            self.plan.pack_inputs(a, b)
        }
        .map_err(|e| invalid(&e.to_string()))
    }

    /// Disjoint, at least 8-byte aligned buffers (16-byte input for K32). Sizes are bytes.
    pub fn grid(&self, input: usize, output: usize) -> Result<u32, CodegenError> {
        if self
            .plan
            .byte_lengths()
            .map_err(|e| invalid(&e.to_string()))?
            != (input, output)
        {
            return Err(invalid("incorrect packed matrix lengths"));
        }
        Ok(self.groups)
    }
}

pub(crate) fn shr(dst: u8, src: u8, bits: u32) -> I {
    I::VLshrrevB32 {
        dst: V(dst),
        shift: VecSrc::from_u32(bits),
        src: V(src),
    }
}
pub(crate) fn mask(dst: u8, src: u8, bits: u32) -> I {
    I::VAndB32 {
        dst: V(dst),
        lhs: VecSrc::from_u32(bits),
        rhs: V(src),
    }
}
fn plus(dst: u8, src: u8, k: u32) -> I {
    I::VAddU32 {
        dst: V(dst),
        lhs: VecSrc::from_u32(k),
        rhs: V(src),
    }
}
pub(crate) fn lgkm() -> I {
    I::SWaitCnt(Cdna3WaitCnt::lgkmcnt(0))
}

/// Select both physical block size and schedule. The MI350X choices are
/// the winners of the P3 burst sweep. Other dimensions and targets use
/// one 16x16 tile per block without requiring a profile database.
pub fn compile_matrix_auto(
    plan: MatrixPlan,
    target: AmdTarget,
) -> Result<MatrixProgram, CodegenError> {
    use MatrixSchedule::{Burst, Wave};
    let (block, schedule) = match (target == AmdTarget::mi350x(), plan.input, plan.n) {
        (true, MatrixInput::F64, 512) => (
            128,
            Burst {
                tiles: 1,
                fragments: 8,
            },
        ),
        (true, MatrixInput::F64, 1024) => (
            64,
            Burst {
                tiles: 2,
                fragments: 8,
            },
        ),
        (true, MatrixInput::F64, 2048) => (
            64,
            Wave {
                tiles: 4,
                depth: 8,
                prefetch: true,
            },
        ),
        (true, _, 512 | 1024 | 2048) => (
            128,
            Wave {
                tiles: 2,
                depth: 4,
                prefetch: true,
            },
        ),
        _ => (
            64,
            Wave {
                tiles: 1,
                depth: 1,
                prefetch: false,
            },
        ),
    };
    compile_matrix(plan, target, block, schedule)
}

/// Rebuild a measured schedule and require the complete object to match.
/// The caller selects an eligible device/driver profile before invoking this
/// function. Measured bytes are compared only, never executed or imported.
pub fn compile_measured_matrix(
    plan: MatrixPlan,
    target: AmdTarget,
    variant: &str,
    measured: &[u8],
) -> Result<MatrixProgram, CodegenError> {
    let unsupported = || invalid("no matching measured matrix schedule");
    if target != AmdTarget::mi350x() || !matches!(plan.n, 512 | 1024 | 2048) {
        return Err(unsupported());
    }
    let (schedule, block) = match plan.input {
        MatrixInput::F64 => {
            let mut fields = variant.split('_');
            let name = fields.next().ok_or_else(unsupported)?;
            let tiles = fields
                .next()
                .and_then(|v| v.parse::<u8>().ok())
                .ok_or_else(unsupported)?;
            let depth = fields
                .next()
                .and_then(|v| v.parse::<u8>().ok())
                .ok_or_else(unsupported)?;
            let block = fields
                .next()
                .and_then(|v| v.parse::<u32>().ok())
                .ok_or_else(unsupported)?;
            if fields.next().is_some() {
                return Err(unsupported());
            }
            let s = match name {
                "burst" => MatrixSchedule::Burst {
                    tiles,
                    fragments: depth,
                },
                "wave" => MatrixSchedule::Wave {
                    tiles,
                    depth,
                    prefetch: depth > 1,
                },
                _ => return Err(unsupported()),
            };
            (s, block)
        }
        MatrixInput::F16 | MatrixInput::Bf16 => {
            let (id, tiles) = variant
                .strip_suffix("tile4")
                .map_or((variant, 2), |s| (s, 4));
            let transfer = match id {
                "reuse" => PanelTransfer::Cooperative,
                "row" => PanelTransfer::RowMajor,
                "pipe" => PanelTransfer::Pipelined { row_major: false },
                "piperow" => PanelTransfer::Pipelined { row_major: true },
                "piperowgroup" => PanelTransfer::Grouped,
                "piperowgroupxor" => PanelTransfer::GroupedXor,
                _ => return Err(unsupported()),
            };
            (MatrixSchedule::PanelK32 { tiles, transfer }, 256)
        }
        _ => return Err(unsupported()),
    };
    let program = compile_matrix(plan, target, block, schedule)?;
    if program.artifact().hsaco_bytes() != measured {
        return Err(invalid("measured matrix object changed"));
    }
    Ok(program)
}

pub fn compile_matrix(
    plan: MatrixPlan,
    target: AmdTarget,
    block: u32,
    schedule: MatrixSchedule,
) -> Result<MatrixProgram, CodegenError> {
    let t = Instant::now();
    let (x_bytes, _) = plan.byte_lengths().map_err(|e| invalid(&e.to_string()))?;
    if !target.arch().is_cdna() || !matches!(block, 64 | 128 | 256) {
        return Err(invalid("matrix requires 1, 2 or 4 CDNA waves"));
    }
    let n = plan.n;
    let wide = matches!(
        schedule,
        MatrixSchedule::WaveK32 { .. } | MatrixSchedule::PanelK32 { .. }
    );
    let kind = match plan.input {
        MatrixInput::F16 if wide => Mfma::F16K32,
        MatrixInput::Bf16 if wide => Mfma::Bf16K32,
        _ if wide => return Err(invalid("K32 requires FP16 or BF16")),
        MatrixInput::F64 => Mfma::F64,
        MatrixInput::F32 => Mfma::F32,
        MatrixInput::F16 => Mfma::F16,
        MatrixInput::Bf16 => Mfma::Bf16,
    };
    if !kind.supports(target.arch()) {
        return Err(invalid("unsupported matrix instruction on this target"));
    }
    let panel = if let MatrixSchedule::PanelK32 { transfer, .. } = schedule {
        Some(transfer)
    } else {
        None
    };
    let hybrid = schedule == MatrixSchedule::SharedMfma || panel.is_some();
    let (tiles, depth, prefetch, shared, label) = match schedule {
        MatrixSchedule::PanelK32 {
            tiles: tiles @ (2 | 4),
            transfer: PanelTransfer::GroupedXor,
        } if block == 256 && n >= 128 => (tiles, 2, false, false, "k32_pipe_row_xor"),
        MatrixSchedule::PanelK32 {
            tiles: tiles @ (2 | 4),
            transfer: PanelTransfer::Grouped,
        } if block == 256 && n >= 128 => (tiles, 2, false, false, "k32_pipe_row_grouped"),
        MatrixSchedule::PanelK32 {
            tiles: tiles @ (2 | 4),
            transfer: PanelTransfer::Pipelined { row_major },
        } if block == 256 && n >= 128 => (
            tiles,
            2,
            false,
            false,
            if row_major {
                "k32_pipe_row"
            } else {
                "k32_pipe_packed"
            },
        ),
        MatrixSchedule::PanelK32 {
            tiles: tiles @ (2 | 4),
            transfer: PanelTransfer::RowMajor,
        } if block == 256 && n >= 32 * u32::from(tiles) => {
            (tiles, 1, false, false, "k32_lds_row_major")
        }
        MatrixSchedule::PanelK32 {
            tiles: tiles @ (2 | 4),
            transfer: PanelTransfer::Wave,
        } if block == 256 && n >= 32 * u32::from(tiles) => {
            (tiles, 1, false, false, "k32_panel_wave")
        }
        MatrixSchedule::PanelK32 {
            tiles: tiles @ (2 | 4),
            transfer: PanelTransfer::Cooperative,
        } if block == 256 && n >= 32 * u32::from(tiles) => {
            (tiles, 1, false, false, "k32_lds_reuse")
        }
        MatrixSchedule::PanelK32 {
            tiles: 2,
            transfer: PanelTransfer::Direct,
        } if block == 256 && n >= 64 => (2, 1, false, false, "k32_lds_direct"),
        MatrixSchedule::PanelK32 {
            tiles: 2,
            transfer: PanelTransfer::Registers,
        } if block == 256 && n >= 64 => (2, 1, false, false, "k32_lds_vgpr"),
        MatrixSchedule::SharedBlocked { panels, .. }
            if matches!(panels, 1 | 2 | 4) && block == 256 && kind == Mfma::F64 && n >= 64 =>
        {
            (4, 1, false, true, "lds_blocked")
        }
        MatrixSchedule::SharedMfma if block == 256 && kind == Mfma::F64 && n >= 64 => {
            (2, 1, false, false, "lds_mfma")
        }
        MatrixSchedule::Burst { tiles, fragments }
            if matches!(tiles, 1 | 2 | 4)
                && matches!(fragments, 2 | 4 | 8 | 16)
                && (tiles != 4 || fragments == 2)
                && tiles * fragments <= 16 =>
        {
            (tiles, 2 * fragments, true, false, "mfma_burst")
        }
        MatrixSchedule::Shared { padded } if block == 128 && kind == Mfma::F64 => {
            (1, 1, false, true, if padded { "lds_padded" } else { "lds" })
        }
        MatrixSchedule::WaveK32 {
            tiles,
            depth,
            prefetch,
        }
        | MatrixSchedule::Wave {
            tiles,
            depth,
            prefetch,
        } if matches!(tiles, 1 | 2 | 4) && matches!(depth, 1 | 2 | 4 | 8) => (
            tiles,
            depth,
            prefetch,
            false,
            match (wide, prefetch) {
                (true, true) => "mfma_k32_prefetch",
                (true, false) => "mfma_k32",
                (false, true) => "mfma_prefetch",
                (false, false) => "mfma",
            },
        ),
        _ => return Err(invalid("invalid cooperative schedule")),
    };
    let edge = 16 * u32::from(tiles);
    let wave_count = if shared { 1 } else { block / 64 };
    let per_axis = n / edge;
    let groups = per_axis.pow(2) / wave_count;
    let k = kind.k();
    if groups == 0 || !n.is_multiple_of(k * u32::from(depth)) {
        return Err(invalid("incomplete cooperative tile"));
    }
    let input_shift = kind.src_words().trailing_zeros() + 2;
    let output_shift = if kind == Mfma::F64 { 3 } else { 2 };
    let log = n.trailing_zeros();
    let mut code = Vec::new();
    emit_global_id(block, &mut code);
    if let MatrixSchedule::SharedBlocked {
        panels,
        overlap_reads,
    } = schedule
    {
        blocked_panel(&mut code, target, n, panels, overlap_reads)?;
    } else {
        // v2 = A byte address, v3 = B, v4 = C, v5/6 = K and row strides,
        // v7 = lane column, v8 = K group, v9/10 = tile's row and column.
        code.extend([
            shr(11, 1, if shared { 7 } else { 6 }),
            mask(7, 0, 15),
            mask(8, 0, if shared { 127 } else { 63 }),
            shr(8, 8, 4),
        ]);
        if hybrid {
            // Reorder the four waves in this workgroup into a 2×2 square.
            // v12 = row bit, v13 = column bit.
            code.extend([shr(12, 0, 7), shr(13, 0, 6), mask(13, 13, 1)]);
            // Wave IDs have two low bits for the within-workgroup square.
            // Rotate the low workgroup bits into the row before decoding
            // the column. Each strip has R rows and all columns.
            let bits = if matches!(
                panel,
                Some(PanelTransfer::Grouped | PanelTransfer::GroupedXor)
            ) {
                (per_axis / 2).trailing_zeros().min(2)
            } else {
                0
            };
            code.extend([
                shr(9, 11, per_axis.trailing_zeros() + 1 + bits),
                shift(9, 9, 1 + bits),
            ]);
            if bits != 0 {
                code.extend([
                    shr(14, 11, 1),
                    mask(14, 14, 2 * ((1 << bits) - 1)),
                    bump(9, 14),
                ]);
            }
            code.extend([
                bump(9, 12),
                shr(10, 11, 1 + bits),
                mask(10, 10, per_axis - 2),
                bump(10, 13),
            ]);
        } else {
            code.extend([
                shr(9, 11, per_axis.trailing_zeros()),
                mask(10, 11, per_axis - 1),
            ]);
        }
        code.extend([
            shift(9, 9, edge.trailing_zeros()),
            shift(10, 10, edge.trailing_zeros()),
        ]);
        if panel.is_some_and(PanelTransfer::row_major) {
            // A is a 16x32 block. Each set of four lanes loads one row.
            // B is a 32x16 block. Two lanes load a row. The wave column
            // chooses A's block and the wave row chooses B's block.
            code.extend([
                mask(11, 0, 63),
                shr(2, 11, 2),
                bump(2, 9),
                shift(14, 13, 4),
                bump(2, 14),
                shift(2, 2, log + 1),
                mask(14, 0, 3),
            ]);
            if panel == Some(PanelTransfer::GroupedXor) {
                // A direct load writes lane L to slot L. Fetch the 16-byte
                // chunk selected by (L % 4) XOR (row / 4) within each row.
                code.push(I::VXorB32 {
                    dst: V(14),
                    lhs: VecSrc::Vgpr(V(14)),
                    rhs: V(8),
                });
            }
            code.extend([
                shift(14, 14, 4),
                bump(2, 14),
                shr(3, 11, 1),
                shift(3, 3, log + 1),
                shift(14, 10, 1),
                bump(3, 14),
                shift(14, 12, 5),
                bump(3, 14),
                mask(14, 0, 1),
                shift(14, 14, 4),
                bump(3, 14),
                bump(10, 7),
            ]);
        } else {
            code.extend([
                bump(10, 7),
                shift(11, 8, log),
                plus(2, 9, 0),
                bump(2, 7),
                bump(2, 11),
                shift(2, 2, input_shift),
                shift(3, 10, input_shift),
                shift(11, 11, input_shift),
                bump(3, 11),
            ]);
        }
        code.extend([
            plus(3, 3, (x_bytes / 2) as u32),
            shift(4, 8, if kind == Mfma::F64 { 0 } else { 2 }),
            bump(4, 9),
            shift(4, 4, log),
            bump(4, 10),
            shift(4, 4, output_shift),
            mov(5, (if shared { 8 } else { 4 }) * n * (1 << input_shift)),
            mov(6, n * (1 << output_shift)),
            lgkm(),
        ]);
        if let MatrixSchedule::Shared { padded } = schedule {
            lds(&mut code, target, n, padded)?;
        } else {
            let fragments = if let MatrixSchedule::Burst { fragments, .. } = schedule {
                fragments
            } else {
                1
            };
            wave(
                &mut code,
                target,
                n,
                kind,
                Wave {
                    tiles,
                    depth,
                    prefetch,
                    fragments,
                    hybrid,
                    panel,
                },
            )?;
        }
    }
    code.extend([vm(), I::SEndpgm]);
    let mut abi = AbiLayout::two_f64_buffers();
    if kind != Mfma::F64 {
        abi.args[0].type_name = match kind {
            Mfma::F32 => "float*",
            Mfma::F16 | Mfma::F16K32 => "half*",
            _ => "bfloat16*",
        }
        .into();
        abi.args[1].type_name = "float*".into();
    }
    let artifact = finalize_artifact(
        target,
        "kir_main",
        block,
        abi,
        64,
        label,
        true,
        &code,
        t.elapsed().as_micros() as u64,
    )?;
    Ok(MatrixProgram {
        artifact,
        plan,
        schedule,
        groups,
    })
}

fn ds(write: bool, data: u8, addr: u8, offset: u16) -> I {
    I::Ds64 {
        write,
        data: V(data),
        addr: V(addr),
        offset,
    }
}
fn blocked_panel(
    code: &mut Vec<I>,
    target: AmdTarget,
    n: u32,
    panels: u8,
    overlap: bool,
) -> Result<(), CodegenError> {
    let log = n.trailing_zeros();
    // v2/3 are global A/B offsets, v4 is C. Consecutive lanes load
    // adjacent doubles. Local index = k*64 + row or column.
    code.extend([
        shr(7, 1, 8),
        mask(8, 7, n / 64 - 1),
        shift(8, 8, 6),
        shr(9, 7, log - 6),
        shift(9, 9, 6),
        shr(10, 0, 6),
        shift(10, 10, log),
        mask(11, 0, 63),
        bump(10, 11),
        plus(2, 9, 0),
        bump(2, 10),
        shift(2, 2, 3),
        plus(3, 8, n * n),
        bump(3, 10),
        shift(3, 3, 3),
        shr(12, 0, 4),
        mask(13, 0, 15),
        bump(9, 12),
        bump(8, 13),
        shift(4, 9, log),
        bump(4, 8),
        shift(4, 4, 3),
        shift(12, 12, 3),
        shift(13, 13, 3),
        shift(14, 0, 3),
        mov(5, 32 * n),
        mov(6, 128 * n),
        lgkm(),
    ]);
    for r in 16..48 {
        code.push(mov(r, 0));
    }
    // Prefetch the next global panel while the current panel is read.
    // The final iteration issues no speculative global or shared reads.
    let staging = if overlap { 80 } else { 64 };
    let fetch = [
        load(staging, 2, 4, 0, false),
        load(staging + 2, 3, 4, 0, false),
        bump(2, 5),
        bump(3, 5),
    ];
    let mut body = fetch.to_vec();
    let bank = |k: u16| 48 + if overlap { 16 * (k as u8 % 2) } else { 0 };
    let read = |b: &mut Vec<I>, k: u16| {
        for j in 0..4u8 {
            let offset = k * 512 + u16::from(j) * 128;
            b.extend([
                ds(false, bank(k) + 2 * j, 12, offset),
                ds(false, bank(k) + 8 + 2 * j, 13, 2048 + offset),
            ]);
        }
    };
    for panel in 0..panels {
        body.extend([
            vm(),
            ds(true, staging, 14, 0),
            ds(true, staging + 2, 14, 2048),
            lgkm(),
            I::SBarrier,
        ]);
        if panel + 1 < panels {
            body.extend(fetch);
        }
        for k in 0..4u16 {
            if k == 0 || !overlap {
                read(&mut body, k);
            }
            body.push(lgkm());
            if overlap && k < 3 {
                read(&mut body, k + 1);
            }
            for i in 0..4 {
                for j in 0..4 {
                    let dest = 16 + i * 8 + j * 2;
                    body.push(fp(
                        Fp64Op::Fma(V(dest)),
                        dest,
                        bank(k) + i * 2,
                        bank(k) + 8 + j * 2,
                    ));
                }
            }
        }
        body.push(I::SBarrier);
    }
    counted(code, target, n / (4 * u32::from(panels)), &body)?;
    for i in 0..4 {
        for j in 0..4 {
            code.push(store(16 + i * 8 + j * 2, 4, i32::from(j) * 128, false));
        }
        if i != 3 {
            code.push(bump(4, 6));
        }
    }
    Ok(())
}

fn lds(code: &mut Vec<I>, target: AmdTarget, n: u32, padded: bool) -> Result<(), CodegenError> {
    // Per K slice: 16 doubles. Padding rotates the bank used by adjacent slices.
    let stride = if padded { 136 } else { 128 };
    code.extend([
        shift(12, 0, 3),
        shift(13, 8, 3),
        shift(14, 7, 3),
        mov(15, 8 * n * 8),
    ]);
    if padded {
        code.push(bump(12, 13));
    }
    for r in 16..20 {
        code.push(mov(r, 0));
    }
    let mut body = vec![
        load(20, 2, 4, 0, false),
        load(22, 3, 4, 0, false),
        bump(2, 5),
        bump(3, 5),
        vm(),
        ds(true, 20, 12, 0),
        ds(true, 22, 12, 2048),
        lgkm(),
        I::SBarrier,
    ];
    for j in 0..8u16 {
        body.extend([
            ds(false, 20, 13, j * stride),
            ds(false, 22, 13, j * stride + 64),
            ds(false, 24, 14, 2048 + j * stride),
            lgkm(),
            fp(Fp64Op::Fma(V(16)), 16, 20, 24),
            fp(Fp64Op::Fma(V(18)), 18, 22, 24),
        ]);
    }
    body.push(I::SBarrier);
    counted(code, target, n / 8, &body)?;
    code.extend([store(16, 4, 0, false), bump(4, 15), store(18, 4, 0, false)]);
    Ok(())
}

// Each plane contains four waves of 64 lanes × 16 bytes. The two
// halves of a lane use adjacent 64-bit LDS operations.
fn stage_k32(code: &mut Vec<I>, body: &mut Vec<I>, tiles: u8, transfer: PanelTransfer, n: u32) {
    let operands = 2 * tiles;
    let transpose = transfer.row_major();
    let pipe = transfer.pipelined();
    let reuse = transfer == PanelTransfer::Cooperative || transpose || pipe;
    let planes = if reuse { tiles } else { operands };
    match transfer {
        PanelTransfer::Direct
        | PanelTransfer::Cooperative
        | PanelTransfer::RowMajor
        | PanelTransfer::Pipelined { .. }
        | PanelTransfer::Grouped
        | PanelTransfer::GroupedXor => {
            if transpose {
                // In the A stripe use row*64 + group*16. B's 16-lane
                // transpose starts at group*256 + lane_in_group*8.
                code.extend([shift(10, 12, 11), shift(15, 7, 6), bump(10, 15)]);
                if transfer == PanelTransfer::GroupedXor {
                    // Invert the load permutation for each MFMA row and group.
                    code.extend([
                        shr(11, 7, 2),
                        I::VXorB32 {
                            dst: V(15),
                            lhs: VecSrc::Vgpr(V(11)),
                            rhs: V(8),
                        },
                        shift(15, 15, 4),
                    ]);
                } else {
                    code.push(shift(15, 8, 4));
                }
                code.extend([
                    bump(10, 15),
                    shift(11, 13, 10),
                    shift(15, 7, 3),
                    bump(11, 15),
                    shift(15, 8, 8),
                    bump(11, 15),
                    mov(7, 64),
                ]);
            } else if reuse {
                // A[i] comes from wave (row, i%2), B[j] from (j%2, col).
                // v12/v13 hold the wave row/column bits until this point.
                code.extend([
                    shift(10, 13, 8),
                    bump(2, 10),
                    shift(10, 12, 8),
                    bump(3, 10),
                    mask(15, 0, 63),
                    shift(15, 15, 4),
                    shift(10, 12, 11),
                    bump(10, 15),
                    shift(11, 13, 10),
                    bump(11, 15),
                ]);
            }
            if planes == 4 {
                let (a_step, b_step) = match transfer {
                    _ if transpose => (64 * n, 64),
                    _ if reuse => (512, 512),
                    _ => (256, 256),
                };
                code.extend([plus(14, 2, a_step), plus(15, 3, b_step)]);
            }
            code.push(shift(12, 0, 4));
            // Read lane zero's byte offset once per wave. Keep the
            // plane bases invariant across the K loop.
            code.extend([
                I::SNop { count: 0 },
                I::VReadlaneB32 {
                    dst: Sgpr(10),
                    src: V(12),
                    lane: ScalarSrc::InlineInt(0),
                },
                I::SNop { count: 4 },
            ]);
            for j in 1..if pipe { 2 * planes } else { planes } {
                code.push(I::SAddU32 {
                    dst: Sgpr(10 + j),
                    lhs: ScalarSrc::Sgpr(Sgpr(10)),
                    rhs: ScalarSrc::Literal(4096 * u32::from(j)),
                });
            }
            issue_panel(body, planes, 0, transpose);
            body.extend([vm(), I::SetM0(None)]);
        }
        PanelTransfer::Wave | PanelTransfer::Registers => {
            let staged = transfer == PanelTransfer::Registers;
            if staged {
                code.push(shift(12, 0, 4));
            }
            for j in 0..operands {
                let slot = if staged { j } else { (j % 2) * tiles + j / 2 };
                body.push(load(
                    16 + 4 * slot,
                    2 + j % 2,
                    4,
                    256 * i32::from(j / 2),
                    true,
                ));
            }
            body.push(vm());
            if !staged {
                body.extend([bump(2, 5), bump(3, 5)]);
                return;
            }
            for j in 0..operands {
                for h in 0..2 {
                    body.push(ds(
                        true,
                        16 + 4 * j + 2 * h,
                        12,
                        4096 * u16::from(j) + 8 * u16::from(h),
                    ));
                }
            }
            body.push(lgkm());
        }
    }
    body.extend([
        bump(2, if transpose { 7 } else { 5 }),
        bump(3, 5),
        I::SBarrier,
    ]);
    panel_reads(body, tiles, 0, reuse, transpose);
    body.push(lgkm());
    if pipe {
        // All operands for the first product now live in VGPRs. The next
        // loads target disjoint LDS stripes. Leave VMEM pending across MFMA.
        issue_panel(body, planes, planes, transpose);
    } else {
        body.push(I::SBarrier);
    }
}

fn issue_panel(body: &mut Vec<I>, planes: u8, bank: u8, transpose: bool) {
    // Global and LDS share the immediate offset. Keep it zero.
    for (j, addr) in [2, 3, 14, 15]
        .into_iter()
        .take(usize::from(planes))
        .enumerate()
    {
        body.extend([
            I::SetM0(Some(Sgpr(10 + bank + j as u8))),
            I::SNop { count: 0 },
            I::GlobalLoadLdsX4 {
                vaddr: V(addr),
                saddr: SgprPair(4),
            },
        ]);
    }
    if planes == 4 {
        body.extend([bump(14, if transpose { 7 } else { 5 }), bump(15, 5)]);
    }
}

fn panel_reads(body: &mut Vec<I>, tiles: u8, bank: u16, reuse: bool, transpose: bool) {
    let operands = 2 * tiles;
    for j in 0..operands {
        let dst = 16 + 4 * ((j % 2) * tiles + j / 2);
        let (addr, offset) = if reuse {
            let plane = 2 * (j / 4) + j % 2;
            let stripe = (j / 2 % 2) << (j % 2);
            (
                10 + j % 2,
                4096 * u16::from(plane) + 1024 * u16::from(stripe),
            )
        } else {
            (12, 4096 * u16::from(j))
        };
        let offset = offset + bank;
        for h in 0..2 {
            if transpose && j % 2 == 1 {
                body.push(I::DsReadTr16 {
                    addr: V(addr),
                    dst: V(dst + 2 * h),
                    offset: offset + 128 * u16::from(h),
                });
            } else {
                body.push(ds(false, dst + 2 * h, addr, offset + 8 * u16::from(h)));
            }
        }
    }
}

struct Wave {
    tiles: u8,
    depth: u8,
    prefetch: bool,
    fragments: u8,
    hybrid: bool,
    panel: Option<PanelTransfer>,
}

fn wave(
    code: &mut Vec<I>,
    target: AmdTarget,
    n: u32,
    kind: Mfma,
    config: Wave,
) -> Result<(), CodegenError> {
    let Wave {
        tiles,
        depth,
        prefetch,
        fragments,
        hybrid,
        panel,
    } = config;
    let w = kind.src_words();
    let d = kind.dst_words();
    let k = kind.k();
    let bank = 2 * tiles * w;
    let acc = (16 + bank * fragments * if prefetch { 2 } else { 1 }).next_multiple_of(d);
    let end = acc + tiles * tiles * d;
    for r in acc..end {
        code.push(mov(r, 0));
    }
    let mut body = Vec::new();
    let fetch = |b: &mut Vec<I>, base: u8| {
        for j in 0..tiles {
            let offset = 64 * i32::from(w) * i32::from(j);
            for (dst, addr) in [(base + j * w, 2), (base + (tiles + j) * w, 3)] {
                b.push(if w > 1 {
                    load(dst, addr, 4, offset, w == 4)
                } else {
                    I::GlobalLoadU32 {
                        dst: V(dst),
                        vaddr: V(addr),
                        saddr: SgprPair(4),
                        offset,
                    }
                });
            }
        }
        b.extend([bump(2, 5), bump(3, 5)]);
    };
    let base = |i: u8| {
        16 + if prefetch {
            (i % (2 * fragments)) * bank
        } else {
            0
        }
    };
    if let Some(transfer) = panel {
        stage_k32(code, &mut body, tiles, transfer, n);
    } else if hybrid {
        // Each wave loads one A and one B fragment. Stage each just once.
        // v12 = write slot; v13/v14 = A/B read slots.
        code.extend([
            shift(14, 12, 7),
            bump(3, 14),
            shift(14, 13, 7),
            bump(2, 14),
            mask(15, 0, 63),
            shift(15, 15, 3),
            shift(14, 13, 9),
            bump(14, 15),
            shift(13, 12, 10),
            bump(13, 15),
            shift(12, 0, 3),
        ]);
        body.extend([
            load(16, 2, 4, 0, false),
            load(18, 3, 4, 0, false),
            bump(2, 5),
            bump(3, 5),
            vm(),
            ds(true, 16, 12, 0),
            ds(true, 18, 12, 2048),
            lgkm(),
            I::SBarrier,
            ds(false, 16, 13, 0),
            ds(false, 18, 13, 512),
            ds(false, 20, 14, 2048),
            ds(false, 22, 14, 3072),
            lgkm(),
            I::SBarrier,
        ]);
    } else {
        for j in 0..fragments {
            fetch(&mut body, base(j));
        }
    }
    for step in 0..depth {
        if !hybrid && step % fragments == 0 {
            body.push(vm());
        }
        if prefetch && step + fragments < depth {
            fetch(&mut body, base(step + fragments));
        }
        for i in 0..tiles {
            for j in 0..tiles {
                body.push(I::Matrix {
                    kind,
                    acc: V(acc + (i * tiles + j) * d),
                    a: V(base(step) + i * w),
                    b: V(base(step) + (tiles + j) * w),
                });
            }
        }
        if let Some(transfer) = panel.filter(|p| p.pipelined()) {
            let row_major = transfer.row_major();
            if step == 0 {
                // One barrier releases bank 0 and publishes bank 1.
                body.extend([
                    vm(),
                    I::SetM0(None),
                    bump(2, if row_major { 7 } else { 5 }),
                    bump(3, 5),
                    I::SBarrier,
                ]);
                panel_reads(&mut body, tiles, 4096 * u16::from(tiles), true, row_major);
                body.extend([lgkm(), I::SBarrier]);
            }
        } else if !prefetch && step + 1 < depth {
            fetch(&mut body, base(0));
        }
    }
    counted(code, target, n / (k * u32::from(depth)), &body)?;
    code.extend([I::SNop { count: 15 }, I::SNop { count: 3 }]);
    if kind == Mfma::F64 {
        code.push(shift(6, 6, 2));
    }
    for row in 0..tiles {
        for j in 0..4 {
            for col in 0..tiles {
                let data = acc + (row * tiles + col) * d + j * (d / 4);
                code.push(if kind == Mfma::F64 {
                    store(data, 4, i32::from(col) * 128, false)
                } else {
                    I::GlobalStoreU32 {
                        data: V(data),
                        vaddr: V(4),
                        saddr: SgprPair(6),
                        offset: i32::from(col) * 64,
                    }
                });
            }
            if j < 3 || row + 1 < tiles {
                code.push(bump(4, 6));
            }
        }
        if kind != Mfma::F64 && row + 1 < tiles {
            code.push(plus(4, 4, 12 * n * 4));
        }
    }
    Ok(())
}

/// Simulate the verified executable over packed input bytes.
pub fn simulate_matrix(p: &MatrixProgram, x: &[u8]) -> Result<(Vec<u8>, SimReport), SimError> {
    let (_, bytes) = p
        .plan
        .byte_lengths()
        .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
    let grid = p
        .grid(x.len(), bytes)
        .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
    execute_product(&p.artifact, x, grid, bytes)
}

pub(crate) fn execute_product(
    art: &AmdArtifact,
    x: &[u8],
    grid: u32,
    bytes: usize,
) -> Result<(Vec<u8>, SimReport), SimError> {
    let info = verify_hsaco_against_contract(art.hsaco_bytes(), art.target(), art.contract())
        .map_err(|e| SimError::HsacoVerify(e.to_string()))?;
    let code = &art.hsaco_bytes()[info.code_file_offset..info.code_file_offset + info.code_bytes];
    let insts =
        decode_program(art.target().arch(), code).map_err(|e| SimError::Decode(e.to_string()))?;
    let mut mem = SimMemory::new();
    let a = mem.alloc("x", x, false);
    let b = mem.alloc("y", &vec![0; bytes], true);
    let args = mem.alloc(
        "kernarg",
        &[a.to_le_bytes(), b.to_le_bytes()].concat(),
        false,
    );
    let report = execute_decoded(
        art.target(),
        &info.descriptor,
        &insts,
        grid,
        art.contract().block_x,
        args,
        &mut mem,
    )?;
    let y = mem
        .payload_at(b)
        .ok_or_else(|| SimError::InvalidLaunch("missing output".into()))?;
    Ok((y.to_vec(), report))
}

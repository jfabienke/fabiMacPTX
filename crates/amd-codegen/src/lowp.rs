// SPDX-License-Identifier: MIT OR Apache-2.0
//! Unscaled CDNA4 matrix products with equal source formats.
use crate::fp64::{bump, counted, invalid, load, mov, shift, vm};
use crate::lower::{emit_global_id, finalize_artifact};
use crate::matrix::{lgkm, mask, shr};
use crate::{AbiLayout, AmdArtifact, CodegenError, SimError, SimReport};
use amd_isa::{AmdInst as I, AmdTarget, Mfma, SgprPair, VecSrc, Vgpr as V};
use std::time::Instant;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LowPrecision {
    I8,
    E4M3,
    E2M3,
    E2M1,
}

impl LowPrecision {
    pub fn bits(self) -> u32 {
        match self {
            Self::I8 | Self::E4M3 => 8,
            Self::E2M3 => 6,
            Self::E2M1 => 4,
        }
    }
    fn kind(self) -> Mfma {
        match self {
            Self::I8 => Mfma::I8K64,
            Self::E4M3 => Mfma::F8K128,
            Self::E2M3 => Mfma::F6K128,
            Self::E2M1 => Mfma::F4K128,
        }
    }
}

pub struct LowPrecisionProgram {
    artifact: AmdArtifact,
    n: u32,
    format: LowPrecision,
}
impl LowPrecisionProgram {
    pub fn artifact(&self) -> &AmdArtifact {
        &self.artifact
    }
    pub fn byte_lengths(&self) -> (usize, usize) {
        let size = self.n.pow(2) as usize;
        (size * self.format.bits() as usize / 4, size * 4)
    }
    /// Buffers must be disjoint, with at least 16-byte input and 4-byte output alignment.
    pub fn grid(&self, input: usize, output: usize) -> Result<u32, CodegenError> {
        if self.byte_lengths() != (input, output) {
            return Err(invalid("low precision matrix extent"));
        }
        Ok((self.n / 16).pow(2))
    }
    /// One raw code per element of each row-major matrix. Preserve signed i8 bits.
    /// K fragments contain four lane groups, then N contiguous row/column tuples.
    pub fn pack_inputs(&self, a: &[u8], b: &[u8]) -> Result<Vec<u8>, CodegenError> {
        let n = self.n as usize;
        let width = self.format.bits();
        if a.len() != n * n
            || b.len() != n * n
            || (width < 8 && a.iter().chain(b).any(|&v| u32::from(v) >= 1 << width))
        {
            return Err(invalid("invalid low precision matrix shape or code"));
        }
        let k = self.format.kind().k() as usize;
        let mut data = Vec::with_capacity(self.byte_lengths().0);
        for right in [false, true] {
            for base in (0..n).step_by(k) {
                for g in 0..4 {
                    for i in 0..n {
                        let mut residual = 0u32;
                        let mut bits = 0;
                        for j in 0..k / 4 {
                            // E4M3 distributes the two 16-byte halves over
                            // separate K64 slices (CDNA4 ISA §7.1.5).
                            let t = base
                                + if self.format == LowPrecision::E4M3 {
                                    g * 16 + j % 16 + 64 * (j / 16)
                                } else {
                                    g * k / 4 + j
                                };
                            let v = if right { b[t * n + i] } else { a[i * n + t] };
                            residual |= u32::from(v) << bits;
                            bits += width;
                            if bits >= 8 {
                                data.push(residual as u8);
                                residual >>= 8;
                                bits -= 8;
                            }
                        }
                    }
                }
            }
        }
        Ok(data)
    }
    pub fn simulate(&self, input: &[u8]) -> Result<(Vec<u8>, SimReport), SimError> {
        let bytes = self.byte_lengths().1;
        let groups = self
            .grid(input.len(), bytes)
            .map_err(|e| SimError::InvalidLaunch(e.to_string()))?;
        crate::matrix::execute_product(&self.artifact, input, groups, bytes)
    }
}

/// One full wave computes a 16×16 tile. No data-dependent specialization.
pub fn compile_low_precision(
    n: u32,
    format: LowPrecision,
    target: AmdTarget,
) -> Result<LowPrecisionProgram, CodegenError> {
    let t = Instant::now();
    let kind = format.kind();
    if !kind.supports(target.arch()) || !n.is_power_of_two() || !(128..=4096).contains(&n) {
        return Err(invalid(
            "low precision requires gfx950 and power-of-two N in 128..=4096",
        ));
    }
    let log = n.trailing_zeros();
    let words = kind.src_words();
    let mut code = Vec::new();
    emit_global_id(64, &mut code);
    // v2/v3 = first A/B tuple, v4 = C element, v5/v6 = K/row strides.
    code.extend([
        shr(7, 1, 6),
        shr(8, 7, log - 4),
        shift(8, 8, 4),
        mask(9, 7, n / 16 - 1),
        shift(9, 9, 4),
        mask(10, 0, 15),
        shr(11, 0, 4),
        shift(4, 11, 2),
        bump(4, 8),
        shift(4, 4, log),
        bump(4, 9),
        bump(4, 10),
        shift(4, 4, 2),
        shift(11, 11, log),
        bump(11, 10),
        bump(8, 11),
        bump(9, 11),
    ]);
    for (dst, src) in [(2, 8), (3, 9)] {
        if words == 6 {
            code.extend([shift(dst, src, 4), shift(12, src, 3), bump(dst, 12)]);
        } else {
            code.push(shift(dst, src, if words == 8 { 5 } else { 4 }));
        }
    }
    code.extend([
        I::VAddU32 {
            dst: V(3),
            lhs: VecSrc::from_u32(n * n * format.bits() / 8),
            rhs: V(3),
        },
        mov(5, 16 * n * u32::from(words)),
        mov(6, n * 4),
        lgkm(),
    ]);
    let acc = 16 + 2 * words;
    for r in acc..acc + 4 {
        code.push(mov(r, 0));
    }
    let mut body = Vec::new();
    let chunk: u8 = if words == 6 { 2 } else { 4 };
    for j in (0..words).step_by(usize::from(chunk)) {
        for (reg, addr) in [(16, 2), (16 + words, 3)] {
            body.push(load(reg + j, addr, 4, 4 * i32::from(j), chunk == 4));
        }
    }
    body.extend([
        bump(2, 5),
        bump(3, 5),
        vm(),
        I::Matrix {
            kind,
            acc: V(acc),
            a: V(16),
            b: V(16 + words),
        },
    ]);
    counted(&mut code, target, n / kind.k(), &body)?;
    code.extend([I::SNop { count: 15 }, I::SNop { count: 3 }]);
    for j in 0..4 {
        code.push(I::GlobalStoreU32 {
            data: V(acc + j),
            vaddr: V(4),
            saddr: SgprPair(6),
            offset: 0,
        });
        if j < 3 {
            code.push(bump(4, 6));
        }
    }
    code.extend([vm(), I::SEndpgm]);
    let mut abi = AbiLayout::two_f32_buffers();
    abi.args[0].type_name = "uchar*".into();
    if format == LowPrecision::I8 {
        abi.args[1].type_name = "int*".into();
    }
    let label = match format {
        LowPrecision::I8 => "mfma_i8",
        LowPrecision::E4M3 => "mfma_e4m3",
        LowPrecision::E2M3 => "mfma_e2m3",
        LowPrecision::E2M1 => "mfma_e2m1",
    };
    let artifact = finalize_artifact(
        target,
        "kir_main",
        64,
        abi,
        64,
        label,
        true,
        &code,
        t.elapsed().as_micros() as u64,
    )?;
    Ok(LowPrecisionProgram {
        artifact,
        n,
        format,
    })
}

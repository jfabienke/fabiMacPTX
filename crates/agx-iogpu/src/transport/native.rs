// SPDX-License-Identifier: MIT OR Apache-2.0
//! Fixed-width G13 command for one proven split launch. Only the resident
//! worker can select this path. No arbitrary packet lists enter the API.
use super::{LiveKernelInput, TransportError, rebase_partition, validate_partition};
use crate::{
    BuiltSegmentList, ComputeHardwareKernelCommand, HardwareKernelCommandHeader, MemoryRange,
    POOL1_USC_EXEC_BASE, RESOURCE_FLAG_COMPUTE_RO, RESOURCE_FLAG_COMPUTE_RW,
    SILICON_CDM_ACTIVE_BYTES, SILICON_CDM_TERMINATE_WORD, verify_silicon_binary_submission,
};

const PACKET: usize = SILICON_CDM_ACTIVE_BYTES - 4; // launch + barrier
const SLOT: usize = 256;

pub(super) struct Layout {
    pub count: usize,
    pub stride: usize,
    pub len: usize,
    pub prefix: usize,
    pub inputs: u64,
    pub output: u64,
    pub uniforms: u64,
    pub pipeline: u32,
    pub shader: u32,
}

pub(super) struct Controls {
    pub cdm: Vec<u8>,
    pub uniforms: Vec<u8>,
    pub pipeline: Vec<u8>,
}

fn reject(message: impl ToString) -> TransportError {
    TransportError::PreSubmitRejected(message.to_string())
}

impl Layout {
    fn validate(&self, job: &LiveKernelInput) -> Result<(), TransportError> {
        validate_partition(
            &job.uniform_template,
            &job.rebase_offsets,
            self.len,
            self.prefix,
        )?;
        let usc = agx_codegen::UscDescriptor::decode(&job.binary.usc_descriptor).map_err(reject)?;
        if !(2..=8).contains(&self.count)
            || self.stride.saturating_sub(16) < self.len - self.prefix
            || !self.stride.is_multiple_of(0x4000)
            || self.stride > (256 << 20) / self.count
            || job.uniform_template.len() != usize::from(usc.uniform_half_regs) * 2
            || job.module_arena.is_some()
            || job.grid[1..] != [1, 1]
            || job.block[1..] != [1, 1]
        {
            return Err(reject("unsupported native launch layout"));
        }
        Ok(())
    }

    pub fn encode(
        &self,
        job: &LiveKernelInput,
        cmd: &mut ComputeHardwareKernelCommand,
    ) -> Result<Controls, TransportError> {
        self.validate(job)?;
        let bytes = self.count * SLOT;
        let mut controls = Controls {
            cdm: Vec::with_capacity(self.count * PACKET + 8),
            uniforms: vec![0; bytes],
            pipeline: vec![0; bytes],
        };
        for lane in 0..self.count {
            let off = lane * SLOT;
            let (binary, packet) = job.prepare_slot(
                self.uniforms
                    .checked_add(off as u64)
                    .ok_or_else(|| reject("uniform overflow"))?,
                self.shader,
                self.pipeline
                    .checked_add(off as u32)
                    .ok_or_else(|| reject("pipeline overflow"))?,
            )?;
            let base = self
                .output
                .checked_add((lane * self.stride) as u64)
                .ok_or_else(|| reject("output overflow"))?;
            let uniforms = rebase_partition(&job.uniform_template, self.prefix, self.inputs, base)?;
            controls.uniforms[off..off + uniforms.len()].copy_from_slice(&uniforms);
            controls.pipeline[off..off + binary.usc_descriptor.len()]
                .copy_from_slice(&binary.usc_descriptor);
            controls.cdm.extend_from_slice(&packet[..PACKET]);
        }
        // Observed on Mac13,2 / 26B131 for N=2,8. The end VA points
        // at the single terminator. Keep the existing single path unchanged.
        cmd.cdm_stream_end_va = cmd
            .cdm_stream_start_va
            .checked_add(controls.cdm.len() as u64)
            .ok_or_else(|| reject("native CDM overflow"))?;
        controls
            .cdm
            .extend_from_slice(&SILICON_CDM_TERMINATE_WORD.to_le_bytes());
        controls.cdm.extend_from_slice(&[0; 4]);
        Ok(controls)
    }

    pub fn verify(
        &self,
        job: &LiveKernelInput,
        controls: &Controls,
        cmd: &ComputeHardwareKernelCommand,
        hdr: &HardwareKernelCommandHeader,
        seg: &BuiltSegmentList,
        owned: &[MemoryRange],
    ) -> Result<(), TransportError> {
        self.validate(job)?;
        let n = self.count;
        if self.pipeline.checked_add(((n - 1) * SLOT) as u32).is_none()
            || controls.cdm.len() != n * PACKET + 8
            || controls.cdm[n * PACKET..] != [0, 0, 0, 0x40, 0, 0, 0, 0]
            || controls.pipeline.len() != n * SLOT
            || controls.uniforms.len() != n * SLOT
            || cmd.cdm_stream_end_va.checked_sub(cmd.cdm_stream_start_va)
                != Some((n * PACKET) as u64)
        {
            return Err(reject("native command size or termination"));
        }
        let listed = seg.listed_resource_ids();
        let mut seen = std::collections::BTreeSet::new();
        for (addr, len, role) in [
            (self.inputs, self.prefix + 16, RESOURCE_FLAG_COMPUTE_RO),
            (self.output, self.stride * n, RESOURCE_FLAG_COMPUTE_RW),
            (self.uniforms, n * SLOT, RESOURCE_FLAG_COMPUTE_RO),
            (
                POOL1_USC_EXEC_BASE + u64::from(self.pipeline),
                n * SLOT,
                RESOURCE_FLAG_COMPUTE_RO,
            ),
            (
                cmd.cdm_stream_start_va,
                controls.cdm.len(),
                RESOURCE_FLAG_COMPUTE_RO,
            ),
            (
                cmd.aux_buf_va,
                crate::wire::G13_STATE_BYTES as usize,
                RESOURCE_FLAG_COMPUTE_RW,
            ),
            (
                POOL1_USC_EXEC_BASE + u64::from(self.shader),
                job.binary.code.len(),
                RESOURCE_FLAG_COMPUTE_RO,
            ),
        ] {
            let owner = crate::builder::check_owned_and_listed(
                "native resource",
                addr,
                len as u64,
                owned,
                &listed,
            )
            .map_err(reject)?;
            if owner.gpu_va != addr
                || !seen.insert(owner.res_id)
                || owned.iter().any(|other| {
                    other.res_id != owner.res_id
                        && other.gpu_va < addr + len as u64
                        && addr < other.gpu_va.saturating_add(other.size)
                })
                || seg.groups.iter().any(|g| {
                    g.resource_ids
                        .iter()
                        .zip(&g.resource_flags)
                        .take(g.entry_count.into())
                        .any(|(&id, &flags)| id == owner.res_id && flags != role)
                })
            {
                return Err(reject(
                    "aliased resource or incorrect access in native command",
                ));
            }
        }
        for lane in 0..n {
            let off = lane * SLOT;
            let output = self.output + (lane * self.stride) as u64;
            let (binary, expected) = job.prepare_slot(
                self.uniforms + off as u64,
                self.shader,
                self.pipeline + off as u32,
            )?;
            let uniforms = &controls.uniforms[off..off + job.uniform_template.len()];
            let original = &job.uniform_template;
            if controls.cdm[lane * PACKET..(lane + 1) * PACKET] != expected[..PACKET]
                || controls.pipeline[off..off + binary.usc_descriptor.len()]
                    != binary.usc_descriptor
                || super::uniform_offset(uniforms, 0)? != self.inputs + 256
                || super::uniform_offset(uniforms, 8)?
                    != self.inputs + super::uniform_offset(original, 8)?
                || super::uniform_offset(uniforms, 16)? != output + 256
                || uniforms[24..] != original[24..]
            {
                return Err(reject("native launch or relocation mismatch"));
            }
            // Validate every exact launch with the single-dispatch rules.
            // Packet equality, full span and shared terminator are checked above.
            let start = cmd.cdm_stream_start_va + (lane * PACKET) as u64;
            let single = ComputeHardwareKernelCommand {
                cdm_stream_start_va: start,
                cdm_stream_end_va: start + SILICON_CDM_ACTIVE_BYTES as u64,
                ..*cmd
            };
            verify_silicon_binary_submission(
                hdr,
                &single,
                seg,
                owned,
                &binary,
                &expected,
                POOL1_USC_EXEC_BASE,
                output,
            )
            .map_err(reject)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::{Layout, LiveKernelInput};
    use crate::{
        BuiltSegmentList, ComputeHardwareKernelCommand, HardwareKernelCommandHeader, MemoryRange,
        POOL1_USC_EXEC_BASE as CODE, POOL5_DATA_BASE as DATA, RESOURCE_FLAG_COMPUTE_RO as RO,
        RESOURCE_FLAG_COMPUTE_RW as RW, ResourceBinding, wire::G13StateLayout,
    };

    #[test]
    fn native_stream_binds_every_packet_descriptor_and_guarded_output() {
        let mut layout = Layout {
            count: 8,
            stride: 0x4000,
            len: 3588,
            prefix: 3072,
            inputs: DATA,
            output: DATA + 0x4000,
            uniforms: DATA + 0x24000,
            shader: 0,
            pipeline: 0x8000,
        };
        let ptx = r".version 8.0
.target sm_80
.address_size 64
.visible .entry t(.param .u64 x, .param .u64 y, .param .u64 z) {
.reg .b64 %ptr;
.reg .b32 %v;
ld.param.u64 %ptr,[x];
ld.global.u32 %v,[%ptr];
ld.param.u64 %ptr,[z];
st.global.u32 [%ptr],%v;
ret;
}";
        let binary =
            agx_codegen::compile_ptx_to_silicon_bundle(ptx, agx_codegen::LowerConfig::default())
                .expect("test kernel")
                .silicon;
        let mut uniform_template: Vec<u8> = [256u64, 1536, 3328]
            .into_iter()
            .flat_map(u64::to_le_bytes)
            .collect();
        uniform_template.extend([1u32; 3].into_iter().flat_map(u32::to_le_bytes));
        let job = LiveKernelInput {
            module_arena: None,
            id: "t".into(),
            binary,
            grid: [1; 3],
            block: [1; 3],
            uniform_template,
            rebase_offsets: vec![0, 8, 16],
        };
        let mut cmd = ComputeHardwareKernelCommand {
            cdm_stream_start_va: DATA + 0x28000,
            ..Default::default()
        }
        .with_state(G13StateLayout::M1Ultra, DATA + 0x30000)
        .expect("state");
        let hdr = HardwareKernelCommandHeader::default();
        let mut owned = Vec::new();
        let mut bindings = Vec::new();
        for (addr, size, flags) in [
            (layout.inputs, 0x4000, RO),
            (layout.output, 0x20000, RW),
            (layout.uniforms, 0x4000, RO),
            (cmd.cdm_stream_start_va, 0x4000, RO),
            (cmd.aux_buf_va, crate::wire::G13_STATE_BYTES, RW),
            (CODE, 0x4000, RO),
            (CODE + 0x8000, 0x4000, RO),
        ] {
            let res_id = owned.len() as u32 + 1;
            owned.push(MemoryRange {
                res_id,
                gpu_va: addr,
                size,
                is_code_heap: addr == CODE,
            });
            bindings.push(ResourceBinding { res_id, flags });
        }
        let segment = |list: &[ResourceBinding]| {
            BuiltSegmentList::build(1, 0, 0x338, 0x4000, list).expect("segment")
        };
        let seg = segment(&bindings);
        for n in [0, 1, 9, usize::MAX] {
            layout.count = n;
            assert!(layout.encode(&job, &mut cmd).is_err());
        }
        layout.count = 2;
        layout.stride = 512;
        assert!(layout.encode(&job, &mut cmd).is_err());
        layout.stride = 0x4000;
        for n in 2..=8 {
            layout.count = n;
            let mut ctl = layout.encode(&job, &mut cmd).expect("valid encoding");
            assert_eq!(
                cmd.cdm_stream_end_va - cmd.cdm_stream_start_va,
                (36 * n) as u64
            );
            assert_eq!(&ctl.cdm[36 * n..], &[0, 0, 0, 64, 0, 0, 0, 0]);
            let verify = |c: &super::Controls| layout.verify(&job, c, &cmd, &hdr, &seg, &owned);
            verify(&ctl).expect("valid native command");
            for i in 0..ctl.cdm.len() {
                ctl.cdm[i] ^= 1;
                assert!(verify(&ctl).is_err());
                ctl.cdm[i] ^= 1;
            }
            ctl.pipeline[256] ^= 1;
            assert!(verify(&ctl).is_err());
            ctl.pipeline[256] ^= 1;
            ctl.uniforms.copy_within(16..24, 256 + 16);
            assert!(verify(&ctl).is_err());
        }
        let ctl = layout.encode(&job, &mut cmd).expect("controls");
        owned[1].size -= 1;
        assert!(layout.verify(&job, &ctl, &cmd, &hdr, &seg, &owned).is_err());
        owned[1].size += 1;
        bindings[0].flags = RW;
        assert!(
            layout
                .verify(&job, &ctl, &cmd, &hdr, &segment(&bindings), &owned)
                .is_err()
        );
        cmd.cdm_stream_end_va += 4;
        assert!(layout.verify(&job, &ctl, &cmd, &hdr, &seg, &owned).is_err());
    }
}

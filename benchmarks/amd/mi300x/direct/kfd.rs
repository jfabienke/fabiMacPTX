// SPDX-License-Identifier: MIT OR Apache-2.0
use crate::{Backend, Kernel, Result, BLOCK};
use amda_elf::IsaTarget;
use amda_hal::{
    discover_kfd_topology_nodes, encode_aql_header, try_open_kfd_backend, AqlPacketType,
    CodeObjectId, DeviceBackend, FenceScope, KernelDispatchPacket, QueueId, SignalId,
};

pub struct Kfd {
    hal: Box<dyn DeviceBackend>,
    queue: QueueId,
    start: SignalId,
    done: SignalId,
    args: u64,
    object: Option<CodeObjectId>,
    handle: u64,
    agent: bool,
    packets: Vec<[u8; 64]>,
}

fn packet(
    handle: u64,
    args: u64,
    n: u32,
    signal: u64,
    acquire: FenceScope,
    release: FenceScope,
) -> [u8; 64] {
    KernelDispatchPacket {
        header: encode_aql_header(AqlPacketType::KernelDispatch, true, acquire, release),
        setup: 1,
        workgroup_size_x: BLOCK as u16,
        workgroup_size_y: 1,
        workgroup_size_z: 1,
        reserved0: 0,
        grid_size_x: n,
        grid_size_y: 1,
        grid_size_z: 1,
        private_segment_size: 0,
        group_segment_size: 0,
        kernel_object: handle,
        kernarg_address: args,
        reserved2: 0,
        completion_signal: signal,
    }
    .to_bytes()
}

// Serialized single-agent replays. Every dispatch waits for its predecessor.
// Keep host-visible fences at both ends and pair release/acquire for y dependencies.
fn build_batch(
    out: &mut Vec<[u8; 64]>,
    agent: bool,
    handle: u64,
    args: u64,
    n: u32,
    count: usize,
    done: u64,
) {
    out.clear();
    for i in 0..count {
        let last = i + 1 == count;
        let acquire = if agent && i != 0 {
            FenceScope::Agent
        } else {
            FenceScope::System
        };
        let release = if agent && !last {
            FenceScope::Agent
        } else {
            FenceScope::System
        };
        out.push(packet(
            handle,
            args,
            n,
            if last { done } else { 0 },
            acquire,
            release,
        ));
    }
}

impl Kfd {
    pub fn open(agent: bool) -> Result<Self> {
        // AMDA orders all topology nodes before applying CUDA_VISIBLE_DEVICES.
        let index = std::env::var("CUDA_VISIBLE_DEVICES")?.parse::<usize>()?;
        let nodes = discover_kfd_topology_nodes()?;
        let (node, info) = nodes.get(index).ok_or("KFD node absent")?;
        if node.drm_render_minor != std::env::var("KIR_RENDER_MINOR")?.parse::<u32>()?
            || info.isa != IsaTarget::Gfx950
        {
            return Err("unexpected KFD device".into());
        }
        let hal = try_open_kfd_backend()?;
        if !hal.is_hardware_backend()
            || hal.devices().len() != 1
            || hal.devices()[0].isa != IsaTarget::Gfx950
        {
            return Err("expected one hardware gfx950 device".into());
        }
        let queue = hal.create_queue(0, 4096)?;
        let start = hal.create_signal(0)?;
        let done = hal.create_signal(0)?;
        let args = hal.alloc_vram(0, 16, 64)?;
        Ok(Self {
            hal,
            queue,
            start,
            done,
            args,
            object: None,
            handle: 0,
            agent,
            packets: Vec::with_capacity(100),
        })
    }
}

impl Backend for Kfd {
    fn load(&mut self, k: &Kernel) -> Result<()> {
        let obj = self.hal.load_code_object(0, k.image)?;
        self.object = Some(obj);
        let (handle, meta) = self.hal.get_kernel(obj, "kir_main")?;
        if meta.wavefront_size != 64
            || meta.kernarg_segment_size != if k.width == 0 { 0 } else { 16 }
            || meta.private_segment_fixed_size != 0
            || meta.group_segment_fixed_size != 0
            || handle.0 == 0
        {
            return Err("unexpected kernel descriptor".into());
        }
        self.handle = handle.0;
        Ok(())
    }
    fn unload(&mut self) -> Result<()> {
        self.hal
            .unload_code_object(self.object.take().ok_or("missing object")?)?;
        Ok(())
    }
    fn alloc(&self, len: usize) -> Result<u64> {
        Ok(self.hal.alloc_vram(0, len, 256)?)
    }
    fn free(&self, p: u64) -> Result<()> {
        Ok(self.hal.free_vram(0, p)?)
    }
    fn write(&self, p: u64, b: &[u8]) -> Result<()> {
        Ok(self.hal.copy_htod(0, p, b)?)
    }
    fn read(&self, p: u64, b: &mut [u8]) -> Result<()> {
        Ok(self.hal.copy_dtoh(0, b, p)?)
    }
    fn prepare(&mut self, n: u32, args: Option<[u64; 2]>, count: usize) -> Result<()> {
        let addr = if let Some([x, y]) = args {
            self.write(self.args, &[x.to_le_bytes(), y.to_le_bytes()].concat())?;
            self.args
        } else {
            0
        };
        build_batch(
            &mut self.packets,
            self.agent,
            self.handle,
            addr,
            n,
            count,
            self.done.0,
        );
        Ok(())
    }
    fn submit(&mut self) -> Result<()> {
        self.hal.signal_store(self.done, 1)?;
        self.hal.submit_aql_packets(self.queue, &self.packets)?;
        Ok(())
    }
    fn wait(&self) -> Result<()> {
        Ok(self.hal.signal_wait(self.done, 0)?)
    }
    fn profile_ns(&mut self) -> Result<Option<u64>> {
        let first = if self.packets.len() > 1 {
            self.hal.signal_store(self.start, 1)?;
            self.packets[0][56..].copy_from_slice(&self.start.0.to_le_bytes());
            self.start
        } else {
            self.done
        };
        self.submit()?;
        self.wait()?;
        let a = self.hal.signal_timestamps_ns(first)?;
        let b = self.hal.signal_timestamps_ns(self.done)?;
        Ok(match (a, b) {
            (Some((t, _)), Some((_, end))) if t > 0 && end > t => Some(end - t),
            _ => None,
        })
    }
    fn close(self) -> Result<()> {
        self.hal.destroy_queue(self.queue)?;
        self.hal.destroy_signal(self.done)?;
        self.hal.destroy_signal(self.start)?;
        self.free(self.args)
    }
}

#[test]
fn packet_uses_work_items_and_system_fences() {
    let p = packet(123, 456, 256, 789, FenceScope::System, FenceScope::System);
    assert_eq!(&p[12..16], &256u32.to_le_bytes());
    assert_eq!(&p[4..6], &128u16.to_le_bytes());
    assert_eq!(&p[56..], &789u64.to_le_bytes());
    let (_, barrier, acq, rel) = amda_hal::decode_aql_header(u16::from_le_bytes([p[0], p[1]]));
    assert!(barrier && acq == FenceScope::System && rel == FenceScope::System);
}

#[test]
fn agent_fences_are_paired_and_host_boundaries_preserved() {
    for count in [1, 10, 100] {
        let mut packets = Vec::new();
        build_batch(&mut packets, true, 1, 2, 128, count, 17);
        for (i, p) in packets.iter().enumerate() {
            let (_, ordered, acq, rel) =
                amda_hal::decode_aql_header(u16::from_le_bytes([p[0], p[1]]));
            assert!(ordered);
            assert_eq!(
                acq,
                if i == 0 {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                }
            );
            assert_eq!(
                rel,
                if i + 1 == count {
                    FenceScope::System
                } else {
                    FenceScope::Agent
                }
            );
            assert_eq!(p[56], if i + 1 == count { 17 } else { 0 });
        }
    }
}

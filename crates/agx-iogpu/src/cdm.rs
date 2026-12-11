// SPDX-License-Identifier: MIT OR Apache-2.0
//! Offline Apple G13 Compute Data Master (`CDM`) dispatch stream builder, decoder, and verifier.
//!
//! Clean-room implementation (MIT OR Apache-2.0) encoding little-endian 32-bit-word CDM packets.
//! Packet block types and pipeline-heap addressing are corroborated against:
//! - Mesa Asahi `src/asahi/genxml/cmdbuf.xml` (MIT)
//! - Apple G13 CDM direct dispatch + 23-byte USC descriptor wire layout
//!
//! Contains **zero** IOKit calls and **zero** `unsafe` code.

use std::collections::BTreeSet;
use std::fmt;

use agx_codegen::USC_DESCRIPTOR_LEN;

use crate::builder::MemoryRange;

/// Maximum threads per threadgroup on Apple G13 (`1024`).
pub const MAX_THREADGROUP_THREADS: u32 = 1024;
/// Maximum threadgroup shared memory per dispatch on Apple G13 (`32 KiB`).
pub const MAX_SHARED_MEMORY_BYTES: u32 = 32_768;
/// Required alignment for threadgroup shared memory allocations (`16 B`).
pub const SHARED_MEMORY_ALIGNMENT: u32 = 16;
/// Maximum 32-bit GPR count per thread on Apple G13 (`128`).
pub const MAX_REGISTER_COUNT: u8 = 128;
/// Maximum preshader register count encodable in the launch header (`63`).
pub const MAX_PRESHADER_REGS: u8 = 63;
/// Exclusive upper bound of the 40-bit Apple G13 GPU virtual address space (`1 TiB`).
pub const MAX_GPU_VA_EXCLUSIVE: u64 = 1u64 << 40;

const BLOCK_TYPE_SHIFT: u32 = 29;
const BLOCK_TYPE_MASK: u32 = 0x7 << BLOCK_TYPE_SHIFT;

const MODE_SHIFT: u32 = 27;
const MODE_MASK: u32 = 0x3 << MODE_SHIFT;
const UNIFORM_WG_BIT: u32 = 1 << 26;
const SHARED_UNITS_SHIFT: u32 = 14;
const SHARED_UNITS_MASK: u32 = 0xfff << SHARED_UNITS_SHIFT;
const REG_COUNT_SHIFT: u32 = 6;
const REG_COUNT_MASK: u32 = 0xff << REG_COUNT_SHIFT;
const PRESHADER_REGS_MASK: u32 = 0x3f;

const BARRIER_WAIT_BIT: u32 = 1 << 0;
const BARRIER_FLUSH_BIT: u32 = 1 << 1;
const BARRIER_RESERVED_MASK: u32 = !(BLOCK_TYPE_MASK | BARRIER_WAIT_BIT | BARRIER_FLUSH_BIT);

const STREAM_LINK_HI_MASK: u32 = 0xff;
const STREAM_LINK_RESERVED_MASK: u32 = !(BLOCK_TYPE_MASK | STREAM_LINK_HI_MASK);

const TERMINATE_RESERVED_MASK: u32 = !BLOCK_TYPE_MASK;

/// Apple G13 Compute Data Master (`CDM`) packet block types (word 0 bits `[31:29]`).
#[repr(u8)]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CdmBlockType {
    /// Launch a compute kernel (`0`, 8 words = `32 B`).
    ComputeKernel = 0,
    /// Compute barrier / memory fence between dispatches (`3`, 1 word = `4 B`).
    Barrier = 3,
    /// 64-bit link to the next CDM command chunk (`4`, 2 words = `8 B`).
    StreamLink = 4,
    /// Mandatory end-of-stream terminator word (`5`, 1 word = `4 B`).
    StreamTerminate = 5,
}

impl CdmBlockType {
    /// Extracts the block type from bits `[31:29]` of a CDM packet header word.
    ///
    /// # Errors
    /// Returns [`CdmError::UnknownBlockType`] if the 3-bit tag is not a recognized CDM block type.
    pub fn from_word(word: u32) -> Result<Self, CdmError> {
        let raw = ((word & BLOCK_TYPE_MASK) >> BLOCK_TYPE_SHIFT) as u8;
        match raw {
            0 => Ok(Self::ComputeKernel),
            3 => Ok(Self::Barrier),
            4 => Ok(Self::StreamLink),
            5 => Ok(Self::StreamTerminate),
            other => Err(CdmError::UnknownBlockType(other)),
        }
    }
}

/// Dispatch grid addressing mode encoded in bits `[28:27]` of a `ComputeKernel` header word.
#[repr(u8)]
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum CdmDispatchMode {
    /// Grid dimensions specify total threads (`0`, global/non-uniform dispatch).
    #[default]
    Global = 0,
    /// Grid dimensions specify workgroup counts (`1`, local/workgroup dispatch).
    Local = 1,
    /// Indirect dispatch with global thread counts (`2`).
    IndirectGlobal = 2,
    /// Indirect dispatch with workgroup counts (`3`).
    IndirectLocal = 3,
}

impl CdmDispatchMode {
    fn from_bits(bits: u32) -> Self {
        match bits & 0x3 {
            0 => Self::Global,
            1 => Self::Local,
            2 => Self::IndirectGlobal,
            _ => Self::IndirectLocal,
        }
    }
}

/// Parameters for a `ComputeKernel` (block type `0`, `32 B`) CDM dispatch packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct ComputeKernelPacket {
    /// Dispatch mode (`Global`, `Local`, `IndirectGlobal`, or `IndirectLocal`).
    pub mode: CdmDispatchMode,
    /// Whether every threadgroup has a uniform size (`true` for standard workgroup dispatches).
    pub uniform_workgroup_size: bool,
    /// 4-byte-aligned 32-bit offset of the 23-byte USC descriptor within the pipeline heap.
    pub usc_pipeline_ptr: u32,
    /// 3D grid dimensions (`[x, y, z]`, workgroups or threads depending on `mode`).
    pub grid_size: [u32; 3],
    /// 3D threadgroup dimensions (`[x, y, z]`, product must be in `1..=1024`).
    pub threadgroup_size: [u32; 3],
    /// Threadgroup shared memory in bytes (`0..=32768`, 16-byte aligned).
    pub shared_memory_bytes: u32,
    /// 32-bit general-purpose register count (`0..=128`).
    pub register_count: u8,
    /// Preshader register count (`0..=63`).
    pub preshader_regs: u8,
}

impl ComputeKernelPacket {
    /// Validates all hardware bounds and alignment invariants for this compute launch packet.
    ///
    /// # Errors
    /// Returns [`CdmError`] if any dimension, volume, shared-memory size, register count, or
    /// pipeline pointer alignment is invalid.
    pub fn validate(&self) -> Result<(), CdmError> {
        if self.grid_size.contains(&0) {
            return Err(CdmError::ZeroGridDimension(self.grid_size));
        }
        if self.threadgroup_size.contains(&0) {
            return Err(CdmError::ZeroThreadgroupDimension(self.threadgroup_size));
        }
        let volume = u64::from(self.threadgroup_size[0])
            .saturating_mul(u64::from(self.threadgroup_size[1]))
            .saturating_mul(u64::from(self.threadgroup_size[2]));
        if volume == 0 || volume > u64::from(MAX_THREADGROUP_THREADS) {
            return Err(CdmError::ThreadgroupVolumeExceeded {
                size: self.threadgroup_size,
                volume,
            });
        }
        if self.shared_memory_bytes > MAX_SHARED_MEMORY_BYTES {
            return Err(CdmError::SharedMemoryOutOfRange(self.shared_memory_bytes));
        }
        if !self
            .shared_memory_bytes
            .is_multiple_of(SHARED_MEMORY_ALIGNMENT)
        {
            return Err(CdmError::MisalignedSharedMemory(self.shared_memory_bytes));
        }
        if self.register_count > MAX_REGISTER_COUNT {
            return Err(CdmError::InvalidRegisterCount(self.register_count));
        }
        if self.preshader_regs > MAX_PRESHADER_REGS {
            return Err(CdmError::InvalidPreshaderRegs(self.preshader_regs));
        }
        if !self.usc_pipeline_ptr.is_multiple_of(4) {
            return Err(CdmError::MisalignedPipelinePtr(self.usc_pipeline_ptr));
        }
        Ok(())
    }

    fn encode_words(&self) -> Result<[u32; 8], CdmError> {
        self.validate()?;
        let shared_units = self.shared_memory_bytes / SHARED_MEMORY_ALIGNMENT;
        let header = ((CdmBlockType::ComputeKernel as u32) << BLOCK_TYPE_SHIFT)
            | ((self.mode as u32) << MODE_SHIFT)
            | if self.uniform_workgroup_size {
                UNIFORM_WG_BIT
            } else {
                0
            }
            | ((shared_units << SHARED_UNITS_SHIFT) & SHARED_UNITS_MASK)
            | ((u32::from(self.register_count) << REG_COUNT_SHIFT) & REG_COUNT_MASK)
            | (u32::from(self.preshader_regs) & PRESHADER_REGS_MASK);

        Ok([
            header,
            self.usc_pipeline_ptr,
            self.grid_size[0],
            self.grid_size[1],
            self.grid_size[2],
            self.threadgroup_size[0],
            self.threadgroup_size[1],
            self.threadgroup_size[2],
        ])
    }

    fn decode_words(words: &[u32; 8]) -> Result<Self, CdmError> {
        let header = words[0];
        let mode = CdmDispatchMode::from_bits((header & MODE_MASK) >> MODE_SHIFT);
        let uniform_workgroup_size = (header & UNIFORM_WG_BIT) != 0;
        let shared_units = (header & SHARED_UNITS_MASK) >> SHARED_UNITS_SHIFT;
        let shared_memory_bytes = shared_units * SHARED_MEMORY_ALIGNMENT;
        let register_count = ((header & REG_COUNT_MASK) >> REG_COUNT_SHIFT) as u8;
        let preshader_regs = (header & PRESHADER_REGS_MASK) as u8;

        let pkt = Self {
            mode,
            uniform_workgroup_size,
            usc_pipeline_ptr: words[1],
            grid_size: [words[2], words[3], words[4]],
            threadgroup_size: [words[5], words[6], words[7]],
            shared_memory_bytes,
            register_count,
            preshader_regs,
        };
        Ok(pkt)
    }
}

/// Parameters for a `Barrier` (block type `3`, `4 B`) CDM synchronization packet.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct CdmBarrier {
    /// Wait for prior compute dispatches to complete before issuing subsequent kernels.
    pub wait_for_completion: bool,
    /// Flush/invalidate memory caches across the compute barrier.
    pub flush_caches: bool,
}

impl CdmBarrier {
    fn encode_word(self) -> u32 {
        ((CdmBlockType::Barrier as u32) << BLOCK_TYPE_SHIFT)
            | if self.wait_for_completion {
                BARRIER_WAIT_BIT
            } else {
                0
            }
            | if self.flush_caches {
                BARRIER_FLUSH_BIT
            } else {
                0
            }
    }

    fn decode_word(word: u32, byte_offset: usize) -> Result<Self, CdmError> {
        if (word & BARRIER_RESERVED_MASK) != 0 {
            return Err(CdmError::NonZeroReservedBits { byte_offset, word });
        }
        Ok(Self {
            wait_for_completion: (word & BARRIER_WAIT_BIT) != 0,
            flush_caches: (word & BARRIER_FLUSH_BIT) != 0,
        })
    }
}

/// Decoded Apple G13 Compute Data Master (`CDM`) packet.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum CdmPacket {
    /// Launch a compute kernel (block type `0`, `32 B`).
    ComputeKernel(ComputeKernelPacket),
    /// Compute barrier / memory fence (block type `3`, `4 B`).
    Barrier(CdmBarrier),
    /// 64-bit link to another 4-byte-aligned CDM chunk (block type `4`, `8 B`).
    StreamLink { target_va: u64 },
    /// Mandatory end-of-stream terminator (block type `5`, `4 B`).
    StreamTerminate,
}

impl CdmPacket {
    /// Returns the [`CdmBlockType`] tag of this packet.
    #[must_use]
    pub const fn block_type(&self) -> CdmBlockType {
        match self {
            Self::ComputeKernel(_) => CdmBlockType::ComputeKernel,
            Self::Barrier(_) => CdmBlockType::Barrier,
            Self::StreamLink { .. } => CdmBlockType::StreamLink,
            Self::StreamTerminate => CdmBlockType::StreamTerminate,
        }
    }
}

/// Errors produced when building, decoding, or verifying a CDM stream.
#[derive(Clone, Debug, Eq, PartialEq)]
pub enum CdmError {
    EmptyStream,
    MisalignedStreamLength(usize),
    UnknownBlockType(u8),
    TruncatedPacket {
        block_type: CdmBlockType,
        byte_offset: usize,
        expected_words: usize,
        available_words: usize,
    },
    NonZeroReservedBits {
        byte_offset: usize,
        word: u32,
    },
    ZeroGridDimension([u32; 3]),
    ZeroThreadgroupDimension([u32; 3]),
    ThreadgroupVolumeExceeded {
        size: [u32; 3],
        volume: u64,
    },
    SharedMemoryOutOfRange(u32),
    MisalignedSharedMemory(u32),
    InvalidRegisterCount(u8),
    InvalidPreshaderRegs(u8),
    MisalignedPipelinePtr(u32),
    InvalidStreamLinkVa(u64),
    MissingTerminator,
    TrailingDataAfterTerminator {
        packet_index: usize,
    },
    PipelineAddressOverflow {
        pipeline_heap_va: u64,
        offset: u32,
    },
    UnownedAddress {
        label: &'static str,
        va: u64,
        len: u64,
    },
    UnlistedResource {
        label: &'static str,
        res_id: u32,
    },
}

impl fmt::Display for CdmError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptyStream => write!(f, "CDM stream is empty"),
            Self::MisalignedStreamLength(len) => {
                write!(f, "CDM stream length {len} is not 4-byte aligned")
            }
            Self::UnknownBlockType(tag) => write!(f, "unknown CDM block type {tag}"),
            Self::TruncatedPacket {
                block_type,
                byte_offset,
                expected_words,
                available_words,
            } => write!(
                f,
                "truncated CDM {block_type:?} packet at +{byte_offset:#x}: need {expected_words} words, got {available_words}"
            ),
            Self::NonZeroReservedBits { byte_offset, word } => write!(
                f,
                "non-zero reserved bits in CDM word {word:#010x} at +{byte_offset:#x}"
            ),
            Self::ZeroGridDimension(dims) => {
                write!(f, "CDM grid_size {dims:?} contains a zero dimension")
            }
            Self::ZeroThreadgroupDimension(dims) => {
                write!(f, "CDM threadgroup_size {dims:?} contains a zero dimension")
            }
            Self::ThreadgroupVolumeExceeded { size, volume } => write!(
                f,
                "CDM threadgroup_size {size:?} volume {volume} exceeds max {MAX_THREADGROUP_THREADS}"
            ),
            Self::SharedMemoryOutOfRange(bytes) => write!(
                f,
                "CDM shared_memory_bytes {bytes} exceeds max {MAX_SHARED_MEMORY_BYTES}"
            ),
            Self::MisalignedSharedMemory(bytes) => write!(
                f,
                "CDM shared_memory_bytes {bytes} is not {SHARED_MEMORY_ALIGNMENT}-byte aligned"
            ),
            Self::InvalidRegisterCount(n) => {
                write!(f, "CDM register_count {n} exceeds max {MAX_REGISTER_COUNT}")
            }
            Self::InvalidPreshaderRegs(n) => {
                write!(f, "CDM preshader_regs {n} exceeds max {MAX_PRESHADER_REGS}")
            }
            Self::MisalignedPipelinePtr(ptr) => {
                write!(f, "CDM usc_pipeline_ptr {ptr:#x} is not 4-byte aligned")
            }
            Self::InvalidStreamLinkVa(va) => {
                write!(
                    f,
                    "CDM stream link target VA {va:#x} must be non-zero, 4-byte aligned, and < 2^40"
                )
            }
            Self::MissingTerminator => {
                write!(f, "CDM stream does not end with StreamTerminate")
            }
            Self::TrailingDataAfterTerminator { packet_index } => {
                write!(
                    f,
                    "CDM stream has trailing packets after StreamTerminate at packet index {packet_index}"
                )
            }
            Self::PipelineAddressOverflow {
                pipeline_heap_va,
                offset,
            } => write!(
                f,
                "pipeline address overflow: {pipeline_heap_va:#x} + {offset:#x}"
            ),
            Self::UnownedAddress { label, va, len } => write!(
                f,
                "CDM {label} span [{va:#x}, +{len:#x}) is not inside any owned memory range"
            ),
            Self::UnlistedResource { label, res_id } => write!(
                f,
                "CDM {label} uses resource {res_id} missing from segment resource list"
            ),
        }
    }
}

impl std::error::Error for CdmError {}

fn validate_stream_link_va(va: u64) -> Result<(), CdmError> {
    if va == 0 || !va.is_multiple_of(4) || va >= MAX_GPU_VA_EXCLUSIVE {
        return Err(CdmError::InvalidStreamLinkVa(va));
    }
    Ok(())
}

/// Encodes an arbitrary slice of [`CdmPacket`]s into little-endian 32-bit words.
///
/// Most callers should prefer [`CdmStreamBuilder`], which automatically appends
/// [`CdmPacket::StreamTerminate`].
///
/// # Errors
/// Returns [`CdmError`] if any packet fails validation.
pub fn encode_cdm_packets(packets: &[CdmPacket]) -> Result<Vec<u8>, CdmError> {
    let mut out = Vec::new();
    for pkt in packets {
        match *pkt {
            CdmPacket::ComputeKernel(kernel) => {
                let words = kernel.encode_words()?;
                for w in words {
                    out.extend_from_slice(&w.to_le_bytes());
                }
            }
            CdmPacket::Barrier(barrier) => {
                out.extend_from_slice(&barrier.encode_word().to_le_bytes());
            }
            CdmPacket::StreamLink { target_va } => {
                validate_stream_link_va(target_va)?;
                let hi = ((target_va >> 32) as u32) & STREAM_LINK_HI_MASK;
                let lo = target_va as u32;
                let w0 = ((CdmBlockType::StreamLink as u32) << BLOCK_TYPE_SHIFT) | hi;
                out.extend_from_slice(&w0.to_le_bytes());
                out.extend_from_slice(&lo.to_le_bytes());
            }
            CdmPacket::StreamTerminate => {
                let word = (CdmBlockType::StreamTerminate as u32) << BLOCK_TYPE_SHIFT;
                out.extend_from_slice(&word.to_le_bytes());
            }
        }
    }
    Ok(out)
}

/// Builder for a validated, `StreamTerminate`-terminated Apple G13 CDM dispatch stream.
#[derive(Clone, Debug, Default, Eq, PartialEq)]
pub struct CdmStreamBuilder {
    packets: Vec<CdmPacket>,
}

impl CdmStreamBuilder {
    /// Creates an empty CDM stream builder.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates and appends a [`ComputeKernelPacket`] dispatch.
    ///
    /// # Errors
    /// Returns [`CdmError`] if any kernel dimension, volume, shared memory, register count, or
    /// pipeline pointer alignment is invalid.
    pub fn push_kernel(&mut self, kernel: ComputeKernelPacket) -> Result<&mut Self, CdmError> {
        kernel.validate()?;
        self.packets.push(CdmPacket::ComputeKernel(kernel));
        Ok(self)
    }

    /// Appends a [`CdmBarrier`] synchronization packet.
    pub fn push_barrier(&mut self, barrier: CdmBarrier) -> &mut Self {
        self.packets.push(CdmPacket::Barrier(barrier));
        self
    }

    /// Validates and appends a [`CdmPacket::StreamLink`] to `target_va`.
    ///
    /// # Errors
    /// Returns [`CdmError::InvalidStreamLinkVa`] if `target_va` is zero, misaligned, or `>= 2^40`.
    pub fn push_stream_link(&mut self, target_va: u64) -> Result<&mut Self, CdmError> {
        validate_stream_link_va(target_va)?;
        self.packets.push(CdmPacket::StreamLink { target_va });
        Ok(self)
    }

    /// Appends the mandatory [`CdmPacket::StreamTerminate`] word and encodes the stream to bytes.
    ///
    /// # Errors
    /// Returns [`CdmError`] if encoding any packet fails.
    pub fn finish(mut self) -> Result<Vec<u8>, CdmError> {
        self.packets.push(CdmPacket::StreamTerminate);
        encode_cdm_packets(&self.packets)
    }
}

/// Decodes a little-endian 32-bit-word Apple G13 CDM stream into [`CdmPacket`]s.
///
/// Every valid stream encoded by [`CdmStreamBuilder`] or [`encode_cdm_packets`] round-trips
/// bijectively through this decoder.
///
/// # Errors
/// Returns [`CdmError`] if the slice is empty, not 4-byte aligned, contains an unknown block type,
/// is truncated, or has non-zero reserved bits.
pub fn decode_cdm_stream(bytes: &[u8]) -> Result<Vec<CdmPacket>, CdmError> {
    if bytes.is_empty() {
        return Err(CdmError::EmptyStream);
    }
    if !bytes.len().is_multiple_of(4) {
        return Err(CdmError::MisalignedStreamLength(bytes.len()));
    }

    let (chunks, _) = bytes.as_chunks::<4>();
    let words: Vec<u32> = chunks.iter().copied().map(u32::from_le_bytes).collect();

    let mut packets = Vec::new();
    let mut idx = 0usize;
    while idx < words.len() {
        let byte_offset = idx * 4;
        let w0 = words[idx];
        let block_type = CdmBlockType::from_word(w0)?;
        match block_type {
            CdmBlockType::ComputeKernel => {
                let avail = words.len() - idx;
                if avail < 8 {
                    return Err(CdmError::TruncatedPacket {
                        block_type,
                        byte_offset,
                        expected_words: 8,
                        available_words: avail,
                    });
                }
                let arr = [
                    words[idx],
                    words[idx + 1],
                    words[idx + 2],
                    words[idx + 3],
                    words[idx + 4],
                    words[idx + 5],
                    words[idx + 6],
                    words[idx + 7],
                ];
                packets.push(CdmPacket::ComputeKernel(ComputeKernelPacket::decode_words(
                    &arr,
                )?));
                idx += 8;
            }
            CdmBlockType::Barrier => {
                packets.push(CdmPacket::Barrier(CdmBarrier::decode_word(
                    w0,
                    byte_offset,
                )?));
                idx += 1;
            }
            CdmBlockType::StreamLink => {
                let avail = words.len() - idx;
                if avail < 2 {
                    return Err(CdmError::TruncatedPacket {
                        block_type,
                        byte_offset,
                        expected_words: 2,
                        available_words: avail,
                    });
                }
                if (w0 & STREAM_LINK_RESERVED_MASK) != 0 {
                    return Err(CdmError::NonZeroReservedBits {
                        byte_offset,
                        word: w0,
                    });
                }
                let hi = u64::from(w0 & STREAM_LINK_HI_MASK);
                let lo = u64::from(words[idx + 1]);
                let target_va = (hi << 32) | lo;
                packets.push(CdmPacket::StreamLink { target_va });
                idx += 2;
            }
            CdmBlockType::StreamTerminate => {
                if (w0 & TERMINATE_RESERVED_MASK) != 0 {
                    return Err(CdmError::NonZeroReservedBits {
                        byte_offset,
                        word: w0,
                    });
                }
                packets.push(CdmPacket::StreamTerminate);
                idx += 1;
            }
        }
    }

    Ok(packets)
}

/// Summary report returned by [`verify_cdm_stream`].
#[derive(Clone, Debug, Eq, PartialEq)]
pub struct CdmVerifyReport {
    /// Total byte length of the verified CDM stream.
    pub byte_len: usize,
    /// Total number of decoded packets (including the terminating `StreamTerminate`).
    pub packet_count: usize,
    /// Number of `ComputeKernel` dispatches verified.
    pub kernel_count: usize,
    /// Number of `Barrier` packets verified.
    pub barrier_count: usize,
    /// Number of `StreamLink` packets verified.
    pub stream_link_count: usize,
}

fn check_owned_and_listed(
    label: &'static str,
    va: u64,
    len: u64,
    owned: &[MemoryRange],
    listed: &BTreeSet<u32>,
) -> Result<(), CdmError> {
    let owner = owned
        .iter()
        .copied()
        .find(|r| r.contains_span(va, len))
        .ok_or(CdmError::UnownedAddress { label, va, len })?;
    if !listed.contains(&owner.res_id) {
        return Err(CdmError::UnlistedResource {
            label,
            res_id: owner.res_id,
        });
    }
    Ok(())
}

/// Decodes and statically verifies an Apple G13 CDM dispatch stream offline.
///
/// Enforces:
/// 1. Non-empty, 4-byte-aligned stream that decodes cleanly and ends with `StreamTerminate` (with
///    no trailing packets after termination).
/// 2. Every `ComputeKernel` has valid grid/threadgroup dimensions (`1..=1024` threads/group), valid
///    `shared_memory_bytes <= 32768`, valid register counts, and its 23-byte USC descriptor at
///    `pipeline_heap_va + usc_pipeline_ptr` lies inside an owned and segment-listed
///    [`MemoryRange`].
/// 3. Every `StreamLink` target VA is valid and lies inside an owned and segment-listed
///    [`MemoryRange`].
///
/// # Errors
/// Returns [`CdmError`] if any structural, bounds, ownership, or resource-listing check fails.
pub fn verify_cdm_stream(
    bytes: &[u8],
    pipeline_heap_va: u64,
    owned: &[MemoryRange],
    listed: &BTreeSet<u32>,
) -> Result<CdmVerifyReport, CdmError> {
    let packets = decode_cdm_stream(bytes)?;
    let Some(last) = packets.last() else {
        return Err(CdmError::EmptyStream);
    };
    if *last != CdmPacket::StreamTerminate {
        return Err(CdmError::MissingTerminator);
    }

    let mut kernel_count = 0usize;
    let mut barrier_count = 0usize;
    let mut stream_link_count = 0usize;

    for (idx, pkt) in packets.iter().enumerate() {
        match *pkt {
            CdmPacket::ComputeKernel(kernel) => {
                kernel.validate()?;
                let desc_va = pipeline_heap_va
                    .checked_add(u64::from(kernel.usc_pipeline_ptr))
                    .ok_or(CdmError::PipelineAddressOverflow {
                        pipeline_heap_va,
                        offset: kernel.usc_pipeline_ptr,
                    })?;
                check_owned_and_listed(
                    "usc_pipeline_descriptor",
                    desc_va,
                    USC_DESCRIPTOR_LEN as u64,
                    owned,
                    listed,
                )?;
                kernel_count += 1;
            }
            CdmPacket::Barrier(_) => {
                barrier_count += 1;
            }
            CdmPacket::StreamLink { target_va } => {
                validate_stream_link_va(target_va)?;
                check_owned_and_listed("cdm_stream_link", target_va, 4, owned, listed)?;
                stream_link_count += 1;
            }
            CdmPacket::StreamTerminate => {
                if idx + 1 != packets.len() {
                    return Err(CdmError::TrailingDataAfterTerminator { packet_index: idx });
                }
            }
        }
    }

    Ok(CdmVerifyReport {
        byte_len: bytes.len(),
        packet_count: packets.len(),
        kernel_count,
        barrier_count,
        stream_link_count,
    })
}

/// Exact G13 silicon `CDM Launch Word 0` (`Direct`, 1 uniform group of 64, 1 preshader group of
/// 16; matches Mesa `cmdbuf.xml`).
pub const SILICON_CDM_LAUNCH_WORD0: u32 = 0x0000_1002;
/// Exact G13 silicon `CDM Barrier` word (`Block Type = 3`, compute wait + USC cache flush).
pub const SILICON_CDM_BARRIER_WORD: u32 = 0x6000_217c;
/// Exact G13 silicon `CDM Stream Terminate` word (`Block Type = 2 << 29`; matches `cmdbuf.xml`).
pub const SILICON_CDM_TERMINATE_WORD: u32 = 0x4000_0000;
/// Active byte length of a single-dispatch silicon CDM stream (`10` words = `40 B` = `0x28`).
pub const SILICON_CDM_ACTIVE_BYTES: usize = 40;
/// Padded byte length including the trailing zero word of 8-byte `CDM Stream Terminate` (`44 B`).
pub const SILICON_CDM_PADDED_BYTES: usize = 44;

/// Encodes a silicon-verified Apple G13 single-dispatch CDM stream (`44 B` padded, `40 B` active):
/// `[0x0000_1002, usc_pipeline_offset, gx, gy, gz, tx, ty, tz, 0x6000_217c, 0x4000_0000, 0]`.
///
/// # Errors
/// Returns [`CdmError`] if `usc_pipeline_offset` is not 64-byte aligned, any dimension is zero,
/// or threadgroup volume exceeds [`MAX_THREADGROUP_THREADS`].
pub fn encode_silicon_single_dispatch(
    usc_pipeline_offset: u32,
    grid_size: [u32; 3],
    threadgroup_size: [u32; 3],
) -> Result<[u8; SILICON_CDM_PADDED_BYTES], CdmError> {
    if !usc_pipeline_offset.is_multiple_of(64) {
        return Err(CdmError::MisalignedPipelinePtr(usc_pipeline_offset));
    }
    if grid_size.contains(&0) {
        return Err(CdmError::ZeroGridDimension(grid_size));
    }
    if threadgroup_size.contains(&0) {
        return Err(CdmError::ZeroThreadgroupDimension(threadgroup_size));
    }
    let volume = u64::from(threadgroup_size[0])
        .saturating_mul(u64::from(threadgroup_size[1]))
        .saturating_mul(u64::from(threadgroup_size[2]));
    if volume == 0 || volume > u64::from(MAX_THREADGROUP_THREADS) {
        return Err(CdmError::ThreadgroupVolumeExceeded {
            size: threadgroup_size,
            volume,
        });
    }

    let words: [u32; 11] = [
        SILICON_CDM_LAUNCH_WORD0,
        usc_pipeline_offset,
        grid_size[0],
        grid_size[1],
        grid_size[2],
        threadgroup_size[0],
        threadgroup_size[1],
        threadgroup_size[2],
        SILICON_CDM_BARRIER_WORD,
        SILICON_CDM_TERMINATE_WORD,
        0,
    ];
    let mut out = [0u8; SILICON_CDM_PADDED_BYTES];
    for (i, w) in words.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
    }
    Ok(out)
}

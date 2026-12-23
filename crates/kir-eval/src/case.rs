// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compact JSON test-case loader, buffer packer, and ULP comparator for KIR kernels.

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use kir::interp::Launch;
use kir::ir::{Kernel, Op, Scalar, Shuffle, Space, Special, Type};

use crate::json::{self, Val};

#[derive(Clone, Debug)]
pub enum CheckFormat {
    F32,
    U32,
}

#[derive(Clone, Debug)]
pub struct CheckSpec {
    pub buf_name: String,
    pub format: CheckFormat,
    pub expected: Vec<u8>,
    pub max_ulp: u32,
}

/// Immutable parsed case. Launch overrides share the input buffers, check and source text.
#[derive(Clone, Debug)]
pub struct CaseSpec {
    pub(crate) launch: Launch,
    data: Arc<CaseData>,
}

#[derive(Debug, Default)]
struct CaseData {
    descriptors: BTreeMap<usize, [u32; 4]>,
    buffers: BTreeMap<String, (u64, usize)>,
    buffer_formats: BTreeMap<String, CheckFormat>,
    global_init: Vec<u8>,
    globals: BTreeMap<String, Vec<u8>>,
    constants: BTreeMap<String, Vec<u8>>,
    check_globals: BTreeMap<String, Vec<u8>>,
    grid_sync: Option<String>,
    logical_grid_x: Option<u32>,
    zero_shared: bool,
    zero_inactive_down: bool,
    ordered_rendezvous: bool,
    collective_split: bool,
    params_raw: Vec<Val>,
    check: Option<CheckSpec>,
    check_buffers: BTreeMap<String, Vec<u8>>,
    raw_json: String,
}

impl CaseSpec {
    /// Explicit texture and surface headers keyed by allocation base.
    pub fn descriptors(&self) -> &BTreeMap<usize, [u32; 4]> {
        &self.data.descriptors
    }

    // Private to evaluation. An in-memory case has no JSON source to archive.
    pub(crate) fn arena(
        launch: Launch,
        memory: Vec<u8>,
        args: &[super::ArenaArg],
    ) -> Result<Self, String> {
        Self::arena_with_length(launch, memory.len(), memory, args)
    }

    // Compilation needs bounds and bindings only. Keep this layout private
    // and never pass it to the interpreter or simulator without its bytes.
    pub(crate) fn arena_layout(
        launch: Launch,
        len: usize,
        args: &[super::ArenaArg],
    ) -> Result<Self, String> {
        Self::arena_with_length(launch, len, Vec::new(), args)
    }

    fn arena_with_length(
        launch: Launch,
        len: usize,
        global_init: Vec<u8>,
        args: &[super::ArenaArg],
    ) -> Result<Self, String> {
        use super::ArenaArg;
        if len == 0 || !len.is_multiple_of(4) {
            return Err("expected a nonempty word-aligned arena".into());
        }
        let num = |n| Val::Num(json::Number::Unsigned(n));
        let mut params_raw = Vec::with_capacity(args.len());
        for &arg in args {
            let (key, value) = match arg {
                ArenaArg::Offset(off) => {
                    if off >= len || !off.is_multiple_of(4) {
                        return Err("unaligned or out-of-range buffer offset".into());
                    }
                    (
                        "buf_at",
                        Val::Arr(vec![Val::Str("arena".into()), num(off as u64)]),
                    )
                }
                ArenaArg::Word(bits) => ("u32", num(u64::from(bits))),
            };
            params_raw.push(Val::Obj(BTreeMap::from([(key.into(), value)])));
        }
        Ok(Self {
            launch,
            data: Arc::new(CaseData {
                buffers: BTreeMap::from([("arena".into(), (0, len))]),
                buffer_formats: BTreeMap::from([("arena".into(), CheckFormat::U32)]),
                global_init,
                params_raw,
                ..CaseData::default()
            }),
        })
    }

    pub(crate) fn collective_split(&self) -> bool {
        self.data.collective_split
    }

    pub(crate) fn ordered_rendezvous(&self) -> bool {
        self.data.ordered_rendezvous
    }

    /// The interpreter starts with zeroed shared storage. An explicit case
    /// request also materializes that state in the compiled G13 program.
    pub(crate) fn zero_shared_bytes(&self, kernel: &Kernel) -> Result<u32, String> {
        if !self.data.zero_shared {
            return Ok(0);
        }
        kernel
            .layout
            .shared
            .checked_add(self.launch.dynamic_shared)
            .filter(|&n| n > 0 && n <= 32_768 && n.is_multiple_of(4))
            .map(|n| n as u32)
            .ok_or_else(|| "zero_shared needs 4..32768 word-aligned shared bytes".into())
    }

    /// Logical grid width used by a single-CTA replay.
    pub fn logical_grid_x(&self) -> Option<u32> {
        self.data.logical_grid_x
    }

    /// Byte offset of the runtime's two coordination words, relative to the case buffers.
    pub fn grid_sync_offset(&self) -> Option<u64> {
        self.data
            .grid_sync
            .as_ref()
            .and_then(|name| self.buffers().get(name))
            .map(|&(off, _)| off)
    }

    /// Apply identical per-launch semantics before interpretation and code generation.
    pub fn bind_kernel<'a>(
        &self,
        module: &kir::ir::Module,
        kernel: &'a Kernel,
    ) -> Result<Cow<'a, Kernel>, String> {
        let mut bound = self.bind_grid_sync(module, kernel)?;
        // Replay CTA zero of an independent, one-dimensional grid. A
        // grid-stride loop must advance by the original grid width even
        // though only one physical block and its scratch are allocated.
        if let Some(width) = self.data.logical_grid_x {
            let mut used = false;
            for inst in bound.to_mut().blocks.iter_mut().flat_map(|b| &mut b.insts) {
                if inst.op == Op::Special(Special::NctaidX) {
                    inst.op = Op::Const(u64::from(width));
                    used = true;
                }
            }
            if !used {
                return Err("logical_grid_x requires a grid-width read".into());
            }
        }
        if self.data.zero_inactive_down {
            let mut changed = false;
            for inst in bound.to_mut().blocks.iter_mut().flat_map(|b| &mut b.insts) {
                if inst.op == Op::Shuffle(Shuffle::Down) {
                    inst.op = Op::Shuffle(Shuffle::DownZero);
                    changed = true;
                }
            }
            if !changed {
                return Err("inactive_shuffle_down requires a downward shuffle".into());
            }
        }
        Ok(bound)
    }

    /// Specialize the two CUDA environment words from the same arena layout
    /// used by the interpreter and compiled program. A serial simulator cannot
    /// guarantee progress for a cooperative grid containing multiple CTAs.
    fn bind_grid_sync<'a>(
        &self,
        module: &kir::ir::Module,
        kernel: &'a Kernel,
    ) -> Result<Cow<'a, Kernel>, String> {
        let Some(name) = &self.data.grid_sync else {
            return Ok(Cow::Borrowed(kernel));
        };
        if self.launch.grid != [1, 1, 1] {
            return Err("grid_sync requires a single CTA".into());
        }
        let &(offset, 8) = self.buffers().get(name).ok_or("unknown grid_sync buffer")? else {
            return Err("grid_sync requires eight bytes".into());
        };
        if self.initial_memory()[offset as usize..][..8] != [0; 8] {
            return Err("grid_sync must be zero initialized".into());
        }
        let mem = kir::interp::static_memory(module).map_err(|e| e.to_string())?;
        let ptr = (mem.global.len().next_multiple_of(256) as u64)
            .checked_add(offset)
            .ok_or("grid_sync pointer overflow")?;
        if ptr == 0 {
            return Err("grid_sync must have a nonzero arena offset".into());
        }
        let mut bound = kernel.clone();
        let mut seen = [false; 2];
        for inst in bound.blocks.iter_mut().flat_map(|b| &mut b.insts) {
            if let Op::EnvReg(i @ (1 | 2)) = inst.op {
                seen[usize::from(i - 1)] = true;
                inst.op = Op::Const(if i == 1 { ptr >> 32 } else { ptr & 0xffff_ffff });
            }
        }
        if seen != [true; 2] {
            return Err("grid_sync requires envreg1 and envreg2".into());
        }
        Ok(Cow::Owned(bound))
    }

    /// An entry can use a pointer into data declared by another entry.
    /// Include the module's allocations when a fixture names such a symbol.
    pub fn needs_linked_data(&self, k: &Kernel) -> bool {
        self.data
            .globals
            .keys()
            .chain(self.data.check_globals.keys())
            .any(|name| {
                !k.data
                    .iter()
                    .any(|d| d.space == Space::Global && d.name == *name)
            })
            || self.data.constants.keys().any(|name| {
                !k.data
                    .iter()
                    .any(|d| d.space == Space::Const && d.name == *name)
            })
    }

    // A linked function can access a symbol through a pointer even when
    // the selected kernel has no direct reference to the declaration.
    fn symbol_range(
        module: &kir::ir::Module,
        space: Space,
        name: &str,
        size: usize,
    ) -> Result<std::ops::Range<usize>, String> {
        let kind = if space == Space::Const {
            "constant"
        } else {
            "global"
        };
        let mut matches = module
            .kernels
            .iter()
            .flat_map(|k| &k.data)
            .filter(|d| d.space == space && d.name == name);
        let sym = matches
            .next()
            .ok_or_else(|| format!("unknown {kind}: {name}"))?;
        if sym.size != size || matches.any(|d| d.offset != sym.offset || d.size != size) {
            return Err(format!("ambiguous {kind} or invalid binding size: {name}"));
        }
        let start = usize::try_from(sym.offset).map_err(|_| "symbol offset overflow")?;
        Ok(start..start.checked_add(size).ok_or("symbol offset overflow")?)
    }

    /// Materialize per-case module initializers for a device backend.
    pub fn static_memory(
        &self,
        module: &kir::ir::Module,
    ) -> Result<kir::interp::StaticMemory, String> {
        let mut mem = kir::interp::static_memory(module).map_err(|e| e.to_string())?;
        for (space, bindings, image) in [
            (Space::Global, &self.data.globals, &mut mem.global),
            (Space::Const, &self.data.constants, &mut mem.constant),
        ] {
            for (name, bytes) in bindings {
                let range = Self::symbol_range(module, space, name, bytes.len())?;
                image
                    .get_mut(range)
                    .ok_or("symbol outside static memory")?
                    .copy_from_slice(bytes);
            }
        }
        Ok(mem)
    }

    pub(crate) fn verify_globals(
        &self,
        module: &kir::ir::Module,
        image: &[u8],
    ) -> Result<(), String> {
        for (name, expected) in &self.data.check_globals {
            let range = Self::symbol_range(module, Space::Global, name, expected.len())?;
            let got = image.get(range).ok_or("missing global in output")?;
            if let Some(i) = expected.iter().zip(got).position(|(a, b)| a != b) {
                return Err(format!(
                    "global {name} byte {i}: expected {}, got {}",
                    expected[i], got[i]
                ));
            }
        }
        Ok(())
    }

    /// Keep the buffers and checks while trying different launch dimensions.
    pub fn with_launch(&self, launch: Launch) -> Self {
        Self {
            launch,
            data: self.data.clone(),
        }
    }

    pub fn launch(&self) -> Launch {
        self.launch
    }

    /// Initial contents of all dynamic buffers, including alignment padding.
    pub fn initial_memory(&self) -> &[u8] {
        &self.data.global_init
    }

    pub fn check(&self) -> Option<&CheckSpec> {
        self.data.check.as_ref()
    }

    /// Byte offset and length in the packed arena.
    pub fn buffers(&self) -> &BTreeMap<String, (u64, usize)> {
        &self.data.buffers
    }

    /// Exact input used for archive validation, including whitespace.
    pub fn source(&self) -> &str {
        &self.data.raw_json
    }
}

#[derive(Clone, Debug)]
pub struct Mismatch {
    pub buffer: String,
    pub idx: usize,
    pub exp_bits: u32,
    pub got_bits: u32,
    pub is_f32: bool,
}

#[derive(Clone, Debug)]
pub struct CompareReport {
    pub ok: bool,
    pub max_ulp: u32,
    pub mismatches: usize,
    pub first: Option<Mismatch>,
}

fn encode_texture(spec: &Val) -> Result<Vec<u8>, String> {
    use kir::texture::{LINEAR, NORMALIZED, UINT, header};
    let spec = spec.as_obj()?;
    let shape = spec
        .get("shape")
        .ok_or("texture requires shape")?
        .as_arr()?
        .iter()
        .map(Val::as_u32)
        .collect::<Result<Vec<_>, _>>()?;
    let mut flags = match spec
        .get("filter")
        .map(Val::as_str)
        .transpose()?
        .unwrap_or("point")
    {
        "point" => 0,
        "linear" => LINEAR,
        _ => return Err("unknown texture filter".into()),
    };
    match spec
        .get("coordinates")
        .map(Val::as_str)
        .transpose()?
        .unwrap_or("texel")
    {
        "texel" => (),
        "normalized" => flags |= NORMALIZED,
        _ => return Err("unknown texture coordinates".into()),
    }
    let values = match (spec.get("rgba_f32"), spec.get("rgba_u32")) {
        (Some(arr), None) => arr.as_arr()?,
        (None, Some(arr)) => {
            flags |= UINT;
            arr.as_arr()?
        }
        _ => return Err("texture requires exactly one of rgba_f32 or rgba_u32".into()),
    };
    let h = header(&shape, flags, values.len()).map_err(|e| e.to_string())?;
    let mut out: Vec<u8> = h.into_iter().flat_map(u32::to_le_bytes).collect();
    for value in values {
        let bits = if flags & UINT != 0 {
            value.as_u32()?
        } else {
            (value.as_f64()? as f32).to_bits()
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    Ok(out)
}

fn decode_buf_spec(val: &Val) -> Result<(Vec<u8>, CheckFormat), String> {
    let obj = val.as_obj()?;
    if let Some(spec) = obj.get("surface") {
        let spec = spec.as_obj()?;
        let shape = spec
            .get("shape")
            .ok_or("surface requires shape")?
            .as_arr()?
            .iter()
            .map(Val::as_u32)
            .collect::<Result<Vec<_>, _>>()?;
        let data = spec
            .get("bytes")
            .ok_or("surface requires bytes")?
            .as_arr()?;
        let h = kir::texture::surface_header(&shape, data.len()).map_err(|e| e.to_string())?;
        let mut bytes = h.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
        for b in data {
            bytes.push(u8::try_from(b.as_u32()?).map_err(|_| "invalid surface byte")?);
        }
        bytes.resize(bytes.len().next_multiple_of(4), 0);
        return Ok((bytes, CheckFormat::U32));
    }
    if let Some(spec) = obj.get("texture") {
        return Ok((encode_texture(spec)?, CheckFormat::U32));
    }
    if let Some(levels) = obj.get("mipmap") {
        let levels = levels.as_arr()?;
        if !(1..=25).contains(&levels.len()) {
            return Err("invalid mipmap level count".into());
        }
        let mut bytes = [levels.len() as u32, 0, 0, kir::texture::MIP_TAG]
            .into_iter()
            .flat_map(u32::to_le_bytes)
            .collect::<Vec<_>>();
        bytes.resize(16 + 4 * levels.len(), 0);
        let mut next = None;
        for (i, spec) in levels.iter().enumerate() {
            let level = encode_texture(spec)?;
            let mut shape = [0u32; 4];
            for (dst, word) in shape.iter_mut().zip(level.as_chunks::<4>().0) {
                *dst = u32::from_le_bytes(*word);
            }
            if shape[3] >> 8 & 255 != 2
                || shape[3] & kir::texture::UINT != 0
                || next.is_some_and(|x| x != shape)
            {
                return Err(
                    "mipmap requires matching 2D float levels with halved dimensions".into(),
                );
            }
            next = Some([(shape[0] / 2).max(1), (shape[1] / 2).max(1), 1, shape[3]]);
            let off = u32::try_from(bytes.len()).map_err(|_| "mipmap too large")?;
            bytes[16 + 4 * i..20 + 4 * i].copy_from_slice(&off.to_le_bytes());
            bytes.extend_from_slice(&level);
        }
        return Ok((bytes, CheckFormat::U32));
    }
    if let Some(arr) = obj.get("f32") {
        let items = arr.as_arr()?;
        let mut out = Vec::with_capacity(items.len() * 4);
        for item in items {
            let f = item.as_f64()? as f32;
            out.extend_from_slice(&f.to_le_bytes());
        }
        return Ok((out, CheckFormat::F32));
    }
    if let Some(arr) = obj.get("u32") {
        let items = arr.as_arr()?;
        let mut out = Vec::with_capacity(items.len() * 4);
        for item in items {
            out.extend_from_slice(&item.as_u32()?.to_le_bytes());
        }
        return Ok((out, CheckFormat::U32));
    }
    if let Some(spec) = obj.get("f32_fill") {
        let a = spec.as_arr()?;
        if a.len() != 2 {
            return Err("f32_fill expects [value, count]".to_owned());
        }
        let v = a[0].as_f64()? as f32;
        let n = usize::try_from(a[1].as_u64()?).map_err(|_| "count overflow".to_owned())?;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((out, CheckFormat::F32));
    }
    if let Some(spec) = obj.get("f32_lin") {
        let a = spec.as_arr()?;
        if a.len() != 3 {
            return Err("f32_lin expects [start, step, count]".to_owned());
        }
        let start = a[0].as_f64()? as f32;
        let step = a[1].as_f64()? as f32;
        let n = usize::try_from(a[2].as_u64()?).map_err(|_| "count overflow".to_owned())?;
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = start + (i as f32) * step;
            out.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((out, CheckFormat::F32));
    }
    if let Some(spec) = obj.get("u32_fill") {
        let a = spec.as_arr()?;
        if a.len() != 2 {
            return Err("u32_fill expects [value, count]".to_owned());
        }
        let v = a[0].as_u32()?;
        let n = usize::try_from(a[1].as_u64()?).map_err(|_| "count overflow".to_owned())?;
        let mut out = Vec::with_capacity(n * 4);
        for _ in 0..n {
            out.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((out, CheckFormat::U32));
    }
    if let Some(spec) = obj.get("u32_lin") {
        let a = spec.as_arr()?;
        if a.len() != 3 {
            return Err("u32_lin expects [start, step, count]".to_owned());
        }
        let start = a[0].as_u32()?;
        let step = a[1].as_u32()?;
        let n = usize::try_from(a[2].as_u64()?).map_err(|_| "count overflow".to_owned())?;
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            let v = start.wrapping_add((i as u32).wrapping_mul(step));
            out.extend_from_slice(&v.to_le_bytes());
        }
        return Ok((out, CheckFormat::U32));
    }
    if let Some(z) = obj.get("zeros") {
        let n = usize::try_from(z.as_u64()?).map_err(|_| "zeros overflow".to_owned())?;
        let mut bytes = vec![0u8; n];
        if let Some(patches) = obj.get("u32_at") {
            for (index, value) in patches.as_obj()? {
                let pos = index
                    .parse::<usize>()
                    .ok()
                    .and_then(|i| i.checked_mul(4))
                    .ok_or("invalid word index")?;
                bytes
                    .get_mut(pos..)
                    .and_then(|b| b.get_mut(..4))
                    .ok_or("word index outside buffer")?
                    .copy_from_slice(&value.as_u32()?.to_le_bytes());
            }
        }
        return Ok((bytes, CheckFormat::U32));
    }
    Err(
        "buffer spec requires one of f32, u32, f32_fill, f32_lin, u32_fill, u32_lin, zeros"
            .to_owned(),
    )
}

fn parse_dim3(val: Option<&Val>, default: [u32; 3]) -> Result<[u32; 3], String> {
    let Some(v) = val else {
        return Ok(default);
    };
    let a = v.as_arr()?;
    if a.len() != 3 {
        return Err("dimensions must have 3 elements [x, y, z]".to_owned());
    }
    Ok([a[0].as_u32()?, a[1].as_u32()?, a[2].as_u32()?])
}

pub fn load_case(json_text: &str) -> Result<CaseSpec, String> {
    let root = json::parse(json_text)?;
    let obj = root.as_obj()?;
    let grid = parse_dim3(obj.get("grid"), [1, 1, 1])?;
    let logical_grid_x = obj.get("logical_grid_x").map(Val::as_u32).transpose()?;
    if let Some(width) = logical_grid_x
        && (grid != [1; 3]
            || !(2..=i32::MAX as u32).contains(&width)
            || obj.contains_key("grid_sync"))
    {
        return Err(
            "logical_grid_x requires one physical CTA, width 2..=2147483647 and no grid_sync"
                .into(),
        );
    }
    let block = parse_dim3(obj.get("block"), [1, 1, 1])?;
    let dynamic_shared = match obj.get("dynamic_shared") {
        Some(v) => {
            usize::try_from(v.as_u64()?).map_err(|_| "dynamic_shared overflow".to_owned())?
        }
        None => 0,
    };
    let step_limit = match obj.get("step_limit") {
        Some(v) => v.as_u64()?,
        None => Launch::default().step_limit,
    };

    let read_arrays = |field: &str| -> Result<BTreeMap<String, Vec<u8>>, String> {
        let mut globals = BTreeMap::new();
        if let Some(data) = obj.get(field) {
            for (name, value) in data.as_obj()? {
                globals.insert(name.clone(), decode_buf_spec(value)?.0);
            }
        }
        Ok(globals)
    };
    let globals = read_arrays("globals")?;
    let constants = read_arrays("constants")?;
    let check_globals = read_arrays("check_globals")?;
    let mut buffers = BTreeMap::new();
    let mut buffer_formats = BTreeMap::new();
    let mut global_init = Vec::new();
    let mut descriptors = BTreeMap::new();
    let guard = match obj.get("buffer_guards") {
        None | Some(Val::Bool(false)) => 0,
        Some(Val::Bool(true)) => 256,
        _ => return Err("buffer_guards expects a boolean".into()),
    };
    if let Some(bufs_val) = obj.get("bufs") {
        for (index, (name, spec)) in bufs_val.as_obj()?.iter().enumerate() {
            // Guard bytes are part of the actual device image, outside the
            // logical buffers. Keep each parameter base 256-byte aligned.
            let aligned = global_init.len().next_multiple_of(256) + guard;
            global_init.resize(aligned, if guard == 0 { 0 } else { 0xa5 ^ index as u8 });
            let off = global_init.len() as u64;
            let (bytes, fmt) = decode_buf_spec(spec)?;
            let fields = spec.as_obj()?;
            if fields.contains_key("mipmap") {
                // Metadata only. The table and level headers are part of
                // the binding, and texels stay in the device allocation.
                let words = bytes.as_chunks::<4>().0;
                let top = words
                    .first_chunk::<4>()
                    .ok_or("short mipmap header")?
                    .map(u32::from_le_bytes);
                descriptors.insert(off as usize, top);
                for slot in 0..top[0] as usize {
                    let pos = u32::from_le_bytes(*words.get(4 + slot).ok_or("missing mip level")?)
                        as usize;
                    let level = words
                        .get(pos / 4..)
                        .and_then(|w| w.first_chunk::<4>())
                        .ok_or("invalid mip header")?
                        .map(u32::from_le_bytes);
                    descriptors.insert(off as usize + pos, level);
                }
            } else if fields.contains_key("texture") || fields.contains_key("surface") {
                let header = bytes
                    .as_chunks::<4>()
                    .0
                    .first_chunk::<4>()
                    .ok_or("short image header")?
                    .map(u32::from_le_bytes);
                descriptors.insert(off as usize, header);
            }
            let len = bytes.len();
            global_init.extend_from_slice(&bytes);
            global_init.resize(global_init.len() + guard, 0x5a ^ index as u8);
            buffers.insert(name.clone(), (off, len));
            buffer_formats.insert(name.clone(), fmt);
        }
    }

    let params_raw = match obj.get("params") {
        Some(v) => v.as_arr()?.to_vec(),
        None => Vec::new(),
    };

    let check = if let Some(chk_val) = obj.get("check") {
        let chk_obj = chk_val.as_obj()?;
        let buf_name = chk_obj
            .get("buf")
            .ok_or_else(|| "check.buf is required".to_owned())?
            .as_str()?
            .to_owned();
        let &(_, buf_len) = buffers
            .get(&buf_name)
            .ok_or_else(|| format!("check.buf `{buf_name}` not found in bufs"))?;
        let max_ulp = match chk_obj.get("max_ulp") {
            Some(v) => v.as_u32()?,
            None => 0,
        };
        let (expected, format) = decode_buf_spec(chk_val)?;
        if expected.len() != buf_len {
            return Err(format!(
                "check expected length ({} B) does not match buffer `{buf_name}` length ({buf_len} B)",
                expected.len()
            ));
        }
        Some(CheckSpec {
            buf_name,
            format,
            expected,
            max_ulp,
        })
    } else {
        None
    };

    let check_buffers = read_arrays("check_buffers")?;
    for (name, expected) in &check_buffers {
        let primary = check
            .as_ref()
            .ok_or("check_buffers requires a primary check")?;
        if primary.buf_name == *name {
            return Err(format!("duplicate output check for `{name}`"));
        }
        let &(_, len) = buffers
            .get(name)
            .ok_or_else(|| format!("check_buffers references unknown buffer `{name}`"))?;
        if len != expected.len() || !len.is_multiple_of(4) {
            return Err(format!(
                "check_buffers requires a full word array for `{name}`"
            ));
        }
    }

    Ok(CaseSpec {
        launch: Launch {
            grid,
            block,
            dynamic_shared,
            step_limit,
        },
        data: Arc::new(CaseData {
            descriptors,
            buffers,
            buffer_formats,
            global_init,
            globals,
            constants,
            check_globals,
            collective_split: match obj.get("split_barrier") {
                None => false,
                Some(v) if v.as_str()? == "collective" && !obj.contains_key("warp_rendezvous") => {
                    true
                }
                _ => return Err("split_barrier expects collective without warp_rendezvous".into()),
            },
            ordered_rendezvous: match obj.get("warp_rendezvous") {
                None => false,
                Some(v) if v.as_str()? == "ordered" => true,
                _ => return Err("warp_rendezvous expects ordered".into()),
            },
            zero_inactive_down: match obj.get("inactive_shuffle_down") {
                None => false,
                Some(v) if v.as_str()? == "zero" => true,
                _ => return Err("inactive_shuffle_down expects zero".into()),
            },
            zero_shared: match obj.get("zero_shared") {
                None | Some(Val::Bool(false)) => false,
                Some(Val::Bool(true)) => true,
                _ => return Err("zero_shared expects a boolean".into()),
            },
            logical_grid_x,
            grid_sync: obj
                .get("grid_sync")
                .map(Val::as_str)
                .transpose()?
                .map(str::to_owned),
            params_raw,
            check,
            check_buffers,
            raw_json: json_text.to_owned(),
        }),
    })
}

fn pack_params_inner(
    kernel: &Kernel,
    case: &CaseSpec,
    dyn_base: u64,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    if case.data.params_raw.len() != kernel.params.len() {
        return Err(format!(
            "case provides {} params, kernel `{}` expects {}",
            case.data.params_raw.len(),
            kernel.name,
            kernel.params.len()
        ));
    }
    let mut out = vec![0u8; kernel.layout.param];
    let mut rebase_offsets = Vec::new();
    for (desc, raw) in kernel.params.iter().zip(case.data.params_raw.iter()) {
        let obj = raw.as_obj()?;
        if obj.len() != 1 {
            return Err(format!(
                "param `{}` requires a single argument value",
                desc.name
            ));
        }
        let aggregate = obj.get("fields");
        let fields = if let Some(v) = aggregate {
            if desc.ty != Type::Scalar(Scalar::I8) || desc.size < 8 {
                return Err(format!(
                    "param `{}` requires a byte array for fields",
                    desc.name
                ));
            }
            v.as_arr()?
        } else {
            std::slice::from_ref(raw)
        };
        let off = usize::try_from(desc.offset).map_err(|_| "parameter offset overflow")?;
        let mut bytes = Vec::new();
        for field in fields {
            let obj = field.as_obj()?;
            if obj.len() != 1 {
                return Err(format!(
                    "param `{}` requires a single value per field",
                    desc.name
                ));
            }
            if let Some(v) = obj.get("bytes") {
                for b in v.as_arr()? {
                    bytes.push(
                        u8::try_from(b.as_u64()?).map_err(|_| "parameter byte out of range")?,
                    );
                }
            } else if let Some(v) = obj.get("u8") {
                bytes.push(u8::try_from(v.as_u64()?).map_err(|_| "parameter out of u8 range")?);
            } else if let Some(v) = obj.get("u16") {
                let v = u16::try_from(v.as_u64()?).map_err(|_| "parameter out of u16 range")?;
                bytes.extend(v.to_le_bytes());
            } else if let Some(v) = obj.get("u32") {
                bytes.extend(v.as_u32()?.to_le_bytes());
            } else if let Some(v) = obj.get("i32") {
                bytes.extend(v.as_i32()?.to_le_bytes());
            } else if let Some(v) = obj.get("f32") {
                bytes.extend((v.as_f64()? as f32).to_le_bytes());
            } else if let Some(v) = obj.get("u64") {
                bytes.extend(v.as_u64()?.to_le_bytes());
            } else if let Some(v) = obj.get("buf").or_else(|| obj.get("buf_at")) {
                if aggregate.is_none() && !matches!(desc.ty, Type::I64 | Type::Ptr(Space::Global)) {
                    return Err(format!(
                        "param `{}` cannot hold a global buffer pointer",
                        desc.name
                    ));
                }
                let (name, relative) = if obj.contains_key("buf_at") {
                    let [buffer, offset] = v.as_arr()? else {
                        return Err("buf_at expects [name, byte_offset]".into());
                    };
                    (buffer.as_str()?, offset.as_u64()?)
                } else {
                    (v.as_str()?, 0)
                };
                let &(buffer_offset, len) = case
                    .data
                    .buffers
                    .get(name)
                    .ok_or_else(|| format!("param references unknown buffer `{name}`"))?;
                if obj.contains_key("buf_at") && relative >= len as u64 {
                    return Err(format!("byte offset outside buffer `{name}`"));
                }
                let position = off
                    .checked_add(bytes.len())
                    .ok_or("parameter offset overflow")?;
                if aggregate.is_some() && !position.is_multiple_of(8) {
                    return Err(format!("unaligned buffer pointer in param `{}`", desc.name));
                }
                rebase_offsets.push(position);
                let address = buffer_offset
                    .checked_add(relative)
                    .and_then(|offset| offset.checked_add(dyn_base))
                    .ok_or("buffer address overflow")?;
                bytes.extend(address.to_le_bytes());
            } else {
                return Err(format!(
                    "param `{}` requires one of u8, u16, u32, i32, f32, u64, bytes, buf, buf_at",
                    desc.name
                ));
            }
        }
        if bytes.len() != desc.size {
            return Err(format!(
                "param `{}` expects {} bytes, case supplied {}",
                desc.name,
                desc.size,
                bytes.len()
            ));
        }
        out.get_mut(off..)
            .and_then(|tail| tail.get_mut(..bytes.len()))
            .ok_or_else(|| format!("param `{}` outside parameter layout", desc.name))?
            .copy_from_slice(&bytes);
    }
    Ok((out, rebase_offsets))
}

/// Return the packed bytes and exact byte offsets of buffer pointer fields.
/// Integer arguments equal to arena offsets are still ordinary scalars.
pub fn pack_params_with_relocations(
    kernel: &Kernel,
    case: &CaseSpec,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    pack_params_inner(kernel, case, 0)
}

pub fn pack_params_with_base(
    kernel: &Kernel,
    case: &CaseSpec,
    dyn_base: u64,
) -> Result<Vec<u8>, String> {
    let (bytes, _) = pack_params_inner(kernel, case, dyn_base)?;
    Ok(bytes)
}

pub fn pack_uniform_template(
    kernel: &Kernel,
    uniform_regs: u16,
    ntid_uniform_base: u8,
    case: &CaseSpec,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    if agx_codegen::requires_arena(kernel) {
        return Err("module memory requires static bindings".into());
    }
    let (param_bytes, rebase_offsets) = pack_params_inner(kernel, case, 0)?;
    let out = kir_runtime::g13::uniforms_for_launch(
        &param_bytes,
        uniform_regs,
        ntid_uniform_base,
        case.launch,
    )?;
    Ok((out, rebase_offsets))
}

fn f32_ulp_diff(a_bits: u32, b_bits: u32) -> Option<u32> {
    if a_bits == b_bits {
        return Some(0);
    }
    let af = f32::from_bits(a_bits);
    let bf = f32::from_bits(b_bits);
    if af.is_nan() && bf.is_nan() {
        return Some(0);
    }
    if af.is_nan() || bf.is_nan() || af.is_infinite() || bf.is_infinite() {
        return None;
    }
    let to_ordered = |bits: u32| -> i64 {
        if (bits & 0x8000_0000) != 0 {
            -(i64::from(bits & 0x7fff_ffff))
        } else {
            i64::from(bits)
        }
    };
    u32::try_from(to_ordered(a_bits).abs_diff(to_ordered(b_bits))).ok()
}

fn compare_bytes(
    name: &str,
    expected: &[u8],
    got: &[u8],
    format: &CheckFormat,
    max_ulp_allowed: u32,
) -> Result<CompareReport, String> {
    if expected.len() != got.len() || !expected.len().is_multiple_of(4) {
        return Err(format!(
            "buffer size mismatch (expected {} B, got {} B)",
            expected.len(),
            got.len()
        ));
    }
    let count = expected.len() / 4;
    let is_f32 = matches!(format, CheckFormat::F32);
    let mut max_ulp: u32 = 0;
    let mut mismatches: usize = 0;
    let mut first: Option<Mismatch> = None;

    for i in 0..count {
        let o = i * 4;
        let eb = u32::from_le_bytes([
            expected[o],
            expected[o + 1],
            expected[o + 2],
            expected[o + 3],
        ]);
        let gb = u32::from_le_bytes([got[o], got[o + 1], got[o + 2], got[o + 3]]);
        let distance = if is_f32 {
            f32_ulp_diff(eb, gb)
        } else {
            (eb == gb).then_some(0)
        };
        // Preserve the JSON diagnostic for incomparable values. It is never a tolerance.
        max_ulp = max_ulp.max(distance.unwrap_or(u32::MAX));
        if distance.is_none_or(|ulp| ulp > max_ulp_allowed) {
            mismatches += 1;
            if first.is_none() {
                first = Some(Mismatch {
                    buffer: name.to_owned(),
                    idx: i,
                    exp_bits: eb,
                    got_bits: gb,
                    is_f32,
                });
            }
        }
    }
    Ok(CompareReport {
        ok: mismatches == 0,
        max_ulp,
        mismatches,
        first,
    })
}

/// A named check declares the primary writable buffer. Additional outputs in
/// check_buffers are always bit-exact. Compare declared outputs against either
/// the supplied reference (diff/simulator) or the case expectation. All other
/// bytes must be preserved by both programs. Without a check, compare all buffers
/// against the reference using their declared formats.
pub fn compare_all_buffers(
    case: &CaseSpec,
    reference: Option<&[u8]>,
    got: &[u8],
    max_ulp_allowed: u32,
) -> Result<CompareReport, String> {
    let init = &case.data.global_init;
    if init.len() != got.len() || reference.is_some_and(|r| r.len() != init.len()) {
        return Err("global arena length mismatch".into());
    }
    let mut total = CompareReport {
        ok: true,
        max_ulp: 0,
        mismatches: 0,
        first: None,
    };
    let mut end = 0;
    for (name, &(off, len)) in &case.data.buffers {
        let start = off as usize;
        let padding = end..start;
        if got[padding.clone()] != init[padding.clone()]
            || reference.is_some_and(|r| r[padding.clone()] != init[padding.clone()])
        {
            return Err(format!("modified alignment padding before buffer `{name}`"));
        }
        end = start + len;
        let range = start..end;
        let actual = &got[range.clone()];
        let original = &init[range.clone()];
        let other = reference.map(|r| &r[range]);
        let (expected, observed, format) = match &case.data.check {
            Some(chk) if chk.buf_name == *name => {
                (other.unwrap_or(&chk.expected), actual, &chk.format)
            }
            Some(_) if case.data.check_buffers.contains_key(name) => (
                other.unwrap_or(&case.data.check_buffers[name]),
                actual,
                &CheckFormat::U32,
            ),
            Some(_) => {
                // Both sides of a diff must preserve inputs, even for identical stray writes.
                let changed = other.filter(|&r| r != original).unwrap_or(actual);
                (original, changed, &CheckFormat::U32)
            }
            None => (
                other.ok_or("missing reference for multi-buffer comparison")?,
                actual,
                case.data
                    .buffer_formats
                    .get(name)
                    .unwrap_or(&CheckFormat::U32),
            ),
        };
        if expected == observed {
            continue;
        }
        let rep = compare_bytes(name, expected, observed, format, max_ulp_allowed)?;
        total.ok &= rep.ok;
        total.max_ulp = total.max_ulp.max(rep.max_ulp);
        total.mismatches += rep.mismatches;
        total.first = total.first.or(rep.first);
    }
    if got[end..] != init[end..] || reference.is_some_and(|r| r[end..] != init[end..]) {
        return Err("modified trailing buffer guard".into());
    }
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::{CheckFormat, compare_all_buffers, compare_bytes, load_case};

    #[test]
    fn additional_outputs_require_exact_words_and_preserve_inputs() {
        let json = r#"{"bufs":{"x":{"zeros":4},"y":{"zeros":4},"z":{"zeros":4}},
            "check":{"buf":"z","f32":[0],"max_ulp":4},
            "check_buffers":{"y":{"u32":[7]}}}"#;
        let case = load_case(json).expect("two outputs");
        let mut output = case.data.global_init.clone();
        output[256] = 7;
        assert!(
            compare_all_buffers(&case, None, &output, 4)
                .expect("valid")
                .ok
        );
        for at in [0, 256] {
            let mut other = output.clone();
            other[at] += 1;
            for reference in [None, Some(output.as_slice())] {
                assert!(
                    !compare_all_buffers(&case, reference, &other, u32::MAX)
                        .expect("exact mismatch")
                        .ok
                );
            }
        }
        for replacement in [
            r#""z":{"u32":[7]}"#,
            r#""a":{"u32":[7]}"#,
            r#""y":{"u32":[7,8]}"#,
        ] {
            assert!(load_case(&json.replace(r#""y":{"u32":[7]}"#, replacement)).is_err());
        }
        assert!(
            load_case(r#"{"bufs":{"x":{"zeros":4}},"check_buffers":{"x":{"zeros":4}}}"#).is_err()
        );
    }

    #[test]
    fn interior_pointers_rebase_within_logical_buffers() {
        let module: kir::ir::Module = "kir 1
kernel ptr 0 0 16
param direct i64 0 8
param packed i8 8 8
block ^0
  ret
end
"
        .parse()
        .expect("pointer kernel");
        let pack = |arg: &str, base| {
            let case = load_case(&format!(
                r#"{{"buffer_guards":true,"bufs":{{"x":{{"zeros":8}}}},"params":[{{"buf_at":{arg}}},{{"fields":[{{"buf_at":["x",7]}}]}}]}}"#
            ))?;
            super::pack_params_inner(&module.kernels[0], &case, base)
        };
        let (bytes, offsets) = pack(r#"["x",4]"#, 512).expect("interior pointers");
        assert_eq!(offsets, [0, 8]);
        assert_eq!(
            bytes,
            [772u64, 775]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>()
        );
        for arg in [
            r#"["x",8]"#,
            r#"["x",-1]"#,
            r#"["x",0.5]"#,
            r#"["other",0]"#,
            r#"["x"]"#,
        ] {
            assert!(pack(arg, 0).is_err());
        }
        assert!(pack(r#"["x",4]"#, u64::MAX - 256).is_err());
    }

    #[test]
    fn aggregate_fields_rebase_only_declared_buffer_pointers() {
        let module: kir::ir::Module = "kir 1
kernel agg 0 0 32
param count i64 0 8
param data i8 8 24
block ^0
  ret
end
"
        .parse()
        .expect("aggregate kernel");
        let kernel = &module.kernels[0];
        let pack = |fields: &str, base| {
            let case = load_case(&format!(
                r#"{{"buffer_guards":true,"bufs":{{"a":{{"zeros":4}},"z":{{"zeros":4}}}},"params":[{{"u64":7}},{{"fields":[{fields}]}}]}}"#
            ))?;
            super::pack_params_inner(kernel, &case, base)
        };
        let fields = r#"{"buf":"z"},{"u32":19},{"u32":0},{"buf":"a"}"#;
        let (bytes, offsets) = pack(fields, 512).expect("two relocations");
        assert_eq!(offsets, [8, 24]);
        assert_eq!(
            bytes,
            [7_u64, 1536, 19, 768]
                .into_iter()
                .flat_map(u64::to_le_bytes)
                .collect::<Vec<_>>()
        );
        assert!(pack(fields, u64::MAX).is_err());
        for malformed in [
            r#"{"buf":"z"}"#,
            r#"{"u32":1},{"buf":"a"},{"u32":0},{"u64":0}"#,
            r#"{"buf":"unknown"},{"u64":0},{"u64":0}"#,
            r#"{"buf":"a","u64":3},{"u64":0},{"u64":0}"#,
            r#"{"fields":[{"buf":"a"}]},{"u64":0},{"u64":0}"#,
        ] {
            assert!(pack(malformed, 0).is_err());
        }
    }

    #[test]
    fn guards_protect_both_ends_of_each_logical_buffer() {
        let case = load_case(
            r#"{"buffer_guards":true,"bufs":{"x":{"zeros":4},"z":{"zeros":4}},"check":{"buf":"z","u32":[0]}}"#,
        ).expect("guarded case");
        let init = case.initial_memory();
        assert_eq!(case.buffers()["x"], (256, 4));
        assert_eq!(case.buffers()["z"], (1024, 4));
        assert_eq!(init.len(), 1284);
        for at in [255, 260, 1023, 1028, 1283] {
            let mut damaged = init.to_vec();
            damaged[at] = 0;
            assert!(compare_all_buffers(&case, Some(init), &damaged, 0).is_err());
            assert!(compare_all_buffers(&case, Some(&damaged), init, 0).is_err());
        }
    }

    #[test]
    fn tolerance_only_applies_to_comparable_floats() {
        let accepts = |a: f32, b: f32, fmt: CheckFormat, limit| {
            compare_bytes("out", &a.to_le_bytes(), &b.to_le_bytes(), &fmt, limit)
                .expect("one word")
                .ok
        };
        use CheckFormat::{F32, U32};
        for (a, b) in [
            (f32::INFINITY, f32::NEG_INFINITY),
            (f32::INFINITY, f32::MAX),
            (f32::NAN, 1.0),
        ] {
            assert!(!accepts(a, b, F32, u32::MAX));
        }
        let other_nan = f32::from_bits(0xffc0_0001);
        assert!(accepts(f32::NAN, other_nan, F32, 0));
        assert!(accepts(-0.0, 0.0, F32, 0));
        assert!(accepts(f32::INFINITY, f32::INFINITY, F32, 0));
        assert!(accepts(1.0, 1.0 + f32::EPSILON, F32, 1));
        assert!(!accepts(f32::NAN, other_nan, U32, u32::MAX));
        assert!(!accepts(-0.0, 0.0, U32, u32::MAX));
    }

    #[test]
    fn named_check_protects_inputs_and_alignment_padding_on_both_sides() {
        let case = load_case(
            r#"{"bufs":{"x":{"f32":[0]},"y":{"zeros":4}},"check":{"buf":"y","f32":[0]}}"#,
        )
        .expect("case");
        let mut bytes = case.data.global_init.clone();
        bytes[3] = 128;
        for (a, b) in [
            (&bytes, &bytes),
            (&bytes, &case.data.global_init),
            (&case.data.global_init, &bytes),
        ] {
            assert!(
                !compare_all_buffers(&case, Some(a), b, u32::MAX)
                    .expect("comparison")
                    .ok
            );
        }
        bytes[3] = 0;
        bytes[4] = 1;
        assert!(compare_all_buffers(&case, None, &bytes, 0).is_err());
    }
}

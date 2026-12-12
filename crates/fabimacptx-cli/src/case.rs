// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compact JSON test-case loader, buffer packer, and ULP comparator for `fabimacptx`.

use std::collections::BTreeMap;

use kir::interp::Launch;
use kir::ir::Kernel;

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

#[derive(Clone, Debug)]
pub struct CaseSpec {
    pub launch: Launch,
    pub buffers: BTreeMap<String, (u64, usize)>,
    pub buffer_formats: BTreeMap<String, CheckFormat>,
    pub global_init: Vec<u8>,
    pub params_raw: Vec<Val>,
    pub check: Option<CheckSpec>,
    pub raw_json: String,
}

#[derive(Clone, Debug)]
pub struct Mismatch {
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

fn decode_buf_spec(val: &Val) -> Result<(Vec<u8>, CheckFormat), String> {
    let obj = val.as_obj()?;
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
        return Ok((vec![0u8; n], CheckFormat::U32));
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

    let mut buffers = BTreeMap::new();
    let mut buffer_formats = BTreeMap::new();
    let mut global_init = Vec::new();
    if let Some(bufs_val) = obj.get("bufs") {
        for (name, spec) in bufs_val.as_obj()? {
            // 256-byte align each buffer inside global memory.
            let aligned = global_init.len().next_multiple_of(256);
            global_init.resize(aligned, 0);
            let off = global_init.len() as u64;
            let (bytes, fmt) = decode_buf_spec(spec)?;
            let len = bytes.len();
            global_init.extend_from_slice(&bytes);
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
        let &(buf_off, buf_len) = buffers
            .get(&buf_name)
            .ok_or_else(|| format!("check.buf `{buf_name}` not found in bufs"))?;
        let _ = buf_off;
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

    Ok(CaseSpec {
        launch: Launch {
            grid,
            block,
            dynamic_shared,
            step_limit,
        },
        buffers,
        buffer_formats,
        global_init,
        params_raw,
        check,
        raw_json: json_text.to_owned(),
    })
}

fn pack_params_inner(
    kernel: &Kernel,
    case: &CaseSpec,
    dyn_base: u64,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    if case.params_raw.len() != kernel.params.len() {
        return Err(format!(
            "case provides {} params, kernel `{}` expects {}",
            case.params_raw.len(),
            kernel.name,
            kernel.params.len()
        ));
    }
    let mut out = vec![0u8; kernel.layout.param];
    let mut rebase_offsets = Vec::new();
    for (desc, raw) in kernel.params.iter().zip(case.params_raw.iter()) {
        let obj = raw.as_obj()?;
        let mut is_buf = false;
        let bytes: Vec<u8> = if let Some(v) = obj.get("u32") {
            v.as_u32()?.to_le_bytes().to_vec()
        } else if let Some(v) = obj.get("i32") {
            v.as_i32()?.to_le_bytes().to_vec()
        } else if let Some(v) = obj.get("f32") {
            (v.as_f64()? as f32).to_le_bytes().to_vec()
        } else if let Some(v) = obj.get("u64") {
            v.as_u64()?.to_le_bytes().to_vec()
        } else if let Some(v) = obj.get("buf") {
            let name = v.as_str()?;
            let &(off, _) = case
                .buffers
                .get(name)
                .ok_or_else(|| format!("param references unknown buffer `{name}`"))?;
            is_buf = true;
            off.checked_add(dyn_base)
                .ok_or_else(|| "buffer address overflow".to_owned())?
                .to_le_bytes()
                .to_vec()
        } else {
            return Err(format!(
                "param `{}` requires one of u32, i32, f32, u64, buf",
                desc.name
            ));
        };
        if bytes.len() != desc.size {
            return Err(format!(
                "param `{}` expects {} bytes, case supplied {}",
                desc.name,
                desc.size,
                bytes.len()
            ));
        }
        let off = desc.offset as usize;
        out[off..off + bytes.len()].copy_from_slice(&bytes);
        if is_buf {
            rebase_offsets.push(off);
        }
    }
    Ok((out, rebase_offsets))
}

pub fn pack_params_with_base(
    kernel: &Kernel,
    case: &CaseSpec,
    dyn_base: u64,
) -> Result<Vec<u8>, String> {
    let (bytes, _) = pack_params_inner(kernel, case, dyn_base)?;
    Ok(bytes)
}

pub fn pack_uniform_template_for_live(
    kernel: &Kernel,
    uniform_regs: u16,
    ntid_uniform_base: u8,
    case: &CaseSpec,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    let (param_bytes, rebase_offsets) = pack_params_inner(kernel, case, 0)?;
    let total_bytes = usize::from(uniform_regs) * 4;
    let ntid_off = usize::from(ntid_uniform_base) * 4;
    if param_bytes.len() > total_bytes || ntid_off + 12 > total_bytes {
        return Err("uniform buffer layout smaller than params + ntid".to_owned());
    }
    let mut out = vec![0u8; total_bytes];
    out[..param_bytes.len()].copy_from_slice(&param_bytes);
    out[ntid_off..ntid_off + 4].copy_from_slice(&case.launch.block[0].to_le_bytes());
    out[ntid_off + 4..ntid_off + 8].copy_from_slice(&case.launch.block[1].to_le_bytes());
    out[ntid_off + 8..ntid_off + 12].copy_from_slice(&case.launch.block[2].to_le_bytes());
    Ok((out, rebase_offsets))
}

fn f32_ulp_diff(a_bits: u32, b_bits: u32) -> u32 {
    if a_bits == b_bits {
        return 0;
    }
    let af = f32::from_bits(a_bits);
    let bf = f32::from_bits(b_bits);
    if af.is_nan() && bf.is_nan() {
        return 0;
    }
    if af.is_nan() || bf.is_nan() || af.is_infinite() || bf.is_infinite() {
        return u32::MAX;
    }
    let to_ordered = |bits: u32| -> i64 {
        if (bits & 0x8000_0000) != 0 {
            -(i64::from(bits & 0x7fff_ffff))
        } else {
            i64::from(bits)
        }
    };
    to_ordered(a_bits)
        .abs_diff(to_ordered(b_bits))
        .min(u64::from(u32::MAX)) as u32
}

pub fn compare_bytes(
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
        let ulp = if is_f32 {
            f32_ulp_diff(eb, gb)
        } else if eb == gb {
            0
        } else {
            u32::MAX
        };
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        if ulp > max_ulp_allowed {
            mismatches += 1;
            if first.is_none() {
                first = Some(Mismatch {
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

/// Compares **all** buffers declared in `case` (using each buffer's declared [`CheckFormat`]) so
/// equivalence never depends on alphabetical buffer naming when `case.check` is omitted.
pub fn compare_all_buffers(
    case: &CaseSpec,
    expected_global: &[u8],
    got_global: &[u8],
    max_ulp_allowed: u32,
) -> Result<CompareReport, String> {
    if case.buffers.is_empty() {
        return compare_bytes(
            expected_global,
            got_global,
            &CheckFormat::U32,
            max_ulp_allowed,
        );
    }
    let mut max_ulp: u32 = 0;
    let mut mismatches: usize = 0;
    let mut first: Option<Mismatch> = None;

    for (name, &(off, len)) in &case.buffers {
        let fmt = case.buffer_formats.get(name).unwrap_or(&CheckFormat::U32);
        let exp = expected_global
            .get(off as usize..off as usize + len)
            .ok_or_else(|| format!("expected buffer `{name}` out of bounds"))?;
        let got = got_global
            .get(off as usize..off as usize + len)
            .ok_or_else(|| format!("got buffer `{name}` out of bounds"))?;
        let rep = compare_bytes(exp, got, fmt, max_ulp_allowed)?;
        if rep.max_ulp > max_ulp {
            max_ulp = rep.max_ulp;
        }
        mismatches += rep.mismatches;
        if first.is_none() && rep.first.is_some() {
            first = rep.first;
        }
    }
    Ok(CompareReport {
        ok: mismatches == 0,
        max_ulp,
        mismatches,
        first,
    })
}

// SPDX-License-Identifier: MIT OR Apache-2.0
//! Compact JSON test-case loader, buffer packer, and ULP comparator for KIR kernels.

use std::collections::BTreeMap;
use std::sync::Arc;

use kir::interp::Launch;
use kir::ir::{Kernel, Space, Type};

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

#[derive(Debug)]
struct CaseData {
    buffers: BTreeMap<String, (u64, usize)>,
    buffer_formats: BTreeMap<String, CheckFormat>,
    global_init: Vec<u8>,
    params_raw: Vec<Val>,
    check: Option<CheckSpec>,
    raw_json: String,
}

impl CaseSpec {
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

    Ok(CaseSpec {
        launch: Launch {
            grid,
            block,
            dynamic_shared,
            step_limit,
        },
        data: Arc::new(CaseData {
            buffers,
            buffer_formats,
            global_init,
            params_raw,
            check,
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
            if !matches!(desc.ty, Type::I64 | Type::Ptr(Space::Global)) {
                return Err(format!(
                    "param `{}` cannot hold a global buffer pointer",
                    desc.name
                ));
            }
            let name = v.as_str()?;
            let &(off, _) = case
                .data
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
        out.get_mut(off..)
            .and_then(|tail| tail.get_mut(..bytes.len()))
            .ok_or_else(|| format!("param `{}` outside parameter layout", desc.name))?
            .copy_from_slice(&bytes);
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

pub fn pack_uniform_template(
    kernel: &Kernel,
    uniform_regs: u16,
    ntid_uniform_base: u8,
    case: &CaseSpec,
) -> Result<(Vec<u8>, Vec<usize>), String> {
    let (param_bytes, rebase_offsets) = pack_params_inner(kernel, case, 0)?;
    let out = kir_runtime::g13::uniforms(
        &param_bytes,
        uniform_regs,
        ntid_uniform_base,
        case.launch.block,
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

/// A named check declares one writable buffer. Compare its contents against either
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
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::{CheckFormat, compare_all_buffers, compare_bytes, load_case};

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

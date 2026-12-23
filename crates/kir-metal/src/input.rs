//! Trusted input only. Source compilation and bitcode disassembly are cold-path operations.
use kir::ir::Module;
use std::io::Write;
use std::process::{Command, Stdio};

fn tool(mut command: Command, input: &[u8]) -> Result<Vec<u8>, String> {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| format!("cannot start {:?}: {e}", command.get_program()))?;
    let mut pipe = child.stdin.take().ok_or("missing compiler pipe")?;
    // Drain both outputs while writing, including on early frontend errors.
    std::thread::scope(|scope| {
        let writer = scope.spawn(move || pipe.write_all(input));
        let out = child.wait_with_output().map_err(|e| e.to_string())?;
        if !out.status.success() {
            return Err(String::from_utf8_lossy(&out.stderr)
                .chars()
                .take(2048)
                .collect());
        }
        writer
            .join()
            .map_err(|_| "compiler pipe failed")?
            .map_err(|e| e.to_string())?;
        Ok(out.stdout)
    })
}

fn lower(text: &[u8]) -> Result<Module, String> {
    let source = std::str::from_utf8(text).map_err(|e| e.to_string())?;
    kir::air::lower(source).map_err(|e| e.to_string())
}

pub(super) fn load(data: &[u8], kind: u32) -> Result<Module, String> {
    match kind {
        0 => lower(data),
        1 => {
            let mut compiler = if let Some(path) = std::env::var_os("KIR_METAL_COMPILER") {
                Command::new(path)
            } else {
                let mut cmd = Command::new("xcrun");
                cmd.args(["-sdk", "macosx", "metal"]);
                cmd
            };
            let mut lookup = Command::new("xcrun");
            lookup.arg("--show-sdk-path");
            let sdk = tool(lookup, &[])?;
            if let Ok(cache) = std::env::var("CLANG_MODULE_CACHE_PATH") {
                compiler.arg(format!("-fmodules-cache-path={cache}"));
            }
            compiler
                .arg("-isysroot")
                .arg(std::str::from_utf8(&sdk).map_err(|e| e.to_string())?.trim())
                .args([
                    "-fno-fast-math",
                    "-S",
                    "-emit-llvm",
                    "-x",
                    "metal",
                    "-",
                    "-o",
                    "-",
                ]);
            lower(&tool(compiler, data)?)
        }
        #[cfg(target_os = "macos")]
        2 => match std::env::var_os("KIR_METALLIB_AIR_PACK") {
            Some(path) => {
                use std::io::Read;
                let mut pack = Vec::new();
                std::fs::File::open(path)
                    .and_then(|f| f.take((PACK_LIMIT + 1) as u64).read_to_end(&mut pack))
                    .map_err(|e| format!("cannot read AIR pack: {e}"))?;
                load_pack(data, &pack)
            }
            None => metallib(data, disassemble),
        },
        _ => Err("unsupported library format".into()),
    }
}

#[cfg(target_os = "macos")]
const PACK_LIMIT: usize = 64 << 20;

#[cfg(target_os = "macos")]
fn disassemble(bc: &[u8]) -> Result<Module, String> {
    lower(&disassembly(bc)?)
}

#[cfg(target_os = "macos")]
fn disassembly(bc: &[u8]) -> Result<Vec<u8>, String> {
    let mut dis = Command::new("llvm-dis");
    dis.args(["-", "-o", "-"]);
    tool(dis, bc)
}

/// Prepare a trusted companion file for this exact linked compute library.
/// Only disassembly is reused. Every load rechecks the container, imports AIR
/// and verifies KIR. The hashes detect stale or damaged files, not authorship.
#[cfg(target_os = "macos")]
pub fn preimport_metallib(data: &[u8]) -> Result<Vec<u8>, String> {
    use super::mac::sha256;
    if data.len() > PACK_LIMIT {
        return Err("oversized metallib".into());
    }
    let mut bytes = b"KIRAIR01".to_vec();
    bytes.extend_from_slice(&sha256(data)?);
    metallib(data, |bc| {
        let text = disassembly(bc)?;
        if bytes.len() + 4 + text.len() + 32 > PACK_LIMIT {
            return Err("oversized AIR pack".into());
        }
        bytes.extend_from_slice(&(text.len() as u32).to_le_bytes());
        bytes.extend_from_slice(&text);
        lower(&text)
    })?;
    bytes.extend_from_slice(&sha256(&bytes)?);
    Ok(bytes)
}

#[cfg(target_os = "macos")]
fn load_pack(data: &[u8], pack: &[u8]) -> Result<Module, String> {
    let mut entries = pack_entries(data, pack)?;
    let module = metallib(data, |_| {
        let (size, rest) = entries.split_at_checked(4).ok_or("missing AIR entry")?;
        let n = u32::from_le_bytes(size.try_into().map_err(|_| "bad AIR length")?) as usize;
        let (text, rest) = rest.split_at_checked(n).ok_or("truncated AIR pack")?;
        entries = rest;
        lower(text)
    })?;
    if !entries.is_empty() {
        return Err("extra AIR pack data".into());
    }
    Ok(module)
}

#[cfg(target_os = "macos")]
fn pack_entries<'a>(data: &[u8], pack: &'a [u8]) -> Result<&'a [u8], String> {
    use super::mac::sha256;
    if !(72..=PACK_LIMIT).contains(&pack.len())
        || &pack[..8] != b"KIRAIR01"
        || pack[8..40] != sha256(data)?
    {
        return Err("AIR pack does not match metallib".into());
    }
    let (body, hash) = pack.split_at(pack.len() - 32);
    if hash != sha256(body)? {
        return Err("corrupt AIR pack".into());
    }
    Ok(&body[40..])
}

#[cfg(all(test, target_os = "macos"))]
#[test]
fn pack_rejects_stale_library_truncation_and_changed_bytes() {
    use super::mac::sha256;
    let mut pack = b"KIRAIR01".to_vec();
    pack.extend_from_slice(&sha256(b"abc").expect("digest"));
    pack.extend_from_slice(b"payload");
    pack.extend_from_slice(&sha256(&pack).expect("digest"));
    assert_eq!(pack_entries(b"abc", &pack).expect("valid pack"), b"payload");
    assert!(pack_entries(b"xyz", &pack).is_err());
    assert!(pack_entries(b"abc", &pack[..42]).is_err());
    pack[41] ^= 1;
    assert!(pack_entries(b"abc", &pack).is_err());
}

#[cfg(target_os = "macos")]
fn metallib(
    data: &[u8],
    mut import: impl FnMut(&[u8]) -> Result<Module, String>,
) -> Result<Module, String> {
    use super::mac::sha256;
    // The compute-only MTLB 2.9 layout emitted by the benchmark toolchain.
    // Accept one LLVM wrapper per function. Reject other record layouts.
    fn take<'a>(input: &mut &'a [u8], n: usize) -> Result<&'a [u8], String> {
        let (part, rest) = input.split_at_checked(n).ok_or("truncated metallib")?;
        *input = rest;
        Ok(part)
    }
    fn word(bytes: &[u8]) -> Result<usize, String> {
        let n = u64::from_le_bytes(bytes.try_into().map_err(|_| "bad metallib integer")?);
        n.try_into().map_err(|_| "metallib integer overflow".into())
    }
    fn field<'a>(input: &mut &'a [u8], tag: &[u8]) -> Result<&'a [u8], String> {
        if take(input, 4)? != tag {
            return Err("unsupported metallib function record".into());
        }
        let len = u16::from_le_bytes(take(input, 2)?.try_into().map_err(|_| "bad tag length")?);
        take(input, usize::from(len))
    }
    if data.len() < 92
        || &data[..10] != b"MTLB\x01\x80\x02\0\x09\0"
        || word(&data[16..24])? != data.len()
        || word(&data[24..32])? != 88
    {
        return Err("expected macOS compute metallib 2.9".into());
    }
    let count = u32::from_le_bytes(data[88..92].try_into().map_err(|_| "bad count")?);
    let code = data
        .get(word(&data[72..80])?..)
        .ok_or("bad bitcode offset")?;
    if !(1..=64).contains(&count) || word(&data[80..88])? != code.len() {
        return Err("invalid metallib directory".into());
    }
    let mut records = data
        .get(92..word(&data[40..48])?)
        .ok_or("bad function table")?;
    if word(&data[32..40])?.checked_add(4) != Some(records.len()) {
        return Err("bad function table size".into());
    }
    let mut kernels = Vec::new();
    let mut offset = 0;
    for _ in 0..count {
        let length = u32::from_le_bytes(
            take(&mut records, 4)?
                .try_into()
                .map_err(|_| "bad record")?,
        );
        let mut row = take(
            &mut records,
            length.checked_sub(4).ok_or("short record")? as usize,
        )?;
        let name = field(&mut row, b"NAME")?
            .strip_suffix(&[0])
            .ok_or("bad function name")?;
        if field(&mut row, b"TYPE")? != [2] {
            return Err("expected compute entry".into());
        }
        let hash = field(&mut row, b"HASH")?;
        let size = word(field(&mut row, b"MDSZ")?)?;
        let offsets = field(&mut row, b"OFFT")?;
        if offsets.len() != 24
            || word(&offsets[16..])? != offset
            || field(&mut row, b"VERS")?.len() != 8
            || row != b"ENDT"
        {
            return Err("invalid function offsets or version".into());
        }
        let end = offset.checked_add(size).ok_or("bitcode size overflow")?;
        let bc = code.get(offset..end).ok_or("bad bitcode range")?;
        if !bc.starts_with(b"\xde\xc0\x17\x0b") || hash != sha256(bc)? {
            return Err("bad metallib bitcode or hash".into());
        }
        let module = import(bc)?;
        if module.kernels.len() != 1 || module.kernels[0].name.as_bytes() != name {
            return Err("metallib entry does not match AIR".into());
        }
        kernels.extend(module.kernels);
        offset = end;
    }
    if records != b"ENDT" || offset != code.len() {
        return Err("unclaimed metallib data".into());
    }
    let module = Module { kernels };
    module.verify().map_err(|e| e.to_string())?;
    Ok(module)
}

//! Keep the optional LLVM disassembler out of the Rust compiler and runtime.
use std::fs;
use std::io::{Read, Seek};
use std::path::Path;
use std::process::Command;

pub(crate) fn is_program(path: &Path) -> bool {
    matches!(
        path.extension().and_then(|s| s.to_str()),
        Some("kir" | "ptx" | "air" | "ll")
    )
}

pub(crate) fn read_program(path: &str) -> Result<String, String> {
    if path == "-" {
        return crate::read_input(path);
    }
    read_file(Path::new(path))
}

pub(crate) fn read_file(path: &Path) -> Result<String, String> {
    let read_error = |e| format!("read `{}` failed: {e}", path.display());
    if path.extension().is_some_and(|ext| ext == "metallib") {
        return Err(
            "unsupported Metal library, provide an individual .air object or AIR .ll".into(),
        );
    }
    if !path.extension().is_some_and(|ext| ext == "air") {
        return fs::read_to_string(path).map_err(read_error);
    }
    let mut file = fs::File::open(path).map_err(read_error)?;
    let mut magic = [0; 4];
    file.read_exact(&mut magic).map_err(read_error)?;
    file.rewind().map_err(read_error)?;
    if !matches!(&magic, b"BC\xc0\xde" | b"\xde\xc0\x17\x0b") {
        return Err("expected LLVM bitcode in .air file, use .ll for text".into());
    }
    // Pass an open descriptor. Neither a shell nor an LLVM option parser sees
    // the input path. Using stdin also keeps file names out of the cache key.
    let output = Command::new("llvm-dis")
        .args(["-o", "-", "-"])
        .stdin(file)
        .output()
        .map_err(|e| format!("binary AIR requires llvm-dis on PATH: {e}"))?;
    if !output.status.success() {
        return Err(format!(
            "llvm-dis failed for {}: {}",
            path.display(),
            String::from_utf8_lossy(&output.stderr).trim()
        ));
    }
    let text = String::from_utf8(output.stdout).map_err(|_| "llvm-dis returned non-UTF-8 text")?;
    if !kir::air::is_air_source(&text) {
        return Err("expected Apple AIR bitcode".into());
    }
    Ok(text)
}

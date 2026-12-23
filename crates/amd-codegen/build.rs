// SPDX-License-Identifier: MIT OR Apache-2.0
//! Invalidate local timing decisions on compiler source or recipe changes.
//! Include unstaged changes and support source archives without Git metadata.
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::{env, fs, io};

fn fingerprint(path: &Path, hash: &mut DefaultHasher) -> io::Result<()> {
    if path.is_dir() {
        let mut files = fs::read_dir(path)?
            .map(|entry| entry.map(|e| e.path()))
            .collect::<io::Result<Vec<_>>>()?;
        files.sort();
        for file in files {
            fingerprint(&file, hash)?;
        }
    } else if matches!(
        path.extension().and_then(|s| s.to_str()),
        Some("rs" | "toml")
    ) {
        path.hash(hash);
        fs::read(path)?.hash(hash);
    }
    Ok(())
}

fn main() -> io::Result<()> {
    let mut hash = DefaultHasher::new();
    for path in [
        "build.rs",
        "Cargo.toml",
        "src",
        "../amd-isa/src",
        "../amd-isa/Cargo.toml",
        "../kir/src",
        "../kir/Cargo.toml",
        "../../Cargo.toml",
    ] {
        println!("cargo:rerun-if-changed={path}");
        fingerprint(Path::new(path), &mut hash)?;
    }
    for key in [
        "CARGO_FEATURE_SCALARIZE",
        "CARGO_FEATURE_HARDWARE_FIXTURES",
        "FABIMACPTX_AMD_STEP",
    ] {
        if key == "FABIMACPTX_AMD_STEP" {
            println!("cargo:rerun-if-env-changed={key}");
        }
        env::var_os(key).hash(&mut hash);
    }
    println!("cargo:rustc-env=AMD_PROFILE_BUILD={:016x}", hash.finish());
    Ok(())
}

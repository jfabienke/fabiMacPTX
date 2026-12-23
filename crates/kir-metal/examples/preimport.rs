//! Offline build step for applications shipping a trusted linked compute library.
#[cfg(target_os = "macos")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use std::{fs, io::Write, time::Instant};
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [library, output] = args.as_slice() else {
        return Err("usage: preimport library.metallib output.airpack".into());
    };
    let data = fs::read(library)?;
    let start = Instant::now();
    let pack = kir_metal::preimport_metallib(&data)?;
    let elapsed = start.elapsed().as_nanos();
    fs::File::create_new(output)?.write_all(&pack)?;
    println!("{{\"preimport_ns\":{elapsed},\"bytes\":{}}}", pack.len());
    Ok(())
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("metallib import requires macOS");
    std::process::exit(1);
}

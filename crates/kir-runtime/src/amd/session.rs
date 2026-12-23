// SPDX-License-Identifier: MIT OR Apache-2.0
//! Opt-in MI350X session. The standalone worker owns the only live KFD context.
use super::{AmdArtifact, AmdTarget, client::Client};
use crate::Error;
use std::path::Path;

/// Persistent KFD worker for locally qualified MI350X objects. No HIP dispatch fallback.
pub struct KfdSession(Client);

impl KfdSession {
    /// Start a trusted `dispatch` executable produced by the direct harness.
    /// Use the KFD node index and DRM render minor matched by its device probe.
    pub fn open(worker: &Path, kfd_index: usize, render_minor: u32) -> Result<Self, Error> {
        if !cfg!(all(target_os = "linux", target_arch = "x86_64")) {
            return Err(Error::Unsupported("MI350X requires x86-64 Linux".into()));
        }
        if !worker.is_absolute() || render_minor < 128 {
            return Err(Error::InvalidBinding(
                "expected absolute helper path and DRM render minor".into(),
            ));
        }
        Client::start(worker, kfd_index, render_minor)
            .map(Self)
            .map_err(map_io)
    }

    /// Run 1..=100 ordered dispatches. Each invocation binds disjoint x and y allocations.
    /// Unsupported objects leave the caller's output unchanged.
    pub fn dispatch(
        &mut self,
        artifact: &AmdArtifact,
        x: &[u32],
        y: &mut [u32],
        count: u32,
    ) -> Result<(), Error> {
        check(artifact, x.len(), y.len(), count)?;
        self.0
            .execute(artifact.hsaco_bytes(), x, y, count)
            .map_err(map_io)
    }

    /// Drain the worker and report any cleanup failure.
    pub fn close(self) -> Result<(), Error> {
        self.0.finish().map_err(map_io)
    }
}

fn map_io(err: std::io::Error) -> Error {
    match err.kind() {
        std::io::ErrorKind::Unsupported => Error::Unsupported(err.to_string()),
        std::io::ErrorKind::InvalidInput => Error::InvalidBinding(err.to_string()),
        _ => Error::Execution(format!("KFD worker: {err}")),
    }
}

fn check(artifact: &AmdArtifact, x: usize, y: usize, count: u32) -> Result<(), Error> {
    let c = artifact.contract();
    if artifact.target() != AmdTarget::mi350x()
        || c.block_x != 128
        || c.abi != amd_codegen::AbiLayout::two_u32_buffers()
    {
        return Err(Error::Unsupported(
            "KFD requires gfx950, block 128, two u32 buffers".into(),
        ));
    }
    if x == 0
        || x != y
        || x > super::client::MAX_WORDS
        || c.grid_for_u32(x, 256).is_err()
        || !(1..=100).contains(&count)
    {
        return Err(Error::InvalidBinding(
            "KFD requires equal complete blocks and 1..=100 launches".into(),
        ));
    }
    Ok(())
}

#[test]
fn rejects_unqualified_launches_before_io() {
    let a = amd_codegen::compile_copy_u32(AmdTarget::mi350x(), 128).expect("copy");
    assert!(check(&a, 128, 128, 100).is_ok());
    for (x, y, n) in [
        (0, 0, 1),
        (129, 129, 1),
        (128, 256, 1),
        (128, 128, 0),
        (128, 128, 101),
        (1 << 25, 1 << 25, 1),
    ] {
        assert!(check(&a, x, y, n).is_err());
    }
    let old = amd_codegen::compile_copy_u32(AmdTarget::mi300x(), 128).expect("copy");
    assert!(check(&old, 128, 128, 1).is_err());
}

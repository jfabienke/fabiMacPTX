// SPDX-License-Identifier: MIT OR Apache-2.0
// Shared by kir-runtime and the hardware qualification client.
use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};

pub(crate) const MAX_WORDS: usize = 1 << 24;
pub(crate) const MAX_IMAGE: usize = 65536;
pub(crate) const READY: &[u8; 8] = b"KIRKFD01";

pub(crate) struct Client {
    child: Child,
    failed: bool,
}

impl Client {
    pub(crate) fn start(exe: &Path, index: usize, minor: u32) -> io::Result<Self> {
        let child = Command::new(exe)
            .args(["agent", "serve"])
            .env("KIR_LIVE_GFX950", "1")
            .env("CUDA_VISIBLE_DEVICES", index.to_string())
            .env("KIR_RENDER_MINOR", minor.to_string())
            .env("AMDA_WATCHDOG_MS", "5000")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .spawn()?;
        let mut client = Self {
            child,
            failed: true,
        };
        let mut hello = [0; 8];
        client
            .child
            .stdout
            .as_mut()
            .ok_or_else(|| io::Error::other("missing KFD stdout"))?
            .read_exact(&mut hello)?;
        if &hello != READY {
            return Err(io::Error::other("incompatible KFD helper"));
        }
        client.failed = false;
        Ok(client)
    }

    pub(crate) fn execute(
        &mut self,
        image: &[u8],
        x: &[u32],
        y: &mut [u32],
        count: u32,
    ) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("KFD session unavailable"));
        }
        if image.is_empty()
            || image.len() > MAX_IMAGE
            || x.len() != y.len()
            || x.is_empty()
            || x.len() > MAX_WORDS
            || !x.len().is_multiple_of(128)
            || !(1..=100).contains(&count)
        {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "invalid KFD launch",
            ));
        }
        // Any partial exchange retires the session. Publish y only after a complete response.
        self.failed = true;
        let writer = self
            .child
            .stdin
            .as_mut()
            .ok_or_else(|| io::Error::other("missing KFD stdin"))?;
        for field in [image.len() as u32, x.len() as u32, count] {
            writer.write_all(&field.to_le_bytes())?;
        }
        writer.write_all(image)?;
        let mut chunk = [0; 16384];
        for words in [x, &*y] {
            for part in words.chunks(chunk.len() / 4) {
                for (word, slot) in part.iter().zip(chunk.as_chunks_mut::<4>().0) {
                    *slot = word.to_le_bytes();
                }
                writer.write_all(&chunk[..part.len() * 4])?;
            }
        }
        writer.flush()?;
        let reader = self
            .child
            .stdout
            .as_mut()
            .ok_or_else(|| io::Error::other("missing KFD stdout"))?;
        let mut status = [0; 1];
        reader.read_exact(&mut status)?;
        if status[0] == 1 {
            self.failed = false;
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "HSACO outside qualified KFD set",
            ));
        }
        if status[0] != 0 {
            return Err(io::Error::other("KFD dispatch failed"));
        }
        let mut bytes = vec![0; y.len() * 4];
        reader.read_exact(&mut bytes)?;
        for (out, v) in y.iter_mut().zip(bytes.as_chunks::<4>().0) {
            *out = u32::from_le_bytes(*v);
        }
        self.failed = false;
        Ok(())
    }

    pub(crate) fn finish(mut self) -> io::Result<()> {
        self.child.stdin.take();
        if self.child.wait()?.success() && !self.failed {
            Ok(())
        } else {
            Err(io::Error::other("KFD worker failed"))
        }
    }
}

impl Drop for Client {
    fn drop(&mut self) {
        self.child.stdin.take();
        if self.failed {
            let _ = self.child.kill();
        }
        let _ = self.child.wait();
    }
}

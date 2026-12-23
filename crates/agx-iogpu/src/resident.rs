//! Exact-input replay. Only a request token crosses the channel on a repeat.
//! The worker owns the mapping. A read-only borrow excludes new submissions.
use crate::transport::TransportError;
use std::ops::Range;
use std::sync::Arc;

// Keep small transfers on the caller. For large ones the full verification
// scans would otherwise be limited to a single core's memory bandwidth.
const PARALLEL_MIN: usize = 2 * 1024 * 1024;
const COPY_MIN: usize = 4 * 1024 * 1024;
const VERIFY_MIN: usize = 640 * 1024;
const CHUNK: usize = 384 * 1024;
const LARGE_CHUNK: usize = 1024 * 1024;

#[cfg(target_os = "macos")]
fn apply<T: Send>(tasks: &mut [T], run: fn(&mut T)) {
    use std::ffi::c_void;
    struct Context<T> {
        tasks: *mut T,
        run: fn(&mut T),
    }
    extern "C" fn invoke<T: Send>(context: *mut c_void, index: usize) {
        // SAFETY: apply is synchronous and the context remains on its stack.
        let context = unsafe { &*context.cast::<Context<T>>() };
        // SAFETY: GCD invokes each index in 0..tasks.len() exactly once.
        // Only that invocation holds a reference to the corresponding task.
        let task = unsafe { &mut *context.tasks.wrapping_add(index) };
        (context.run)(task);
    }
    unsafe extern "C" {
        fn dispatch_apply_f(
            count: usize,
            queue: *mut c_void,
            context: *mut c_void,
            work: extern "C" fn(*mut c_void, usize),
        );
    }
    let mut context = Context {
        tasks: tasks.as_mut_ptr(),
        run,
    };
    // SAFETY: DISPATCH_APPLY_AUTO is null. All calls finish before return.
    // The task slice is exclusively borrowed and each element is Send.
    unsafe {
        dispatch_apply_f(
            tasks.len(),
            std::ptr::null_mut(),
            (&raw mut context).cast(),
            invoke::<T>,
        )
    };
}

#[cfg(not(target_os = "macos"))]
fn apply<T: Send>(tasks: &mut [T], run: fn(&mut T)) {
    tasks.iter_mut().for_each(run);
}

/// Exact match including the last partial chunk, padding and unchanged inputs.
pub fn matches_bytes(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() || a.len() < PARALLEL_MIN {
        return a == b;
    }
    let mut tasks: Vec<_> = a
        .chunks(CHUNK)
        .zip(b.chunks(CHUNK))
        .map(|(x, y)| (x, y, false))
        .collect();
    apply(&mut tasks, |(x, y, equal)| *equal = x == y);
    tasks.iter().all(|t| t.2)
}

fn copy_bytes(src: &[u8], dst: &mut [u8]) {
    if src.len() < COPY_MIN {
        dst.copy_from_slice(src);
        return;
    }
    let mut tasks: Vec<_> = src.chunks(CHUNK).zip(dst.chunks_mut(CHUNK)).collect();
    apply(&mut tasks, |(s, d)| d.copy_from_slice(s));
}

// Consecutive runs partition the complete output. Unchanged runs borrow
// their reference bytes from the immutable, already qualified input.
struct Run {
    range: Range<usize>,
    changed: Option<Box<[u8]>>,
}

struct Snapshot {
    len: usize,
    chunk: usize,
    runs: Vec<Run>,
    resets: Vec<Reset>,
    copied: usize,
    filled: usize,
}

// Only mapped dispatches specialize restoration. A matching prefix and
// suffix need no writes. A proven repeated input word can be reconstructed
// in the mapping without streaming the original bytes from the host.
struct Reset {
    range: Range<usize>,
    word: Option<[u8; 4]>,
}

impl Reset {
    fn plan(range: Range<usize>, initial: &[u8], output: &[u8], mapped: bool) -> Self {
        if mapped && range.len().is_multiple_of(4) {
            let src = initial[range.clone()].as_chunks::<4>().0;
            let dst = output[range.clone()].as_chunks::<4>().0;
            let mut pairs = src.iter().zip(dst);
            if let Some(first) = pairs.position(|(a, b)| a != b) {
                let last = src.len() - pairs.rev().take_while(|(a, b)| a == b).count();
                let word = src[first];
                if src[first..last].iter().all(|w| *w == word) {
                    return Self {
                        range: range.start + first * 4..range.start + last * 4,
                        word: Some(word),
                    };
                }
            }
        }
        Self { range, word: None }
    }
}

fn reset_bytes(src: &[u8], dst: &mut [u8], word: Option<[u8; 4]>) {
    if let Some(pattern) = word {
        // Both the planned fill and the parallel chunk size are whole words.
        dst.as_chunks_mut::<4>().0.fill(pattern);
    } else {
        copy_bytes(src, dst);
    }
}

// Group a single health read with work on disjoint ranges of the idle
// mapping. apply joins all tasks before either submit or publication.
enum Task<'a, F> {
    Health(Option<F>, Result<(), TransportError>),
    Compare(&'a [u8], &'a [u8], bool),
    Restore(&'a [u8], &'a mut [u8], Option<[u8; 4]>),
}

impl<F: FnOnce() -> Result<(), TransportError> + Send> Task<'_, F> {
    fn run(
        health: F,
        bytes: usize,
        chunk: usize,
        parts: impl Iterator<Item = Self>,
    ) -> Result<(), TransportError> {
        let mut tasks = Vec::with_capacity(1 + bytes.div_ceil(chunk));
        tasks.push(Self::Health(
            Some(health),
            Err(TransportError::CommandFailed(
                "missing resident health check",
            )),
        ));
        tasks.extend(parts);
        apply(&mut tasks, |task| match task {
            Self::Health(check, result) => {
                if let Some(read) = check.take() {
                    *result = read();
                }
            }
            Self::Compare(a, b, equal) => *equal = a == b,
            Self::Restore(src, dst, word) => reset_bytes(src, dst, *word),
        });
        for task in tasks {
            match task {
                Self::Health(_, result) => result?,
                Self::Compare(_, _, false) => {
                    return Err(TransportError::VerificationFailed(
                        "resident output changed".into(),
                    ));
                }
                _ => {}
            }
        }
        Ok(())
    }
}

// The same comparison schedule covers the first command's peer outputs
// and the retained reference runs on subsequent commands. The health task
// must join even if one of the comparisons fails.
fn check_regions<'a>(
    mut parts: impl Iterator<Item = (&'a [u8], &'a [u8])>,
    bytes: usize,
    chunk: usize,
    health: impl FnOnce() -> Result<(), TransportError> + Send,
) -> Result<(), TransportError> {
    if bytes >= VERIFY_MIN {
        return Task::run(
            health,
            bytes,
            chunk,
            parts
                .flat_map(|(a, b)| a.chunks(chunk).zip(b.chunks(chunk)))
                .map(|(a, b)| Task::Compare(a, b, false)),
        );
    }
    health()?;
    if !parts.all(|(a, b)| a == b) {
        return Err(TransportError::VerificationFailed(
            "resident output changed".into(),
        ));
    }
    Ok(())
}

impl Snapshot {
    #[cfg(test)]
    fn capture(initial: &[u8], output: &[u8], mapped: bool) -> Self {
        Self::capture_output(initial, output, mapped, 0)
    }

    fn capture_output(initial: &[u8], output: &[u8], mapped: bool, input_len: usize) -> Self {
        const PAGE: usize = 4096;
        assert_eq!(initial.len(), output.len());
        let mut runs = Vec::new();
        let mut pages = initial.chunks(PAGE).zip(output.chunks(PAGE)).peekable();
        let mut start = 0;
        while let Some((a, b)) = pages.next() {
            let changed = a != b;
            let mut end = start + a.len();
            while let Some((next, _)) = pages.next_if(|(x, y)| (x != y) == changed) {
                end += next.len();
            }
            runs.push(Run {
                range: start..end,
                changed: changed.then(|| output[start..end].into()),
            });
            start = end;
        }
        let resets: Vec<_> = runs
            .iter()
            .filter(|r| r.changed.is_some())
            .map(|r| Reset::plan(r.range.clone(), initial, output, mapped))
            .collect();
        Self {
            len: initial.len(),
            // Amortize dispatch_apply overhead on large mapped arenas.
            chunk: if mapped && initial.len() + input_len >= PARALLEL_MIN {
                LARGE_CHUNK
            } else {
                CHUNK
            },
            copied: resets
                .iter()
                .filter(|r| r.word.is_none())
                .map(|r| r.range.len())
                .sum(),
            filled: resets
                .iter()
                .filter(|r| r.word.is_some())
                .map(|r| r.range.len())
                .sum(),
            runs,
            resets,
        }
    }

    #[cfg(test)]
    fn verify(
        &self,
        initial: &[u8],
        output: &[u8],
        health: impl FnOnce() -> Result<(), TransportError> + Send,
    ) -> Result<(), TransportError> {
        self.verify_regions(initial, output, self.len, (&[], &[]), health)
    }

    fn verify_regions(
        &self,
        initial: &[u8],
        output: &[u8],
        stride: usize,
        inputs: (&[u8], &[u8]),
        health: impl FnOnce() -> Result<(), TransportError> + Send,
    ) -> Result<(), TransportError> {
        // Check the completed command's health alongside large readback scans.
        // No publication is possible until both checks finish.
        if inputs.0.len() != inputs.1.len()
            || output.is_empty()
            || stride == 0
            || !output.len().is_multiple_of(stride)
            || stride < self.len
            || initial.len() != self.len
        {
            health()?;
            return Err(TransportError::VerificationFailed(
                "resident arena length changed".into(),
            ));
        }
        let parts = std::iter::once(inputs).chain(output.chunks(stride).flat_map(|slot| {
            self.runs.iter().map(move |run| {
                let expected = run
                    .changed
                    .as_deref()
                    .unwrap_or(&initial[run.range.clone()]);
                (&slot[run.range.clone()], expected)
            })
        }));
        let bytes = self.len * (output.len() / stride) + inputs.0.len();
        check_regions(parts, bytes, self.chunk, health)
    }

    // Each slot has a separate guarded output but the same verified reset plan.
    // Split the idle allocation into disjoint destinations before parallel work.
    fn restore_slots(
        &self,
        initial: &[u8],
        mapped: &mut [u8],
        stride: usize,
        prepared: bool,
        health: impl FnOnce() -> Result<(), TransportError> + Send,
    ) -> Result<usize, TransportError> {
        let count = mapped.len() / stride;
        let written = (self.copied + self.filled) * count;
        let parts = mapped
            .chunks_exact_mut(stride)
            .flat_map(|slot| self.destinations(initial, slot));
        if prepared || written < VERIFY_MIN {
            health()?;
            for (src, dst, word) in parts {
                reset_bytes(src, dst, word);
            }
        } else {
            // Keep multiple workers for restores below two large chunks.
            let chunk = if written < PARALLEL_MIN {
                CHUNK
            } else {
                self.chunk
            };
            Task::run(
                health,
                written,
                chunk,
                parts.flat_map(move |(src, dst, word)| {
                    src.chunks(chunk)
                        .zip(dst.chunks_mut(chunk))
                        .map(move |(src, dst)| Task::Restore(src, dst, word))
                }),
            )?;
        }
        Ok(self.copied * count)
    }

    fn destinations<'a>(
        &'a self,
        initial: &'a [u8],
        mut tail: &'a mut [u8],
    ) -> impl Iterator<Item = (&'a [u8], &'a mut [u8], Option<[u8; 4]>)> {
        let mut cursor = 0;
        self.resets.iter().map(move |reset| {
            let range = reset.range.clone();
            let (_, start) = std::mem::take(&mut tail).split_at_mut(range.start - cursor);
            let (dst, rest) = start.split_at_mut(range.len());
            tail = rest;
            cursor = range.end;
            (&initial[range], dst, reset.word)
        })
    }

    #[cfg(test)]
    fn restore(
        &self,
        initial: &[u8],
        mapped: &mut [u8],
        prepared: bool,
        health: impl FnOnce() -> Result<(), TransportError> + Send,
    ) -> Result<usize, TransportError> {
        self.restore_slots(initial, mapped, mapped.len(), prepared, health)
    }
}

/// Issued only after a fresh dispatch, a full readback check and both health checks.
pub struct Completion {
    snapshot: Arc<Snapshot>,
    /// The last verified command, excluding any intervening CPU waits.
    pub interval_ns: (u64, u64),
    /// Logical dispatches. GPU time counts each physical command interval once.
    pub dispatches: usize,
    pub gpu_ns: u64,
    /// Bytes copied from the original input, excluding guards and controls.
    pub uploaded: usize,
    /// Original input bytes regenerated in the mapping using a repeated word.
    pub filled: usize,
}

impl Completion {
    /// Publish only after the caller has matched the entire original input.
    /// No bytes are written if the destination has the wrong length.
    pub fn publish(&self, arena: &mut [u8]) -> Result<usize, TransportError> {
        if arena.len() != self.snapshot.len {
            return Err(TransportError::VerificationFailed(
                "resident destination length changed".into(),
            ));
        }
        let mut copied = 0;
        for run in &self.snapshot.runs {
            if let Some(bytes) = &run.changed {
                copy_bytes(bytes, &mut arena[run.range.clone()]);
                copied += bytes.len();
            }
        }
        Ok(copied)
    }
}

mod live {
    use super::{Arc, Completion, Snapshot, TransportError};
    #[cfg(all(target_os = "macos", feature = "session-registry"))]
    use crate::transport::{LiveKernelInput, run_resident};
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::mpsc::{self, Receiver, Sender};
    mod pipeline;
    use pipeline::Pair;
    pub use pipeline::PipelineMode;

    #[derive(Clone, Copy)]
    enum Request {
        Prepare,
        Dispatch,
        Mapped(usize),
        Native(usize),
    }

    impl Request {
        fn count(self) -> usize {
            match self {
                Self::Mapped(n) | Self::Native(n) => n,
                _ => 1,
            }
        }
    }

    type Qualify = Box<dyn FnOnce(&[u8]) -> Result<(), TransportError>>;

    pub(crate) struct Stream {
        stop: Option<Arc<AtomicBool>>,
        qualify: std::cell::Cell<Option<Qualify>>,
        first: Request,
        request: Receiver<Request>,
        response: Sender<(Completion, usize)>,
    }

    pub struct ResidentSession {
        primary: Lane,
        pair: Option<Pair>,
        native_width: Option<usize>,
    }

    struct Lane {
        request: Option<Sender<Request>>,
        response: Receiver<(Completion, usize)>,
        worker: Option<std::thread::JoinHandle<Result<(), TransportError>>>,
    }

    #[cfg(all(target_os = "macos", feature = "session-registry"))]
    impl ResidentSession {
        /// Bind one immutable executable, launch and complete initial arena.
        pub fn new(
            job: LiveKernelInput,
            initial: Arc<[u8]>,
            qualify: impl FnOnce(&[u8]) -> Result<(), TransportError> + Send + 'static,
        ) -> Result<Self, TransportError> {
            Ok(Self {
                primary: Lane::start(job, initial, 0, qualify, None)?,
                native_width: None,
                pair: None,
            })
        }

        /// Require a compiler proof bound to this binary, geometry and layout
        /// before separating X/Y and the guarded Z tail. Only the tail is
        /// exposed after full verification. Report proof time separately.
        pub fn split(
            job: LiveKernelInput,
            tier1: &agx_codegen::AgxBinary,
            initial: Arc<[u8]>,
            prefix: usize,
            qualify: impl FnOnce(&[u8]) -> Result<(), TransportError> + Send + 'static,
        ) -> Result<(Self, std::time::Duration), TransportError> {
            let elapsed = Self::prove(&job, tier1, initial.len(), prefix)?;
            let primary = Lane::start(job, initial, prefix, qualify, None)?;
            Ok((
                Self {
                    primary,
                    native_width: None,
                    pair: None,
                },
                elapsed,
            ))
        }

        /// One fixed command with shared, proven read-only inputs and a
        /// distinct guarded Z for each launch. Each request runs the full group.
        pub fn native_batch(
            job: LiveKernelInput,
            tier1: &agx_codegen::AgxBinary,
            initial: Arc<[u8]>,
            prefix: usize,
            qualify: impl FnOnce(&[u8]) -> Result<(), TransportError> + Send + 'static,
            count: usize,
        ) -> Result<(Self, std::time::Duration), TransportError> {
            if !(2..=8).contains(&count) || job.grid[1..] != [1, 1] || job.block[1..] != [1, 1] {
                return Err(TransportError::PreSubmitRejected(
                    "expected 2..=8 identical 1D launches".into(),
                ));
            }
            let (mut session, proof) = Self::split(job, tier1, initial, prefix, qualify)?;
            session.native_width = Some(count);
            Ok((session, proof))
        }

        /// Two independent, guarded split mappings for exactly the same launch.
        /// The first multi-command request qualifies the second lane serially.
        pub fn pipeline(
            job: LiveKernelInput,
            tier1: &agx_codegen::AgxBinary,
            initial: Arc<[u8]>,
            prefix: usize,
            qualify: impl FnOnce(&[u8]) -> Result<(), TransportError> + Clone + Send + 'static,
            mode: PipelineMode,
        ) -> Result<(Self, std::time::Duration), TransportError> {
            let elapsed = Self::prove(&job, tier1, initial.len(), prefix)?;
            let stop = Arc::new(AtomicBool::new(false));
            let primary = Lane::start(
                job.clone(),
                initial.clone(),
                prefix,
                qualify.clone(),
                Some(stop.clone()),
            )?;
            let peer = Lane::start(job, initial, prefix, qualify, Some(stop.clone()))?;
            Ok((
                Self {
                    primary,
                    pair: Some(Pair::new(mode, peer, stop)),
                    native_width: None,
                },
                elapsed,
            ))
        }

        fn prove(
            job: &LiveKernelInput,
            tier1: &agx_codegen::AgxBinary,
            len: usize,
            prefix: usize,
        ) -> Result<std::time::Duration, TransportError> {
            let start = std::time::Instant::now();
            let [x, y, z] = crate::transport::validate_partition(
                &job.uniform_template,
                &job.rebase_offsets,
                len,
                prefix,
            )?;
            let bounds = agx_codegen::access::prove_xyz_access(
                tier1,
                &job.binary,
                &job.uniform_template,
                job.grid[0],
                job.block[0],
            )
            .ok_or_else(|| {
                TransportError::PreSubmitRejected("unproven split buffer access".into())
            })?;
            if !bounds.fits([x, y, z]) {
                return Err(TransportError::PreSubmitRejected(format!(
                    "split buffer access exceeds binding {bounds:?}"
                )));
            }
            Ok(start.elapsed())
        }
    }

    impl Lane {
        #[cfg(all(target_os = "macos", feature = "session-registry"))]
        fn start(
            job: LiveKernelInput,
            initial: Arc<[u8]>,
            prefix: usize,
            qualify: impl FnOnce(&[u8]) -> Result<(), TransportError> + Send + 'static,
            stop: Option<Arc<AtomicBool>>,
        ) -> Result<Self, TransportError> {
            let (request, receive) = mpsc::channel();
            let (respond, response) = mpsc::channel();
            let worker = std::thread::Builder::new()
                .name("kir-resident".into())
                .spawn(move || {
                    let Ok(first @ (Request::Dispatch | Request::Mapped(_) | Request::Native(_))) =
                        receive.recv()
                    else {
                        return Ok(());
                    };
                    let stream = Stream {
                        stop,
                        first,
                        qualify: std::cell::Cell::new(Some(Box::new(qualify))),
                        request: receive,
                        response: respond,
                    };
                    run_resident(&initial, job, &stream, prefix)
                })
                .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
            Ok(Self {
                request: Some(request),
                response,
                worker: Some(worker),
            })
        }
    }

    impl ResidentSession {
        /// Start restoring the previous result while the caller checks the
        /// input. Dropping the session cancels this without submitting work.
        pub fn prepare(&self) {
            if self.pair.is_none()
                && self.native_width.is_none()
                && let Some(request) = &self.primary.request
            {
                // A failed worker is joined by dispatch or close.
                let _ = request.send(Request::Prepare);
            }
        }

        pub fn dispatch(&mut self) -> Result<Completion, TransportError> {
            if self.pair.is_some() || self.native_width.is_some() {
                return Err(TransportError::PreSubmitRejected(
                    "a pipeline requires mapped dispatch".into(),
                ));
            }
            self.primary
                .submit(Request::Dispatch)
                .map(|(result, _)| result)
        }

        /// Read the verified arena in place. The borrow prevents prepare,
        /// resubmission and teardown until the caller finishes reading it.
        /// Each lane restores, gates, submits and verifies its own commands.
        /// Return the last logical result only after every lane passes.
        pub fn dispatch_mapped(
            &mut self,
            count: usize,
        ) -> Result<(Completion, &[u8]), TransportError> {
            if !(1..=128).contains(&count) {
                return Err(TransportError::PreSubmitRejected(
                    "expected 1..=128 mapped commands".into(),
                ));
            }
            let (result, addr) = if let Some(width) = self.native_width {
                if count != width {
                    return Err(TransportError::PreSubmitRejected(
                        "fixed native dispatch count changed".into(),
                    ));
                }
                self.primary.submit(Request::Native(width))?
            } else if let Some(pair) = &mut self.pair {
                match pair.run(&mut self.primary, count) {
                    Ok(reply) => reply,
                    Err(error) => {
                        return Err(pipeline::failure(error, self.close().err()));
                    }
                }
            } else {
                self.primary.submit(Request::Mapped(count))?
            };
            let base = std::ptr::with_exposed_provenance::<u8>(addr);
            // SAFETY: serve sends only completed and verified mappings, then
            // waits for a new request. Only this session holds the sender.
            // The exclusive borrow prevents sending requests or disconnecting
            // while this slice lives. The snapshot length excludes the guard.
            let bytes = unsafe { std::slice::from_raw_parts(base, result.snapshot.len) };
            Ok((result, bytes))
        }

        pub fn close(&mut self) -> Result<(), TransportError> {
            let peer = self.pair.as_mut().map_or(Ok(()), Pair::close);
            self.primary.close().and(peer)
        }
    }

    impl Lane {
        fn begin(&mut self, kind: Request) -> Result<(), TransportError> {
            if let Some(request) = &self.request
                && request.send(kind).is_ok()
            {
                return Ok(());
            }
            self.stopped()
        }

        fn stopped<T>(&mut self) -> Result<T, TransportError> {
            self.close()?;
            Err(TransportError::CompletionUncertain(
                "resident worker stopped".into(),
            ))
        }

        fn finish(&mut self) -> Result<(Completion, usize), TransportError> {
            self.response.recv().or_else(|_| self.stopped())
        }

        fn submit(&mut self, kind: Request) -> Result<(Completion, usize), TransportError> {
            self.begin(kind)?;
            self.finish()
        }

        fn close(&mut self) -> Result<(), TransportError> {
            self.request.take();
            if let Some(worker) = self.worker.take() {
                worker.join().map_err(|_| {
                    TransportError::CompletionUncertain("resident worker panicked".into())
                })??;
            }
            Ok(())
        }
    }

    impl Drop for Lane {
        fn drop(&mut self) {
            let _ = self.close();
        }
    }

    impl Drop for ResidentSession {
        fn drop(&mut self) {
            let _ = self.close();
        }
    }

    // Signal a paired worker before teardown, including on an unwind.
    struct CancelOnExit<'a>(Option<&'a AtomicBool>);
    impl Drop for CancelOnExit<'_> {
        fn drop(&mut self) {
            if let Some(stop) = self.0 {
                stop.store(true, Ordering::Release);
            }
        }
    }

    pub(crate) struct Mappings {
        pub output: *mut u8,
        pub stride: usize,
        pub inputs: Option<(*const u8, usize)>,
    }

    #[cfg(test)]
    impl From<*mut u8> for Mappings {
        fn from(output: *mut u8) -> Self {
            Self {
                output,
                stride: 0,
                inputs: None,
            }
        }
    }

    impl Stream {
        pub(crate) fn width(&self) -> usize {
            match self.first {
                Request::Native(n) => n,
                _ => 1,
            }
        }
        #[cfg(all(target_os = "macos", feature = "session-registry"))]
        pub(crate) fn large_mapped(&self, len: usize) -> bool {
            matches!(self.first, Request::Mapped(_) | Request::Native(_))
                && len >= super::PARALLEL_MIN
        }

        /// # Safety
        /// The worker exclusively owns initialized, disjoint mappings covering
        /// each region plus its own 16-byte guard. For a native group the
        /// output spans width fully initialized strides in one allocation.
        /// On success submit has waited for completion and issued its
        /// acquire fence. No other queue can submit to it.
        pub(crate) unsafe fn serve(
            &self,
            initial: &[u8],
            mappings: Mappings,
            mut submit: impl FnMut() -> Result<(u64, u64), TransportError>,
            health: impl Fn(bool) -> Result<(), TransportError> + Sync,
            guards: impl Fn(&[u8]) -> bool,
        ) -> Result<(), TransportError> {
            let _cancel = CancelOnExit(self.stop.as_deref());
            let base = mappings.output;
            let (inputs, initial) = initial.split_at(mappings.inputs.map_or(0, |(_, len)| len));
            let width = self.width();
            let stride = if width == 1 {
                initial.len() + 16
            } else {
                mappings.stride
            };
            let span = stride
                .checked_mul(width)
                .filter(|n| *n <= isize::MAX as usize)
                .ok_or_else(|| TransportError::PreSubmitRejected("invalid resident span".into()))?;
            if !(1..=8).contains(&width)
                || stride < initial.len() + 16
                || (width > 1 && inputs.is_empty())
            {
                return Err(TransportError::PreSubmitRejected(
                    "invalid resident slot layout".into(),
                ));
            }
            let mut reference: Option<Arc<Snapshot>> = None;
            let mut next = self.first;
            let mut last_end = 0;
            loop {
                if width > 1 && !matches!(next, Request::Native(n) if n == width) {
                    return Err(TransportError::PreSubmitRejected(
                        "native request changed".into(),
                    ));
                }
                let mut prepare_only = matches!(next, Request::Prepare);
                let mut uploaded = 0;
                let mut filled = 0;
                let mut gpu_ns = 0;
                let mut dispatches = 0;
                let result = loop {
                    filled += reference.as_ref().map_or(0, |s| s.filled) * width;
                    uploaded += if let Some(previous) = &reference {
                        // SAFETY: The prior command completed, and no slice or GPU
                        // reference is live across this exclusive restoration.
                        let mapped = unsafe { std::slice::from_raw_parts_mut(base, span) };
                        previous
                            .restore_slots(initial, mapped, stride, prepare_only, || health(true))?
                    } else {
                        health(true)?;
                        width * initial.len() + inputs.len()
                    };
                    if prepare_only {
                        let Ok(confirmed @ (Request::Dispatch | Request::Mapped(_))) =
                            self.request.recv()
                        else {
                            return Ok(());
                        };
                        next = confirmed;
                        prepare_only = false;
                    }
                    if self
                        .stop
                        .as_ref()
                        .is_some_and(|stop| stop.load(Ordering::Acquire))
                    {
                        return Err(TransportError::VerificationFailed(
                            pipeline::CANCELLED.into(),
                        ));
                    }
                    let interval_ns = submit()?;
                    if interval_ns.0 >= interval_ns.1 || interval_ns.0 < last_end {
                        health(false)?;
                        return Err(TransportError::VerificationFailed(
                            "invalid resident GPU interval".into(),
                        ));
                    }
                    // SAFETY: The command completed and the owned mapping includes
                    // all 16 guard bytes. The borrow ends before the next request.
                    let mapped = unsafe { std::slice::from_raw_parts(base, span) };
                    let prefix = mappings.inputs.map(|(ptr, len)| {
                        // SAFETY: Same completion fence and lifetime as the output.
                        // The allocation is distinct and includes its own guard.
                        unsafe { std::slice::from_raw_parts(ptr, len + 16) }
                    });
                    if !mapped
                        .chunks_exact(stride)
                        .all(|slot| guards(&slot[..initial.len() + 16]))
                        || prefix.is_some_and(|bytes| !guards(bytes))
                    {
                        health(false)?;
                        return Err(TransportError::VerificationFailed(
                            "resident guard check failed".into(),
                        ));
                    }
                    let observed = &prefix.unwrap_or_default()[..inputs.len()];
                    let output = &mapped[..initial.len()];
                    let snapshot = if let Some(previous) = &reference {
                        previous.verify_regions(
                            initial,
                            mapped,
                            stride,
                            (inputs, observed),
                            || health(false),
                        )?;
                        previous
                    } else {
                        // Compare shared inputs once and every peer to slot zero.
                        // Only the pinned digest below can qualify slot zero.
                        let peers = mapped
                            .chunks_exact(stride)
                            .skip(1)
                            .map(|slot| (output, &slot[..initial.len()]));
                        super::check_regions(
                            std::iter::once((inputs, observed)).chain(peers),
                            inputs.len() + (width - 1) * initial.len(),
                            super::CHUNK,
                            || health(false),
                        )?;
                        let qualify = self.qualify.take().ok_or(TransportError::CommandFailed(
                            "missing first readback check",
                        ))?;
                        qualify(output)?;
                        reference.insert(Arc::new(Snapshot::capture_output(
                            initial,
                            output,
                            matches!(self.first, Request::Mapped(_) | Request::Native(_)),
                            inputs.len(),
                        )))
                    };
                    last_end = interval_ns.1;
                    gpu_ns += interval_ns.1 - interval_ns.0;
                    dispatches += width;
                    if dispatches == next.count() {
                        break Completion {
                            snapshot: Arc::clone(snapshot),
                            interval_ns,
                            dispatches,
                            gpu_ns,
                            uploaded,
                            filled,
                        };
                    }
                };
                if self
                    .response
                    .send((
                        result,
                        base.wrapping_add((width - 1) * stride).expose_provenance(),
                    ))
                    .is_err()
                {
                    return Ok(());
                }
                let Ok(request) = self.request.recv() else {
                    return Ok(());
                };
                next = request;
            }
        }
    }

    #[test]
    fn mapped_slice_borrows_the_live_arena_but_excludes_guards() {
        let (send, request) = mpsc::channel();
        let (response, receive) = mpsc::channel();
        let worker = std::thread::spawn(move || {
            let first = request.recv().expect("first dispatch");
            let stream = Stream {
                stop: None,
                first,
                request,
                response,
                qualify: std::cell::Cell::new(Some(Box::new(|_| Ok(())))),
            };
            let initial = [7u8; 256];
            let mut storage = [7u8; 272];
            let base = storage.as_mut_ptr();
            let mut count = 0;
            let submit = || {
                // SAFETY: Only the mock owns the 272-byte mapping during submission.
                let bytes = unsafe { std::slice::from_raw_parts_mut(base, 272) };
                assert_eq!(&bytes[..256], &initial);
                bytes[64..128].fill(42);
                count += 1;
                Ok((count, count + 1))
            };
            // SAFETY: The initialized storage outlives serve, and the sole
            // sender is borrowed for the duration of each read.
            unsafe { stream.serve(&initial, base.into(), submit, |_| Ok(()), |_| true) }
        });
        let mut session = ResidentSession {
            native_width: None,
            primary: Lane {
                request: Some(send),
                response: receive,
                worker: Some(worker),
            },
            pair: None,
        };
        assert!(session.dispatch_mapped(0).is_err());
        assert!(session.dispatch_mapped(129).is_err());
        let (first, bytes) = session.dispatch_mapped(1).expect("first");
        assert_eq!(first.uploaded, 256);
        assert_eq!(bytes.len(), 256);
        assert_eq!(&bytes[64..128], &[42; 64]);
        let address = bytes.as_ptr().addr();
        let (last, bytes) = session.dispatch_mapped(128).expect("group");
        assert_eq!(address, bytes.as_ptr().addr());
        assert_eq!(
            (last.dispatches, last.uploaded, last.filled),
            (128, 0, 128 * 64)
        );
        assert_eq!(last.interval_ns, (129, 130));
        assert_eq!(&bytes[64..128], &[42; 64]);
        session.close().expect("release");
        assert!(session.dispatch_mapped(1).is_err());
    }

    #[test]
    fn separate_mappings_verify_both_guards_and_every_input() {
        for fault in [
            "none",
            "first",
            "input",
            "input guard",
            "output guard",
            "output",
        ] {
            let (send, request) = mpsc::channel();
            let (response, receive) = mpsc::channel();
            let stream = Stream {
                stop: None,
                first: Request::Mapped(1),
                request,
                response,
                qualify: std::cell::Cell::new(Some(Box::new(|output| {
                    assert_eq!(output, &[13u8; 64]);
                    Ok(())
                }))),
            };
            send.send(Request::Mapped(2)).expect("group");
            drop(send);
            let n = super::PARALLEL_MIN + 4;
            let initial = vec![7; n + 64];
            let mut prefix = vec![7u8; n + 16];
            let mut tail = [7u8; 80];
            let inputs = prefix.as_mut_ptr();
            let output = tail.as_mut_ptr();
            let mappings = Mappings {
                output,
                inputs: Some((inputs, n)),
                stride: 0,
            };
            let mut count = 0;
            let submit = || {
                count += 1;
                // SAFETY: Mock exclusively owns both initialized allocations during submit.
                let bytes = unsafe { std::slice::from_raw_parts_mut(output, 80) };
                // SAFETY: The mock owns the separate input plus its guard while submitting.
                let source = unsafe { std::slice::from_raw_parts_mut(inputs, n + 16) };
                assert_eq!(&bytes[..64], &[7; 64]);
                bytes[..64].fill(13);
                if fault == "first" {
                    source[0] = 9;
                }
                if count == 3 {
                    match fault {
                        "input" => source[n - 1] = 9,
                        "input guard" => source[n] = 9,
                        "output guard" => bytes[64] = 9,
                        "output" => bytes[0] = 9,
                        _ => {}
                    }
                }
                Ok((count, count + 1))
            };
            // SAFETY: Both guarded allocations outlive the synchronous mock.
            let result = unsafe {
                stream.serve(
                    &initial,
                    mappings,
                    submit,
                    |_| Ok(()),
                    |b| b[b.len() - 16..] == [7; 16],
                )
            };
            assert_eq!(result.is_ok(), fault == "none");
            let replies = receive.try_iter().collect::<Vec<_>>();
            assert_eq!(
                replies.len(),
                match fault {
                    "first" => 0,
                    "none" => 2,
                    _ => 1,
                }
            );
            if fault == "none" {
                assert_eq!(replies[0].0.uploaded, n + 64);
                assert_eq!(replies[1].0.filled, 128);
                assert_eq!(replies[1].0.uploaded, 0);
            }
        }
    }

    #[test]
    fn native_group_checks_cold_and_warm_middle_slots_before_publication() {
        const STRIDE: usize = 512;
        for fault in [
            "none", "first", "middle", "guard", "inputs", "last", "interval",
        ] {
            let (send, request) = mpsc::channel();
            let (response, receive) = mpsc::channel();
            let stream = Stream {
                stop: None,
                first: Request::Native(4),
                request,
                response,
                qualify: std::cell::Cell::new(Some(Box::new(|output| {
                    assert_eq!(&output[4..12], &[42; 8]);
                    Ok(())
                }))),
            };
            send.send(Request::Native(4)).expect("repeat");
            drop(send);
            let initial = [7; 320];
            let mut outputs = [7u8; 4 * STRIDE];
            let mut inputs = [7u8; 80];
            let base = outputs.as_mut_ptr();
            let input = inputs.as_mut_ptr();
            let mappings = Mappings {
                output: base,
                stride: STRIDE,
                inputs: Some((input, 64)),
            };
            let mut calls = 0;
            let submit = || {
                // SAFETY: The synchronous mock has exclusive access during submit.
                let bytes = unsafe { std::slice::from_raw_parts_mut(base, 4 * STRIDE) };
                for slot in bytes.as_chunks_mut::<STRIDE>().0 {
                    assert_eq!(slot, &[7; STRIDE]);
                    slot[4..12].fill(42);
                }
                calls += 1;
                match (calls, fault) {
                    (1, "first") | (2, "middle") => bytes[STRIDE + 5] ^= 1,
                    (2, "last") => bytes[3 * STRIDE + 255] ^= 1,
                    (2, "guard") => bytes[2 * STRIDE + 271] ^= 1,
                    // SAFETY: The separate mock input is exclusively held during submit.
                    (2, "inputs") => unsafe { *input.wrapping_add(63) ^= 1 },
                    (2, "interval") => return Ok((10, 20)),
                    _ => {}
                }
                Ok((10 * calls, 10 * calls + 5))
            };
            // SAFETY: Both initialized allocations remain live until the worker returns.
            let result = unsafe {
                stream.serve(
                    &initial,
                    mappings,
                    submit,
                    |_| Ok(()),
                    |b| b[b.len() - 16..] == [7; 16],
                )
            };
            assert_eq!(result.is_ok(), fault == "none");
            assert_eq!(calls, if fault == "first" { 1 } else { 2 });
            let replies: Vec<_> = receive.try_iter().collect();
            assert_eq!(
                replies.len(),
                match fault {
                    "none" => 2,
                    "first" => 0,
                    _ => 1,
                }
            );
            for (i, (done, addr)) in replies.iter().enumerate() {
                assert_eq!((done.dispatches, done.gpu_ns), (4, 5));
                assert_eq!(
                    (done.uploaded, done.filled),
                    if i == 0 { (64 + 4 * 256, 0) } else { (0, 32) }
                );
                assert_eq!(*addr, base.wrapping_add(3 * STRIDE).addr());
            }
        }
    }

    #[test]
    fn mapped_group_checks_every_step_and_never_replies_with_a_partial_result() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for fault in ["none", "stale", "output", "guard", "health"] {
            let (send, request) = mpsc::channel();
            let (response, receive) = mpsc::channel();
            let stream = Stream {
                stop: None,
                first: Request::Mapped(1),
                request,
                response,
                qualify: std::cell::Cell::new(Some(Box::new(|_| Ok(())))),
            };
            send.send(Request::Mapped(4)).expect("group");
            drop(send);
            let initial = [7u8; 256];
            let mut storage = [7u8; 272];
            let base = storage.as_mut_ptr();
            let mut count = 0;
            let pre = AtomicUsize::new(0);
            let post = AtomicUsize::new(0);
            let health = |before: bool| {
                let counter = if before { &pre } else { &post };
                if counter.fetch_add(1, Ordering::Relaxed) == 2 && !before && fault == "health" {
                    return Err(TransportError::CommandFailed("mock recovery"));
                }
                Ok(())
            };
            let submit = || {
                // SAFETY: The synchronous mock exclusively owns the test
                // allocation and its 16 guard bytes for each simulated job.
                let bytes = unsafe { std::slice::from_raw_parts_mut(base, 272) };
                assert_eq!(&bytes[..256], &initial);
                bytes[8..24].fill(42);
                count += 1;
                if count == 3 {
                    match fault {
                        "output" => bytes[255] = 50,
                        "guard" => bytes[256] = 50,
                        "stale" => return Ok((20, 23)),
                        _ => {}
                    }
                }
                Ok((10 * count, 10 * count + 3))
            };
            // SAFETY: The initialized storage outlives the stream. No GPU is involved.
            let result =
                unsafe { stream.serve(&initial, base.into(), submit, health, |b| b[256] == 7) };
            assert_eq!(count, if fault == "none" { 5 } else { 3 });
            assert_eq!(pre.load(Ordering::Relaxed), count as usize);
            assert_eq!(post.load(Ordering::Relaxed), count as usize);
            let (first, addr) = receive.try_recv().expect("initial");
            assert_eq!(first.dispatches, 1);
            assert_eq!(result.is_ok(), fault == "none");
            if fault == "none" {
                let (group, end_addr) = receive.try_recv().expect("complete group");
                assert_eq!(addr, end_addr);
                assert_eq!((group.dispatches, group.gpu_ns), (4, 12));
                assert_eq!((group.uploaded, group.filled), (0, 64));
                assert_eq!(group.interval_ns, (50, 53));
            }
            assert!(receive.try_recv().is_err());
        }
    }

    #[test]
    fn failed_preflight_blocks_a_captured_repeat_after_large_restoration() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let (send, request) = mpsc::channel();
        let (response, receive) = mpsc::channel();
        let stream = Stream {
            stop: None,
            first: Request::Mapped(1),
            request,
            response,
            qualify: std::cell::Cell::new(Some(Box::new(|_| Ok(())))),
        };
        send.send(Request::Mapped(1)).expect("mapped repeat");
        drop(send);
        let initial = vec![0; super::VERIFY_MIN + 17];
        let mut storage = vec![0; initial.len() + 16];
        let base = storage.as_mut_ptr();
        let checks = AtomicUsize::new(0);
        let mut submissions = 0;
        let submit = || {
            submissions += 1;
            // SAFETY: The mock owns the arena exclusively during submit.
            unsafe { base.write_bytes(1, initial.len()) };
            Ok((1, 2))
        };
        let health = |before| {
            if before && checks.fetch_add(1, Ordering::Relaxed) != 0 {
                return Err(TransportError::CommandFailed("mock recovery"));
            }
            Ok(())
        };
        // SAFETY: storage outlives the stream, includes all guard bytes
        // and is touched only by the synchronous mock and the worker.
        let result = unsafe { stream.serve(&initial, base.into(), submit, health, |_| true) };
        assert_eq!(result, Err(TransportError::CommandFailed("mock recovery")));
        assert_eq!(checks.load(Ordering::Relaxed), 2);
        assert_eq!(submissions, 1);
        assert!(receive.try_recv().is_ok());
        assert!(receive.try_recv().is_err());
    }

    #[test]
    fn replay_requires_confirmation_and_never_publishes_an_invalid_completion() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        for fault in ["digest", "cancel", "guard", "other page", "health", "none"] {
            let (send, request) = mpsc::channel();
            let (response, receive) = mpsc::channel();
            let stream = Stream {
                stop: None,
                first: Request::Dispatch,
                request,
                response,
                qualify: std::cell::Cell::new(Some(Box::new(move |output| {
                    assert_eq!(output.len(), 8193);
                    assert_eq!(output[4100], 77);
                    if fault == "digest" {
                        return Err(TransportError::VerificationFailed("digest".into()));
                    }
                    Ok(())
                }))),
            };
            send.send(Request::Prepare).expect("prepare");
            if fault != "cancel" {
                send.send(Request::Dispatch).expect("confirm");
            }
            drop(send);
            let initial = vec![0; 8193];
            let mut storage = vec![0; initial.len() + 16];
            let base = storage.as_mut_ptr();
            let mut count = 0;
            let checked = AtomicUsize::new(0);
            let submit = || {
                // SAFETY: Mock device only touches the owned test allocation
                // during submit, when serve holds no references to it.
                let bytes = unsafe { std::slice::from_raw_parts_mut(base, initial.len() + 16) };
                assert_eq!(&bytes[..initial.len()], &initial);
                count += 1;
                bytes[4100] = 77;
                if count == 2 {
                    match fault {
                        "guard" => bytes[initial.len()] = 42,
                        "other page" => bytes[1] = 42,
                        _ => {}
                    }
                }
                Ok((count, count + 1))
            };
            let health = |before: bool| {
                if !before && checked.fetch_add(1, Ordering::Relaxed) == 1 && fault == "health" {
                    return Err(TransportError::CommandFailed("mock recovery"));
                }
                Ok(())
            };
            // SAFETY: The mock owns the initialized arena and guards. submit
            // above finishes synchronously. No real device is involved.
            let result = unsafe {
                stream.serve(&initial, base.into(), submit, health, |b| {
                    b[initial.len()] == 0
                })
            };
            if fault == "digest" {
                assert!(result.is_err());
                assert_eq!(count, 1);
                assert!(receive.try_recv().is_err());
                continue;
            }
            assert_eq!(count, if fault == "cancel" { 1 } else { 2 });
            assert_eq!(count as usize, checked.load(Ordering::Relaxed));
            let (first, address) = receive.try_recv().expect("full first result");
            assert_eq!(address, base.addr());
            assert_eq!(first.uploaded, initial.len());
            let mut host = initial.clone();
            first.publish(&mut host).expect("publish");
            assert_eq!(host[4100], 77);
            assert_eq!(result.is_ok(), matches!(fault, "cancel" | "none"));
            if fault == "none" {
                let (second, next_address) = receive.try_recv().expect("confirmed dispatch");
                assert_eq!(address, next_address);
                assert_eq!(second.uploaded, 4096);
                assert_eq!(second.interval_ns, (2, 3));
            }
            assert!(receive.try_recv().is_err());
        }
    }
}

#[cfg(all(target_os = "macos", feature = "session-registry"))]
pub(crate) use live::{Mappings, Stream};
pub use live::{PipelineMode, ResidentSession};

#[cfg(test)]
mod tests {
    use super::{Arc, Completion, Snapshot};

    #[test]
    fn mapped_restoration_fills_only_verified_spans_and_copies_arbitrary_inputs() {
        for n in [
            64,
            super::VERIFY_MIN + 40,
            4 * super::CHUNK + 512,
            super::PARALLEL_MIN - 8192,
            super::PARALLEL_MIN + 40,
        ] {
            let mut initial = vec![3; n + 2 * 4096];
            initial[12..n].as_chunks_mut::<4>().0.fill([1, 2, 3, 4]);
            let mut output = initial.clone();
            output[13..n - 3].fill(5);
            output[32..36].copy_from_slice(&initial[32..36]);
            let snapshot = Snapshot::capture(&initial, &output, true);
            assert_eq!(
                snapshot.chunk,
                if initial.len() >= super::PARALLEL_MIN {
                    super::LARGE_CHUNK
                } else {
                    super::CHUNK
                }
            );
            snapshot
                .verify(&initial, &output, || Ok(()))
                .expect("verify");
            let mut corrupted = output.clone();
            *corrupted.last_mut().expect("tail") ^= 1;
            assert!(snapshot.verify(&initial, &corrupted, || Ok(())).is_err());
            let mut mapped = output.clone();
            assert_eq!(
                snapshot.restore(&initial, &mut mapped, false, || Ok(())),
                Ok(0)
            );
            assert_eq!(snapshot.filled, n - 12);
            assert_eq!(mapped, initial);
            initial[32] ^= 1;
            let snapshot = Snapshot::capture(&initial, &output, true);
            let mut mapped = output.clone();
            assert_eq!(snapshot.filled, 0);
            assert!(
                snapshot
                    .restore(&initial, &mut mapped, false, || Ok(()))
                    .expect("copy")
                    >= n
            );
            assert_eq!(mapped, initial);
        }
    }

    #[test]
    fn native_parallel_checks_cover_slot_tails_and_preserve_padding() {
        let n = super::VERIFY_MIN + 32;
        let stride = n + 96;
        let initial = vec![0; n];
        let mut output = initial.clone();
        output[4..n - 4].fill(42);
        let reference = Snapshot::capture(&initial, &output, true);
        let mut slots = vec![0xaa; 4 * stride];
        for slot in slots.chunks_mut(stride) {
            slot[..n].copy_from_slice(&output);
        }
        let check = |slots: &[u8]| {
            reference.verify_regions(&initial, slots, stride, (&[7], &[7]), || Ok(()))
        };
        check(&slots).expect("all slots");
        assert!(check(&slots[..slots.len() - 1]).is_err());
        slots[2 * stride - 1 - 96] ^= 1;
        assert!(check(&slots).is_err());
        slots[2 * stride - 1 - 96] ^= 1;
        assert!(
            reference
                .verify_regions(&initial, &slots, stride, (&[7], &[8]), || Ok(()))
                .is_err()
        );
        let resets = reference.restore_slots(&initial, &mut slots, stride, false, || Ok(()));
        assert_eq!(resets, Ok(0));
        for slot in slots.chunks(stride) {
            assert_eq!(slot[..n], initial);
            assert_eq!(slot[n..], [0xaa; 96]);
        }
    }

    #[test]
    fn large_sparse_restoration_preserves_gaps_and_checks_health_once() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        let n = super::VERIFY_MIN;
        let initial = vec![0; n * 2 + 19];
        let mut output = initial.clone();
        output[4096..n].fill(1);
        output[n + 4096..].fill(2);
        let saved = Snapshot::capture(&initial, &output, false);
        for prepared in [false, true] {
            let mut mapped = output.clone();
            mapped[0] = 3;
            mapped[n] = 4;
            let checks = AtomicUsize::new(0);
            let copied = saved.restore(&initial, &mut mapped, prepared, || {
                checks.fetch_add(1, Ordering::Relaxed);
                Ok(())
            });
            assert_eq!(copied, Ok(initial.len() - 8192));
            assert_eq!(checks.load(Ordering::Relaxed), 1);
            assert_eq!(mapped[0], 3);
            assert_eq!(mapped[n], 4);
            mapped[0] = 0;
            mapped[n] = 0;
            assert_eq!(mapped, initial);
        }
    }

    #[test]
    fn sparse_runs_cover_all_bytes_and_retain_only_changed_chunks() {
        let initial: Vec<_> = (0..2 * super::VERIFY_MIN + 73)
            .map(|i| (i % 251) as u8)
            .collect();
        let mut output = initial.clone();
        let last = output.len() - 1;
        for i in [0, 8192, 12288, last] {
            output[i] ^= 0x40;
        }
        let saved = Arc::new(Snapshot::capture(&initial, &output, false));
        let retained: usize = saved
            .runs
            .iter()
            .filter_map(|run| run.changed.as_deref())
            .map(<[u8]>::len)
            .sum();
        assert_eq!(retained, 3 * 4096 + 73);
        assert_eq!(saved.runs.len(), 5);
        saved
            .verify(&initial, &output, || Ok(()))
            .expect("all runs");
        for run in &saved.runs {
            for i in [run.range.start, run.range.end - 1] {
                output[i] ^= 1;
                assert!(saved.verify(&initial, &output, || Ok(())).is_err());
                output[i] ^= 1;
            }
        }
        let result = Completion {
            snapshot: saved,
            interval_ns: (1, 2),
            dispatches: 1,
            gpu_ns: 1,
            filled: 0,
            uploaded: retained,
        };
        let mut host = initial.clone();
        assert!(result.publish(&mut host[..last]).is_err());
        assert_eq!(host, initial);
        assert_eq!(result.publish(&mut host), Ok(retained));
        assert_eq!(host, output);
    }

    #[test]
    fn large_readbacks_require_both_health_and_the_complete_tail() {
        let initial = vec![1; super::VERIFY_MIN + 17];
        let mut output = initial.clone();
        let reference = Snapshot::capture(&initial, &output, false);
        reference
            .verify(&initial, &output, || Ok(()))
            .expect("all bytes");
        assert!(
            reference
                .verify(&initial, &output, || Err(
                    super::TransportError::CommandFailed("mock health")
                ))
                .is_err()
        );
        output[initial.len() - 1] = 0;
        assert!(reference.verify(&initial, &output, || Ok(())).is_err());
    }

    #[test]
    fn parallel_copy_and_comparison_cover_unaligned_tails() {
        let bytes: Vec<_> = (0..super::PARALLEL_MIN * 2 + 5)
            .map(|i| (i % 251) as u8)
            .collect();
        for n in [
            super::PARALLEL_MIN - 1,
            super::PARALLEL_MIN,
            bytes.len() - 1,
        ] {
            let src = &bytes[1..=n];
            let mut dst = vec![0; n + 2];
            super::copy_bytes(src, &mut dst[1..=n]);
            assert_eq!(dst[0], 0);
            assert_eq!(dst[n + 1], 0);
            assert_eq!(src, &dst[1..=n]);
            assert!(super::matches_bytes(src, &dst[1..=n]));
            assert!(!super::matches_bytes(src, &dst[1..n]));
            for i in [1, super::CHUNK, super::CHUNK + 1, n] {
                dst[i] ^= 1;
                assert!(!super::matches_bytes(src, &dst[1..=n]));
                dst[i] ^= 1;
            }
        }
    }

    #[test]
    fn resident_replay_restores_and_publishes_only_changed_runs() {
        let initial = vec![1; 16_387];
        for changes in [
            vec![],
            vec![0],
            vec![4096],
            vec![8191, 8192],
            vec![4097, 16386],
            vec![16386],
        ] {
            let mut output = initial.clone();
            for index in changes {
                output[index] = 2;
            }
            let snapshot = Arc::new(Snapshot::capture(&initial, &output, false));
            snapshot
                .verify(&initial, &output, || Ok(()))
                .expect("same result");
            let mut mapped = output.clone();
            let uploaded = snapshot
                .restore(&initial, &mut mapped, false, || Ok(()))
                .expect("restore");
            assert_eq!(mapped, initial);
            let result = Completion {
                snapshot,
                interval_ns: (1, 2),
                dispatches: 1,
                gpu_ns: 1,
                filled: 0,
                uploaded,
            };
            let mut host = initial.clone();
            assert_eq!(result.publish(&mut host), Ok(result.uploaded));
            assert_eq!(host, output);
            assert_eq!(result.interval_ns, (1, 2));
            if output[4097] == 2 {
                assert_eq!(uploaded, 4096 + 3);
            }
        }
    }

    #[test]
    fn changes_outside_the_dirty_ranges_also_invalidate_replay() {
        let initial = vec![0; 16_385];
        let mut output = initial.clone();
        output[8191..=8192].fill(42);
        let reference = Snapshot::capture(&initial, &output, false);
        assert_eq!(reference.runs.len(), 3);
        assert_eq!(reference.runs[1].range, 4096..12288);
        for i in [0, 4095, 8191, 8192, 12288, 16384] {
            let mut changed = output.clone();
            changed[i] ^= 1;
            assert!(reference.verify(&initial, &changed, || Ok(())).is_err());
        }
        assert!(
            reference
                .verify(&initial, &output[..16384], || Ok(()))
                .is_err()
        );
    }
}

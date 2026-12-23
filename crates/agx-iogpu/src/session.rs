//! A single executable's persistent queue and allocations stay on one worker.
//! Changing the compiled code, geometry, arguments or allocation size closes it.
use crate::transport::{LiveKernelInput, TransportError};

/// Readback and the actual GPU completion timestamps for one dispatch.
#[derive(Debug, Eq, PartialEq)]
pub struct Completion {
    pub output: Vec<u8>,
    pub interval_ns: (u64, u64),
}

#[derive(Default)]
pub struct LiveSession {
    #[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
    worker: Option<Worker>,
    #[cfg(all(target_os = "macos", feature = "session-registry"))]
    registry_health: bool,
}
impl LiveSession {
    /// Validate the OS and loaded drivers on opening each worker, then check
    /// the connected accelerator's recovery counter around every dispatch.
    #[cfg(all(target_os = "macos", feature = "session-registry"))]
    pub fn with_registry_health() -> Self {
        Self {
            worker: None,
            registry_health: true,
        }
    }

    /// Performs exactly one dispatch. Reuse requires an identical verified
    /// submission template. Only the contents of global memory may change.
    pub fn dispatch(
        &mut self,
        input: LiveKernelInput,
        data: Vec<u8>,
    ) -> Result<Vec<u8>, TransportError> {
        self.dispatch_timed(input, data).map(|result| result.output)
    }

    pub fn dispatch_timed(
        &mut self,
        input: LiveKernelInput,
        data: Vec<u8>,
    ) -> Result<Completion, TransportError> {
        #[cfg(all(target_os = "macos", feature = "live-iogpu-s3"))]
        {
            self.dispatch_with(input, data, crate::transport::run_session)
        }
        #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s3")))]
        {
            let _ = (input, data);
            Err(TransportError::DisarmedBuild)
        }
    }

    #[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
    fn dispatch_with(
        &mut self,
        input: LiveKernelInput,
        data: Vec<u8>,
        run: Runner,
    ) -> Result<Completion, TransportError> {
        if self
            .worker
            .as_ref()
            .is_some_and(|w| w.input != input || w.len != data.len())
        {
            self.close()?;
        }
        if self.worker.is_none() {
            self.worker = Some(Worker::start(
                input,
                data.len(),
                run,
                #[cfg(all(target_os = "macos", feature = "session-registry"))]
                self.registry_health,
            )?);
        }
        if let Some(worker) = &self.worker
            && worker.submit.send(data).is_ok()
            && let Ok(result) = worker.output.recv()
        {
            return Ok(result);
        }
        self.close()?;
        Err(TransportError::CompletionUncertain(
            "session stopped without output".into(),
        ))
    }

    pub fn close(&mut self) -> Result<(), TransportError> {
        #[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
        if let Some(worker) = self.worker.take() {
            drop(worker.submit);
            worker.thread.join().map_err(|_| {
                TransportError::CompletionUncertain("session worker panicked".into())
            })??;
        }
        Ok(())
    }
}
impl Drop for LiveSession {
    fn drop(&mut self) {
        let _ = self.close();
    }
}

#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
type Runner = fn(&[u8], &[LiveKernelInput], &Stream) -> Result<(), TransportError>;

#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
pub(crate) struct Stream {
    pub receive: std::sync::mpsc::Receiver<Vec<u8>>,
    pub respond: std::sync::mpsc::Sender<Completion>,
    #[cfg(all(target_os = "macos", feature = "session-registry"))]
    pub registry_health: bool,
}

#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
struct Worker {
    input: LiveKernelInput,
    len: usize,
    submit: std::sync::mpsc::Sender<Vec<u8>>,
    output: std::sync::mpsc::Receiver<Completion>,
    thread: std::thread::JoinHandle<Result<(), TransportError>>,
}

#[cfg(any(test, all(target_os = "macos", feature = "live-iogpu-s3")))]
impl Worker {
    fn start(
        input: LiveKernelInput,
        len: usize,
        run: Runner,
        #[cfg(all(target_os = "macos", feature = "session-registry"))] registry_health: bool,
    ) -> Result<Self, TransportError> {
        let (submit, receive) = std::sync::mpsc::channel();
        let (respond, output) = std::sync::mpsc::channel();
        let stream = Stream {
            receive,
            respond,
            #[cfg(all(target_os = "macos", feature = "session-registry"))]
            registry_health,
        };
        let kernel = input.clone();
        let thread = std::thread::Builder::new()
            .name("kir-g13".into())
            .spawn(move || {
                if let Ok(first) = stream.receive.recv() {
                    run(&first, &[kernel], &stream)?;
                }
                Ok(())
            })
            .map_err(|e| TransportError::PreSubmitRejected(e.to_string()))?;
        Ok(Self {
            input,
            len,
            submit,
            output,
            thread,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{Completion, LiveKernelInput, LiveSession, Stream, TransportError};
    use agx_codegen::SiliconBinary;
    fn input() -> LiveKernelInput {
        LiveKernelInput {
            id: "offline".into(),
            binary: SiliconBinary {
                requires_module_arena: false,
                scratch_stride: 0,
                cta_stride: 0,
                contains_trap: false,
                name: "offline".into(),
                code: vec![],
                usc_descriptor: [0; 23],
                reg_groups: 1,
                gpr_count: 1,
            },
            grid: [1; 3],
            block: [1; 3],
            module_arena: None,
            uniform_template: vec![0; 4],
            rebase_offsets: vec![],
        }
    }

    fn fake(first: &[u8], _: &[LiveKernelInput], stream: &Stream) -> Result<(), TransportError> {
        for (i, data) in std::iter::once(first.to_vec())
            .chain(stream.receive.iter())
            .enumerate()
        {
            if data[0] == 255 {
                return Err(TransportError::CompletionUncertain("mock".into()));
            }
            stream
                .respond
                .send(Completion {
                    output: vec![data[0], i as u8],
                    interval_ns: (10, 11 + i as u64),
                })
                .expect("receiver");
        }
        Ok(())
    }

    #[test]
    fn session_reuses_only_identical_submissions_and_propagates_errors() {
        let mut s = LiveSession::default();
        let mut k = input();
        for (data, expected) in [
            (vec![1], vec![1, 0]),
            (vec![7], vec![7, 1]),
            (vec![4, 5], vec![4, 0]),
        ] {
            let result = s
                .dispatch_with(k.clone(), data, fake)
                .expect("mock dispatch");
            assert_eq!(result.interval_ns, (10, 11 + u64::from(expected[1])));
            assert_eq!(result.output, expected);
        }
        k.uniform_template[0] = 1;
        assert_eq!(
            s.dispatch_with(k.clone(), vec![2, 3], fake)
                .map(|r| r.output),
            Ok(vec![2, 0])
        );
        assert_eq!(
            s.dispatch_with(k.clone(), vec![255, 0], fake),
            Err(TransportError::CompletionUncertain("mock".into()))
        );
        assert_eq!(
            s.dispatch_with(k, vec![4, 1], fake).map(|r| r.output),
            Ok(vec![4, 0])
        );
        s.close().expect("teardown");
    }

    #[cfg(not(all(target_os = "macos", feature = "live-iogpu-s3")))]
    #[test]
    fn offline_session_never_submits() {
        assert_eq!(
            LiveSession::default().dispatch(input(), vec![1]),
            Err(TransportError::DisarmedBuild)
        );
    }
}

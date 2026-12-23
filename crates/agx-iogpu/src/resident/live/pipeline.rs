//! Two disjoint resident queues. Only verified replies cross back to the
//! caller. The primary always owns the last logical result and its view.
use super::{Arc, AtomicBool, Completion, Lane, Ordering, Request, TransportError};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum PipelineMode {
    /// Restore the idle lane while its peer runs. Submissions stay serial.
    Prefetch,
    /// Two independent submissions per round, then join both checks.
    Overlap,
    /// One worker request per lane. Each lane advances at its own pace.
    Batch,
}

pub(super) struct Pair {
    mode: PipelineMode,
    peer: Lane,
    stop: Arc<AtomicBool>,
    ready: bool,
}

type Reply = (Completion, usize);

pub(super) const CANCELLED: &str = "resident peer stopped";

// A cancellation is a consequence of the other queue's error. Preserve
// the actual failure for the caller even when the cancelled worker exits first.
pub(super) fn failure(error: TransportError, other: Option<TransportError>) -> TransportError {
    match (&error, other) {
        (TransportError::VerificationFailed(reason), Some(cause)) if reason == CANCELLED => cause,
        _ => error,
    }
}

impl Pair {
    pub(super) fn new(mode: PipelineMode, peer: Lane, stop: Arc<AtomicBool>) -> Self {
        Self {
            mode,
            peer,
            stop,
            ready: false,
        }
    }

    pub(super) fn close(&mut self) -> Result<(), TransportError> {
        self.stop.store(true, Ordering::Release);
        self.peer.close()
    }

    pub(super) fn run(
        &mut self,
        primary: &mut Lane,
        count: usize,
    ) -> Result<Reply, TransportError> {
        if count == 1 {
            return primary.submit(Request::Mapped(1));
        }
        let mut totals = Totals::default();
        // Allocate and qualify the peer only when needed. Both first
        // launches must be verified before allowing any simultaneous work.
        if !self.ready {
            totals.add(self.peer.submit(Request::Mapped(1))?.0)?;
            let reply = primary.submit(Request::Mapped(count - 1))?;
            self.ready = true;
            return totals.finish(reply, count);
        }
        let last = match self.mode {
            PipelineMode::Prefetch => {
                for left in (2..=count).rev() {
                    let (current, next) = if left.is_multiple_of(2) {
                        (&mut self.peer, &mut *primary)
                    } else {
                        (&mut *primary, &mut self.peer)
                    };
                    next.begin(Request::Prepare)?;
                    totals.add(current.submit(Request::Mapped(1))?.0)?;
                }
                primary.submit(Request::Mapped(1))?
            }
            PipelineMode::Overlap => {
                if !count.is_multiple_of(2) {
                    totals.add(primary.submit(Request::Mapped(1))?.0)?;
                }
                for _ in 1..count / 2 {
                    let (completed, _) = self.both(primary, 1, 1, &mut totals)?;
                    totals.add(completed)?;
                }
                self.both(primary, 1, 1, &mut totals)?
            }
            PipelineMode::Batch => self.both(primary, count.div_ceil(2), count / 2, &mut totals)?,
        };
        totals.finish(last, count)
    }

    fn both(
        &mut self,
        primary: &mut Lane,
        first: usize,
        second: usize,
        totals: &mut Totals,
    ) -> Result<Reply, TransportError> {
        self.peer.begin(Request::Mapped(second))?;
        primary.begin(Request::Mapped(first))?;
        // Drain both workers even if one fails. No view is created here.
        let a = primary.finish();
        let b = self.peer.finish();
        match (a, b) {
            (Err(error), peer) => Err(failure(error, peer.err())),
            (Ok(reply), peer) => {
                totals.add(peer?.0)?;
                Ok(reply)
            }
        }
    }
}

#[derive(Default)]
struct Totals {
    dispatches: usize,
    uploaded: usize,
    filled: usize,
    gpu_ns: u64,
}

impl Totals {
    fn add(&mut self, result: Completion) -> Result<(), TransportError> {
        self.dispatches += result.dispatches;
        self.uploaded += result.uploaded;
        self.filled += result.filled;
        self.gpu_ns = self.gpu_ns.checked_add(result.gpu_ns).ok_or_else(|| {
            TransportError::VerificationFailed("pipeline interval overflow".into())
        })?;
        Ok(())
    }

    fn finish(self, (mut result, addr): Reply, count: usize) -> Result<Reply, TransportError> {
        result.dispatches += self.dispatches;
        if result.dispatches != count {
            return Err(TransportError::VerificationFailed(
                "missing pipeline completion".into(),
            ));
        }
        result.uploaded += self.uploaded;
        result.filled += self.filled;
        result.gpu_ns = result.gpu_ns.checked_add(self.gpu_ns).ok_or_else(|| {
            TransportError::VerificationFailed("pipeline interval overflow".into())
        })?;
        Ok((result, addr))
    }
}

#[cfg(test)]
mod tests {
    use super::super::{ResidentSession, Stream, TransportError};
    use super::{Arc, AtomicBool, Lane, Ordering, Pair, PipelineMode};
    use std::sync::{atomic::AtomicUsize, mpsc};

    struct Counts {
        submitted: AtomicUsize,
        checked: AtomicUsize,
    }

    fn lane(stop: Arc<AtomicBool>, fail: usize) -> (Lane, Arc<Counts>) {
        let (send, request) = mpsc::channel();
        let (response, receive) = mpsc::channel();
        let counts = Arc::new(Counts {
            submitted: AtomicUsize::new(0),
            checked: AtomicUsize::new(0),
        });
        let log = counts.clone();
        let worker = std::thread::spawn(move || {
            let Ok(first) = request.recv() else {
                return Ok(());
            };
            let stream = Stream {
                stop: Some(stop),
                first,
                request,
                response,
                qualify: std::cell::Cell::new(Some(Box::new(|output| {
                    if output[0] != 3 {
                        return Err(TransportError::CommandFailed("bad first output"));
                    }
                    Ok(())
                }))),
            };
            let mut storage = [0u8; 80];
            let base = storage.as_mut_ptr();
            let submit = || {
                let seq = log.submitted.fetch_add(1, Ordering::Relaxed) + 1;
                // SAFETY: Only this synchronous mock accesses the idle allocation.
                let mapped = unsafe { std::slice::from_raw_parts_mut(base, 80) };
                assert_eq!(mapped, &[0; 80]);
                mapped[..64].fill(if seq == fail { 5 } else { 3 });
                Ok((seq as u64 * 8, seq as u64 * 8 + 4))
            };
            let health = |before: bool| {
                if !before {
                    log.checked.fetch_add(1, Ordering::Relaxed);
                }
                Ok(())
            };
            // SAFETY: This worker owns the entire initialized mapping and guard.
            unsafe {
                stream.serve(&[0; 64], base.into(), submit, health, |v| {
                    v[64..] == [0; 16]
                })
            }
        });
        (
            Lane {
                request: Some(send),
                response: receive,
                worker: Some(worker),
            },
            counts,
        )
    }

    const MODES: [PipelineMode; 3] = [
        PipelineMode::Prefetch,
        PipelineMode::Overlap,
        PipelineMode::Batch,
    ];

    #[test]
    fn paired_work_is_issued_before_waiting_and_batches_use_two_requests() {
        use super::Request;
        use std::time::Duration;
        // Hold both replies to make issue order observable without timings.
        for mode in MODES {
            let channel = || {
                let (send, incoming) = mpsc::channel();
                let (reply, response) = mpsc::channel();
                (
                    Lane {
                        request: Some(send),
                        response,
                        worker: None,
                    },
                    incoming,
                    reply,
                )
            };
            let (mut primary, a, reply_a) = channel();
            let (peer, b, reply_b) = channel();
            let mut pair = Pair::new(mode, peer, Arc::new(AtomicBool::new(false)));
            pair.ready = true;
            let run = std::thread::spawn(move || pair.run(&mut primary, 8));
            let timeout = Duration::from_secs(2);
            let first = a.recv_timeout(timeout).expect("primary request");
            let second = b.recv_timeout(timeout).expect("peer request");
            match mode {
                PipelineMode::Prefetch => {
                    assert!(matches!(first, Request::Prepare));
                    assert!(matches!(second, Request::Mapped(1)));
                }
                PipelineMode::Overlap => {
                    assert!(matches!(first, Request::Mapped(1)));
                    assert!(matches!(second, Request::Mapped(1)));
                }
                PipelineMode::Batch => {
                    assert!(matches!(first, Request::Mapped(4)));
                    assert!(matches!(second, Request::Mapped(4)));
                }
            }
            drop((reply_a, reply_b));
            assert!(run.join().expect("drain").is_err());
        }
    }

    #[test]
    fn groups_count_real_work_and_keep_the_final_view_on_the_primary() {
        for mode in MODES {
            let stop = Arc::new(AtomicBool::new(false));
            let (primary, a) = lane(stop.clone(), 0);
            let (other, b) = lane(stop.clone(), 0);
            let mut session = ResidentSession {
                primary,
                native_width: None,
                pair: Some(Pair::new(mode, other, stop)),
            };
            assert!(session.dispatch_mapped(0).is_err());
            assert!(session.dispatch_mapped(129).is_err());
            assert!(session.dispatch().is_err());
            let mut total = 0;
            let mut addr = None;
            let mut end = 0;
            for count in [1, 2, 1, 3, 7, 8, 127, 128] {
                let (r, bytes) = session.dispatch_mapped(count).expect("group");
                let cold = usize::from(total < 3);
                total += count;
                assert_eq!(bytes, &[3; 64]);
                assert_eq!(*addr.get_or_insert(bytes.as_ptr()), bytes.as_ptr());
                assert_eq!(r.dispatches, count);
                assert_eq!(r.uploaded, 64 * cold);
                assert_eq!(r.filled, 64 * (count - cold));
                assert_eq!(r.gpu_ns, 4 * count as u64);
                assert!(r.interval_ns.0 > end);
                end = r.interval_ns.1;
                assert_eq!(
                    a.checked.load(Ordering::Relaxed) + b.checked.load(Ordering::Relaxed),
                    total
                );
            }
            assert!(b.checked.load(Ordering::Relaxed) > 100);
            session.close().expect("drain");
        }
    }

    #[test]
    fn either_failure_retires_both_workers_without_a_partial_view() {
        for mode in MODES {
            for (fail_a, fail_b) in [(0, 1), (3, 0), (0, 2)] {
                let stop = Arc::new(AtomicBool::new(false));
                let (primary, a) = lane(stop.clone(), fail_a);
                let (other, b) = lane(stop.clone(), fail_b);
                let mut session = ResidentSession {
                    primary,
                    native_width: None,
                    pair: Some(Pair::new(mode, other, stop.clone())),
                };
                session.dispatch_mapped(1).expect("first");
                if fail_b != 1 {
                    session.dispatch_mapped(2).expect("prime");
                }
                let error = session
                    .dispatch_mapped(8)
                    .err()
                    .expect("expected failed lane");
                assert_ne!(
                    error,
                    TransportError::VerificationFailed(super::CANCELLED.into())
                );
                assert!(stop.load(Ordering::Acquire));
                assert!(session.dispatch_mapped(1).is_err());
                for lane in [a, b] {
                    assert_eq!(
                        lane.submitted.load(Ordering::Relaxed),
                        lane.checked.load(Ordering::Relaxed)
                    );
                }
            }
        }
    }
}

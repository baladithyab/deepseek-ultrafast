//! The transport-independent core of the bridge: the event relay behind one `TokenStream` and the registry of
//! request slots behind one `Engine`.
//!
//! Nothing here depends on the GPU runtime or on Python, so it builds and is tested on any host. The engine side plugs
//! in through [`EventSource`]; the only production implementation sits next to the engine glue.
//!
//! # Slot lifetime
//!
//! A request id is *reserved* from the moment its job is queued until the native engine has dropped the job. The
//! signal is the job's `completion` watch: it never carries a value and closes exactly when the last sender inside the
//! job is dropped, whether or not anything still reads the event stream. A slot is *live* while that watch is open.
//! Consequences, all enforced in [`Registry`]:
//!
//! * a duplicate id is refused while the first request is live, and accepted once the engine has released it, with no
//!   explicit removal step that could remove a newer request that reused the id (a slot is only ever replaced after it
//!   reports released);
//! * "busy" for a cache reset means "some slot is live", which includes the engine's post-`Done` bookkeeping and a job
//!   whose stream the caller already dropped;
//! * a stream that is dropped or abandoned never frees a slot early.
//!
//! # Back-pressure
//!
//! The engine pushes events with a non-blocking `try_send` into a per-request bounded pipe, so a slow consumer never
//! stalls a rank thread. A full pipe is a stream failure ([`StreamError::Overflow`]), not a drop: the request is
//! cancelled and the consumer sees the error. The pipe is the only buffer between the engine and Python; there is no
//! second queue here.

use std::collections::HashMap;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use tokio::sync::{Mutex, watch};

/// Why a request ended, as the native engine reports it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FinishReason {
    Stop,
    Length,
    Cancelled,
}

impl FinishReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Cancelled => "cancelled",
        }
    }
}

/// One event of a request, in order: `Started` (absent if the request was cancelled before it ran), any number of
/// `Tokens`, then exactly one `Done`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEvent {
    Started { prompt_tokens: usize, cached_tokens: usize },
    Tokens(Vec<i32>),
    Done { finish: FinishReason, completion_tokens: usize },
}

/// The engine's bounded event pipe overflowed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Overflow;

/// The ways a stream can fail instead of finishing with `Done`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StreamError {
    /// The consumer fell behind the engine by more than the pipe's capacity. The request has been cancelled.
    Overflow,
    /// The engine dropped the request without a terminal event.
    Disconnected,
}

impl fmt::Display for StreamError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Overflow => "the generation event buffer overflowed because the consumer fell behind; the request was cancelled",
            Self::Disconnected => "the engine dropped the request without a terminal event",
        })
    }
}

impl std::error::Error for StreamError {}

pub type Recv<'a> = Pin<Box<dyn Future<Output = Result<Option<StreamEvent>, Overflow>> + Send + 'a>>;

/// Where a stream's events come from.
pub trait EventSource: Send + 'static {
    /// The next event; `Ok(None)` once every producer is gone. Must be cancel safe: the future is dropped whenever the
    /// awaiting Python task is cancelled, and a later call must not lose or repeat an event.
    fn recv(&mut self) -> Recv<'_>;
}

/// Whether the engine has dropped the job behind `completion` (all event senders gone). Monotonic.
pub fn is_released(completion: &watch::Receiver<()>) -> bool {
    completion.has_changed().is_err()
}

/// Resolves once the engine has dropped the job behind `completion`.
pub async fn released(mut completion: watch::Receiver<()>) {
    // The watch never carries a value, so `changed` only ever returns the closed error; the loop guards a spurious wake.
    while completion.changed().await.is_ok() {}
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Phase {
    /// Events may still arrive.
    Live,
    /// The stream is over (terminal event delivered or failure reported); the slot may still be held by the engine.
    Draining,
    /// The engine released the job and the end of stream was delivered.
    Closed,
}

struct State {
    source: Option<Box<dyn EventSource>>,
    phase: Phase,
}

/// The consumer side of one request.
///
/// `next_event` is the whole protocol: events in order, `Ok(None)` exactly once the stream is over **and** the engine
/// has released the job (so `None` is a release barrier: after it, the request id is reusable and a cache reset no
/// longer sees this request), an error at most once, and `Ok(None)` for every call after that. Dropping the relay
/// cancels the job.
pub struct Relay {
    state: Mutex<State>,
    cancel: Arc<AtomicBool>,
    completion: watch::Receiver<()>,
}

impl Relay {
    pub fn new(source: Box<dyn EventSource>, cancel: Arc<AtomicBool>, completion: watch::Receiver<()>) -> Self {
        Self { state: Mutex::new(State { source: Some(source), phase: Phase::Live }), cancel, completion }
    }

    /// Asks the engine to stop the request. Idempotent, never blocks, and harmless once the request has finished.
    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }

    /// Cancel safe: dropping the future between events loses nothing; a later call continues from the same point.
    pub async fn next_event(&self) -> Result<Option<StreamEvent>, StreamError> {
        let mut state = self.state.lock().await;
        match state.phase {
            Phase::Live => {
                let source = state.source.as_mut().expect("a live relay owns its source");
                let outcome = source.recv().await;
                match outcome {
                    Ok(Some(event)) => {
                        if matches!(event, StreamEvent::Done { .. }) {
                            Self::finish(&mut state);
                        }
                        Ok(Some(event))
                    }
                    Ok(None) => {
                        Self::finish(&mut state);
                        Err(StreamError::Disconnected)
                    }
                    Err(Overflow) => {
                        self.cancel();
                        Self::finish(&mut state);
                        Err(StreamError::Overflow)
                    }
                }
            }
            Phase::Draining => {
                released(self.completion.clone()).await;
                state.phase = Phase::Closed;
                Ok(None)
            }
            Phase::Closed => Ok(None),
        }
    }

    /// Frees whatever the pipe still buffers and refuses further events; the engine may keep running the job.
    fn finish(state: &mut State) {
        state.source = None;
        state.phase = Phase::Draining;
    }
}

impl Drop for Relay {
    fn drop(&mut self) {
        self.cancel();
    }
}

/// The handle `Registry` keeps for one queued request.
pub struct Slot {
    cancel: Arc<AtomicBool>,
    completion: watch::Receiver<()>,
}

impl Slot {
    pub fn new(cancel: Arc<AtomicBool>, completion: watch::Receiver<()>) -> Self {
        Self { cancel, completion }
    }

    fn live(&self) -> bool {
        !is_released(&self.completion)
    }

    fn cancel(&self) {
        self.cancel.store(true, Ordering::Release);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdmitError {
    /// The registry is closed.
    Closed,
    /// Another live request already holds the id.
    Duplicate,
}

impl fmt::Display for AdmitError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Closed => "the engine is closed",
            Self::Duplicate => "a request with this id is still active in the engine",
        })
    }
}

impl std::error::Error for AdmitError {}

/// Request id → slot. Callers serialize access (the engine keeps it behind one mutex next to the runtime), so that
/// "check the id, queue the job, insert the slot" and "check for live slots, reset the cache" are each atomic.
#[derive(Default)]
pub struct Registry {
    slots: HashMap<String, Slot>,
    closed: bool,
}

impl Registry {
    fn prune(&mut self) {
        self.slots.retain(|_, slot| slot.live());
    }

    /// Whether a new request may take `id`. Pairs with [`insert`](Self::insert) once the job is actually queued.
    pub fn check(&mut self, id: &str) -> Result<(), AdmitError> {
        if self.closed {
            return Err(AdmitError::Closed);
        }
        self.prune();
        if self.slots.contains_key(id) { Err(AdmitError::Duplicate) } else { Ok(()) }
    }

    /// Records a queued request. `check` must have accepted `id` under the same exclusive access.
    pub fn insert(&mut self, id: String, slot: Slot) {
        let previous = self.slots.insert(id, slot);
        debug_assert!(previous.is_none(), "insert follows a successful check");
    }

    /// Signals cancellation to the live request `id`; `false` if there is none (unknown or already released).
    pub fn cancel(&mut self, id: &str) -> bool {
        match self.slots.get(id) {
            Some(slot) if slot.live() => {
                slot.cancel();
                true
            }
            Some(_) => {
                self.slots.remove(id);
                false
            }
            None => false,
        }
    }

    /// The number of requests the engine still holds.
    pub fn live(&mut self) -> usize {
        self.prune();
        self.slots.len()
    }

    /// Refuses all further requests and cancels every live one. The slots stay until the engine releases them.
    pub fn close(&mut self) {
        self.closed = true;
        for slot in self.slots.values() {
            slot.cancel();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::VecDeque;
    use std::time::Duration;
    use tokio::sync::mpsc;
    use tokio::time::timeout;

    /// A scripted source: events are pushed through a channel, as the production pipe does.
    struct Scripted(mpsc::UnboundedReceiver<Result<StreamEvent, Overflow>>);

    impl EventSource for Scripted {
        fn recv(&mut self) -> Recv<'_> {
            Box::pin(async move {
                match self.0.recv().await {
                    Some(Ok(event)) => Ok(Some(event)),
                    Some(Err(overflow)) => Err(overflow),
                    None => Ok(None),
                }
            })
        }
    }

    struct Fixture {
        relay: Relay,
        events: mpsc::UnboundedSender<Result<StreamEvent, Overflow>>,
        cancel: Arc<AtomicBool>,
        /// Dropping it is the engine releasing the job.
        job: watch::Sender<()>,
    }

    fn fixture() -> Fixture {
        let (events, rx) = mpsc::unbounded_channel();
        let (job, completion) = watch::channel(());
        let cancel = Arc::new(AtomicBool::new(false));
        Fixture { relay: Relay::new(Box::new(Scripted(rx)), cancel.clone(), completion), events, cancel, job }
    }

    fn done(finish: FinishReason, completion_tokens: usize) -> StreamEvent {
        StreamEvent::Done { finish, completion_tokens }
    }

    const TICK: Duration = Duration::from_millis(50);

    #[tokio::test(start_paused = true)]
    async fn events_arrive_in_order_and_none_waits_for_the_engine_to_release_the_job() {
        let Fixture { relay, events, job, .. } = fixture();
        events.send(Ok(StreamEvent::Started { prompt_tokens: 4, cached_tokens: 0 })).unwrap();
        events.send(Ok(StreamEvent::Tokens(vec![7, 8]))).unwrap();
        events.send(Ok(done(FinishReason::Stop, 2))).unwrap();

        assert_eq!(relay.next_event().await, Ok(Some(StreamEvent::Started { prompt_tokens: 4, cached_tokens: 0 })));
        assert_eq!(relay.next_event().await, Ok(Some(StreamEvent::Tokens(vec![7, 8]))));
        assert_eq!(relay.next_event().await, Ok(Some(done(FinishReason::Stop, 2))));

        // `Done` is out, but the engine still holds the job (post-job bookkeeping): the end of stream must wait.
        assert!(timeout(TICK, relay.next_event()).await.is_err(), "None must not precede the release");
        drop(job);
        assert_eq!(relay.next_event().await, Ok(None));
        assert_eq!(relay.next_event().await, Ok(None));
    }

    #[tokio::test(start_paused = true)]
    async fn events_after_the_terminal_event_are_never_delivered() {
        let Fixture { relay, events, job, .. } = fixture();
        events.send(Ok(done(FinishReason::Length, 1))).unwrap();
        events.send(Ok(StreamEvent::Tokens(vec![9]))).unwrap();
        assert_eq!(relay.next_event().await, Ok(Some(done(FinishReason::Length, 1))));
        drop(job);
        assert_eq!(relay.next_event().await, Ok(None));
    }

    #[tokio::test(start_paused = true)]
    async fn a_disconnect_before_done_is_an_error_reported_once() {
        let Fixture { relay, events, job, .. } = fixture();
        events.send(Ok(StreamEvent::Tokens(vec![1]))).unwrap();
        drop(events);
        drop(job);
        assert_eq!(relay.next_event().await, Ok(Some(StreamEvent::Tokens(vec![1]))));
        assert_eq!(relay.next_event().await, Err(StreamError::Disconnected));
        assert_eq!(relay.next_event().await, Ok(None));
    }

    #[tokio::test(start_paused = true)]
    async fn overflow_cancels_the_job_and_the_stream_still_waits_for_its_release() {
        let Fixture { relay, events, cancel, job } = fixture();
        events.send(Err(Overflow)).unwrap();
        assert!(!cancel.load(Ordering::Acquire));
        assert_eq!(relay.next_event().await, Err(StreamError::Overflow));
        assert!(cancel.load(Ordering::Acquire), "an overflowed request must be cancelled");

        assert!(timeout(TICK, relay.next_event()).await.is_err(), "the job is still draining");
        drop(job);
        assert_eq!(relay.next_event().await, Ok(None));
    }

    #[tokio::test(start_paused = true)]
    async fn abandoning_a_pending_call_loses_no_event() {
        let Fixture { relay, events, job, .. } = fixture();
        // A Python task cancelled while waiting drops the future mid-await.
        assert!(timeout(TICK, relay.next_event()).await.is_err());
        events.send(Ok(StreamEvent::Tokens(vec![3]))).unwrap();
        events.send(Ok(done(FinishReason::Cancelled, 1))).unwrap();
        assert_eq!(relay.next_event().await, Ok(Some(StreamEvent::Tokens(vec![3]))));

        // Abandoned while draining as well.
        assert_eq!(relay.next_event().await, Ok(Some(done(FinishReason::Cancelled, 1))));
        assert!(timeout(TICK, relay.next_event()).await.is_err());
        drop(job);
        assert_eq!(relay.next_event().await, Ok(None));
    }

    #[tokio::test(start_paused = true)]
    async fn concurrent_readers_see_each_event_once() {
        let Fixture { relay, events, job, .. } = fixture();
        let relay = Arc::new(relay);
        let readers: Vec<_> = (0..3)
            .map(|_| {
                let relay = relay.clone();
                tokio::spawn(async move {
                    let mut seen = VecDeque::new();
                    while let Ok(Some(event)) = relay.next_event().await {
                        seen.push_back(event);
                    }
                    seen
                })
            })
            .collect();
        for token in 0..6 {
            events.send(Ok(StreamEvent::Tokens(vec![token]))).unwrap();
        }
        events.send(Ok(done(FinishReason::Length, 6))).unwrap();
        tokio::task::yield_now().await;
        drop(job);
        let mut all: Vec<StreamEvent> = Vec::new();
        for reader in readers {
            all.extend(reader.await.unwrap());
        }
        assert_eq!(all.len(), 7);
        let mut tokens: Vec<i32> = all.iter().filter_map(|e| if let StreamEvent::Tokens(t) = e { Some(t[0]) } else { None }).collect();
        tokens.sort_unstable();
        assert_eq!(tokens, [0, 1, 2, 3, 4, 5]);
        assert_eq!(all.iter().filter(|e| matches!(e, StreamEvent::Done { .. })).count(), 1);
    }

    #[test]
    fn dropping_the_relay_cancels_the_job() {
        let Fixture { relay, cancel, .. } = fixture();
        assert!(!cancel.load(Ordering::Acquire));
        relay.cancel();
        assert!(cancel.load(Ordering::Acquire));

        let Fixture { relay, cancel, .. } = fixture();
        drop(relay);
        assert!(cancel.load(Ordering::Acquire));
    }

    fn slot() -> (Slot, watch::Sender<()>, Arc<AtomicBool>) {
        let (job, completion) = watch::channel(());
        let cancel = Arc::new(AtomicBool::new(false));
        (Slot::new(cancel.clone(), completion), job, cancel)
    }

    #[test]
    fn an_id_is_reserved_until_the_engine_releases_the_job() {
        let mut registry = Registry::default();
        registry.check("a").unwrap();
        let (first, job, _) = slot();
        registry.insert("a".into(), first);
        assert_eq!(registry.check("a"), Err(AdmitError::Duplicate));
        registry.check("b").unwrap();
        assert_eq!(registry.live(), 1);

        drop(job);
        assert_eq!(registry.live(), 0);
        registry.check("a").unwrap();
    }

    #[test]
    fn a_reused_id_is_never_confused_with_its_predecessor() {
        let mut registry = Registry::default();
        let (old, old_job, old_cancel) = slot();
        registry.insert("a".into(), old);
        drop(old_job);

        registry.check("a").unwrap();
        let (new, new_job, new_cancel) = slot();
        registry.insert("a".into(), new);

        // Cancelling by id reaches the live successor only.
        assert!(registry.cancel("a"));
        assert!(new_cancel.load(Ordering::Acquire));
        assert!(!old_cancel.load(Ordering::Acquire));
        assert_eq!(registry.live(), 1);
        drop(new_job);
        assert!(!registry.cancel("a"));
        assert_eq!(registry.live(), 0);
    }

    #[test]
    fn cancel_reports_only_requests_the_engine_still_holds() {
        let mut registry = Registry::default();
        assert!(!registry.cancel("missing"));
        let (live, _job, cancel) = slot();
        registry.insert("a".into(), live);
        assert!(registry.cancel("a"));
        assert!(cancel.load(Ordering::Acquire));
    }

    #[test]
    fn close_refuses_new_ids_and_cancels_every_live_one() {
        let mut registry = Registry::default();
        let (a, _a_job, a_cancel) = slot();
        let (b, b_job, _) = slot();
        registry.insert("a".into(), a);
        registry.insert("b".into(), b);
        drop(b_job);

        registry.close();
        assert!(a_cancel.load(Ordering::Acquire));
        assert_eq!(registry.check("c"), Err(AdmitError::Closed));
        // A released slot is not busy, a live one still is, even after close.
        assert_eq!(registry.live(), 1);
    }
}

use std::{fmt, sync::{Arc, atomic::{AtomicBool, Ordering}}};

use tokio::sync::{mpsc, watch};

#[derive(Debug)]
pub enum Event {
    Started { prompt_tokens: usize, cached_tokens: usize },
    Tokens(Vec<i32>),
    Done { finish: Finish, completion_tokens: usize },
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Finish {
    Stop,
    Length,
    Cancelled,
}

#[derive(Clone)]
pub struct JobEvents(EventSink);

#[derive(Clone)]
enum EventSink {
    Unbounded(mpsc::UnboundedSender<Event>),
    Bounded(Arc<BoundedSink>),
}

struct BoundedSink {
    tx: mpsc::Sender<Event>,
    overflow: Arc<AtomicBool>,
    _completion: watch::Sender<()>,
}

impl From<mpsc::UnboundedSender<Event>> for JobEvents {
    fn from(tx: mpsc::UnboundedSender<Event>) -> Self {
        Self(EventSink::Unbounded(tx))
    }
}

impl JobEvents {
    /// A nonblocking event pipe. Overflow fails the request instead of stalling GPU ranks.
    pub fn bounded(capacity: usize) -> (Self, BoundedEvents) {
        let (tx, rx) = mpsc::channel(capacity);
        let (_completion, completion) = watch::channel(());
        let overflow = Arc::new(AtomicBool::new(false));
        let sink = BoundedSink { tx, overflow: overflow.clone(), _completion };
        (Self(EventSink::Bounded(Arc::new(sink))), BoundedEvents { rx, overflow, completion })
    }

    pub fn send(&self, event: Event) -> Result<(), Event> {
        match &self.0 {
            EventSink::Unbounded(tx) => tx.send(event).map_err(|error| error.0),
            EventSink::Bounded(sink) => {
                if sink.overflow.load(Ordering::Acquire) {
                    return Err(event);
                }
                sink.tx.try_send(event).map_err(|error| {
                    if matches!(error, mpsc::error::TrySendError::Full(_)) {
                        sink.overflow.store(true, Ordering::Release);
                    }
                    error.into_inner()
                })
            }
        }
    }
}

pub struct BoundedEvents {
    rx: mpsc::Receiver<Event>,
    overflow: Arc<AtomicBool>,
    completion: watch::Receiver<()>,
}

#[derive(Debug)]
pub struct EventOverflow;

impl fmt::Display for EventOverflow {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("generation event buffer overflowed")
    }
}

impl std::error::Error for EventOverflow {}

impl BoundedEvents {
    pub async fn recv(&mut self) -> Result<Option<Event>, EventOverflow> {
        if self.overflow.load(Ordering::Acquire) {
            return Err(EventOverflow);
        }
        let event = self.rx.recv().await;
        if self.overflow.load(Ordering::Acquire) {
            return Err(EventOverflow);
        }
        Ok(event)
    }

    /// The watch closes without an update when the native job drops its last sender.
    /// It is independent of whether the caller consumes or drops this event stream.
    pub fn completion(&self) -> watch::Receiver<()> {
        self.completion.clone()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn a_reader_drains_tokens_and_a_terminal_event_in_order() {
        let (tx, mut rx) = JobEvents::bounded(2);
        tx.send(Event::Tokens(vec![4, 5])).unwrap();
        tx.send(Event::Done { finish: Finish::Length, completion_tokens: 2 }).unwrap();
        drop(tx);

        assert!(matches!(rx.recv().await, Ok(Some(Event::Tokens(ids))) if ids == [4, 5]));
        assert!(matches!(rx.recv().await, Ok(Some(Event::Done { finish: Finish::Length, completion_tokens: 2 }))));
        assert!(matches!(rx.recv().await, Ok(None)));
    }

    #[tokio::test]
    async fn a_slow_reader_gets_overflow_not_a_partial_success() {
        let (tx, mut rx) = JobEvents::bounded(1);
        tx.send(Event::Tokens(vec![4])).unwrap();
        assert!(tx.send(Event::Tokens(vec![5])).is_err());
        assert!(tx.send(Event::Done { finish: Finish::Length, completion_tokens: 2 }).is_err());
        assert!(rx.recv().await.is_err());
    }

    #[tokio::test]
    async fn dropping_a_stream_rejects_output_and_completion_waits_for_last_sender() {
        let (tx, rx) = JobEvents::bounded(1);
        let held = tx.clone();
        let mut completion = rx.completion();
        drop(rx);
        assert!(tx.send(Event::Tokens(vec![5])).is_err());
        drop(tx);
        assert!(matches!(completion.has_changed(), Ok(false)));
        drop(held);
        assert!(completion.changed().await.is_err());
    }
}

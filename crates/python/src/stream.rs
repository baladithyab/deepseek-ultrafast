//! The Python-visible stream types. `TokenStream` is deliberately opaque: it has no constructor, only `Engine.submit`
//! makes one, and its sole state is the [`Relay`] behind it.

use std::sync::Arc;

use pyo3::exceptions::PyRuntimeError;
use pyo3::prelude::*;

use crate::relay::{Relay, StreamEvent};

/// One event of a request. `kind` is `"started"`, `"tokens"` or `"done"`; the other fields are `None` where they do not
/// apply: `token_ids` for `tokens`, `prompt_tokens` and `cached_tokens` for `started`, `finish_reason` and
/// `completion_tokens` for `done`.
#[pyclass(module = "ultrafast_native", frozen, get_all)]
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenEvent {
    kind: &'static str,
    token_ids: Option<Vec<i32>>,
    prompt_tokens: Option<usize>,
    cached_tokens: Option<usize>,
    finish_reason: Option<&'static str>,
    completion_tokens: Option<usize>,
}

impl From<StreamEvent> for TokenEvent {
    fn from(event: StreamEvent) -> Self {
        let empty = Self {
            kind: "",
            token_ids: None,
            prompt_tokens: None,
            cached_tokens: None,
            finish_reason: None,
            completion_tokens: None,
        };
        match event {
            StreamEvent::Started { prompt_tokens, cached_tokens } => Self {
                kind: "started",
                prompt_tokens: Some(prompt_tokens),
                cached_tokens: Some(cached_tokens),
                ..empty
            },
            StreamEvent::Tokens(token_ids) => Self { kind: "tokens", token_ids: Some(token_ids), ..empty },
            StreamEvent::Done { finish, completion_tokens } => Self {
                kind: "done",
                finish_reason: Some(finish.as_str()),
                completion_tokens: Some(completion_tokens),
                ..empty
            },
        }
    }
}

#[pymethods]
impl TokenEvent {
    fn __repr__(&self) -> String {
        let mut fields = format!("kind={:?}", self.kind);
        if let Some(ids) = &self.token_ids {
            fields += &format!(", token_ids={ids:?}");
        }
        if let Some(n) = self.prompt_tokens {
            fields += &format!(", prompt_tokens={n}");
        }
        if let Some(n) = self.cached_tokens {
            fields += &format!(", cached_tokens={n}");
        }
        if let Some(reason) = self.finish_reason {
            fields += &format!(", finish_reason={reason:?}");
        }
        if let Some(n) = self.completion_tokens {
            fields += &format!(", completion_tokens={n}");
        }
        format!("TokenEvent({fields})")
    }
}

/// The events of one request.
///
/// `next_event()` is awaitable and never blocks the event loop. It returns the events in order (`started`, any number of
/// `tokens`, then the single `done`), then `None` once the engine has released the request. After `None` the request id
/// is reusable and `Engine.reset_prefix_cache()` no longer counts the request as active. It raises `RuntimeError` if the
/// consumer fell behind the bounded event buffer (the request is cancelled) or the engine dropped the request without a
/// terminal event; later calls return `None`.
///
/// `cancel()` and dropping the stream both cancel the request; the id stays reserved until the engine has released it.
#[pyclass(module = "ultrafast_native", frozen)]
pub struct TokenStream {
    relay: Arc<Relay>,
}

impl TokenStream {
    pub(crate) fn new(relay: Relay) -> Self {
        Self { relay: Arc::new(relay) }
    }
}

#[pymethods]
impl TokenStream {
    fn next_event<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let relay = self.relay.clone();
        pyo3_async_runtimes::tokio::future_into_py(py, async move {
            match relay.next_event().await {
                Ok(event) => Ok(event.map(TokenEvent::from)),
                Err(error) => Err(PyRuntimeError::new_err(error.to_string())),
            }
        })
    }

    /// Asks the engine to stop the request; the stream then ends with `done` (`finish_reason="cancelled"`).
    fn cancel(&self) {
        self.relay.cancel();
    }
}

impl Drop for TokenStream {
    fn drop(&mut self) {
        // A pending `next_event` future keeps the relay alive past this object, so cancel here, not only in the relay.
        self.relay.cancel();
    }
}

/// These run a real asyncio loop through an embedded interpreter, so they cover the awaitable bridge itself:
/// `future_into_py`, cancellation of a pending await, the event conversion and the exception types. Events come from a
/// scripted source; nothing here involves the engine.
#[cfg(test)]
mod tests {
    use std::ffi::CStr;
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::time::Duration;

    use pyo3::types::PyDict;
    use tokio::sync::{mpsc, watch};

    use super::*;
    use crate::relay::{EventSource, FinishReason, Overflow, Recv};

    type Feed = mpsc::UnboundedSender<Result<StreamEvent, Overflow>>;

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

    struct Rig {
        stream: TokenStream,
        feed: Feed,
        /// Dropping it is the engine releasing the job.
        job: watch::Sender<()>,
        cancel: Arc<AtomicBool>,
    }

    fn rig() -> Rig {
        let (feed, rx) = mpsc::unbounded_channel();
        let (job, completion) = watch::channel(());
        let cancel = Arc::new(AtomicBool::new(false));
        let stream = TokenStream::new(Relay::new(Box::new(Scripted(rx)), cancel.clone(), completion));
        Rig { stream, feed, job, cancel }
    }

    /// Runs `code` with `stream` bound and returns its `result` global.
    fn run<'py>(py: Python<'py>, stream: TokenStream, code: &CStr) -> PyResult<Bound<'py, PyAny>> {
        let globals = PyDict::new(py);
        globals.set_item("stream", Bound::new(py, stream)?)?;
        py.run(code, Some(&globals), None)?;
        Ok(globals.get_item("result")?.expect("the script sets `result`"))
    }

    type Seen = (String, Option<Vec<i32>>, Option<usize>, Option<usize>, Option<String>, Option<usize>);

    fn seen_event(
        kind: &str,
        token_ids: Option<Vec<i32>>,
        prompt_tokens: Option<usize>,
        cached_tokens: Option<usize>,
        finish_reason: Option<&str>,
        completion_tokens: Option<usize>,
    ) -> Seen {
        (kind.to_string(), token_ids, prompt_tokens, cached_tokens, finish_reason.map(str::to_string), completion_tokens)
    }

    #[test]
    fn events_reach_python_in_order_and_none_waits_for_the_engine_to_release_the_job() {
        let Rig { stream, feed, job, .. } = rig();
        feed.send(Ok(StreamEvent::Started { prompt_tokens: 4, cached_tokens: 1 })).unwrap();
        feed.send(Ok(StreamEvent::Tokens(vec![7, 8]))).unwrap();
        feed.send(Ok(StreamEvent::Done { finish: FinishReason::Stop, completion_tokens: 2 })).unwrap();
        // The engine keeps the job for a while after `Done` (post-job bookkeeping).
        let release = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(300));
            drop(job);
        });

        let (seen, gap): (Vec<Seen>, f64) = Python::attach(|py| {
            let result = run(
                py,
                stream,
                c"
import asyncio, time

async def drive():
    seen, done_at = [], None
    while True:
        event = await asyncio.wait_for(stream.next_event(), 10)
        if event is None:
            return seen, time.monotonic() - done_at
        if event.kind == 'done':
            done_at = time.monotonic()
        seen.append((event.kind, event.token_ids, event.prompt_tokens, event.cached_tokens,
                     event.finish_reason, event.completion_tokens))

result = asyncio.run(drive())
",
            )?;
            result.extract()
        })
        .unwrap();
        release.join().unwrap();

        assert_eq!(
            seen,
            [
                seen_event("started", None, Some(4), Some(1), None, None),
                seen_event("tokens", Some(vec![7, 8]), None, None, None, None),
                seen_event("done", None, None, None, Some("stop"), Some(2)),
            ]
        );
        assert!(gap >= 0.15, "end of stream arrived {gap:.3}s after done, before the engine released the job");
    }

    #[test]
    fn a_task_cancelled_while_awaiting_loses_no_event() {
        let Rig { stream, feed, job, .. } = rig();
        let producer = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(200));
            feed.send(Ok(StreamEvent::Tokens(vec![5]))).unwrap();
            feed.send(Ok(StreamEvent::Done { finish: FinishReason::Length, completion_tokens: 1 })).unwrap();
            drop(job);
        });

        let kinds: Vec<String> = Python::attach(|py| {
            let result = run(
                py,
                stream,
                c"
import asyncio

async def drive():
    pending = stream.next_event()
    await asyncio.sleep(0.05)
    assert pending.cancel(), 'the pending await was not cancellable'
    kinds = []
    while True:
        event = await asyncio.wait_for(stream.next_event(), 10)
        if event is None:
            return kinds
        kinds.append(event.kind)

result = asyncio.run(drive())
",
            )?;
            result.extract()
        })
        .unwrap();
        producer.join().unwrap();
        assert_eq!(kinds, ["tokens", "done"]);
    }

    #[test]
    fn an_overflow_raises_runtime_error_once_cancels_the_job_and_still_ends_with_none() {
        let Rig { stream, feed, job, cancel } = rig();
        feed.send(Err(Overflow)).unwrap();
        drop(job);

        let (message, after): (String, Option<String>) = Python::attach(|py| {
            let result = run(
                py,
                stream,
                c"
import asyncio

async def drive():
    try:
        await asyncio.wait_for(stream.next_event(), 10)
    except RuntimeError as error:
        message = str(error)
    else:
        raise AssertionError('overflow must raise')
    again = await asyncio.wait_for(stream.next_event(), 10)
    return message, again

result = asyncio.run(drive())
",
            )?;
            result.extract()
        })
        .unwrap();
        assert!(message.contains("overflowed"), "{message}");
        assert_eq!(after, None);
        assert!(cancel.load(Ordering::Acquire), "an overflowed request must be cancelled");
    }

    #[test]
    fn cancel_and_drop_both_cancel_the_request() {
        let Rig { stream, cancel, .. } = rig();
        Python::attach(|py| run(py, stream, c"stream.cancel()\nresult = None").map(|_| ())).unwrap();
        assert!(cancel.load(Ordering::Acquire));

        let Rig { stream, cancel, .. } = rig();
        assert!(!cancel.load(Ordering::Acquire));
        drop(stream);
        assert!(cancel.load(Ordering::Acquire));
    }
}

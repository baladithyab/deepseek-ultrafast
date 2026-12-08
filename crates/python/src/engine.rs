//! `Engine`: the one in-process GPU runtime, started with process-local KV and driven with exact token ids.
//!
//! Built only with the `gpu` feature. Nothing here stands in for the engine: without the feature the class does not
//! exist.
//!
//! # Locking
//!
//! One mutex guards the runtime handle together with the request registry. Every operation that must be atomic with
//! respect to another takes it:
//!
//! * `submit`: check the id, queue the job, insert the slot;
//! * `reset_prefix_cache`: check that no slot is live, clear the cache. No job can be queued in between, and a job
//!   queued earlier holds a live slot until the engine drops it;
//! * `cache_snapshot_inventory`: read the cache's inventory, so it never interleaves with a reset;
//! * `close`: close the registry (refuses new ids, cancels live requests) and take the runtime out.
//!
//! The GIL is released before the lock is taken and for the whole of start-up and shutdown, so a slow call never holds
//! up other Python threads. No call waits on a rank while holding the lock: `submit` only pushes onto the engine's
//! queue, `reset_prefix_cache` blocks on a host-memory clear and `cache_snapshot_inventory` on a host-memory read,
//! during which new submissions wait.
//!
//! An `Engine` dropped without `close()` runs the same shutdown (and says so on stderr) rather than leave the runtime
//! and its GPUs without an owner.
//!
//! # Failure
//!
//! `Engine(...)` raises `RuntimeError` for a startup failure the runtime can report (a bad checkpoint, no CUDA). Once
//! the rank threads run, the runtime handles an error in any rank by terminating the process, because the ranks share
//! GPU barriers and cannot be resynchronised. That is not turned into an exception here and cannot be, and it is
//! distinct from the per-request failures a stream reports (`RuntimeError` from `next_event`).

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use deepseek_ultrafast_kv_transfer::TokenMatch;
use deepseek_ultrafast_model::limits::MAX_M;
use deepseek_ultrafast_model::vision::IMAGE_TOKEN;
use deepseek_ultrafast_server::generation::{BoundedEvents, Event, EventOverflow, Finish, JobEvents, max_new_limit};
use deepseek_ultrafast_server::request_log::Trace;
use deepseek_ultrafast_server::runtime::{EngineArgs, EngineRuntime, Job};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyString, PyTuple};

use crate::relay::{AdmitError, EventSource, FinishReason, Overflow, Recv, Registry, Relay, Slot, StreamEvent};
use crate::request;
use crate::stream::TokenStream;

/// Events one request's pipe buffers before the engine declares the consumer too slow and cancels the request.
///
/// At the engine's reported ~3.3 ms decode step (an upstream figure, not measured here) this is about three seconds of
/// consumer stall. An event is one `Vec` of token ids, so the buffer costs kilobytes per request. The pipe is the only
/// bound between the engine and Python: the engine's own admission queue is unbounded, and the frontend limits queued
/// requests above this layer.
const EVENT_PIPE_CAPACITY: usize = 1024;

struct NativeEvents(BoundedEvents);

impl EventSource for NativeEvents {
    fn recv(&mut self) -> Recv<'_> {
        Box::pin(async move {
            match self.0.recv().await {
                Ok(event) => Ok(event.map(stream_event)),
                Err(EventOverflow) => Err(Overflow),
            }
        })
    }
}

fn stream_event(event: Event) -> StreamEvent {
    match event {
        Event::Started { prompt_tokens, cached_tokens } => StreamEvent::Started { prompt_tokens, cached_tokens },
        Event::Tokens(ids) => StreamEvent::Tokens(ids),
        Event::Done { finish, completion_tokens } => StreamEvent::Done {
            finish: match finish {
                Finish::Stop => FinishReason::Stop,
                Finish::Length => FinishReason::Length,
                Finish::Cancelled => FinishReason::Cancelled,
            },
            completion_tokens,
        },
    }
}

struct Inner {
    runtime: Option<EngineRuntime>,
    registry: Registry,
    /// Submission counter for request-local cache keys.
    submissions: u64,
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    // A panic under the lock leaves the data consistent (every mutation is a single step), so keep going.
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

fn closed() -> PyErr {
    PyRuntimeError::new_err("the engine is closed")
}

/// The running engine. Starting it blocks for the model load (minutes) with the GIL released; there can be one per
/// process, ever.
#[pyclass(module = "ultrafast_native", frozen)]
pub struct Engine {
    inner: Mutex<Inner>,
    /// Held for the whole of a close, so a second `close()` returns only once the first has finished.
    closing: Mutex<()>,
    vocab: i32,
    eos: i32,
    max_seq: usize,
}

impl Engine {
    fn admit(&self, id: String, tokens: Vec<i32>, max_new: usize, seed: u64, stops: Vec<i32>, cache_scope: Option<&str>) -> PyResult<Relay> {
        let mut inner = lock(&self.inner);
        let Inner { runtime, registry, submissions } = &mut *inner;
        let runtime = runtime.as_ref().ok_or_else(closed)?;
        registry.check(&id).map_err(|error| match error {
            AdmitError::Closed => closed(),
            AdmitError::Duplicate => PyValueError::new_err(format!(
                "request_id {id:?} is already active; ids must be unique until the stream has ended"
            )),
        })?;
        *submissions += 1;
        let (events, receiver) = JobEvents::bounded(EVENT_PIPE_CAPACITY);
        let completion = receiver.completion();
        let cancel = Arc::new(AtomicBool::new(false));
        let job = Job {
            trace: Trace::native(&id),
            session: request::cache_session(cache_scope, *submissions),
            images: None,
            tokens: Arc::new(tokens),
            token_match: TokenMatch::Exact,
            max_new,
            seed,
            stop_ids: Arc::new(stops),
            cancel: cancel.clone(),
            events,
        };
        // A rejected job is dropped here: its senders go, so no slot is ever recorded for it.
        runtime.submit(job).map_err(|_| PyRuntimeError::new_err("the engine has stopped accepting requests"))?;
        registry.insert(id, Slot::new(cancel.clone(), completion.clone()));
        Ok(Relay::new(Box::new(NativeEvents(receiver)), cancel, completion))
    }

    /// Closes the registry (which cancels live requests), takes the runtime out and joins it. Never leaves a runtime
    /// running without an owner: either this call shuts it down or an earlier call is still doing so, and a second
    /// caller waits for that.
    fn shut_down(&self) -> Result<(), String> {
        let _closing = lock(&self.closing);
        let runtime = {
            let mut inner = lock(&self.inner);
            inner.registry.close();
            inner.runtime.take()
        };
        match runtime {
            Some(runtime) => runtime.shutdown().map_err(|error| format!("{error:#}")),
            None => Ok(()),
        }
    }
}

#[pymethods]
impl Engine {
    #[new]
    #[pyo3(signature = (checkpoint, gpus, max_seq, chunk))]
    fn new(py: Python<'_>, checkpoint: PathBuf, gpus: Vec<i32>, max_seq: usize, chunk: usize) -> PyResult<Self> {
        if chunk == 0 {
            return Err(PyValueError::new_err("chunk must be at least 1"));
        }
        // Every request keeps 4 * MAX_M tokens of speculative headroom; with less there is no room for a prompt.
        if max_seq <= 4 * MAX_M {
            return Err(PyValueError::new_err(format!("max_seq must exceed {}", 4 * MAX_M)));
        }
        let args = EngineArgs { ckpt: checkpoint, gpus, max_seq, chunk };
        args.validate().map_err(|error| PyValueError::new_err(format!("{error:#}")))?;
        let runtime = py
            .detach(|| EngineRuntime::start_local(args))
            .map_err(|error| PyRuntimeError::new_err(format!("engine failed to start: {error:#}")))?;
        Ok(Self {
            vocab: runtime.vocab_size(),
            eos: runtime.eos(),
            max_seq,
            inner: Mutex::new(Inner { runtime: Some(runtime), registry: Registry::default(), submissions: 0 }),
            closing: Mutex::new(()),
        })
    }

    /// Queues one request and returns its stream. Synchronous and non-blocking: nothing waits for the GPU.
    ///
    /// `token_ids` are exact vocabulary ids (text only); `seed` is the unsigned 64-bit seed (wrap a signed one before
    /// calling); `stop_token_ids` are added to the native end-of-sentence id. `max_tokens` is clamped to what the engine
    /// and context allow, and the request then ends with `length`; zero is refused. Raises `ValueError` for a bad
    /// argument or a `request_id` that is still active, `RuntimeError` once the engine is closed.
    /// A non-empty `cache_scope` enables exact-prefix reuse within this process. Pass an access-scoped key;
    /// without one, the request cannot share KV with any other request.
    #[pyo3(signature = (request_id, token_ids, max_tokens, seed, stop_token_ids, *, cache_scope=None))]
    fn submit(
        &self,
        py: Python<'_>,
        request_id: String,
        token_ids: Vec<i64>,
        max_tokens: i128,
        seed: u64,
        stop_token_ids: Vec<i64>,
        cache_scope: Option<String>,
    ) -> PyResult<TokenStream> {
        let relay = py.detach(|| -> PyResult<Relay> {
            request::request_id(&request_id).map_err(PyValueError::new_err)?;
            let tokens = request::prompt_tokens(&token_ids, self.vocab, IMAGE_TOKEN).map_err(PyValueError::new_err)?;
            let stops = request::stop_tokens(self.eos, &stop_token_ids, self.vocab).map_err(PyValueError::new_err)?;
            let limit = max_new_limit(tokens.len(), self.max_seq);
            if limit == 0 {
                return Err(PyValueError::new_err(format!(
                    "the prompt ({} tokens) does not fit the context ({} tokens, minus {} reserved)",
                    tokens.len(),
                    self.max_seq,
                    4 * MAX_M
                )));
            }
            let max_new = request::output_budget(max_tokens, limit).map_err(PyValueError::new_err)?;
            self.admit(request_id, tokens, max_new, seed, stops, cache_scope.as_deref())
        })?;
        Ok(TokenStream::new(relay))
    }

    /// Signals the live request `request_id` to stop; `False` if the engine holds no such request. Idempotent.
    fn cancel(&self, py: Python<'_>, request_id: &str) -> bool {
        py.detach(|| lock(&self.inner).registry.cancel(request_id))
    }

    /// Whether the engine is accepting and running requests: `False` once `close()` has begun.
    fn is_running(&self, py: Python<'_>) -> bool {
        py.detach(|| lock(&self.inner).runtime.as_ref().is_some_and(EngineRuntime::is_running))
    }

    /// Clears the local KV cache. Returns `False`, changing nothing, while any request is queued, running or still
    /// being released by the engine; `True` only after the cache was actually cleared. Raises `RuntimeError` if the
    /// clear fails or the engine is closed. New submissions wait while the clear runs.
    fn reset_prefix_cache(&self, py: Python<'_>) -> PyResult<bool> {
        py.detach(|| {
            let mut inner = lock(&self.inner);
            let Inner { runtime, registry, .. } = &mut *inner;
            let runtime = runtime.as_ref().ok_or_else(closed)?;
            if registry.live() > 0 {
                return Ok(false);
            }
            runtime
                .reset_local_prefix_cache()
                .map_err(|error| PyRuntimeError::new_err(format!("prefix cache reset failed: {error:#}")))?;
            Ok(true)
        })
    }

    /// Metadata of the caller-scoped snapshots the local KV cache can serve, for publishing cache events; `None` when
    /// generation `after` is still current. See `ultrafast_native.pyi` for the tuple. Raises `RuntimeError` once the
    /// engine is closed. Holds no payload: token ids are copied only for entries newer than `after`.
    #[pyo3(signature = (after=None))]
    fn cache_snapshot_inventory<'py>(&self, py: Python<'py>, after: Option<u64>) -> PyResult<Option<Bound<'py, PyTuple>>> {
        let inventory = py.detach(|| {
            let inner = lock(&self.inner);
            let runtime = inner.runtime.as_ref().ok_or_else(closed)?;
            runtime
                .cache_snapshot_inventory(after)
                .map_err(|error| PyRuntimeError::new_err(format!("cache inventory failed: {error:#}")))
        })?;
        inventory
            .map(|inventory| {
                let entries: Vec<_> = inventory
                    .entries
                    .into_iter()
                    .map(|entry| (PyString::new(py, &entry.scope), entry.revision, entry.tokens))
                    .collect();
                (inventory.generation, inventory.reset_epoch, entries).into_pyobject(py)
            })
            .transpose()
    }

    /// Cancels every live request, refuses new ones, waits for the runtime to drain and exit, and releases the GPUs.
    /// Blocks (with the GIL released) until that is done; safe to call twice. Raises `RuntimeError` with the engine's
    /// error if the shutdown reported one; the runtime is gone either way.
    fn close(&self, py: Python<'_>) -> PyResult<()> {
        py.detach(|| self.shut_down())
            .map_err(|error| PyRuntimeError::new_err(format!("engine shutdown failed: {error}")))
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        if lock(&self.inner).runtime.is_none() {
            return;
        }
        // Dropped while the GPUs are still held. Do not leak the runtime to a detached thread: shut it down here.
        eprintln!("ultrafast_native: Engine dropped without close(); cancelling its requests and shutting the runtime down");
        let result = Python::try_attach(|py| py.detach(|| self.shut_down())).unwrap_or_else(|| self.shut_down());
        if let Err(error) = result {
            eprintln!("ultrafast_native: engine shutdown failed: {error}");
        }
    }
}

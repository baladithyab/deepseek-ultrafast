//! Embeddable lifecycle of the GPU engine, independent of any HTTP server.
//!
//! [`EngineRuntime::start`] loads the model on the requested GPUs, brings up the KV peer and returns once the engine is
//! ready for requests. Requests are [`Job`]s, the type the HTTP handlers already build: the caller supplies the prompt
//! token ids (nothing is tokenized here), the KV session key, a stop-token list, a sampling seed and a token budget,
//! and reads [`Event`]s from the job's unbounded `events` channel: `Started` (absent if the job was cancelled before
//! it ran), then `Tokens` batches in order, then exactly one `Done` carrying the [`Finish`] reason. Dropping the
//! event receiver, or setting `Job::cancel`, cancels the job.
//!
//! The engine trusts the job. As `api::submit` does, a caller keeps `tokens` non-empty, keeps `max_new` within
//! `generation::max_new_limit(tokens.len(), args.max_seq)`, and supplies `images` whenever `tokens` holds image
//! placeholder ids. The `serve` binary is a consumer of this same type; it clones [`EngineRuntime::sender`] into its
//! `api::App`.
//!
//! # Ownership
//!
//! `EngineRuntime` owns everything it started: the engine thread (which owns the rank threads), a private
//! multi-thread tokio runtime that the engine uses for KV networking, the KV peer and the submission sender.
//! [`EngineRuntime::shutdown`] and `Drop` both run the same teardown, in this order: stop admission, wait for the
//! engine thread to drain its accepted work and exit, shut the KV peer down, drop the tokio runtime. Both block.
//! Call them from a thread that is not running inside a tokio runtime (tokio panics when a runtime is dropped, or
//! blocked on, from async context). Only `shutdown` reports an engine failure; `Drop` can only print it.
//!
//! Accepted work is drained, not aborted: a job whose event receiver is alive keeps decoding until it finishes, so
//! cancel the jobs you own (`Job::cancel`, or drop their receivers) before a prompt shutdown.
//!
//! # Process-wide state and failure
//!
//! * One runtime per process, ever. The CUDA profile is a process-global one-shot (`profile::init`), so a second
//!   `start` fails, even after the first runtime shut down or failed once CUDA was probed.
//! * Logging is the host's decision. The runtime emits [`deepseek_ultrafast_logging`] events but never calls
//!   `deepseek_ultrafast_logging::init`, which is also a process-global one-shot and redirects the process's stdout and
//!   stderr to `/dev/null`; an embedder that wants the JSON log calls it before `start`. The runtime does not touch
//!   the environment either; see [`silence_native_logging`].
//! * Engine failures are process-fatal, not recoverable. The rank threads share GPU barriers and NVLS state, so one
//!   failed rank would leave the others blocked forever. `start` returns `Err` only for failures that happen before
//!   the rank threads are spawned (argument and checkpoint validation, CUDA probe, tokenizer and KV option setup,
//!   config and checkpoint open). Any later failure (device init, weight load, graph capture, KV peer startup, a
//!   per-request error such as a required-RDMA KV failure, a panic in a CPU helper thread) logs the termination
//!   record and calls `std::process::exit(1)` from inside the engine, killing an embedding process exactly as it
//!   kills the HTTP server. A panic in a rank thread is not even converted to that exit; it leaves the other ranks
//!   blocked at their next barrier. See `engine::run` for the full list.

pub use crate::engine::EngineArgs;
pub use crate::generation::{Event, Finish, Job, JobSender};

use crate::{chat, engine, peer};
use anyhow::{Context, Result, anyhow};
use deepseek_ultrafast_kv_transfer::{Inventory, PeerCache};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::thread::JoinHandle;
use tokenizers::pipeline::Tokenizer;

static CLAIMED: AtomicBool = AtomicBool::new(false);

/// Silences cuDNN debug logging and OpenCV logging for this process, as the `serve` binary does before it starts.
///
/// [`EngineRuntime::start`] does not do this itself because it mutates the process environment.
///
/// # Safety
///
/// No other thread may read or write the process environment while this runs, the same contract as
/// [`std::env::set_var`]. Call it first thing, before the host starts threads that touch the environment.
pub unsafe fn silence_native_logging() {
    unsafe {
        std::env::set_var("CUDNN_LOGLEVEL_DBG", "0");
        std::env::set_var("OPENCV_LOG_LEVEL", "SILENT");
    }
}

/// A job the runtime did not accept because it is closed or its engine has stopped. The job is handed back unsent.
pub struct Rejected(pub Job);

impl std::fmt::Debug for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("Rejected(..)")
    }
}
impl std::fmt::Display for Rejected {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("engine runtime is closed or stopped")
    }
}
impl std::error::Error for Rejected {}

/// A running GPU engine. See the [module documentation](self) for ownership, shutdown and failure semantics.
pub struct EngineRuntime {
    jobs: JobSender,
    engine: Option<JoinHandle<Result<()>>>,
    peer: Option<Arc<PeerCache>>,
    tok: Arc<Tokenizer>,
    vocab: i32,
    eos: i32,
    args: EngineArgs,
    // Declared last so it is dropped after the teardown in `Drop`, which needs it to shut the peer down.
    rt: tokio::runtime::Runtime,
}

impl EngineRuntime {
    /// Validates `args`, loads the model on `args.gpus` and blocks until the engine can take requests (minutes for a
    /// full checkpoint). Call it from a thread that may block and is not inside a tokio runtime.
    ///
    /// Startup errors before rank threads are spawned return `Err`; rank errors thereafter
    /// kill the process (see the module documentation).
    pub fn start(args: EngineArgs) -> Result<Self> {
        Self::start_with_mode(args, peer::Mode::from_env()?)
    }

    /// Starts with process-local KV regardless of the host's `DSUF_KV_MODE` or Redis settings.
    pub fn start_local(args: EngineArgs) -> Result<Self> {
        Self::start_with_mode(args, peer::Mode::Local)
    }

    fn start_with_mode(args: EngineArgs, mode: peer::Mode) -> Result<Self> {
        args.validate()?;
        deepseek_ultrafast_model::st::require_checkpoint(&args.ckpt)?;
        deepseek_ultrafast_cuda::init()?;
        let cc = deepseek_ultrafast_cuda::device_cc(args.gpus[0])?;
        anyhow::ensure!(
            !CLAIMED.swap(true, Ordering::AcqRel),
            "an EngineRuntime was already started in this process; the CUDA profile is process-global"
        );
        deepseek_ultrafast_cuda::profile::init(cc, args.gpus.len());
        let rt = tokio::runtime::Runtime::new()?;
        let peer_options = peer::Options::new(&args, mode)?;
        let tok = Arc::new(deepseek_ultrafast_engine::load_tokenizer(&args.ckpt)?);
        let vocab = deepseek_ultrafast_engine::vocab_size(&tok) as i32;
        let peer_options = peer_options.with_token_text(|| Arc::new(crate::token_text::token_text(&tok)));
        let eos = tok.token_to_id(chat::EOS).context("tokenizer has no end-of-sentence token")? as i32;

        let (jobs, incoming) = mpsc::channel();
        let (ready_tx, ready_rx) = mpsc::channel();
        let worker = {
            let (args, handle) = (args.clone(), rt.handle().clone());
            std::thread::Builder::new()
                .name("engine".into())
                .spawn(move || engine::run(args, incoming, ready_tx, peer_options, handle))
                .context("spawn engine thread")?
        };
        // The engine drops `ready_tx` only when it returns, so a closed channel means startup ended without a peer.
        let Ok(peer) = ready_rx.recv() else {
            worker.join().map_err(|_| anyhow!("engine thread panicked"))??;
            anyhow::bail!("engine exited before it became ready");
        };
        Ok(Self { jobs: JobSender::new(jobs), engine: Some(worker), peer: Some(peer), tok, vocab, eos, args, rt })
    }

    /// Queues `job` for admission. Never blocks on the GPU. Returns the job unsent once the runtime is closed or the
    /// engine has stopped.
    pub fn submit(&self, job: Job) -> Result<(), Rejected> {
        self.jobs.send(job).map_err(|error| Rejected(error.0))
    }

    /// Clones the submission handle used by the HTTP server. After `close` no clone accepts work.
    pub fn sender(&self) -> JobSender {
        self.jobs.clone()
    }

    /// Stops admission. Accepted jobs still run to their `Done` and the engine then exits.
    /// Use [`shutdown`](Self::shutdown) to wait for that.
    pub fn close(&self) {
        self.jobs.close();
    }

    /// Whether the engine thread is still alive. It is only `false` after a clean drain, since engine failures
    /// terminate the process.
    pub fn is_running(&self) -> bool {
        self.engine.as_ref().is_some_and(|engine| !engine.is_finished())
    }

    /// Closes the runtime, waits for the engine to drain and exit, shuts the KV peer down and drops the tokio runtime.
    /// Returns the engine's error, if it returned one. Blocks; see the module documentation for the thread rules.
    pub fn shutdown(mut self) -> Result<()> {
        self.teardown()
    }

    /// The tokio runtime the engine uses for KV networking, for hosts that need to run their own async work next to it
    /// (the `serve` binary runs axum on it).
    pub fn handle(&self) -> &tokio::runtime::Handle {
        self.rt.handle()
    }

    pub fn tokenizer(&self) -> &Arc<Tokenizer> {
        &self.tok
    }

    /// One past the largest token id, as the sampler and the HTTP API use it.
    pub fn vocab_size(&self) -> i32 {
        self.vocab
    }

    /// The end-of-sentence token id, the stop token the HTTP API puts in `Job::stop_ids`.
    pub fn eos(&self) -> i32 {
        self.eos
    }

    pub fn args(&self) -> &EngineArgs {
        &self.args
    }

    /// Clears local snapshots and fences earlier publications. The caller must prevent new
    /// submissions and wait for active jobs before resetting. Call outside a Tokio runtime.
    pub fn reset_local_prefix_cache(&self) -> Result<()> {
        let cache = self.peer.as_ref().context("engine runtime is stopped")?;
        self.rt.block_on(cache.clear_local())
    }

    /// Metadata of the caller-scoped snapshots the local cache can serve, or `None` when generation `after` is still
    /// current; see [`PeerCache::snapshot_inventory`]. Fails in peer KV mode and once the runtime is stopped. Call
    /// outside a Tokio runtime.
    pub fn cache_snapshot_inventory(&self, after: Option<u64>) -> Result<Option<Inventory>> {
        let cache = self.peer.as_ref().context("engine runtime is stopped")?;
        self.rt.block_on(cache.snapshot_inventory(after))
    }

    fn teardown(&mut self) -> Result<()> {
        self.close();
        let engine = match self.engine.take() {
            Some(engine) => engine.join().map_err(|_| anyhow!("engine thread panicked")).and_then(|result| result),
            None => Ok(()),
        };
        if let Some(peer) = self.peer.take() {
            self.rt.block_on(peer.shutdown());
        }
        engine
    }
}

impl Drop for EngineRuntime {
    fn drop(&mut self) {
        if let Err(error) = self.teardown() {
            deepseek_ultrafast_logging::diagnostic!("engine shutdown: {error:#}");
        }
    }
}

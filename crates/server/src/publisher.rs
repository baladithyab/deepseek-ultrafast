use anyhow::Result;
use deepseek_ultrafast_engine::kvstore::ExportSlot;
use deepseek_ultrafast_engine::model::Rank;
use deepseek_ultrafast_kv_transfer::{ImageSpan, PeerCache, Revision, Snapshot, is_rdma_required};
use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Condvar, Mutex, TryLockError, Weak, mpsc};
use std::time::Duration;

pub type Fence = Arc<Mutex<Option<Revision>>>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Capture {
    Prefill,
    Complete(usize),
}

/// Tokens of per-token state (sliding-window KV and compressor history) each snapshot saves, counted back from its
/// end. Saving the whole sequence up to `SAVED_TAIL` makes a snapshot restorable from token 0, so any shared prefix
/// reuses it and the local inventory advertises it as KV events. A sequence longer than `SAVED_TAIL` restores only
/// from `len - SAVED_TAIL + TAIL_READ` and is not advertised. Each saved token costs the sliding-window rows of every
/// encoder layer plus the compressor history: 32 KiB per token for DeepSeek-V4.1-Flash.
const SNAPSHOT_TAIL: usize = deepseek_ultrafast_kv_transfer::SAVED_TAIL;

/// Shortest sequence worth a snapshot. A scope holds one snapshot and the newest publication replaces it, so a short
/// request (a 1-token health check, a ping) would evict a long shared prefix to save at most a few tokens of prefill.
/// Below this length prefill costs about as much as restoring the snapshot's fixed state (~5 ms at B200 prefill
/// rates), so these sequences are not captured and leave the resident snapshot in place.
const MIN_SNAPSHOT_TOKENS: usize = 256;

impl Capture {
    fn input_tokens(self, total: usize) -> Result<usize> {
        let generated = match self { Self::Prefill => 0, Self::Complete(n) => n };
        total.checked_sub(generated).filter(|&n| n > 0)
            .ok_or_else(|| anyhow::anyhow!("invalid capture input boundary"))
    }
}

fn take_slot<T>(slots: &mut Vec<T>, phase: Capture) -> Option<T> {
    if phase == Capture::Prefill && slots.len() < 2 {
        None
    } else {
        slots.pop()
    }
}

struct FenceRef {
    origin: Option<Revision>,
    fence: Weak<Mutex<Option<Revision>>>,
}
#[derive(Default)]
struct Fences(HashMap<String, FenceRef>);
impl Fences {
    fn begin(&mut self, session: &str, observed: Option<Revision>, local: bool) -> Fence {
        self.0.retain(|_, entry| entry.fence.strong_count() > 0);
        if local
            && let Some(observed) = observed
            && let Some(fence) = self
                .0
                .get(session)
                .filter(|entry| entry.origin.is_some_and(|r| r.epoch == observed.epoch))
                .and_then(|entry| entry.fence.upgrade())
        {
            let current = match fence.try_lock() {
                Ok(revision) => revision
                    .is_some_and(|r| r.epoch == observed.epoch && r.sequence >= observed.sequence),
                Err(TryLockError::WouldBlock) => true,
                Err(TryLockError::Poisoned(_)) => panic!("KV publication fence poisoned"),
            };
            if current {
                return fence;
            }
        }
        let fence = Arc::new(Mutex::new(observed));
        self.0.insert(
            session.into(),
            FenceRef {
                origin: observed,
                fence: Arc::downgrade(&fence),
            },
        );
        fence
    }
}

/// Publications still in flight, per session, oldest first, with the tokens each one captured. Admission uses
/// them to decide whether the next request of the same session should wait for the newest snapshot.
#[derive(Default)]
pub struct Pending {
    sessions: Mutex<HashMap<String, VecDeque<Arc<[i32]>>>>,
    done: Condvar,
}
impl Pending {
    fn add(&self, session: &str, tokens: Arc<[i32]>) {
        self.sessions.lock().unwrap().entry(session.into()).or_default().push_back(tokens);
    }
    /// The oldest publication of `session` finished; the publisher drains them in order.
    fn finish(&self, session: &str) {
        self.remove(session, VecDeque::pop_front);
    }
    /// The publication just added for `session` was never queued.
    fn cancel(&self, session: &str) {
        self.remove(session, VecDeque::pop_back);
    }
    fn remove(&self, session: &str, pop: fn(&mut VecDeque<Arc<[i32]>>) -> Option<Arc<[i32]>>) {
        let mut sessions = self.sessions.lock().unwrap();
        if let Some(queue) = sessions.get_mut(session) {
            pop(queue);
            if queue.is_empty() {
                sessions.remove(session);
            }
        }
        self.done.notify_all();
    }
    /// Waits, up to `timeout`, while an in-flight publication of `session` could let `prompt` reuse more than the
    /// `reusable` tokens the resident snapshot already offers. A snapshot reuses at most the prompt's common token
    /// prefix with the captured tokens, and never the prompt's last token, so a publication whose capped common prefix
    /// is no longer than `reusable` cannot help and is not waited for: with a shared prefix, each request's capture
    /// extends past what the next request shares, and waiting would only add the publication time to every request.
    /// Returns true when nothing that could help is still in flight.
    pub fn wait_for_reuse(&self, session: &str, prompt: &[i32], reusable: usize, timeout: Duration) -> bool {
        let most = prompt.len().saturating_sub(1);
        let helps = |sessions: &HashMap<String, VecDeque<Arc<[i32]>>>| {
            sessions.get(session).is_some_and(|queue| {
                queue.iter().any(|tokens| tokens.iter().zip(&prompt[..most]).take_while(|(a, b)| a == b).count() > reusable)
            })
        };
        let sessions = self.sessions.lock().unwrap();
        let (sessions, _) = self.done.wait_timeout_while(sessions, timeout, |s| helps(s)).unwrap();
        !helps(&sessions)
    }
}

struct Work {
    session: String,
    session_id: Option<Arc<str>>,
    revision: Fence,
    input_tokens: usize,
    finish: Box<dyn FnOnce() -> Result<Arc<Snapshot>> + Send>,
}

fn drain(
    recv: mpsc::Receiver<Work>,
    pending: &Pending,
    publish: impl Fn(&str, Revision, Arc<Snapshot>, usize, Option<Arc<str>>) -> Result<Revision>,
) -> Result<()> {
    while let Ok(work) = recv.recv() {
        let started = std::time::Instant::now();
        let snapshot = (work.finish)()?;
        let (bytes, copied) = (snapshot.manifest.bytes, started.elapsed());
        let mut revision = work.revision.lock().unwrap();
        if let Some(expected) = *revision {
            match publish(&work.session, expected, snapshot, work.input_tokens, work.session_id) {
                Ok(next) => *revision = Some(next),
                Err(e) if is_rdma_required(&e) => return Err(e),
                Err(e) => {
                    *revision = None;
                    deepseek_ultrafast_logging::diagnostic!("KV background publication fenced: {e:#}");
                }
            }
        }
        drop(revision);
        deepseek_ultrafast_logging::diagnostic!(
            "KV publication timing: bytes={bytes} copy_hash_ms={:.1} total_ms={:.1}",
            copied.as_secs_f64() * 1e3,
            started.elapsed().as_secs_f64() * 1e3,
        );
        pending.finish(&work.session);
    }
    Ok(())
}

pub struct Publisher {
    slots: Arc<Mutex<Vec<ExportSlot>>>,
    send: Option<mpsc::SyncSender<Work>>,
    worker: Option<std::thread::JoinHandle<()>>,
    fingerprint: String,
    fences: Fences,
    pending: Arc<Pending>,
}
impl Publisher {
    pub fn new(rank: &Rank, peer: Arc<PeerCache>, runtime: tokio::runtime::Handle) -> Result<Self> {
        let slots = Arc::new(Mutex::new(vec![
            ExportSlot::new(rank, peer.max_bytes())?,
            ExportSlot::new(rank, peer.max_bytes())?,
        ]));
        let fingerprint = peer.fingerprint().to_string();
        let (send, recv) = mpsc::sync_channel::<Work>(2);
        let pending = Arc::new(Pending::default());
        let drained = pending.clone();
        let worker = std::thread::Builder::new()
            .name("kv-publisher".into())
            .spawn(move || {
                if let Err(e) = drain(recv, &drained, |session, revision, snapshot, input_tokens, session_id| {
                    runtime.block_on(peer.publish_with_input_named(session, revision, snapshot, input_tokens, session_id))
                }) {
                    deepseek_ultrafast_logging::termination(&format!("kv publisher: {e:#}"));
                    deepseek_ultrafast_logging::flush_fatal();
                    std::process::exit(1);
                }
            })?;
        Ok(Self {
            slots,
            send: Some(send),
            worker: Some(worker),
            fingerprint,
            fences: Fences::default(),
            pending,
        })
    }
    pub fn pending(&self) -> Arc<Pending> {
        self.pending.clone()
    }
    pub fn fence(&mut self, session: &str, observed: Option<Revision>, local: bool) -> Fence {
        self.fences.begin(session, observed, local)
    }
    pub fn capture(
        &self,
        rank: &Rank,
        session: &str,
        session_id: Option<Arc<str>>,
        tokens: &[i32],
        images: &[ImageSpan],
        revision: Fence,
        phase: Capture,
    ) -> Result<()> {
        if tokens.len() < MIN_SNAPSHOT_TOKENS {
            return Ok(());
        }
        let input_tokens = phase.input_tokens(tokens.len())?;
        let Some(slot) = take_slot(&mut self.slots.lock().unwrap(), phase) else {
            return Ok(());
        };
        if !slot.fits(rank, tokens.len(), SNAPSHOT_TAIL) {
            self.slots.lock().unwrap().push(slot);
            return Ok(());
        }
        let image = slot.capture(rank, tokens, images, &self.fingerprint, SNAPSHOT_TAIL)?;
        let returned = self.slots.clone();
        let finish = Box::new(move || {
            let (snapshot, slot) = image.finish()?;
            returned.lock().unwrap().push(slot);
            Ok(Arc::new(snapshot))
        });
        self.pending.add(session, Arc::from(tokens));
        self.send
            .as_ref()
            .unwrap()
            .try_send(Work {
                session: session.into(),
                session_id,
                revision,
                input_tokens,
                finish,
            })
            .map_err(|_| {
                self.pending.cancel(session);
                anyhow::anyhow!("KV publication worker unavailable")
            })?;
        Ok(())
    }
}
impl Drop for Publisher {
    fn drop(&mut self) {
        self.send.take();
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

#[cfg(test)]
mod pending_tests {
    use super::*;

    const LONG: Duration = Duration::from_secs(5);

    #[test]
    fn waits_for_its_own_session_only() {
        let pending = Arc::new(Pending::default());
        let prompt = [1, 2, 3, 4];
        assert!(pending.wait_for_reuse("a", &prompt, 0, Duration::ZERO));
        pending.add("a", Arc::from(&prompt[..]));
        pending.add("a", Arc::from(&prompt[..]));
        assert!(pending.wait_for_reuse("b", &prompt, 0, Duration::ZERO), "another session's publication");
        assert!(!pending.wait_for_reuse("a", &prompt, 0, Duration::from_millis(20)), "in flight: the wait times out");
        let p = pending.clone();
        let t = std::thread::spawn(move || {
            p.finish("a");
            std::thread::sleep(Duration::from_millis(20));
            p.finish("a");
        });
        assert!(pending.wait_for_reuse("a", &prompt, 0, LONG), "both publications finished");
        t.join().unwrap();
    }

    #[test]
    fn skips_publications_that_cannot_extend_the_resident_reuse() {
        let pending = Pending::default();
        // The previous request shared the first three tokens, then had its own suffix and output.
        pending.add("a", Arc::from(&[1, 2, 3, 70, 71, 72][..]));
        let next = [1, 2, 3, 90, 91];
        assert!(pending.wait_for_reuse("a", &next, 3, Duration::ZERO), "resident snapshot already covers the share");
        assert!(pending.wait_for_reuse("a", &next, 4, Duration::ZERO));
        // Nothing resident yet: the first publication is the only way to reuse the shared prefix.
        assert!(!pending.wait_for_reuse("a", &next, 0, Duration::from_millis(20)));
        assert!(!pending.wait_for_reuse("a", &next, 2, Duration::from_millis(20)));
        // A follow-up turn that extends the captured sequence waits for it.
        let turn = [1, 2, 3, 70, 71, 72, 80];
        assert!(!pending.wait_for_reuse("a", &turn, 3, Duration::from_millis(20)));
        // After the first publication finishes, only the follow-up turn's capture is in flight: it shares no more
        // with `next` than the resident snapshot, but offers `turn` its first 6 tokens.
        pending.add("a", Arc::from(&turn[..]));
        pending.finish("a");
        assert!(pending.wait_for_reuse("a", &next, 3, Duration::ZERO));
        assert!(!pending.wait_for_reuse("a", &turn, 5, Duration::from_millis(20)));
        // The last prompt token is always recomputed, so a resident snapshot covering 6 of `turn`'s 7 tokens leaves
        // nothing for an identical in-flight capture to add.
        assert!(pending.wait_for_reuse("a", &turn, 6, Duration::ZERO), "identical prompt, already fully reused");
    }

    #[test]
    fn cancel_drops_the_newest_publication_and_finish_the_oldest() {
        let pending = Pending::default();
        pending.add("a", Arc::from(&[1, 2, 9][..]));
        pending.add("a", Arc::from(&[1, 2, 3, 4][..]));
        pending.cancel("a");
        assert!(pending.wait_for_reuse("a", &[1, 2, 3, 4, 5], 2, Duration::ZERO), "the cancelled capture is gone");
        pending.add("a", Arc::from(&[1, 2, 3, 4][..]));
        pending.finish("a");
        assert!(!pending.wait_for_reuse("a", &[1, 2, 3, 4, 5], 2, Duration::from_millis(20)), "the newer one stays");
        pending.finish("a");
        assert!(pending.wait_for_reuse("a", &[1, 2, 3, 4, 5], 0, Duration::ZERO), "all finished");
    }
}

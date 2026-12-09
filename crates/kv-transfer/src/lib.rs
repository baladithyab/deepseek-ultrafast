mod address;
mod align;
mod directory;
mod encoding;
mod inventory;
mod rdma;
mod snapshot;
#[cfg(test)]
mod tests;
pub use address::{DEFAULT_KV_PORT, kv_address};
pub use align::{Aligned, TokenText, align};
pub use directory::{DEFAULT_DIRECTORY_PREFIX, DEFAULT_REDIS_URL, Revision};
pub use encoding::{Encoding, Segment};
pub use inventory::{CACHE_SCOPE_PREFIX, Inventory, InventoryEntry, scoped_session, session_scope};
pub use rdma::{RdmaRequired, check_rdma, is_rdma_required};
pub use snapshot::{ImageSpan, MAX_IMAGES, Manifest, PayloadHasher, Prompt, SAVED_TAIL, Snapshot, TAIL_READ, TokenMatch, VERSION, digest, image_prefix, payload_digest};

use anyhow::{Result, ensure};
use deepseek_ultrafast_logging::{Event as LogEvent, EvictionReason};
use directory::Onboarded;
use futures::StreamExt;
use inventory::Advert;
use rdma::{DataPlane, Staged};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::net::SocketAddr;
use std::sync::{Arc, atomic::{AtomicBool, Ordering}};
use std::time::{Duration, Instant};
use tokio::sync::{Mutex, Semaphore};
use tokio::task::JoinHandle;
use uuid::Uuid;
use velo::{DataHandle, Handler, PeerInfo, TypedContext};

const HANDLER: &str = "deepseek-ultrafast.kv.rdma.v2";
pub const MAX_LEASES: usize = 8;
const MAX_ENTRIES: usize = 1024;

#[derive(Clone)]
pub struct Config {
    pub redis_url: String,
    pub directory_prefix: String,
    pub fingerprint: String,
    pub bind: SocketAddr,
    pub max_bytes: usize,
    pub max_snapshot_bytes: usize,
    pub rdma_bytes: u64,
    pub max_seq: usize,
    pub timeout: Duration,
    pub token_text: Option<Arc<TokenText>>,
}
impl Config {
    /// Checks shared by every backend: the profile and the cache budgets.
    /// Network fields (`redis_url`, `directory_prefix`, `bind`, `rdma_bytes`, `timeout`) are
    /// validated only by [`PeerCache::start`].
    fn validate_cache(&self) -> Result<()> {
        ensure!(!self.fingerprint.is_empty(), "KV profile required");
        ensure!(
            self.max_bytes > 0
                && self.max_snapshot_bytes > 0
                && self.max_snapshot_bytes <= self.max_bytes
                && self.max_seq > 0,
            "invalid KV limits"
        );
        Ok(())
    }
}

#[derive(Debug, Serialize, Deserialize)]
enum Fetch {
    Open { key: String, revision: Revision },
    Checkpoint { key: String, revision: Revision },
    Close { lease: Uuid },
}
#[derive(Debug, Serialize, Deserialize)]
enum Reply {
    Miss,
    Open {
        lease: Uuid,
        revision: Revision,
        manifest: Box<Manifest>,
        handle: DataHandle,
        #[serde(default)]
        checkpoint: bool,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        checkpoint_tokens: Option<usize>,
    },
    Closed,
}
struct Offer {
    lease: Uuid,
    revision: Revision,
    manifest: Box<Manifest>,
    handle: DataHandle,
    common: usize,
    aligned: Option<Aligned>,
}
struct Stored {
    snapshot: Arc<Snapshot>,
    staged: Option<Arc<Staged>>,
}
struct Entry {
    stored: Arc<Stored>,
    checkpoint: Option<Arc<Stored>>,
    revision: Revision,
    used: u64,
    last_used: Instant,
    session_id: Option<Arc<str>>,
    /// Present only for a snapshot the local inventory advertises.
    advert: Option<Advert>,
}
impl Entry {
    #[cfg(test)]
    fn select(&self, prompt: Prompt) -> Option<&Arc<Stored>> {
        self.select_by(prompt.tokens.len(), |m| (m.reusable_prefix(prompt), None)).map(|(s, _)| s)
    }
    fn select_by(&self, prompt_len: usize, mut reuse: impl FnMut(&Manifest) -> (usize, Option<Aligned>))
        -> Option<(&Arc<Stored>, Option<Aligned>)> {
        let (common, aligned) = reuse(&self.stored.snapshot.manifest);
        if common < prompt_len.saturating_sub(1)
            && let Some(checkpoint) = &self.checkpoint
            && checkpoint.snapshot.manifest.tokens.len() > common {
            let (c, a) = reuse(&checkpoint.snapshot.manifest);
            if c > common {
                return Some((checkpoint, a));
            }
        }
        (common > 0).then_some((&self.stored, aligned))
    }
    fn bytes(&self) -> usize {
        self.stored.snapshot.manifest.bytes
            + self.checkpoint.as_ref().map_or(0, |s| s.snapshot.manifest.bytes)
    }
    /// What this entry advertises: its advert and the input tokens of its stored snapshot.
    fn advertised(&self) -> Option<(&Advert, &[i32])> {
        self.advert.as_ref().map(|advert| (advert, &self.stored.snapshot.manifest.tokens[..advert.input_tokens]))
    }
    fn checkpoint_for(&self, next: &Manifest, input_tokens: usize) -> Option<Arc<Stored>> {
        if input_tokens == next.tokens.len() { return None; }
        let input = next.prefix(input_tokens);
        std::iter::once(&self.stored).chain(self.checkpoint.as_ref())
            .filter(|s| s.snapshot.manifest.restore_start() < next.restore_start())
            .filter_map(|s| {
                let common = s.snapshot.manifest.reusable_prefix(input);
                (common > 0).then_some((common, s))
            })
            .max_by_key(|(common, _)| *common)
            .map(|(_, s)| s.clone())
    }
}
struct Lease {
    stored: Arc<Stored>,
    expires: Instant,
}
#[derive(Default)]
struct State {
    watching: bool,
    epoch: Option<Uuid>,
    entries: HashMap<String, Entry>,
    leases: HashMap<Uuid, Lease>,
    clock: u64,
    evictions: Vec<LogEvent>,
    /// Inventory generation: advances whenever an advertised entry comes or goes, and on reset.
    generation: u64,
    reset_epoch: u64,
}
impl State {
    fn remove(&mut self, key: &str, reason: EvictionReason) {
        if let Some(entry) = self.entries.remove(key) {
            if entry.advert.is_some() {
                self.generation += 1;
            }
            if let Some(session_id) = entry.session_id {
                self.evictions.push(LogEvent::KvEvicted { session_id, reason, idle_age_ms: deepseek_ultrafast_logging::ms(entry.last_used.elapsed()) });
            }
        }
    }
    /// Drops every resident entry.
    fn clear(&mut self) {
        if self.entries.values().any(|e| e.advert.is_some()) {
            self.generation += 1;
        }
        self.entries.clear();
    }
    fn take_evictions(&mut self) -> Vec<LogEvent> { std::mem::take(&mut self.evictions) }
    fn expire(&mut self) {
        self.leases.retain(|_, l| l.expires > Instant::now());
    }
    fn epoch(&mut self, epoch: Uuid) {
        if self.epoch != Some(epoch) {
            self.clear();
            self.epoch = Some(epoch);
        }
    }
    fn invalidate(&mut self, key: &str, revision: Revision) {
        if self.entries.get(key).is_some_and(|e| {
            e.revision.epoch == revision.epoch && e.revision.sequence < revision.sequence
        }) {
            self.remove(key, EvictionReason::OtherReplica);
        }
    }
    #[cfg(test)]
    fn insert(&mut self, key: String, revision: Revision, stored: Arc<Stored>, budget: usize) {
        self.install(key, revision, stored, budget, None);
    }
    #[cfg(test)]
    fn install(&mut self, key: String, revision: Revision, stored: Arc<Stored>, budget: usize,
               predecessor: Option<(Revision, usize)>) {
        self.install_named(key, revision, stored, budget, predecessor, None, None);
    }
    #[allow(clippy::too_many_arguments, reason = "the single install step of every publication, called in two places")]
    fn install_named(&mut self, key: String, revision: Revision, stored: Arc<Stored>, budget: usize,
                     predecessor: Option<(Revision, usize)>, session_id: Option<Arc<str>>, advert: Option<Advert>) {
        self.epoch(revision.epoch);
        let previous = self.entries.remove(&key);
        // A replacement that advertises the same input as its predecessor (a request's completion after its prefill)
        // keeps the predecessor's revision: nothing advertised changed.
        let previous_advert = previous.as_ref().and_then(Entry::advertised);
        let kept = previous_advert
            .zip(advert.as_ref())
            .filter(|((_, old), new)| *old == &stored.snapshot.manifest.tokens[..new.input_tokens])
            .map(|((old, _), _)| old.revision);
        let changes_advert = kept.is_none() && (previous_advert.is_some() || advert.is_some());
        let checkpoint = previous
            .filter(|e| Some(e.revision) == predecessor.map(|(revision, _)| revision))
            .and_then(|e| e.checkpoint_for(&stored.snapshot.manifest, predecessor.unwrap().1))
            .filter(|s| s.snapshot.manifest.bytes.checked_add(stored.snapshot.manifest.bytes)
                .is_some_and(|bytes| bytes <= budget));
        let bytes = stored.snapshot.manifest.bytes
            + checkpoint.as_ref().map_or(0, |s| s.snapshot.manifest.bytes);
        while self.entries.len() >= MAX_ENTRIES
            || bytes > budget.saturating_sub(self.entries.values().map(Entry::bytes).sum::<usize>())
        {
            let Some(victim) = self
                .entries
                .iter()
                .min_by_key(|(_, e)| e.used)
                .map(|(k, _)| k.clone())
            else {
                break;
            };
            self.remove(&victim, EvictionReason::Lru);
        }
        self.clock += 1;
        if changes_advert {
            self.generation += 1;
        }
        let advert = advert.map(|advert| Advert { revision: kept.unwrap_or(self.generation), ..advert });
        self.entries.insert(
            key,
            Entry {
                stored,
                checkpoint,
                revision,
                used: self.clock,
                last_used: Instant::now(),
                session_id,
                advert,
            },
        );
    }
    fn serve(&mut self, req: Fetch, config: &Config) -> Reply {
        self.expire();
        let checkpoint_request = matches!(req, Fetch::Checkpoint { .. });
        match req {
            Fetch::Open { key, revision } | Fetch::Checkpoint { key, revision } => {
                let Some(e) = self.entries.get_mut(&key).filter(|e| {
                    e.revision.epoch == revision.epoch && e.revision.sequence >= revision.sequence
                }) else {
                    return Reply::Miss;
                };
                let stored = if checkpoint_request {
                    let Some(stored) = &e.checkpoint else { return Reply::Miss };
                    stored
                } else { &e.stored };
                let Some(staged) = &stored.staged else { return Reply::Miss };
                let leased = self
                    .leases
                    .values()
                    .map(|l| l.stored.snapshot.manifest.bytes)
                    .sum::<usize>();
                if self.leases.len() >= MAX_LEASES
                    || stored.snapshot.manifest.bytes > config.max_bytes.saturating_sub(leased)
                {
                    return Reply::Miss;
                }
                self.clock += 1;
                e.used = self.clock;
                e.last_used = Instant::now();
                let lease = Uuid::new_v4();
                let manifest = Box::new(stored.snapshot.manifest.clone());
                let handle = staged.handle;
                self.leases.insert(
                    lease,
                    Lease {
                        stored: stored.clone(),
                        expires: Instant::now() + config.timeout,
                    },
                );
                Reply::Open {
                    lease,
                    revision: e.revision,
                    manifest,
                    handle,
                    checkpoint: !checkpoint_request && e.checkpoint.is_some(),
                    checkpoint_tokens: if checkpoint_request { None } else {
                        e.checkpoint.as_ref().map(|s| s.snapshot.manifest.tokens.len())
                    },
                }
            }
            Fetch::Close { lease } => {
                self.leases.remove(&lease);
                Reply::Closed
            }
        }
    }
    /// The advertised entries; `None` when generation `after` is current. A cursor newer than the current generation
    /// was never handed out, so it gets the full inventory.
    fn inventory(&self, after: Option<u64>) -> Option<Inventory> {
        let seen = after.filter(|&after| after <= self.generation);
        if seen == Some(self.generation) {
            return None;
        }
        let mut entries: Vec<InventoryEntry> = self
            .entries
            .values()
            .filter_map(|e| {
                let (advert, tokens) = e.advertised()?;
                let tokens = seen.is_none_or(|seen| advert.revision > seen).then(|| tokens.to_vec());
                Some(InventoryEntry { scope: advert.scope.clone(), revision: advert.revision, tokens })
            })
            .collect();
        entries.sort_unstable_by_key(|e| e.revision);
        Some(Inventory { generation: self.generation, reset_epoch: self.reset_epoch, entries })
    }
}

#[derive(Clone)]
pub struct Candidate {
    pub revision: Revision,
    pub snapshot: Option<Arc<Snapshot>>,
    pub aligned: Option<Aligned>,
    staged: Option<Arc<Staged>>,
    local: bool,
    key: String,
}
impl Candidate {
    pub fn is_local(&self) -> bool {
        self.local && self.snapshot.is_some()
    }
    pub fn needs_onboard(&self) -> bool {
        !self.local && self.snapshot.is_some()
    }
}
fn report_prefix_miss(key: &str, manifest: &Manifest, prompt: Prompt) {
    if deepseek_ultrafast_logging::serving() { return; }
    let tokens = manifest.token_prefix(prompt.tokens);
    let matched = image_prefix(tokens, &manifest.images, prompt.images);
    let reason = if tokens == 0 { "token_prefix_mismatch" } else if matched == 0 { "image_mismatch" } else { "outside_saved_tail" };
    deepseek_ultrafast_logging::diagnostic!("KV cache miss: key={key} reason={reason} prompt={} stored={} matched={matched} images={}/{} tail_start={} required_tail={TAIL_READ}",
              prompt.tokens.len(), manifest.tokens.len(), prompt.images.len(), manifest.images.len(), manifest.tail_start);
}

/// Networked backend: Redis ownership directory plus the Velo/RDMA data plane.
struct Peer {
    plane: DataPlane,
    dir: directory::Directory,
    scope: String,
    fetch_slot: Semaphore,
    closing: Arc<AtomicBool>,
    tasks: Vec<JoinHandle<()>>,
}
impl Drop for Peer {
    fn drop(&mut self) {
        self.closing.store(true, Ordering::Release);
        for task in &self.tasks {
            task.abort();
        }
    }
}

/// Upper bound on remembered session records of the local ledger.
const MAX_RECORDS: usize = 8 * MAX_ENTRIES;
struct Record {
    sequence: u64,
    touched: u64,
}
/// Process-local ownership ledger standing in for the Redis directory: one monotonic
/// sequence per session so a publication that observed an older revision is rejected,
/// also after its snapshot was evicted. Bounded; records of resident entries are never
/// dropped, any other record is dropped least-recently-touched first, which fences the
/// in-flight publication that observed it (the same effect as Redis record expiry).
struct Ledger {
    epoch: Uuid,
    next: u64,
    clock: u64,
    capacity: usize,
    records: HashMap<String, Record>,
}
impl Ledger {
    fn new(capacity: usize) -> Self {
        Self { epoch: Uuid::new_v4(), next: 0, clock: 0, capacity, records: HashMap::new() }
    }
    fn revision(&self, sequence: u64) -> Revision {
        Revision { epoch: self.epoch, sequence }
    }
    fn lookup(&mut self, key: &str, resident: &HashMap<String, Entry>) -> Revision {
        self.clock += 1;
        if let Some(record) = self.records.get_mut(key) {
            record.touched = self.clock;
            let sequence = record.sequence;
            return self.revision(sequence);
        }
        if self.records.len() >= self.capacity
            && let Some(victim) = self.records.iter()
                .filter(|(k, _)| !resident.contains_key(*k))
                .min_by_key(|(_, r)| r.touched)
                .map(|(k, _)| k.clone())
        {
            self.records.remove(&victim);
        }
        self.next += 1;
        self.records.insert(key.into(), Record { sequence: self.next, touched: self.clock });
        self.revision(self.next)
    }
    fn claim(&mut self, key: &str, expected: Revision) -> Result<Revision> {
        ensure!(expected.epoch == self.epoch, "KV directory: epoch changed");
        let record = self.records.get_mut(key).filter(|r| r.sequence == expected.sequence)
            .ok_or_else(|| anyhow::anyhow!("KV directory: ownership changed, expired or restarted"))?;
        self.next += 1;
        self.clock += 1;
        record.sequence = self.next;
        record.touched = self.clock;
        Ok(self.revision(self.next))
    }
}
/// Local backend: resident snapshots only; no Redis, listener, RDMA or Velo.
struct Local {
    /// Always taken while holding `PeerCache::state`, never across an await.
    ledger: std::sync::Mutex<Ledger>,
}
impl Local {
    fn ledger(&self) -> std::sync::MutexGuard<'_, Ledger> {
        self.ledger.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
    }
}

enum Backend {
    Peer(Peer),
    Local(Local),
}
impl Backend {
    fn closed(&self) -> &'static str {
        match self {
            Self::Peer(_) => "KV ownership subscriber/directory unavailable",
            Self::Local(_) => "KV local cache is shut down",
        }
    }
}

pub struct PeerCache {
    config: Config,
    state: Arc<Mutex<State>>,
    backend: Backend,
}
async fn subscribe(client: &redis::Client, channel: &str) -> Result<impl futures::Stream<Item = redis::Msg> + use<>> {
    let mut pubsub = client.get_async_pubsub().await?;
    pubsub.subscribe(channel).await?;
    Ok(pubsub.into_on_message())
}
impl PeerCache {
    /// Starts a cache for this process only: the snapshots live in host memory under the
    /// same budgets, validation, LRU eviction and monotonic publication rules as
    /// [`PeerCache::start`], but nothing is networked. It performs no I/O and needs no
    /// async runtime. `redis_url`, `directory_prefix`, `bind`, `rdma_bytes` and `timeout`
    /// are ignored; candidates are always local and never need onboarding.
    pub fn start_local(config: Config) -> Result<Self> {
        config.validate_cache()?;
        let ledger = Ledger::new(MAX_RECORDS);
        let state = Arc::new(Mutex::new(State {
            watching: true,
            epoch: Some(ledger.epoch),
            ..Default::default()
        }));
        Ok(Self {
            config,
            state,
            backend: Backend::Local(Local { ledger: std::sync::Mutex::new(ledger) }),
        })
    }
    pub async fn start(config: Config) -> Result<Self> {
        config.validate_cache()?;
        ensure!(
            config.rdma_bytes > 0 && !config.timeout.is_zero(),
            "invalid KV limits"
        );
        ensure!(
            !config.bind.ip().is_unspecified(),
            "KV bind must be a routable IP, not a wildcard"
        );
        directory::validate_prefix(&config.directory_prefix)?;
        let redis = redis::Client::open(config.redis_url.as_str())?;
        let plane = DataPlane::start(config.bind, config.rdma_bytes, config.timeout).await
            .inspect_err(|_| deepseek_ultrafast_logging::kv_failure("startup"))?;
        Self::connect(config, plane, redis).await
    }
    async fn connect(config: Config, plane: DataPlane, redis: redis::Client) -> Result<Self> {
        let scope = digest(
            format!(
                "rdma-v4\0{}\0snapshot-v{VERSION}",
                config.fingerprint
            )
            .as_bytes(),
        );
        let closing = Arc::new(AtomicBool::new(false));
        let (dir, epoch, messages) = tokio::time::timeout(config.timeout, async {
            loop {
                let attempt = async {
                    let dir = directory::Directory::connect(&redis, &config.directory_prefix, config.timeout).await?;
                    let epoch = dir.epoch().await?;
                    let messages = subscribe(&redis, &dir.events(&scope)).await?;
                    Ok::<_, anyhow::Error>((dir, epoch, messages))
                };
                match attempt.await {
                    Ok(connected) => break connected,
                    Err(e) => {
                        deepseek_ultrafast_logging::redis_failure("kv", "connect");
                        deepseek_ultrafast_logging::diagnostic!("KV Redis directory startup retry: {e:#}");
                    }
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
            }
        })
        .await
        .map_err(|_| {
            deepseek_ultrafast_logging::redis_failure("kv", "startup_timeout");
            anyhow::anyhow!("Redis directory unavailable within startup timeout")
        })?;
        let state = Arc::new(Mutex::new(State {
            watching: true,
            epoch: Some(epoch),
            ..Default::default()
        }));
        let hs = state.clone();
        let hc = config.clone();
        plane.velo.register_handler(
            Handler::typed_unary_async(HANDLER, move |ctx: TypedContext<Fetch>| {
                let (state, config) = (hs.clone(), hc.clone());
                async move { Ok(state.lock().await.serve(ctx.input, &config)) }
            })
            .build(),
        )?;
        let watched = state.clone();
        let own = plane.velo.instance_id();
        let (client, channel, stop) = (redis.clone(), dir.events(&scope), closing.clone());
        let watch = tokio::spawn(async move {
            let mut messages = Some(messages);
            loop {
                if let Some(mut stream) = messages.take() {
                    while let Some(message) = stream.next().await {
                        let Ok(payload) = message.get_payload::<Vec<u8>>() else { continue };
                        if let Ok(event) = serde_json::from_slice::<Onboarded>(&payload) {
                            let owner = event.owner();
                            let mut state = watched.lock().await;
                            if event.peer.instance_id() != own {
                                state.invalidate(&event.key, owner.revision);
                            }
                            let evictions = state.take_evictions();
                            drop(state);
                            evictions.into_iter().for_each(deepseek_ultrafast_logging::emit);
                        }
                    }
                    if stop.load(Ordering::Acquire) { return; }
                    let mut state = watched.lock().await;
                    state.watching = false;
                    state.entries.clear();
                    drop(state);
                    deepseek_ultrafast_logging::redis_failure("kv", "ownership_subscription_closed");
                }
                tokio::time::sleep(Duration::from_millis(200)).await;
                match subscribe(&client, &channel).await {
                    Ok(stream) => messages = Some(stream),
                    Err(e) => deepseek_ultrafast_logging::diagnostic!("KV ownership resubscribe failed: {e:#}"),
                }
            }
        });
        let checked = state.clone();
        let (check_dir, scope2) = (dir.clone(), scope.clone());
        let reconcile = tokio::spawn(async move {
            let mut tick = tokio::time::interval(Duration::from_secs(1));
            loop {
                tick.tick().await;
                let entries = {
                    let mut state = checked.lock().await;
                    state.expire();
                    state
                        .entries
                        .iter()
                        .map(|(k, e)| (k.clone(), e.revision))
                        .collect::<Vec<_>>()
                };
                let reply = check_dir.check(&scope2, &entries).await;
                let mut state = checked.lock().await;
                match reply {
                    Ok((epoch, invalid)) => {
                        state.epoch(epoch);
                        for index in invalid {
                            let (key, revision) = &entries[index];
                            if state
                                .entries
                                .get(key)
                                .is_some_and(|e| e.revision == *revision)
                            {
                                state.remove(key, EvictionReason::OwnershipInvalidated);
                            }
                        }
                        state.watching = true;
                    }
                    Err(error) => {
                        if state.watching {
                            deepseek_ultrafast_logging::diagnostic!(
                                "KV directory reconciliation failed; discarding local cache: {error:#}"
                            );
                        }
                        state.entries.clear();
                        state.watching = false;
                    }
                }
                let evictions = state.take_evictions();
                drop(state);
                evictions.into_iter().for_each(deepseek_ultrafast_logging::emit);
            }
        });
        Ok(Self {
            config,
            state,
            backend: Backend::Peer(Peer {
                plane,
                dir,
                scope,
                fetch_slot: Semaphore::new(1),
                closing,
                tasks: vec![watch, reconcile],
            }),
        })
    }
    pub fn fingerprint(&self) -> &str {
        &self.config.fingerprint
    }
    #[allow(
        clippy::misnamed_getters,
        reason = "Capture callers require the per-image bound, not LRU capacity"
    )]
    pub fn max_bytes(&self) -> usize {
        self.config.max_snapshot_bytes
    }
    async fn owner(&self, net: &Peer, key: &str) -> Result<directory::Owner> {
        let owner = net.dir.lookup(&net.scope, key).await?;
        let mut state = self.state.lock().await;
        state.epoch(owner.revision.epoch);
        Ok(owner)
    }
    pub async fn revalidate(&self, session: &str, prompt: Prompt<'_>, candidate: Candidate) -> Result<Candidate> {
        let key = digest(session.as_bytes());
        ensure!(candidate.key == key, "queued KV candidate belongs to another session");
        let net = match &self.backend {
            Backend::Local(local) => return self.lookup_resident(local, key, prompt).await,
            Backend::Peer(net) => net,
        };
        let owner = self.owner(net, &key).await?;
        if owner.peer.as_ref().is_some_and(|p| p.instance_id() == net.plane.velo.instance_id()) {
            return Ok(self.local_candidate(key, owner.revision, prompt).await);
        } else if !candidate.local && owner.peer.is_some() && owner.revision == candidate.revision {
            return Ok(candidate);
        }
        Ok(Candidate {
            revision: owner.revision, snapshot: None, aligned: None, staged: None, local: false,
            ..candidate
        })
    }

    async fn local_candidate(&self, key: String, revision: Revision, prompt: Prompt<'_>) -> Candidate {
        let mut state = self.state.lock().await;
        self.resident(&mut state, key, revision, prompt)
    }
    /// Local-backend lookup: the ledger supplies the revision, resident entries the snapshot.
    async fn lookup_resident(&self, local: &Local, key: String, prompt: Prompt<'_>) -> Result<Candidate> {
        let mut state = self.state.lock().await;
        ensure!(state.watching, "{}", self.backend.closed());
        let revision = local.ledger().lookup(&key, &state.entries);
        Ok(self.resident(&mut state, key, revision, prompt))
    }
    fn resident(&self, state: &mut State, key: String, revision: Revision, prompt: Prompt<'_>) -> Candidate {
        let mut candidate = Candidate {
            revision, snapshot: None, aligned: None, staged: None, local: true,
            key: key.clone(),
        };
        let tokens = prompt.tokens;
        if tokens.len() <= 1 { return candidate; }
        state.clock += 1;
        let clock = state.clock;
        if let Some(e) = state.entries.get_mut(&key).filter(|e| {
            e.revision.epoch == revision.epoch && e.revision.sequence >= revision.sequence
        }) {
            candidate.revision = e.revision;
            if let Some((stored, aligned)) = e.select_by(tokens.len(), |m| self.reuse(m, prompt)) {
                if !Arc::ptr_eq(stored, &e.stored) {
                    deepseek_ultrafast_logging::diagnostic!("KV input checkpoint reused: key={key} prompt={}", tokens.len());
                }
                candidate.snapshot = Some(stored.snapshot.clone());
                candidate.aligned = aligned;
                candidate.staged = stored.staged.clone();
                e.used = clock;
                e.last_used = Instant::now();
            } else {
                report_prefix_miss(&key, &e.stored.snapshot.manifest, prompt);
            }
        } else {
            deepseek_ultrafast_logging::diagnostic!("KV cache miss: key={key} reason=local_entry_unavailable prompt={}", tokens.len());
        }
        candidate
    }

    pub async fn lookup(&self, session: &str, prompt: Prompt<'_>) -> Result<Candidate> {
        let key = digest(session.as_bytes());
        match &self.backend {
            Backend::Local(local) => self.lookup_resident(local, key, prompt).await,
            Backend::Peer(net) => self.lookup_peer(net, key, prompt).await,
        }
    }
    async fn lookup_peer(&self, net: &Peer, key: String, prompt: Prompt<'_>) -> Result<Candidate> {
        let _slot = net.fetch_slot.acquire().await?;
        let owner = self.owner(net, &key).await?;
        let tokens = prompt.tokens;
        let mut candidate = Candidate {
            revision: owner.revision,
            snapshot: None,
            aligned: None,
            staged: None,
            local: false,
            key: key.clone(),
        };
        if tokens.len() <= 1 { return Ok(candidate); }
        let Some(peer) = owner.peer else {
            deepseek_ultrafast_logging::diagnostic!("KV cache miss: key={key} reason=no_directory_owner prompt={}", tokens.len());
            return Ok(candidate);
        };
        if peer.instance_id() == net.plane.velo.instance_id() {
            return Ok(self.local_candidate(key, owner.revision, prompt).await);
        }
        {
            let mut state = self.state.lock().await;
            state.invalidate(&key, owner.revision);
            let evictions = state.take_evictions();
            drop(state);
            evictions.into_iter().for_each(deepseek_ultrafast_logging::emit);
        }
        net.plane.register_peer(peer.clone()).inspect_err(|_| deepseek_ultrafast_logging::kv_failure("register_peer"))?;
        let mut best: Option<Offer> = None;
        for checkpoint_request in [false, true] {
            let request = if checkpoint_request {
                Fetch::Checkpoint { key: key.clone(), revision: candidate.revision }
            } else {
                Fetch::Open { key: key.clone(), revision: candidate.revision }
            };
            let reply = match self.rpc(net, &peer, request).await {
                Ok(reply) => reply,
                Err(e) => {
                    deepseek_ultrafast_logging::diagnostic!("KV donor unavailable before transfer: key={key} {e:#}");
                    break;
                }
            };
            let Reply::Open { lease, revision, manifest, handle, checkpoint, checkpoint_tokens } = reply else {
                deepseek_ultrafast_logging::diagnostic!("KV cache miss: key={key} reason=donor_entry_unavailable prompt={}", tokens.len());
                break;
            };
            if revision.epoch != candidate.revision.epoch || revision.sequence < candidate.revision.sequence {
                let _ = self.rpc(net, &peer, Fetch::Close { lease }).await;
                if let Some(offer) = best { let _ = self.rpc(net, &peer, Fetch::Close { lease: offer.lease }).await; }
                return Err(RdmaRequired("donor returned a stale/different-epoch revision".into()).into());
            }
            candidate.revision = revision;
            let (common, aligned) = match manifest.validate(&self.config.fingerprint, self.config.max_seq, self.config.max_snapshot_bytes) {
                Ok(()) => self.reuse(&manifest, prompt),
                Err(e) => { deepseek_ultrafast_logging::diagnostic!("KV incompatible candidate: key={key} {e:#}"); (0, None) }
            };
            if common > 0 && best.as_ref().is_none_or(|offer| common > offer.common) {
                if let Some(offer) = best.take() { let _ = self.rpc(net, &peer, Fetch::Close { lease: offer.lease }).await; }
                if checkpoint_request {
                    deepseek_ultrafast_logging::diagnostic!("KV input checkpoint reused: key={key} prefix={common} prompt={}", tokens.len());
                }
                best = Some(Offer { lease, revision, manifest, handle, common, aligned });
            } else {
                if common == 0 && best.is_none() && !checkpoint { report_prefix_miss(&key, &manifest, prompt); }
                let _ = self.rpc(net, &peer, Fetch::Close { lease }).await;
            }
            let limit = checkpoint_tokens.unwrap_or(usize::MAX).min(tokens.len() - 1);
            if !checkpoint || best.as_ref().is_some_and(|offer| offer.common >= limit) { break; }
        }
        if let Some(Offer { lease, revision, manifest, handle, aligned, .. }) = best {
            let result = self.receive(net, &key, &peer, *manifest, handle, aligned.as_ref().map_or(prompt, Aligned::prompt)).await;
            let _ = self.rpc(net, &peer, Fetch::Close { lease }).await;
            candidate.revision = revision;
            if let Some((snapshot, staged)) = result? {
                candidate.snapshot = Some(snapshot);
                candidate.aligned = aligned;
                candidate.staged = staged;
            }
        }
        Ok(candidate)
    }
    fn reuse(&self, manifest: &Manifest, prompt: Prompt) -> (usize, Option<Aligned>) {
        let exact = manifest.reusable_prefix(prompt);
        if let Some(text) = &self.config.token_text
            && let Some(aligned) = align(&manifest.tokens, prompt, text) {
            let common = manifest.reusable_prefix(aligned.prompt());
            if common > exact {
                return (common, Some(aligned));
            }
        }
        (exact, None)
    }
    async fn rpc(&self, net: &Peer, peer: &PeerInfo, request: Fetch) -> Result<Reply> {
        tokio::time::timeout(
            self.config.timeout,
            net.plane
                .velo
                .typed_unary::<Reply>(HANDLER)?
                .payload(request)?
                .instance(peer.instance_id())
                .send(),
        )
        .await
        .inspect_err(|_| deepseek_ultrafast_logging::kv_failure("control_timeout"))?
        .inspect_err(|_| deepseek_ultrafast_logging::kv_failure("control_request"))
    }
    async fn receive(
        &self,
        net: &Peer,
        key: &str,
        peer: &PeerInfo,
        manifest: Manifest,
        handle: DataHandle,
        prompt: Prompt<'_>,
    ) -> Result<Option<(Arc<Snapshot>, Option<Arc<Staged>>)>> {
        if let Err(e) = manifest.validate(
            &self.config.fingerprint,
            self.config.max_seq,
            self.config.max_snapshot_bytes,
        ) {
            deepseek_ultrafast_logging::diagnostic!("KV incompatible candidate: key={key} {e:#}");
            return Ok(None);
        }
        if manifest.reusable_prefix(prompt) == 0 {
            report_prefix_miss(key, &manifest, prompt);
            return Ok(None);
        }
        ensure!(
            handle.unpack().0 == peer.worker_id(),
            RdmaRequired("donor handle names another worker".into())
        );
        let data = tokio::time::timeout(
            self.config.timeout,
            net.plane.receive(handle, manifest.bytes),
        )
        .await
        .map_err(|error| { deepseek_ultrafast_logging::kv_failure("get_timeout"); rdma::required(error) })?
        .inspect_err(|_| deepseek_ultrafast_logging::kv_failure("get"))?;
        let snapshot = Arc::new(Snapshot { manifest, data });
        snapshot
            .validate(
                &self.config.fingerprint,
                self.config.max_seq,
                self.config.max_snapshot_bytes,
            )
            .map_err(rdma::required)?;
        let staged = Some(net.plane.stage(&snapshot.data).await
            .inspect_err(|_| deepseek_ultrafast_logging::kv_failure("registration"))?);
        Ok(Some((snapshot, staged)))
    }
    pub async fn onboard_named(&self, session: &str, candidate: &Candidate, session_id: Option<Arc<str>>) -> Result<Revision> {
        ensure!(matches!(self.backend, Backend::Peer(_)), "a local KV cache has no donor to onboard from");
        let stored = Arc::new(Stored {
            snapshot: candidate
                .snapshot
                .clone()
                .ok_or_else(|| anyhow::anyhow!("cannot onboard a miss"))?,
            staged: Some(candidate
                .staged
                .clone()
                .ok_or_else(|| anyhow::anyhow!("candidate is not RDMA staged"))?),
        });
        self.announce(session, candidate.revision, stored, None, session_id).await
    }
    pub async fn publish(
        &self,
        session: &str,
        revision: Revision,
        snapshot: Arc<Snapshot>,
    ) -> Result<Revision> {
        let input_tokens = snapshot.manifest.tokens.len();
        self.publish_with_input(session, revision, snapshot, input_tokens).await
    }
    pub async fn publish_with_input(
        &self,
        session: &str,
        revision: Revision,
        snapshot: Arc<Snapshot>,
        input_tokens: usize,
    ) -> Result<Revision> {
        self.publish_with_input_named(session, revision, snapshot, input_tokens, None).await
    }
    pub async fn publish_with_input_named(
        &self, session: &str, revision: Revision, snapshot: Arc<Snapshot>,
        input_tokens: usize, session_id: Option<Arc<str>>,
    ) -> Result<Revision> {
        ensure!(input_tokens > 0 && input_tokens <= snapshot.manifest.tokens.len(),
                "invalid KV publication input boundary");
        snapshot.validate_published(
            &self.config.fingerprint,
            self.config.max_seq,
            self.config.max_snapshot_bytes,
        )?;
        let staged = match &self.backend {
            Backend::Peer(net) => Some(net.plane.stage(&snapshot.data).await
                .inspect_err(|_| deepseek_ultrafast_logging::kv_failure("registration"))?),
            Backend::Local(_) => None,
        };
        self.announce(session, revision, Arc::new(Stored { snapshot, staged }), Some(input_tokens), session_id)
            .await
    }
    async fn claim(&self, key: &str, expected: Revision) -> Result<Revision> {
        match &self.backend {
            Backend::Peer(net) => net.dir.claim(&net.scope, key, expected, &net.plane.velo.peer_info()).await
                .map(|owner| owner.revision)
                .inspect_err(directory::log_failure),
            Backend::Local(local) => local.ledger().claim(key, expected),
        }
    }
    async fn announce(
        &self,
        session: &str,
        revision: Revision,
        stored: Arc<Stored>,
        input_tokens: Option<usize>,
        session_id: Option<Arc<str>>,
    ) -> Result<Revision> {
        let key = digest(session.as_bytes());
        let mut state = self.state.lock().await;
        ensure!(state.watching, "{}", self.backend.closed());
        ensure!(
            state.epoch == Some(revision.epoch),
            "local directory epoch advanced"
        );
        ensure!(
            state
                .entries
                .get(&key)
                .is_none_or(|e| e.revision.epoch == revision.epoch
                    && e.revision.sequence <= revision.sequence),
            "local ownership generation advanced"
        );
        let outcome = match self.claim(&key, revision).await {
            Ok(next) => {
                // Only the local backend keeps an inventory; a peer cache is advertised through its directory.
                let advert = match &self.backend {
                    Backend::Local(_) => Advert::of(session, &stored.snapshot.manifest, input_tokens),
                    Backend::Peer(_) => None,
                };
                state.install_named(key, next, stored, self.config.max_bytes,
                    input_tokens.map(|input| (revision, input)), session_id, advert);
                Ok(next)
            }
            Err(error) => {
                if state
                    .entries
                    .get(&key)
                    .is_some_and(|e| e.revision == revision)
                {
                    state.remove(&key, EvictionReason::OwnershipInvalidated);
                }
                Err(error)
            }
        };
        let evictions = state.take_evictions();
        drop(state);
        evictions.into_iter().for_each(deepseek_ultrafast_logging::emit);
        outcome
    }
    /// Clears the process-local store. Rotating the epoch also rejects snapshots from
    /// a publisher that was already finishing a capture when reset was requested.
    pub async fn clear_local(&self) -> Result<()> {
        let Backend::Local(local) = &self.backend else {
            anyhow::bail!("a local reset is not supported in peer cache mode");
        };
        let mut state = self.state.lock().await;
        ensure!(state.watching, "{}", self.backend.closed());
        let mut ledger = local.ledger();
        *ledger = Ledger::new(ledger.capacity);
        let generation = state.generation;
        state.epoch(ledger.epoch);
        // A reset changes the inventory even when it held nothing, and counts once however much it dropped.
        state.generation = generation + 1;
        state.reset_epoch += 1;
        Ok(())
    }
    /// Metadata of the snapshots this local cache advertises (see [`Inventory`]), or `None` when generation `after`
    /// is still current. Only a resident snapshot of a [`scoped_session`] that holds no images, restores from token 0
    /// and was published with its input boundary is advertised, with its input tokens only; the input checkpoint
    /// an entry may keep is not. Tokens are copied only for entries newer than `after`.
    pub async fn snapshot_inventory(&self, after: Option<u64>) -> Result<Option<Inventory>> {
        ensure!(matches!(self.backend, Backend::Local(_)), "a snapshot inventory is only kept in local cache mode");
        let state = self.state.lock().await;
        ensure!(state.watching, "{}", self.backend.closed());
        Ok(state.inventory(after))
    }

    pub async fn shutdown(&self) {
        if let Backend::Peer(net) = &self.backend {
            net.closing.store(true, Ordering::Release);
            for task in &net.tasks {
                task.abort();
            }
        }
        {
            let mut state = self.state.lock().await;
            state.watching = false;
            state.clear();
            state.leases.clear();
            if let Backend::Local(local) = &self.backend {
                local.ledger().records.clear();
            }
        }
        if let Backend::Peer(net) = &self.backend {
            net.plane.shutdown().await;
        }
    }
}

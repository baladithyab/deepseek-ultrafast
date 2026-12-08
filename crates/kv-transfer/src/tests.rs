use super::*;
fn config() -> Config {
    Config {
        redis_url: DEFAULT_REDIS_URL.into(),
        directory_prefix: DEFAULT_DIRECTORY_PREFIX.into(),
        fingerprint: "p".into(),
        bind: "127.0.0.1:0".parse().unwrap(),
        max_bytes: 8,
        max_snapshot_bytes: 8,
        rdma_bytes: 16 << 20,
        max_seq: 10,
        timeout: Duration::from_secs(1),
        token_text: None,
    }
}
fn revision(n: u64) -> Revision {
    Revision {
        epoch: Uuid::nil(),
        sequence: n,
    }
}
fn image(byte: u8) -> Arc<Stored> {
    let snapshot = Arc::new(Snapshot::new(
        "p".into(),
        vec![1, 2],
        0,
        [0, 2, 2],
        vec![8],
        vec![byte; 8].into(),
    ));
    let staged = rdma::heap_stage(snapshot.data.clone());
    Arc::new(Stored { snapshot, staged: Some(staged) })
}
#[test]
fn lease_pins_registered_generation_across_invalidation_replacement_and_lru() {
    let mut state = State::default();
    let cfg = config();
    let old = image(1);
    let weak = Arc::downgrade(&old);
    state.insert("s".into(), revision(10), old, cfg.max_bytes);
    let Reply::Open { lease, handle, .. } = state.serve(
        Fetch::Open {
            key: "s".into(),
            revision: revision(10),
        },
        &cfg,
    ) else {
        panic!()
    };
    state.invalidate("s", revision(9));
    state.invalidate("s", revision(10));
    assert_eq!(state.entries.len(), 1);
    state.invalidate("s", revision(11));
    assert!(state.entries.is_empty());
    state.insert("s".into(), revision(12), image(2), cfg.max_bytes);
    assert_eq!(state.leases[&lease].stored.staged.as_ref().unwrap().handle, handle);
    assert_eq!(&state.leases[&lease].stored.snapshot.data[..], &[1; 8]);
    assert!(weak.upgrade().is_some());
    state.serve(Fetch::Close { lease }, &cfg);
    assert!(
        weak.upgrade().is_none(),
        "closing final lease releases old staging"
    );
    assert_eq!(state.entries["s"].revision, revision(12));
    state.insert("other".into(), revision(13), image(3), cfg.max_bytes);
    assert!(!state.entries.contains_key("s"));
    assert_eq!(state.entries.len(), 1);
}

#[test]
fn entries_serve_identical_images_and_stop_at_a_changed_one() {
    const IM: i32 = 129264;
    let span = |start: usize, len: usize, pixels: u8| snapshot::ImageSpan {
        start, end: start + len, height: 3, width: 3, digest: [pixels; 32],
    };
    let stored = |tokens: Vec<i32>, images: Vec<snapshot::ImageSpan>| {
        let n = tokens.len();
        let snapshot = Arc::new(Snapshot::encoded("p".into(), tokens, images, 0, [0, n, n], vec![Segment::raw(8)], vec![1u8; 8].into()));
        let staged = rdma::heap_stage(snapshot.data.clone());
        Arc::new(Stored { snapshot, staged: Some(staged) })
    };
    let prompt = vec![1, 2, IM, IM, IM, 3, 4];
    let mut full = prompt.clone();
    full.extend([7, 8]);
    let a = span(2, 3, 1);
    let entry = Entry {
        stored: stored(full, vec![a]),
        checkpoint: Some(stored(prompt.clone(), vec![a])),
        revision: revision(1), used: 0, last_used: Instant::now(), session_id: None, advert: None,
    };
    let next = full_with(&entry, &[9, IM, IM, IM, 5, 6]);
    let b = span(10, 3, 2);
    let selected = entry.select(Prompt::new(&next, &[a, b], TokenMatch::Exact)).expect("hit");
    assert!(Arc::ptr_eq(selected, &entry.stored));
    assert_eq!(selected.snapshot.manifest.reusable_prefix(Prompt::new(&next, &[a, b], TokenMatch::Exact)), 9);
    let changed = span(2, 3, 9);
    let selected = entry.select(Prompt::new(&next, &[changed, b], TokenMatch::Exact)).expect("the leading text");
    assert_eq!(selected.snapshot.manifest.reusable_prefix(Prompt::new(&next, &[changed, b], TokenMatch::Exact)), 2);
    assert_eq!(entry.stored.snapshot.manifest.reusable_prefix(Prompt::text(&next)), 2);
    let mut rewrite = prompt.clone();
    rewrite.extend([70, 80]);
    let selected = entry.select(Prompt::new(&rewrite, &[a], TokenMatch::Exact)).expect("input");
    assert_eq!(selected.snapshot.manifest.reusable_prefix(Prompt::new(&rewrite, &[a], TokenMatch::Exact)), 7);
    assert_eq!(entry.checkpoint.as_ref().unwrap().snapshot.manifest.reusable_prefix(Prompt::new(&rewrite, &[a], TokenMatch::Exact)), 7);
    let lead = vec![IM, IM, IM, 3, 4, 7, 8];
    let front = span(0, 3, 1);
    let entry = Entry {
        stored: stored(lead.clone(), vec![front]), checkpoint: None,
        revision: revision(1), used: 0, last_used: Instant::now(), session_id: None, advert: None,
    };
    let later = |images: Vec<snapshot::ImageSpan>| {
        let mut m = stored(lead.clone(), images).snapshot.manifest.clone();
        m.tail_start = 1;
        m
    };
    assert!(entry.checkpoint_for(&later(vec![front]), 5).is_some());
    assert!(entry.checkpoint_for(&later(vec![span(0, 3, 9)]), 5).is_none());
    assert!(entry.select(Prompt::new(&lead, &[front], TokenMatch::Exact)).is_some());
    assert!(entry.select(Prompt::new(&lead, &[span(0, 3, 9)], TokenMatch::Exact)).is_none());
    let other = span(0, 3, 9);
    let entry = Entry {
        stored: stored(lead.clone(), vec![other]), checkpoint: Some(stored(lead.clone(), vec![front])),
        revision: revision(1), used: 0, last_used: Instant::now(), session_id: None, advert: None,
    };
    let selected = entry.select(Prompt::new(&lead, &[front], TokenMatch::Exact)).expect("the checkpoint's pixels");
    assert!(Arc::ptr_eq(selected, entry.checkpoint.as_ref().unwrap()));
    let selected = entry.select(Prompt::new(&lead, &[other], TokenMatch::Exact)).expect("the current snapshot's pixels");
    assert!(Arc::ptr_eq(selected, &entry.stored));
    assert!(entry.select(Prompt::new(&lead, &[span(0, 3, 5)], TokenMatch::Exact)).is_none());
}
fn full_with(entry: &Entry, tail: &[i32]) -> Vec<i32> {
    let mut next = entry.stored.snapshot.manifest.tokens.clone();
    next.extend_from_slice(tail);
    next
}

#[test]
fn unstaged_resident_snapshots_are_never_served_to_peers() {
    let mut state = State::default();
    let cfg = config();
    let snapshot = Arc::new(Snapshot::new("p".into(), vec![1, 2], 0, [0, 2, 2], vec![8], vec![1; 8].into()));
    state.insert("s".into(), revision(1), Arc::new(Stored { snapshot, staged: None }), cfg.max_bytes);
    for request in [
        Fetch::Open { key: "s".into(), revision: revision(1) },
        Fetch::Checkpoint { key: "s".into(), revision: revision(1) },
    ] {
        assert!(matches!(state.serve(request, &cfg), Reply::Miss));
    }
    assert!(state.leases.is_empty());
}

// Local backend. No Redis, no listener, no Velo/RDMA plane: these run with --no-default-features.

/// Network fields are deliberately unusable: a malformed Redis URL, a wildcard bind,
/// no registered memory and no timeout. Only the cache budgets are meaningful.
fn local_config() -> Config {
    Config {
        redis_url: "not a redis url".into(),
        directory_prefix: String::new(),
        fingerprint: "p".into(),
        bind: "0.0.0.0:0".parse().unwrap(),
        max_bytes: 16,
        max_snapshot_bytes: 8,
        rdma_bytes: 0,
        max_seq: 10,
        timeout: Duration::ZERO,
        token_text: None,
    }
}
fn local_cache() -> PeerCache {
    PeerCache::start_local(local_config()).unwrap()
}
fn snap(tokens: &[i32], byte: u8) -> Arc<Snapshot> {
    let n = tokens.len();
    Arc::new(Snapshot::new("p".into(), tokens.to_vec(), 0, [0, n, n], vec![8], vec![byte; 8].into()))
}
/// Observes the session's revision, then publishes `tokens` against it.
async fn publish(cache: &PeerCache, session: &str, tokens: &[i32], byte: u8) -> Revision {
    let observed = cache.lookup(session, Prompt::text(&[0])).await.unwrap();
    cache.publish(session, observed.revision, snap(tokens, byte)).await.unwrap()
}
/// The resident entry of a session: its revision and the first payload byte.
async fn resident(cache: &PeerCache, session: &str) -> Option<(Revision, u8)> {
    let state = cache.state.lock().await;
    state.entries.get(&digest(session.as_bytes())).map(|e| (e.revision, e.stored.snapshot.data[0]))
}

#[test]
fn local_start_needs_no_runtime_redis_or_bind_and_validates_budgets() {
    // A plain test: without an async runtime any spawn, Handle::current or I/O would panic.
    let cache = local_cache();
    assert_eq!(cache.fingerprint(), "p");
    assert_eq!(cache.max_bytes(), 8);
    assert!(matches!(cache.backend, Backend::Local(_)));
    {
        let state = cache.state.try_lock().unwrap();
        assert!(state.watching && state.entries.is_empty() && state.epoch.is_some());
    }
    let bad: [fn(&mut Config); 5] = [
        |c| c.fingerprint.clear(),
        |c| c.max_bytes = 0,
        |c| c.max_snapshot_bytes = 0,
        |c| c.max_snapshot_bytes = c.max_bytes + 1,
        |c| c.max_seq = 0,
    ];
    for break_it in bad {
        let mut config = local_config();
        break_it(&mut config);
        assert!(PeerCache::start_local(config).is_err());
    }
}

async fn start_error(config: &Config) -> String {
    PeerCache::start(config.clone()).await.err().unwrap().to_string()
}

#[tokio::test]
async fn networked_start_still_rejects_bad_config_before_any_io() {
    let mut cfg = local_config();
    cfg.fingerprint.clear();
    assert!(start_error(&cfg).await.contains("KV profile required"));
    cfg.fingerprint = "p".into();
    assert!(start_error(&cfg).await.contains("invalid KV limits"), "no RDMA budget");
    cfg.rdma_bytes = 1;
    assert!(start_error(&cfg).await.contains("invalid KV limits"), "no timeout");
    cfg.timeout = Duration::from_secs(1);
    assert!(start_error(&cfg).await.contains("routable IP"));
    cfg.bind = "127.0.0.1:0".parse().unwrap();
    assert!(start_error(&cfg).await.contains("invalid KV directory prefix"));
}

#[tokio::test]
async fn local_same_session_hits_and_other_sessions_miss() {
    let cache = local_cache();
    let prompt = [1, 2, 3];
    let miss = cache.lookup("a", Prompt::text(&prompt)).await.unwrap();
    assert!(miss.snapshot.is_none() && !miss.is_local() && !miss.needs_onboard());
    let published = cache.publish("a", miss.revision, snap(&[1, 2], 7)).await.unwrap();
    assert_eq!(published.epoch, miss.revision.epoch);
    assert!(published.sequence > miss.revision.sequence);

    let hit = cache.lookup("a", Prompt::text(&prompt)).await.unwrap();
    assert!(hit.is_local() && !hit.needs_onboard());
    assert!(hit.staged.is_none() && hit.aligned.is_none());
    assert_eq!(hit.revision, published);
    assert_eq!(&hit.snapshot.as_ref().unwrap().data[..], &[7; 8]);

    // Exact tokens: a prompt that shares nothing with the stored tokens reuses nothing.
    let unrelated = cache.lookup("a", Prompt::text(&[9, 9, 9])).await.unwrap();
    assert!(unrelated.snapshot.is_none() && !unrelated.is_local());
    // Another session never sees it and is not given the same revision.
    let other = cache.lookup("b", Prompt::text(&prompt)).await.unwrap();
    assert!(other.snapshot.is_none() && !other.is_local() && !other.needs_onboard());
    assert_ne!(other.revision, hit.revision);
    // A queued candidate cannot be revalidated for another session, only for its own.
    let error = cache.revalidate("b", Prompt::text(&prompt), hit.clone()).await.err().unwrap();
    assert!(error.to_string().contains("another session"), "{error:#}");
    let again = cache.revalidate("a", Prompt::text(&prompt), hit).await.unwrap();
    assert!(again.is_local() && !again.needs_onboard());
    assert_eq!(again.revision, published);
    // A one-token prompt reuses nothing but still reports the revision to publish against.
    let short = cache.lookup("a", Prompt::text(&[1])).await.unwrap();
    assert!(short.snapshot.is_none());
    assert_eq!(short.revision, published);
    // There is no donor to onboard from.
    assert!(cache.onboard_named("a", &again, None).await.is_err());
}

#[tokio::test]
async fn local_publication_is_monotonic_and_rejects_stale_or_invalid_revisions() {
    let cache = local_cache();
    let observed = cache.lookup("a", Prompt::text(&[0])).await.unwrap().revision;
    // Two requests observed the same revision: only the first publication wins.
    let racing = cache.lookup("a", Prompt::text(&[0])).await.unwrap().revision;
    assert_eq!(racing, observed);
    let first = cache.publish("a", observed, snap(&[1, 2], 1)).await.unwrap();
    let stale = cache.publish("a", racing, snap(&[1, 2], 2)).await.err().unwrap();
    assert!(stale.to_string().contains("generation advanced"), "{stale:#}");
    assert_eq!(resident(&cache, "a").await, Some((first, 1)));
    // The same job continues from the revision it was given.
    let second = cache.publish("a", first, snap(&[1, 2, 3], 3)).await.unwrap();
    assert!(second.sequence > first.sequence);
    assert!(cache.publish("a", first, snap(&[1, 2], 4)).await.is_err());
    assert_eq!(resident(&cache, "a").await, Some((second, 3)));
    // Foreign epoch, an invented sequence and a never-observed session are all fenced.
    for invented in [
        Revision { epoch: Uuid::new_v4(), sequence: second.sequence },
        Revision { epoch: second.epoch, sequence: second.sequence + 100 },
    ] {
        assert!(cache.publish("a", invented, snap(&[1, 2], 5)).await.is_err());
    }
    let never = Revision { epoch: second.epoch, sequence: 1 };
    assert!(cache.publish("never-observed", never, snap(&[1, 2], 5)).await.is_err());
    assert_eq!(resident(&cache, "never-observed").await, None);
    // Invalid publications are rejected without consuming the observed revision.
    let current = cache.lookup("a", Prompt::text(&[0])).await.unwrap().revision;
    assert_eq!(current, second);
    let foreign_profile = Arc::new(Snapshot::new("other".into(), vec![1, 2], 0, [0, 2, 2], vec![8], vec![0; 8].into()));
    let oversized = Arc::new(Snapshot::new("p".into(), vec![1, 2], 0, [0, 2, 2], vec![9], vec![0; 9].into()));
    let too_long = Arc::new(Snapshot::new("p".into(), (0..11).collect(), 0, [0, 11, 11], vec![8], vec![0; 8].into()));
    for invalid in [foreign_profile, oversized, too_long] {
        assert!(cache.publish("a", current, invalid).await.is_err());
    }
    assert!(cache.publish_with_input("a", current, snap(&[1, 2], 6), 0).await.is_err());
    assert!(cache.publish_with_input("a", current, snap(&[1, 2], 6), 3).await.is_err());
    assert_eq!(resident(&cache, "a").await, Some((second, 3)));
    assert!(cache.publish("a", current, snap(&[1, 2], 8)).await.is_ok());
}

#[tokio::test]
async fn local_eviction_turns_candidates_into_misses_and_keeps_stale_publications_fenced() {
    let cache = local_cache(); // the budget holds two snapshots
    let a1 = publish(&cache, "a", &[1, 2], 1).await;
    let b1 = publish(&cache, "b", &[3, 4], 2).await;
    let candidate_b = cache.lookup("b", Prompt::text(&[3, 4, 5])).await.unwrap();
    assert!(candidate_b.is_local() && candidate_b.snapshot.is_some());
    assert!(cache.lookup("a", Prompt::text(&[1, 2, 3])).await.unwrap().is_local());
    // "b" is now the least recently used entry, so publishing "c" evicts it.
    let c1 = publish(&cache, "c", &[5, 6], 3).await;
    assert_eq!(resident(&cache, "a").await, Some((a1, 1)));
    assert_eq!(resident(&cache, "b").await, None);
    assert_eq!(resident(&cache, "c").await, Some((c1, 3)));
    // The queued candidate revalidates to a miss instead of resurrecting the freed snapshot.
    let lost = cache.revalidate("b", Prompt::text(&[3, 4, 5]), candidate_b).await.unwrap();
    assert!(lost.snapshot.is_none() && !lost.is_local() && !lost.needs_onboard());
    assert_eq!(lost.revision, b1);
    // Eviction does not forget the session's generation: older observations stay fenced.
    let older = Revision { epoch: b1.epoch, sequence: b1.sequence - 1 };
    let fenced = cache.publish("b", older, snap(&[3, 4], 9)).await.err().unwrap();
    assert!(fenced.to_string().contains("ownership changed"), "{fenced:#}");
    assert_eq!(resident(&cache, "b").await, None);
    // The revision observed after eviction publishes again, within the same budget.
    let again = cache.publish("b", lost.revision, snap(&[3, 4], 9)).await.unwrap();
    assert!(again.sequence > b1.sequence);
    assert_eq!(resident(&cache, "b").await, Some((again, 9)));
    let hit = cache.lookup("b", Prompt::text(&[3, 4, 5])).await.unwrap();
    assert_eq!(hit.revision, again);
    assert_eq!(hit.snapshot.unwrap().data[0], 9);
    assert_eq!(cache.state.lock().await.entries.len(), 2);
}

#[tokio::test]
async fn local_reset_removes_hits_and_rejects_late_publications() {
    let cache = local_cache();
    let prompt = Prompt::text(&[1, 2, 3]);
    let old = publish(&cache, "a", &[1, 2], 1).await;
    let held = cache.lookup("a", prompt).await.unwrap();
    assert!(held.is_local());

    cache.clear_local().await.unwrap();
    let miss = cache.revalidate("a", prompt, held).await.unwrap();
    assert!(miss.snapshot.is_none());
    assert_ne!(miss.revision.epoch, old.epoch);
    assert!(cache.publish("a", old, snap(&[1, 2], 2)).await.is_err());
    cache.publish("a", miss.revision, snap(&[1, 2], 3)).await.unwrap();
    assert_eq!(cache.lookup("a", prompt).await.unwrap().snapshot.unwrap().data[0], 3);

    cache.shutdown().await;
    assert!(cache.clear_local().await.is_err());
}

#[tokio::test]
async fn local_shutdown_clears_the_cache_and_rejects_further_use() {
    let cache = local_cache();
    let revision = publish(&cache, "a", &[1, 2], 1).await;
    let held = cache.lookup("a", Prompt::text(&[1, 2, 3])).await.unwrap();
    cache.shutdown().await;
    {
        let state = cache.state.lock().await;
        assert!(!state.watching && state.entries.is_empty() && state.leases.is_empty());
    }
    let Backend::Local(local) = &cache.backend else { panic!("local backend") };
    assert!(local.ledger().records.is_empty());
    assert!(cache.lookup("a", Prompt::text(&[1, 2, 3])).await.is_err());
    assert!(cache.revalidate("a", Prompt::text(&[1, 2, 3]), held.clone()).await.is_err());
    assert!(cache.publish("a", revision, snap(&[1, 2], 2)).await.is_err());
    // Shutdown is idempotent, and a candidate handed out earlier keeps its own snapshot.
    cache.shutdown().await;
    assert_eq!(&held.snapshot.unwrap().data[..], &[1; 8]);
}

#[test]
fn ledger_is_bounded_and_never_forgets_resident_sessions() {
    let mut ledger = Ledger::new(3);
    let mut resident = HashMap::new();
    let live = ledger.lookup("live", &resident);
    resident.insert("live".to_string(), Entry {
        stored: image(1), checkpoint: None, revision: live, used: 0,
        last_used: Instant::now(), session_id: None, advert: None,
    });
    let first = ledger.lookup("x1", &resident);
    for key in ["x2", "x3", "x4", "x5"] {
        ledger.lookup(key, &resident);
    }
    assert_eq!(ledger.records.len(), 3);
    assert_eq!(ledger.lookup("live", &resident), live);
    // A forgotten session is fenced; asking again mints a newer generation.
    assert!(ledger.claim("x1", first).is_err());
    let again = ledger.lookup("x1", &resident);
    assert!(again.sequence > first.sequence);
    assert!(ledger.claim("x1", first).is_err());
    let claimed = ledger.claim("x1", again).unwrap();
    assert!(claimed.sequence > again.sequence);
    assert!(ledger.claim("x1", again).is_err());
    assert!(ledger.claim("live", Revision { epoch: Uuid::new_v4(), ..live }).is_err());
    assert!(ledger.claim("live", live).is_ok());
}

// Local inventory, read only through the public cache API.

async fn inventory(cache: &PeerCache, after: Option<u64>) -> Option<Inventory> {
    cache.snapshot_inventory(after).await.unwrap()
}
fn listed(generation: u64, reset_epoch: u64, entries: &[(&str, u64, Option<&[i32]>)]) -> Option<Inventory> {
    let entries = entries
        .iter()
        .map(|&(scope, revision, tokens)| InventoryEntry { scope: scope.into(), revision, tokens: tokens.map(<[i32]>::to_vec) })
        .collect();
    Some(Inventory { generation, reset_epoch, entries })
}
/// Observes the session's revision, then publishes `tokens`, of which the first `input` were the request's input.
async fn publish_input(cache: &PeerCache, session: &str, tokens: &[i32], input: usize, byte: u8) -> Revision {
    let observed = cache.lookup(session, Prompt::text(&[0])).await.unwrap();
    cache.publish_with_input(session, observed.revision, snap(tokens, byte), input).await.unwrap()
}
fn roomy_cache() -> PeerCache {
    PeerCache::start_local(Config { max_bytes: 64, ..local_config() }).unwrap()
}

#[tokio::test]
async fn local_inventory_lists_published_scopes_with_their_input_tokens_only() {
    let cache = roomy_cache();
    assert_eq!(inventory(&cache, None).await, listed(0, 0, &[]));
    assert_eq!(inventory(&cache, Some(0)).await, None, "unchanged");
    // Observing a revision is not a publication.
    let a = scoped_session("tenant-a");
    let observed = cache.lookup(&a, Prompt::text(&[1, 2, 3])).await.unwrap();
    assert_eq!(inventory(&cache, Some(0)).await, None);
    // Neither is a publication that fails, whether invalid or against a revision it never observed.
    let foreign = Arc::new(Snapshot::new("other".into(), vec![1, 2], 0, [0, 2, 2], vec![8], vec![0; 8].into()));
    assert!(cache.publish_with_input(&a, observed.revision, foreign, 2).await.is_err());
    let invented = Revision { sequence: observed.revision.sequence + 100, ..observed.revision };
    assert!(cache.publish_with_input(&a, invented, snap(&[1, 2], 1), 2).await.is_err());
    assert_eq!(inventory(&cache, Some(0)).await, None);

    // The generated suffix (token 4) is never advertised.
    cache.publish_with_input(&a, observed.revision, snap(&[1, 2, 3, 4], 1), 3).await.unwrap();
    let first = listed(1, 0, &[("tenant-a", 1, Some(&[1, 2, 3]))]);
    assert_eq!(inventory(&cache, Some(0)).await, first);
    assert_eq!(inventory(&cache, None).await, first);
    assert_eq!(inventory(&cache, Some(1)).await, None);

    // Request-local and other unscoped sessions, vision and snapshots that cannot restore from token 0 are resident
    // but never listed, and do not advance the generation.
    publish_input(&cache, "native-1", &[1, 2, 3], 3, 2).await;
    publish_input(&cache, "plain-session", &[1, 2, 3], 3, 2).await;
    let vision = scoped_session("tenant-v");
    let observed = cache.lookup(&vision, Prompt::text(&[0])).await.unwrap().revision;
    let span = ImageSpan { start: 1, end: 3, height: 1, width: 1, digest: [7; 32] };
    let image = Arc::new(Snapshot::encoded("p".into(), vec![1, 5, 5, 3], vec![span], 0, [0, 4, 4], vec![Segment::raw(8)], vec![3; 8].into()));
    cache.publish_with_input(&vision, observed, image, 4).await.unwrap();
    let tail = scoped_session("tenant-t");
    let observed = cache.lookup(&tail, Prompt::text(&[0])).await.unwrap().revision;
    let floor = Arc::new(Snapshot::new("p".into(), vec![1, 2, 3], 1, [0, 3, 3], vec![8], vec![4; 8].into()));
    cache.publish_with_input(&tail, observed, floor, 3).await.unwrap();
    assert_eq!(cache.state.lock().await.entries.len(), 5);
    // Reusing a listed snapshot only refreshes its LRU position.
    assert!(cache.lookup(&a, Prompt::text(&[1, 2, 3, 9])).await.unwrap().is_local());
    assert_eq!(inventory(&cache, Some(1)).await, None);

    // A second scope arrives; the first, already seen, comes without its tokens.
    publish_input(&cache, &scoped_session("tenant-b"), &[7, 8], 2, 5).await;
    assert_eq!(inventory(&cache, Some(1)).await, listed(2, 0, &[("tenant-a", 1, None), ("tenant-b", 2, Some(&[7, 8]))]));
    assert_eq!(
        inventory(&cache, Some(0)).await,
        listed(2, 0, &[("tenant-a", 1, Some(&[1, 2, 3])), ("tenant-b", 2, Some(&[7, 8]))])
    );
    // A cursor that was never handed out gets everything.
    assert_eq!(inventory(&cache, Some(99)).await, inventory(&cache, None).await);
}

#[tokio::test]
async fn local_inventory_follows_replacement_eviction_and_fenced_publications() {
    let cache = local_cache(); // the budget holds two snapshots
    let (a, b) = (scoped_session("a"), scoped_session("b"));
    let a1 = publish_input(&cache, &a, &[1, 2], 2, 1).await;
    publish_input(&cache, &b, &[3, 4], 2, 2).await;
    assert_eq!(inventory(&cache, None).await, listed(2, 0, &[("a", 1, Some(&[1, 2])), ("b", 2, Some(&[3, 4]))]));

    // A replacement is a new revision of the same scope, with its own input.
    let a2 = cache.publish_with_input(&a, a1, snap(&[1, 2, 5, 6], 3), 3).await.unwrap();
    assert_eq!(inventory(&cache, Some(2)).await, listed(3, 0, &[("b", 2, None), ("a", 3, Some(&[1, 2, 5]))]));
    // The publication that lost the race changes nothing.
    assert!(cache.publish_with_input(&a, a1, snap(&[1, 2], 4), 2).await.is_err());
    assert_eq!(inventory(&cache, Some(3)).await, None);

    // "b" is the least recently used: an unlisted request-local publication evicts it.
    publish_input(&cache, "native-7", &[5, 6], 2, 5).await;
    assert_eq!(resident(&cache, &b).await, None);
    assert_eq!(inventory(&cache, Some(3)).await, listed(4, 0, &[("a", 3, None)]));
    // Evicting an unlisted entry is not a change: "native-7" is the least recently used once "a" is reused.
    assert!(cache.lookup(&a, Prompt::text(&[1, 2, 5, 9])).await.unwrap().is_local());
    let observed = cache.lookup(&b, Prompt::text(&[0])).await.unwrap().revision;
    let b5 = cache.publish_with_input(&b, observed, snap(&[3, 4], 6), 2).await.unwrap();
    assert_eq!(resident(&cache, "native-7").await, None);
    assert_eq!(inventory(&cache, Some(4)).await, listed(5, 0, &[("a", 3, None), ("b", 5, Some(&[3, 4]))]));
    // A replacement that advertises the same input (a completion after its prefill) changes nothing advertised.
    cache.publish_with_input(&b, b5, snap(&[3, 4, 9], 7), 2).await.unwrap();
    assert_eq!(resident(&cache, &b).await.map(|(_, byte)| byte), Some(7));
    assert_eq!(inventory(&cache, Some(5)).await, None);

    // A replacement that can no longer restore from token 0 withdraws the scope.
    let floor = Arc::new(Snapshot::new("p".into(), vec![1, 2, 5, 6, 7], 1, [0, 5, 5], vec![8], vec![7; 8].into()));
    let a3 = cache.publish_with_input(&a, a2, floor, 5).await.unwrap();
    assert_eq!(inventory(&cache, Some(5)).await, listed(6, 0, &[("b", 5, None)]));
    // A later listable replacement brings it back under a new revision.
    cache.publish_with_input(&a, a3, snap(&[1, 2], 8), 2).await.unwrap();
    assert_eq!(inventory(&cache, Some(6)).await, listed(7, 0, &[("b", 5, None), ("a", 7, Some(&[1, 2]))]));
}

#[tokio::test]
async fn local_inventory_reset_and_shutdown() {
    let cache = local_cache();
    let a = scoped_session("a");
    let old = publish_input(&cache, &a, &[1, 2], 2, 1).await;
    assert_eq!(inventory(&cache, None).await, listed(1, 0, &[("a", 1, Some(&[1, 2]))]));

    // A reset drops every entry and counts once, also when there was nothing to drop.
    cache.clear_local().await.unwrap();
    assert_eq!(inventory(&cache, Some(1)).await, listed(2, 1, &[]));
    cache.clear_local().await.unwrap();
    assert_eq!(inventory(&cache, Some(2)).await, listed(3, 2, &[]));
    // A publication that observed the cache before the reset stays out.
    assert!(cache.publish_with_input(&a, old, snap(&[1, 2], 2), 2).await.is_err());
    assert_eq!(inventory(&cache, Some(3)).await, None);
    // Generations keep counting across the reset, so a pre-reset cursor still gets the new entry's tokens.
    publish_input(&cache, &a, &[1, 2], 2, 3).await;
    assert_eq!(inventory(&cache, Some(1)).await, listed(4, 2, &[("a", 4, Some(&[1, 2]))]));

    cache.shutdown().await;
    assert!(cache.snapshot_inventory(None).await.is_err());
    assert!(cache.snapshot_inventory(Some(4)).await.is_err());
}

use anyhow::Result;
use deepseek_ultrafast_kv_transfer::{Config, DEFAULT_DIRECTORY_PREFIX, DEFAULT_REDIS_URL, PeerCache, digest};
use std::time::Duration;
use crate::host_budget::{self, Settings, env};
use crate::cache_identity;

#[derive(Clone, Copy)]
pub(crate) enum Mode {
    Peer,
    Local,
}

impl Mode {
    pub(crate) fn from_env() -> Result<Self> {
        match env("DSUF_KV_MODE")?.as_deref() {
            None | Some("peer") => Ok(Self::Peer),
            Some("local") => Ok(Self::Local),
            Some(other) => anyhow::bail!("unknown DSUF_KV_MODE {other:?}; expected peer or local"),
        }
    }
}

pub struct Options {
    mode: Mode,
    config: Config,
    memory: Settings,
    profile: String,
}

fn decode_numerics() -> String {
    format!("{};tg2sm={}", deepseek_ultrafast_engine::ops::woa64_resolved(), deepseek_ultrafast_engine::ops::tg2_2sm_resolved())
}

impl Options {
    pub fn new(engine: &crate::engine::EngineArgs, mode: Mode) -> Result<Self> {
        let (bind, redis_url) = match mode {
            Mode::Peer => (
                deepseek_ultrafast_kv_transfer::kv_address()?,
                env("DSUF_REDIS_URL")?.unwrap_or_else(|| DEFAULT_REDIS_URL.into()),
            ),
            Mode::Local => (std::net::SocketAddr::from(([0, 0, 0, 0], 0)), String::new()),
        };
        let tg2 = deepseek_ultrafast_cuda::profile::sm103();
        let profile = format!(
            "deepseek-ultrafast-kv-snapshot-v3-image-v2\0tp={}\0max_seq={}\0config={}\0tokenizer={}\0tcgemv2={}",
            engine.gpus.len(), engine.max_seq,
            digest(&std::fs::read(engine.ckpt.join("inference/config.json"))?),
            digest(&std::fs::read(engine.ckpt.join("tokenizer.json"))?),
            tg2 as u8,
        );
        Ok(Self {
            mode,
            profile,
            config: Config {
                redis_url,
                directory_prefix: DEFAULT_DIRECTORY_PREFIX.into(),
                fingerprint: String::new(),
                bind,
                max_bytes: 0,
                max_snapshot_bytes: 0,
                rdma_bytes: 0,
                max_seq: engine.max_seq,
                timeout: Duration::from_secs(30),
                token_text: None,
            },
            memory: Settings,
        })
    }

    pub fn with_token_text(mut self, text: impl FnOnce() -> std::sync::Arc<deepseek_ultrafast_kv_transfer::TokenText>) -> Self {
        if matches!(self.mode, Mode::Peer) {
            self.config.token_text = Some(text());
        }
        self
    }

    fn fingerprint(&self, checkpoint: &str) -> String {
        cache_identity::fingerprint(&self.profile, &decode_numerics(), checkpoint)
    }

    pub async fn start(&self, raw_image_max: usize, checkpoint: &str) -> Result<PeerCache> {
        let available = host_budget::sample()?;
        let budget = self.memory.resolve(available.effective, raw_image_max, matches!(self.mode, Mode::Peer))?;
        deepseek_ultrafast_logging::diagnostic!("KV host budget after ALL-rank CUDA graph warmup: host_available={} effective_available={} fraction={} gross={} payload_lru={} max_snapshot={} registered_limit={} heap_slack={} fp4={} cgroup_limits={:?}",
            available.host, available.effective, Settings::FRACTION, budget.gross, budget.cache,
            budget.snapshot, budget.registered, budget.heap_slack, true, available.limits);
        let mut config = self.config.clone();
        config.fingerprint = self.fingerprint(checkpoint);
        deepseek_ultrafast_logging::diagnostic!("KV snapshot profile: decode numerics {} (fingerprint {})", decode_numerics(), config.fingerprint);
        config.max_bytes = budget.cache;
        config.max_snapshot_bytes = budget.snapshot;
        config.rdma_bytes = budget.registered;
        match self.mode {
            Mode::Peer => PeerCache::start(config).await,
            Mode::Local => PeerCache::start_local(config),
        }
    }
}

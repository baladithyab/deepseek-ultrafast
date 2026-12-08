//! Metadata of the snapshots a local cache can serve to a caller-scoped request, for publishing cache events.
//!
//! A session key built by [`scoped_session`] carries the caller's opaque cache scope. A resident entry of such a
//! session is advertised when its stored snapshot is text-only, restores from token 0 and was published with its
//! input boundary; the advertised tokens are that input only, never the generated suffix. Nothing here holds or
//! copies payload bytes.

use crate::Manifest;
use std::sync::Arc;

/// Prefix of a session key built from a caller's cache scope. The only place the prefix is spelled.
pub const CACHE_SCOPE_PREFIX: &str = "scope:";

/// The session key of a caller's cache scope.
pub fn scoped_session(scope: &str) -> String {
    format!("{CACHE_SCOPE_PREFIX}{scope}")
}

/// The cache scope a session key was built from by [`scoped_session`]; `None` for any other key or an empty scope.
pub fn session_scope(session: &str) -> Option<&str> {
    session.strip_prefix(CACHE_SCOPE_PREFIX).filter(|scope| !scope.is_empty())
}

/// One advertised scope of an [`Inventory`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InventoryEntry {
    /// The caller's cache scope, exactly as passed to [`scoped_session`]. Not logged.
    pub scope: Arc<str>,
    /// The inventory generation at which these tokens were installed: unique, and newer for every replacement that
    /// advertises different tokens.
    pub revision: u64,
    /// The snapshot's input tokens; `None` when the caller already saw this revision.
    pub tokens: Option<Vec<i32>>,
}

/// The advertised scopes of a local cache.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Inventory {
    /// Advances on every change of the advertised set and on every reset; never goes back.
    pub generation: u64,
    /// The number of resets so far.
    pub reset_epoch: u64,
    /// One entry per advertised scope, oldest revision first.
    pub entries: Vec<InventoryEntry>,
}

/// What a resident entry advertises.
pub(crate) struct Advert {
    pub(crate) scope: Arc<str>,
    pub(crate) input_tokens: usize,
    pub(crate) revision: u64,
}

impl Advert {
    /// The advert of a snapshot published for `session` with `input_tokens` of input, if it can be advertised. The
    /// publication has already checked the input boundary against the snapshot. `revision` is assigned at install.
    pub(crate) fn of(session: &str, manifest: &Manifest, input_tokens: Option<usize>) -> Option<Self> {
        let scope = session_scope(session)?;
        let input_tokens = input_tokens?;
        (manifest.images.is_empty() && manifest.restore_start() == 0)
            .then(|| Self { scope: scope.into(), input_tokens, revision: 0 })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Snapshot;

    fn manifest(tokens: usize, tail_start: usize) -> Manifest {
        Snapshot::new("p".into(), (0..tokens as i32).collect(), tail_start, [0, tokens, tokens], vec![8], vec![0; 8].into())
            .manifest
    }

    #[test]
    fn scope_keys_round_trip_and_nothing_else_is_scoped() {
        assert_eq!(scoped_session("a"), format!("{CACHE_SCOPE_PREFIX}a"));
        assert_eq!(session_scope(&scoped_session("a")), Some("a"));
        // A scope that itself looks like a key keeps its own prefix.
        assert_eq!(session_scope(&scoped_session(&scoped_session("a"))), Some(scoped_session("a").as_str()));
        assert_eq!(session_scope(&scoped_session("")), None);
        for unscoped in ["native-1", "session-x", "", "scope", "Scope:a"] {
            assert_eq!(session_scope(unscoped), None, "{unscoped:?}");
        }
    }

    #[test]
    fn only_scoped_text_snapshots_restorable_from_the_start_are_advertised() {
        let session = scoped_session("s");
        let advert = Advert::of(&session, &manifest(4, 0), Some(3)).expect("advertised");
        assert_eq!((&*advert.scope, advert.input_tokens), ("s", 3));
        assert!(Advert::of("native-1", &manifest(4, 0), Some(3)).is_none(), "request-local");
        assert!(Advert::of(&session, &manifest(4, 1), Some(3)).is_none(), "restore floor above zero");
        assert!(Advert::of(&session, &manifest(4, 0), None).is_none(), "unknown input boundary");
        let mut vision = manifest(4, 0);
        vision.images.push(crate::ImageSpan { start: 1, end: 2, height: 1, width: 1, digest: [0; 32] });
        assert!(Advert::of(&session, &vision, Some(3)).is_none(), "vision");
    }
}

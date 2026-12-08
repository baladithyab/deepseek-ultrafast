//! Validation of one `submit` call, before anything is queued. Pure functions: every error is a message for a Python
//! `ValueError`, and nothing here touches the engine.
//!
//! The adapter is text-only and trusts exact token ids: ids are checked against the vocabulary rather than converted
//! silently, and the image placeholder is refused because no image can accompany a request.

/// `request_id` must name the request: non-empty.
pub fn request_id(id: &str) -> Result<(), String> {
    if id.is_empty() { Err("request_id must not be empty".into()) } else { Ok(()) }
}

/// The KV session key of a submission: the caller's non-empty cache scope, which the cache may advertise, or a key of
/// this submission alone. The scope key comes from the KV crate, so the cache recognises exactly these.
#[cfg(feature = "gpu")]
pub fn cache_session(scope: Option<&str>, submission: u64) -> String {
    match scope.filter(|s| !s.is_empty()) {
        Some(scope) => deepseek_ultrafast_kv_transfer::scoped_session(scope),
        None => format!("native-{submission}"),
    }
}

fn in_vocabulary(what: &str, index: usize, value: i64, vocab: i32) -> Result<i32, String> {
    match i32::try_from(value) {
        Ok(id) if (0..vocab).contains(&id) => Ok(id),
        _ => Err(format!("{what}[{index}] = {value} is outside the vocabulary 0..{vocab}")),
    }
}

/// The prompt as engine token ids. Rejects an empty prompt, ids outside `0..vocab` and the image placeholder.
pub fn prompt_tokens(values: &[i64], vocab: i32, image_token: i32) -> Result<Vec<i32>, String> {
    if values.is_empty() {
        return Err("token_ids is empty".into());
    }
    values
        .iter()
        .enumerate()
        .map(|(index, &value)| {
            let id = in_vocabulary("token_ids", index, value, vocab)?;
            if id == image_token {
                return Err(format!("token_ids[{index}] is the image placeholder id {image_token}; this adapter is text-only"));
            }
            Ok(id)
        })
        .collect()
}

/// The stop list the engine gets: its native end-of-sentence id first, then the caller's ids, each once.
pub fn stop_tokens(eos: i32, custom: &[i64], vocab: i32) -> Result<Vec<i32>, String> {
    let mut stops = vec![eos];
    for (index, &value) in custom.iter().enumerate() {
        let id = in_vocabulary("stop_token_ids", index, value, vocab)?;
        if !stops.contains(&id) {
            stops.push(id);
        }
    }
    Ok(stops)
}

/// The token budget the engine runs with: the caller's `max_tokens`, clamped to what the engine and context allow
/// (`limit`, from `max_new_limit`). A request for more than fits is not an error; it ends with `length`. Zero or a
/// negative budget is.
pub fn output_budget(max_tokens: i128, limit: usize) -> Result<usize, String> {
    if max_tokens < 1 {
        return Err(format!("max_tokens must be at least 1, got {max_tokens}"));
    }
    Ok(usize::try_from(max_tokens).unwrap_or(usize::MAX).min(limit))
}

#[cfg(test)]
mod tests {
    use super::*;

    const VOCAB: i32 = 100;
    const IMAGE: i32 = 90;

    #[cfg(feature = "gpu")]
    #[test]
    fn cache_scope_is_stable_and_cannot_alias_a_request_local_key() {
        use deepseek_ultrafast_kv_transfer::session_scope;
        assert_eq!(cache_session(Some("a"), 1), cache_session(Some("a"), 2));
        assert_ne!(cache_session(Some("a"), 1), cache_session(Some("b"), 1));
        let private = cache_session(None, 1);
        assert_ne!(private, cache_session(None, 2));
        assert_ne!(private, cache_session(Some(&private), 1));
        assert_eq!(cache_session(Some(""), 1), private);
        // The cache advertises the scope it was given and never a request-local key.
        assert_eq!(session_scope(&cache_session(Some("a"), 1)), Some("a"));
        assert_eq!(session_scope(&private), None);
    }

    #[test]
    fn prompts_must_be_non_empty_in_vocabulary_ids_without_the_image_placeholder() {
        assert_eq!(prompt_tokens(&[0, 5, 99], VOCAB, IMAGE).unwrap(), [0, 5, 99]);
        assert!(prompt_tokens(&[], VOCAB, IMAGE).unwrap_err().contains("empty"));
        assert!(prompt_tokens(&[1, -1], VOCAB, IMAGE).unwrap_err().contains("token_ids[1] = -1"));
        assert!(prompt_tokens(&[100], VOCAB, IMAGE).unwrap_err().contains("0..100"));
        // Larger than i32 is out of range, not wrapped.
        assert!(prompt_tokens(&[i64::from(i32::MAX) + 1], VOCAB, IMAGE).is_err());
        assert!(prompt_tokens(&[3, IMAGE.into()], VOCAB, IMAGE).unwrap_err().contains("text-only"));
    }

    #[test]
    fn stops_always_include_the_native_eos_once() {
        assert_eq!(stop_tokens(1, &[], VOCAB).unwrap(), [1]);
        assert_eq!(stop_tokens(1, &[7, 1, 7, 8], VOCAB).unwrap(), [1, 7, 8]);
        assert!(stop_tokens(1, &[7, 100], VOCAB).unwrap_err().contains("stop_token_ids[1]"));
        assert!(stop_tokens(1, &[-2], VOCAB).is_err());
    }

    #[test]
    fn the_budget_is_clamped_to_the_engine_limit_and_zero_is_refused() {
        assert_eq!(output_budget(10, 256).unwrap(), 10);
        assert_eq!(output_budget(256, 256).unwrap(), 256);
        assert_eq!(output_budget(257, 256).unwrap(), 256);
        assert_eq!(output_budget(i128::MAX, 256).unwrap(), 256);
        assert!(output_budget(0, 256).unwrap_err().contains("at least 1"));
        assert!(output_budget(-3, 256).is_err());
    }

    #[test]
    fn a_request_id_must_not_be_empty() {
        assert!(request_id("req-1").is_ok());
        assert!(request_id("").is_err());
    }
}

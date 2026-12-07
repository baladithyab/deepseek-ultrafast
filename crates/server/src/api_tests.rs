use super::*;
use axum::{body::Body, http::Request};
use std::time::Duration;
use tower::ServiceExt;

#[tokio::test]
async fn raw_completions_preserve_explicit_token_ids_through_admission() {
    let ids = vec![2, 3, 4];
    for prompt in [json!(ids), json!([ids])] {
        let tok = Arc::new(crate::test_support::tokenizer());
        let vocab = tok.get_vocab(true).values().copied().max().unwrap() as i32 + 1;
        let (jobs, incoming) = std::sync::mpsc::channel();
        let app = Arc::new(App {
            tok,
            vocab,
            jobs: generation::JobSender::new(jobs),
            model: "fixture".into(),
            max_seq: 1024,
            eos: 0,
        });
        let router = router_with_readiness(app, crate::readiness::Readiness::default());
        let request = Request::post("/v1/completions")
            .header("content-type", "application/json")
            .header("x-session-id", "exact-tokens")
            .body(Body::from(
                json!({"model": "fixture", "prompt": prompt, "max_tokens": 1}).to_string(),
            ))
            .unwrap();
        let response = tokio::spawn(router.oneshot(request));
        let job =
            tokio::task::spawn_blocking(move || incoming.recv_timeout(Duration::from_secs(5)))
                .await
                .unwrap()
                .unwrap();
        assert_eq!(&*job.tokens, &ids);
        assert_eq!(job.prompt().token_match, TokenMatch::Exact);
        job.events
            .send(Event::Started {
                prompt_tokens: ids.len(),
                cached_tokens: 0,
            })
            .unwrap();
        job.done(Finish::Length, 0);
        assert_eq!(response.await.unwrap().unwrap().status(), StatusCode::OK);
    }
}

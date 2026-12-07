use deepseek_ultrafast_server::api;
use deepseek_ultrafast_server::readiness::Readiness;
use deepseek_ultrafast_server::runtime::{EngineArgs, EngineRuntime, silence_native_logging};

use anyhow::{Context, Result};
use std::sync::Arc;

const USAGE: &str = "serve [--ckpt DIR] [--gpus 0,1,..] [--max-seq N] [--chunk N] [--host H] [--port P] [--model-name NAME]";

fn main() -> std::process::ExitCode {
    std::panic::set_hook(Box::new(|info| deepseek_ultrafast_logging::termination(&info.to_string())));
    match run() {
        Ok(()) => std::process::ExitCode::SUCCESS,
        Err(error) => {
            deepseek_ultrafast_logging::termination(&format!("{error:#}"));
            std::process::ExitCode::FAILURE
        }
    }
}

fn run() -> Result<()> {
    let mut ea = EngineArgs::default();
    let (mut host, mut port, mut model) = ("0.0.0.0".to_string(), 8000u16, "deepseek-v4.1-flash".to_string());
    let v: Vec<String> = std::env::args().collect();
    let mut i = 1;
    while i < v.len() {
        let val = || v.get(i + 1).cloned().with_context(|| format!("{} needs a value\nusage: {USAGE}", v[i]));
        match v[i].as_str() {
            "--ckpt" => ea.ckpt = val()?.into(),
            "--gpus" => ea.gpus = val()?.split(',').map(|x| x.parse()).collect::<Result<_, _>>()?,
            "--max-seq" => ea.max_seq = val()?.parse()?,
            "--chunk" => ea.chunk = val()?.parse()?,
            "--host" => host = val()?,
            "--port" => port = val()?.parse()?,
            "--model-name" => model = val()?,
            "-h" | "--help" => {
                println!("usage: {USAGE}");
                return Ok(());
            }
            x => anyhow::bail!("unknown arg {x}\nusage: {USAGE}"),
        }
        i += 2;
    }
    anyhow::ensure!(!ea.gpus.is_empty() && ea.gpus.iter().enumerate().all(|(i, gpu)| !ea.gpus[..i].contains(gpu)), "--gpus must name distinct GPUs");
    // Process-wide setup is the host's job, not the runtime's: the library neither mutates the environment nor
    // initialises logging (which redirects stdout and stderr to /dev/null).
    // SAFETY: no other thread exists yet.
    unsafe { silence_native_logging() };
    let _logging = deepseek_ultrafast_logging::init()?;
    let runtime = EngineRuntime::start(ea)?;
    deepseek_ultrafast_server::token_cache::register(runtime.tokenizer().clone());

    let served = runtime.handle().block_on(serve(&runtime, host, port, model));
    // Engine and KV peer shut down after the HTTP side has stopped, as before; an HTTP error is reported first.
    let stopped = runtime.shutdown();
    served?;
    stopped
}

async fn serve(runtime: &EngineRuntime, host: String, port: u16, model: String) -> Result<()> {
    let ready = Readiness::default();
    let result: Result<()> = async {
        let addr = format!("{host}:{port}");
        let listener = tokio::net::TcpListener::bind(&addr).await.with_context(|| format!("bind {addr}"))?;
        let app = Arc::new(api::App {
            tok: runtime.tokenizer().clone(),
            vocab: runtime.vocab_size(),
            jobs: runtime.sender(),
            model,
            max_seq: runtime.args().max_seq,
            eos: runtime.eos(),
        });
        ready.set_ready();
        let shutdown_ready = ready.clone();
        axum::serve(listener, api::router_with_readiness(app, ready.clone())).with_graceful_shutdown(async move {
            let mut term = tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()).expect("SIGTERM handler");
            tokio::select! { _ = tokio::signal::ctrl_c() => {}, _ = term.recv() => {} }
            shutdown_ready.stop();
        }).await?;
        Ok(())
    }.await;
    ready.stop();
    result
}

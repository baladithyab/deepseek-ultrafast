//! `ultrafast_native`: an in-process binding of the UltraFast runtime for a native BIS/vLLM adapter.
//!
//! Token ids in, token ids out: `Engine.submit` queues one request and returns a `TokenStream`; `await
//! stream.next_event()` yields `TokenEvent`s. See `ultrafast_native.pyi` for the exact surface and
//! `docs/BIS-VLLM-ADAPTER.md` for the contract this implements.
//!
//! The pure parts (`relay`, `request`, `stream`) build everywhere. `engine` needs the `gpu` feature: Linux, the CUDA 13
//! toolkit and OpenCV. Without it the module still imports and `ENGINE_AVAILABLE` is `False`.

// Without `gpu` the engine glue, the only non-test user of the relay's producer side and of request validation, is
// absent, so those items are exercised by the unit tests alone.
#![cfg_attr(not(feature = "gpu"), allow(dead_code))]

mod relay;
mod request;
mod stream;

#[cfg(feature = "gpu")]
mod engine;

use std::sync::Once;

use pyo3::prelude::*;

/// Gives the awaitable side its own small runtime. The default would start one worker per core; these workers only
/// forward events and resolve futures, and the GPU work happens on the engine's own threads.
fn init_async_runtime() {
    static INIT: Once = Once::new();
    INIT.call_once(|| {
        let mut builder = ::tokio::runtime::Builder::new_multi_thread();
        builder.worker_threads(2).thread_name("ultrafast-native-io").enable_all();
        pyo3_async_runtimes::tokio::init(builder);
    });
}

#[pymodule]
fn ultrafast_native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    init_async_runtime();
    module.add_class::<stream::TokenEvent>()?;
    module.add_class::<stream::TokenStream>()?;
    #[cfg(feature = "gpu")]
    module.add_class::<engine::Engine>()?;
    module.add("ENGINE_AVAILABLE", cfg!(feature = "gpu"))?;
    module.add("__version__", env!("CARGO_PKG_VERSION"))?;
    Ok(())
}

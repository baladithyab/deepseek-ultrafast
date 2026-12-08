"""In-process binding of the UltraFast runtime: exact token ids in, token ids out.

`Engine` exists only when the extension was built with the `gpu` feature (`ENGINE_AVAILABLE`); there is no stand-in.
"""

import os
from typing import Awaitable, Final, Literal, Optional, Sequence, Union

__version__: Final[str]
ENGINE_AVAILABLE: Final[bool]

class TokenEvent:
    """One event of a request: `started`, then any number of `tokens`, then exactly one `done`.

    Fields that do not apply to the kind are None.
    """

    @property
    def kind(self) -> Literal["started", "tokens", "done"]: ...
    @property
    def token_ids(self) -> Optional[list[int]]:
        """The ids generated since the previous event (`tokens`)."""
    @property
    def prompt_tokens(self) -> Optional[int]:
        """Prompt length (`started`)."""
    @property
    def cached_tokens(self) -> Optional[int]:
        """Prompt tokens served from KV reuse (`started`)."""
    @property
    def finish_reason(self) -> Optional[Literal["stop", "length", "cancelled"]]:
        """Why the request ended (`done`)."""
    @property
    def completion_tokens(self) -> Optional[int]:
        """Tokens generated, including a stop token the engine emitted (`done`)."""

class TokenStream:
    """The events of one request. Created only by `Engine.submit`.

    `next_event()` returns the events in order, then `None` once the request is over and the engine has released it.
    `None` is a release barrier: after it the request id is reusable and `Engine.reset_prefix_cache()` no longer counts
    the request as active. It raises `RuntimeError` if the consumer fell behind the bounded event buffer (the request is
    cancelled) or the engine dropped the request without a terminal event; calls after that return `None`.

    `cancel()` and dropping the stream both cancel the request. The id stays reserved until the engine releases it.
    """

    def next_event(self) -> Awaitable[Optional[TokenEvent]]: ...
    def cancel(self) -> None: ...

class Engine:
    """The in-process GPU runtime, with process-local KV. One per process, ever.

    Construction blocks for the model load with the GIL released and raises `ValueError` for bad arguments,
    `RuntimeError` for a startup failure the runtime can report. A failure in a rank after startup terminates the
    process; it is not an exception.
    """

    def __init__(self, checkpoint: Union[str, os.PathLike[str]], gpus: Sequence[int], max_seq: int, chunk: int) -> None: ...
    def submit(
        self,
        request_id: str,
        token_ids: Sequence[int],
        max_tokens: int,
        seed: int,
        stop_token_ids: Sequence[int],
        *,
        cache_scope: Optional[str] = None,
    ) -> TokenStream:
        """Queue one request. Synchronous; nothing waits for the GPU.

        `seed` is the unsigned 64-bit seed (wrap a signed one first). `stop_token_ids` are added to the native
        end-of-sentence id. `max_tokens` is clamped to what the engine and context allow (the request then ends with
        `length`); zero is refused. Raises `ValueError` for a bad argument or a `request_id` that is still active,
        `RuntimeError` once the engine is closed.

        `cache_scope` allows process-local KV reuse on exact token prefixes. Supply an opaque key scoped to
        the caller's access. None or an empty string gives the submission its own namespace.
        """
    def cancel(self, request_id: str) -> bool:
        """Signal the live request to stop; False if the engine holds no such request."""
    def is_running(self) -> bool:
        """False once `close()` has begun."""
    def reset_prefix_cache(self) -> bool:
        """False, changing nothing, while any request is active (queued, running or being released); True only after
        the local cache was actually cleared. Raises `RuntimeError` if the clear fails or the engine is closed."""
    def cache_snapshot_inventory(
        self, after: Optional[int] = None
    ) -> Optional[tuple[int, int, list[tuple[str, int, Optional[list[int]]]]]]:
        """Metadata of the snapshots the local KV cache can serve to a `cache_scope`: (generation, reset epoch, entries).

        Returns None exactly when `after` equals the current generation. The generation never goes back and
        advances whenever the advertised entries change (one is installed, replaced by different tokens, evicted or
        fenced) and once per successful `reset_prefix_cache()`; the reset epoch counts those resets. `after` greater
        than the generation was never handed out and gets the full inventory.

        One entry per advertised scope, oldest first: (the `cache_scope` exactly as submitted, revision, token ids).
        The revision is the generation the entry's tokens were installed at; a replacement with the same tokens (a
        request's completion after its prefill) keeps it. The token ids are the published request's prompt only, never
        generated tokens, and are None when the entry's revision is at or below `after`. Only a non-empty scope's
        text-only snapshot that restores from token 0 is advertised; a request-local submission never is. Holds no
        payload. Raises `RuntimeError` once the engine is closed.
        """
    def close(self) -> None:
        """Cancel live requests, refuse new ones, wait for the runtime to drain and exit and release the GPUs.

        Blocks with the GIL released; safe to call twice. Call it from a thread, not from the event loop, unless
        blocking the loop for the drain is acceptable."""

"""Native stream events -> vLLM `EngineCoreOutput` deltas.

One `RequestTranslator` per request. Each native event produces at most one
output and every token is delivered exactly once, so vLLM's DELTA, CUMULATIVE
and FINAL_ONLY output kinds all work unchanged.

Rules that come from how vLLM's `OutputProcessor` reads the outputs:

* `prefill_stats` is read only from a request's first output. `started` carries
  it and is never sent alone: it rides on the first output that follows.
* vLLM drops the text of a stop-terminated final token (the EOS or a custom stop
  token) only when that token arrives in the same output as `finish_reason`.
  The native stream sends the stop token in a `tokens` event and the finish in a
  later `done`, so a batch ending in a stop token is held for that `done` and
  merged into the final output. If the engine does not finish after it, the
  held batch goes out with the next tokens instead.
* `done` must agree with what was streamed: `completion_tokens` equals the
  tokens seen. A mismatch fails the request instead of reporting usage the
  client never received.
"""

from __future__ import annotations

from collections.abc import Sequence

from vllm.v1.engine import EngineCoreOutput, FinishReason
from vllm.v1.metrics.stats import PrefillStats

from ultrafast_vllm_adapter.errors import NativeProtocolError
from ultrafast_vllm_adapter.native import (
    EVENT_DONE,
    EVENT_STARTED,
    EVENT_TOKENS,
    FINISH_CANCELLED,
    FINISH_LENGTH,
    FINISH_STOP,
    TokenEvent,
)
from ultrafast_vllm_adapter.requests import SubmitPlan

_FINISH_REASONS = {
    FINISH_STOP: FinishReason.STOP,
    FINISH_LENGTH: FinishReason.LENGTH,
    FINISH_CANCELLED: FinishReason.ABORT,
}


class RequestTranslator:
    """State machine for one request's native event stream."""

    __slots__ = (
        "_plan",
        "_stop_ids",
        "_started",
        "_finished",
        "_emitted",
        "_last_token",
        "_held",
        "_prefill_stats",
        "cached_tokens",
        "finish",
    )

    def __init__(self, plan: SubmitPlan) -> None:
        self._plan = plan
        self._stop_ids = frozenset(plan.stop_token_ids)
        self._started = False
        self._finished = False
        self._emitted = 0
        self._last_token: int | None = None
        self._held: list[int] | None = None
        self._prefill_stats: PrefillStats | None = None
        self.cached_tokens = 0
        self.finish: str | None = None

    @property
    def finished(self) -> bool:
        return self._finished

    @property
    def completion_tokens(self) -> int:
        """Tokens received from the engine so far, held ones included."""
        return self._emitted

    @property
    def request_id(self) -> str:
        return self._plan.request_id

    def on_event(self, event: TokenEvent) -> EngineCoreOutput | None:
        """Consume one native event; return the output to deliver, if any.

        Raises `NativeProtocolError` if the event breaks the stream contract.
        """
        if self._finished:
            raise NativeProtocolError(f"{self.request_id}: event after the terminal event")
        kind = event.kind
        if kind == EVENT_STARTED:
            return self._on_started(event)
        if kind == EVENT_TOKENS:
            return self._on_tokens(event)
        if kind == EVENT_DONE:
            return self._on_done(event)
        raise NativeProtocolError(f"{self.request_id}: unknown event kind {kind!r}")

    def _on_started(self, event: TokenEvent) -> None:
        if self._started:
            raise NativeProtocolError(f"{self.request_id}: second started event")
        prompt_tokens = event.prompt_tokens
        cached_tokens = event.cached_tokens
        if prompt_tokens is None or cached_tokens is None:
            raise NativeProtocolError(f"{self.request_id}: started event without token counts")
        if prompt_tokens != self._plan.prompt_tokens:
            raise NativeProtocolError(
                f"{self.request_id}: engine admitted {prompt_tokens} prompt tokens, "
                f"the request had {self._plan.prompt_tokens}"
            )
        if not 0 <= cached_tokens <= prompt_tokens:
            raise NativeProtocolError(
                f"{self.request_id}: cached_tokens={cached_tokens} outside "
                f"[0, prompt_tokens={prompt_tokens}]"
            )
        stats = PrefillStats()
        stats.set(prompt_tokens, cached_tokens, 0)
        self._prefill_stats = stats
        self.cached_tokens = cached_tokens
        self._started = True
        return None

    def _on_tokens(self, event: TokenEvent) -> EngineCoreOutput | None:
        if not self._started:
            raise NativeProtocolError(f"{self.request_id}: tokens before started")
        token_ids = event.token_ids
        if token_ids is None or len(token_ids) == 0:
            raise NativeProtocolError(f"{self.request_id}: tokens event without tokens")
        self._emitted += len(token_ids)
        if self._emitted > self._plan.max_tokens:
            raise NativeProtocolError(
                f"{self.request_id}: engine produced {self._emitted} tokens, over "
                f"max_tokens={self._plan.max_tokens}"
            )
        batch = self._take_held() + list(token_ids)
        self._last_token = batch[-1]
        if self._last_token in self._stop_ids:
            self._held = batch
            return None
        return self._output(batch)

    def _on_done(self, event: TokenEvent) -> EngineCoreOutput:
        reason = event.finish_reason
        finish_reason = _FINISH_REASONS.get(reason) if reason is not None else None
        if finish_reason is None:
            raise NativeProtocolError(f"{self.request_id}: unknown finish reason {reason!r}")
        if event.completion_tokens != self._emitted:
            raise NativeProtocolError(
                f"{self.request_id}: done reports completion_tokens="
                f"{event.completion_tokens}, the stream carried {self._emitted}"
            )
        if not self._started and reason != FINISH_CANCELLED:
            raise NativeProtocolError(f"{self.request_id}: {reason} finish before started")
        stop_reason = None
        if (
            finish_reason == FinishReason.STOP
            and self._last_token is not None
            and self._last_token in self._plan.custom_stop_ids
        ):
            stop_reason = self._last_token
        self._finished = True
        self.finish = reason
        return self._output(self._take_held(), finish_reason, stop_reason)

    def _take_held(self) -> list[int]:
        held, self._held = self._held, None
        return held if held is not None else []

    def _output(
        self,
        token_ids: Sequence[int],
        finish_reason: FinishReason | None = None,
        stop_reason: int | None = None,
    ) -> EngineCoreOutput:
        stats, self._prefill_stats = self._prefill_stats, None
        return EngineCoreOutput(
            request_id=self._plan.request_id,
            new_token_ids=list(token_ids),
            finish_reason=finish_reason,
            stop_reason=stop_reason,
            prefill_stats=stats,
        )

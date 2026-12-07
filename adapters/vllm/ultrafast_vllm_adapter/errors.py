"""Adapter-specific exceptions.

Request-level problems use vLLM's own types (`VLLMValidationError`,
`EngineDeadError`); these cover what vLLM has no type for.
"""


class UltraFastError(Exception):
    """Base class for adapter errors."""


class UltraFastConfigError(UltraFastError, ValueError):
    """The vLLM configuration cannot be served by the native engine.

    Raised at construction, before any GPU work, listing every violation.
    """


class UltraFastStartupError(UltraFastError, RuntimeError):
    """The native engine could not be loaded or did not start.

    The adapter never falls back to stock vLLM after this.
    """


class UltraFastUnsupportedError(UltraFastError, NotImplementedError):
    """An optional vLLM engine feature the native engine does not provide."""


class NativeProtocolError(UltraFastError, RuntimeError):
    """The native event stream broke its contract for one request."""

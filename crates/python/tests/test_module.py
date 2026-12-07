"""Surface checks that need no GPU: they run against any build of the extension, with or without the engine."""

import pytest

import ultrafast_native as native


def test_module_reports_whether_it_has_an_engine():
    assert isinstance(native.ENGINE_AVAILABLE, bool)
    assert isinstance(native.__version__, str)
    # There is no stand-in: the class exists exactly when the real engine was compiled in.
    assert hasattr(native, "Engine") is native.ENGINE_AVAILABLE


def test_stream_and_event_types_are_opaque():
    for cls in (native.TokenStream, native.TokenEvent):
        assert cls.__module__ == "ultrafast_native"
        with pytest.raises(TypeError):
            cls()


def test_stream_surface():
    assert callable(native.TokenStream.next_event)
    assert callable(native.TokenStream.cancel)
    for name in ("kind", "token_ids", "prompt_tokens", "cached_tokens", "finish_reason", "completion_tokens"):
        assert hasattr(native.TokenEvent, name)

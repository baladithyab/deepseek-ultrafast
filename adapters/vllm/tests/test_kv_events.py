"""KV events from the native snapshot inventory, over a real local ZMQ socket.

The bridge publishes through vLLM's own `ZmqEventPublisher`. The subscriber is
a plain SUB socket in its own context that checks the framing Dynamo's listener
requires (topic, 8-byte big-endian sequence, payload) and decodes the payload as
untyped msgpack, so nothing here relies on the producer's types. The engine is
the inventory double from `fake_native.py`.
"""

from __future__ import annotations

import socket
import sys
import time

import pytest

from fake_native import FakeEngine
from helpers import require_vllm, run, wait_until

require_vllm()

import msgspec  # noqa: E402
import zmq  # noqa: E402
from vllm.config.kv_events import KVEventsConfig  # noqa: E402
from vllm.v1.engine.exceptions import EngineDeadError  # noqa: E402

from factories import make_request  # noqa: E402
from ultrafast_vllm_adapter.client import create_engine_core_client  # noqa: E402
from ultrafast_vllm_adapter.errors import (  # noqa: E402
    NativeProtocolError,
    UltraFastConfigError,
)
from ultrafast_vllm_adapter.kv_events import SnapshotEventBridge  # noqa: E402

BLOCK = 4
TOPIC = "kv@ultrafast"
U64 = 1 << 64
# Keys Dynamo reads to classify a group; absent means a main-attention event.
GROUP_KEYS = {"group_idx", "kv_cache_spec_kind", "kv_cache_spec_sliding_window"}


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


def events_config(port: int) -> KVEventsConfig:
    return KVEventsConfig(
        enable_kv_cache_events=True, publisher="zmq", endpoint=f"tcp://*:{port}", topic=TOPIC
    )


class Subscriber:
    def __init__(self, port: int) -> None:
        self._context = zmq.Context()
        self.socket = self._context.socket(zmq.SUB)
        self.socket.setsockopt(zmq.SUBSCRIBE, TOPIC.encode())
        self.socket.connect(f"tcp://127.0.0.1:{port}")
        self.sequences: list[int] = []

    def batch(self, timeout: float = 5.0) -> list[dict]:
        assert self.socket.poll(int(timeout * 1000)), "no KV event batch arrived"
        topic, sequence, payload = self.socket.recv_multipart()
        assert topic == TOPIC.encode() and len(sequence) == 8
        self.sequences.append(int.from_bytes(sequence, "big"))
        ts, events, data_parallel_rank = msgspec.msgpack.decode(payload)
        assert isinstance(ts, float) and data_parallel_rank == 0
        return events

    def events_through(self, kind: str) -> list[dict]:
        """Events across batches, up to and including the first of `kind`."""
        seen: list[dict] = []
        while not seen or seen[-1]["type"] != kind:
            for event in self.batch():
                if not seen or seen[-1]["type"] != kind:
                    seen.append(event)
        return seen

    def close(self) -> None:
        self.socket.close(linger=0)
        self._context.term()


def warm_up(engine: FakeEngine, subscriber: Subscriber) -> None:
    """Wait for the subscription to reach the publisher, then start from a reset.

    PUB drops what it sends before the subscription lands, so advertise until
    a batch arrives; the reset leaves the bridge with nothing advertised.
    """
    deadline = time.monotonic() + 10
    for attempt in range(10**6):
        engine.inventory.install("warm-up", [attempt] * BLOCK)
        if subscriber.socket.poll(50):
            break
        assert time.monotonic() < deadline, "subscription never reached the publisher"
    engine.inventory.reset()
    subscriber.events_through("AllBlocksCleared")


@pytest.fixture
def wire():
    engine = FakeEngine("ckpt", [0], 320, 128, scripted=False)
    port = free_port()
    subscriber = Subscriber(port)
    bridge = SnapshotEventBridge(engine, events_config(port), BLOCK, poll_interval_s=0.002)
    try:
        warm_up(engine, subscriber)
        yield engine, bridge, subscriber
    finally:
        bridge.close()
        subscriber.close()


def stored(event: dict, salt: str, tokens: list[int]) -> list[int]:
    """Check one store event as Dynamo's map decoder reads it; return its hashes."""
    assert event["type"] == "BlockStored"
    assert event.get("cache_salt") == salt  # the encoder omits a None salt, which Dynamo reads as no salt
    assert event["medium"] == "CPU_TIER1"  # host tier, never GPU
    assert event["block_size"] == BLOCK
    assert event["lora_name"] is None
    assert not GROUP_KEYS & event.keys()
    assert event["token_ids"] == tokens
    hashes = event["block_hashes"]
    assert len(tokens) == len(hashes) * BLOCK
    assert all(isinstance(h, int) and 0 <= h < U64 for h in hashes)
    assert len(set(hashes)) == len(hashes)
    return hashes


def removed(event: dict) -> list[int]:
    assert event["type"] == "BlockRemoved" and event["medium"] == "CPU_TIER1"
    return event["block_hashes"]


def test_a_snapshot_is_published_as_chained_full_prompt_blocks(wire):
    engine, _, subscriber = wire
    prompt = list(range(100, 116))

    engine.inventory.install("tenant-a", prompt[:10])  # two full blocks, two tokens left
    (event,) = subscriber.batch()
    first = stored(event, "tenant-a", prompt[:8])
    assert event["parent_block_hash"] is None

    engine.inventory.install("tenant-a", prompt[:14])  # the same prefix grows by a block
    (event,) = subscriber.batch()
    second = stored(event, "tenant-a", prompt[8:12])
    assert event["parent_block_hash"] == first[-1]

    engine.inventory.install("tenant-a", prompt)  # ends exactly on a block boundary
    (event,) = subscriber.batch()
    stored(event, "tenant-a", prompt[12:16])
    assert event["parent_block_hash"] == second[-1]

    start = subscriber.sequences[0]
    assert subscriber.sequences == list(range(start, start + len(subscriber.sequences)))


def test_a_changed_snapshot_removes_its_old_tail_leaf_first_then_stores(wire):
    engine, _, subscriber = wire
    engine.inventory.install("tenant-a", list(range(1, 13)))
    (event,) = subscriber.batch()
    h1, h2, h3 = stored(event, "tenant-a", list(range(1, 13)))

    diverged = [1, 2, 3, 4, *range(90, 98)]
    engine.inventory.install("tenant-a", diverged)
    remove, store = subscriber.batch()
    assert removed(remove) == [h3, h2]
    new = stored(store, "tenant-a", diverged[4:])
    assert store["parent_block_hash"] == h1 and not {h2, h3} & set(new)

    engine.inventory.install("tenant-a", [1, 2])  # shorter than one block
    (event,) = subscriber.batch()
    assert removed(event) == [new[1], new[0], h1]

    engine.inventory.evict("tenant-a")  # nothing left to withdraw: no batch
    engine.inventory.install("tenant-b", [5, 6, 7, 8])
    (event,) = subscriber.batch()
    stored(event, "tenant-b", [5, 6, 7, 8])


def test_scopes_are_separate_namespaces_with_stable_ids(wire):
    engine, _, subscriber = wire
    prompt = list(range(20, 28))
    engine.inventory.install("tenant-a", prompt)
    (event,) = subscriber.batch()
    a_hashes = stored(event, "tenant-a", prompt)
    engine.inventory.install("tenant-b", prompt)
    (event,) = subscriber.batch()
    b_hashes = stored(event, "tenant-b", prompt)
    assert not set(a_hashes) & set(b_hashes)

    engine.inventory.evict("tenant-a")
    (event,) = subscriber.batch()
    assert removed(event) == a_hashes[::-1]

    engine.inventory.install("tenant-a", prompt)  # the same content gets the same IDs
    (event,) = subscriber.batch()
    assert stored(event, "tenant-a", prompt) == a_hashes


def test_the_default_scope_is_published_without_a_salt():
    """Salt-less requests are hashed in the router's salt-less namespace, so their shared scope must be too."""
    engine = FakeEngine("ckpt", [0], 320, 128, scripted=False)
    port = free_port()
    subscriber = Subscriber(port)
    bridge = SnapshotEventBridge(engine, events_config(port), BLOCK, poll_interval_s=0.002, unsalted_scope="deployment")
    try:
        warm_up(engine, subscriber)
        prompt = list(range(40, 48))
        engine.inventory.install("deployment", prompt)
        (event,) = subscriber.batch()
        default = stored(event, None, prompt)
        engine.inventory.install("tenant-a", prompt)
        (event,) = subscriber.batch()
        assert not set(stored(event, "tenant-a", prompt)) & set(default), "the default scope stays its own namespace"
        engine.inventory.evict("deployment")
        (event,) = subscriber.batch()
        assert removed(event) == default[::-1]
    finally:
        bridge.close()
        subscriber.close()


def test_a_reset_clears_everything_before_new_snapshots(wire):
    engine, _, subscriber = wire
    engine.inventory.install("tenant-a", list(range(8)))
    stored(subscriber.batch()[0], "tenant-a", list(range(8)))

    engine.inventory.reset()
    engine.inventory.install("tenant-b", [9, 9, 9, 9])
    events = subscriber.events_through("BlockStored")
    assert [event["type"] for event in events] == ["AllBlocksCleared", "BlockStored"]
    stored(events[1], "tenant-b", [9, 9, 9, 9])


def test_shutdown_withdraws_a_live_prefix_before_releasing_the_socket(wire):
    engine, bridge, subscriber = wire
    prompt = list(range(8))
    engine.inventory.install("tenant-a", prompt)
    stored(subscriber.batch()[0], "tenant-a", prompt)

    bridge.close()
    assert [event["type"] for event in subscriber.batch()] == ["AllBlocksCleared"]


def test_a_failing_inventory_withdraws_the_advertised_blocks_and_stops(wire):
    engine, bridge, subscriber = wire
    engine.inventory.install("tenant-a", list(range(8)))
    subscriber.batch()

    engine.inventory.error = RuntimeError("native engine closed")
    assert [event["type"] for event in subscriber.batch()] == ["AllBlocksCleared"]
    run(wait_until(lambda: not bridge._thread.is_alive()))
    assert isinstance(bridge.error, RuntimeError)
    calls = len(engine.inventory.calls)
    time.sleep(0.02)
    assert len(engine.inventory.calls) == calls  # no detached poller left behind


class _ScriptedInventory:
    def __init__(self, entries):
        self._entries = entries

    def cache_snapshot_inventory(self, after=None):
        return (1, 0, self._entries)


@pytest.mark.parametrize(
    "entries",
    [
        [("secret-scope", 1, None)],  # tokens withheld for a snapshot never seen
        [("", 1, [1, 2, 3, 4])],  # an unscoped snapshot is never published
        [("secret-scope", 1, [1, 2, 3, 4]), ("secret-scope", 1, [1, 2, 3, 4])],
    ],
)
def test_inventory_contract_violations_stop_the_bridge(entries):
    bridge = SnapshotEventBridge(_ScriptedInventory(entries), events_config(free_port()), BLOCK)
    try:
        run(wait_until(lambda: bridge.error is not None))
        assert isinstance(bridge.error, NativeProtocolError)
        assert "secret-scope" not in str(bridge.error)
    finally:
        bridge.close()


def test_close_releases_the_endpoint_and_forgets_the_state():
    engine = FakeEngine("ckpt", [0], 320, 128, scripted=False)
    engine.inventory.install("tenant-a", list(range(8)))
    port = free_port()
    bridge = SnapshotEventBridge(engine, events_config(port), BLOCK, poll_interval_s=0.002)
    run(wait_until(lambda: bool(bridge._scopes)))
    assert bridge.publisher_config.endpoint == f"tcp://*:{port}"

    bridge.close()
    bridge.close()
    assert not bridge._thread.is_alive() and not bridge._scopes
    assert bridge.publisher_config is None and bridge.error is None

    deadline = time.monotonic() + 5
    while True:  # the OS frees the port shortly after the socket closes
        try:
            SnapshotEventBridge(engine, events_config(port), BLOCK).close()
            break
        except zmq.ZMQError:
            assert time.monotonic() < deadline, "the endpoint was not released"
            time.sleep(0.01)


# -- the engine client ------------------------------------------------------------------


def start(vllm_config, monkeypatch):
    engines: list[FakeEngine] = []

    class Module:
        @staticmethod
        def Engine(*args):  # noqa: N802
            engine = FakeEngine(*args, scripted=False)
            engines.append(engine)
            return engine

    monkeypatch.setitem(sys.modules, "ultrafast_native", Module)
    client = create_engine_core_client(vllm_config=vllm_config, executor_class=object, log_stats=False)
    return client, engines[0]


def test_by_default_no_bridge_starts_and_nothing_is_polled(vllm_config, monkeypatch):
    monkeypatch.delenv("ULTRAFAST_KV_EVENTS", raising=False)
    client, engine = start(vllm_config, monkeypatch)
    try:
        assert client.kv_events is None and client.get_kv_event_sources() == {}
        assert engine.inventory.calls == []
    finally:
        client.shutdown()


def test_enabled_events_without_opt_in_never_start_the_engine(make_vllm_config, monkeypatch):
    monkeypatch.delenv("ULTRAFAST_KV_EVENTS", raising=False)
    config = make_vllm_config(block_size=BLOCK, kv_events_config=events_config(free_port()))
    monkeypatch.setitem(sys.modules, "ultrafast_native", None)  # starting would raise
    with pytest.raises(UltraFastConfigError, match="enable_kv_cache_events must be off"):
        create_engine_core_client(vllm_config=config, executor_class=object, log_stats=False)


def test_opted_in_client_publishes_reports_its_source_and_releases_on_shutdown(
    make_vllm_config, monkeypatch
):
    monkeypatch.setenv("ULTRAFAST_KV_EVENTS", "1")
    port = free_port()
    config = make_vllm_config(block_size=BLOCK, kv_events_config=events_config(port))
    subscriber = Subscriber(port)
    client, engine = start(config, monkeypatch)
    try:
        assert client.get_kv_event_sources()[0].endpoint == f"tcp://*:{port}"
        warm_up(engine, subscriber)
        engine.inventory.install("tenant-a", list(range(8)))
        stored(subscriber.batch()[0], "tenant-a", list(range(8)))

        bridge = client.kv_events
        client.shutdown()
        assert engine.close_calls == 1 and not bridge._thread.is_alive()
        assert not bridge._scopes and client.get_kv_event_sources() == {}
    finally:
        client.shutdown()
        subscriber.close()


def test_a_failed_bridge_makes_the_client_unhealthy(make_vllm_config, monkeypatch):
    monkeypatch.setenv("ULTRAFAST_KV_EVENTS", "1")
    config = make_vllm_config(block_size=BLOCK, kv_events_config=events_config(free_port()))
    client, engine = start(config, monkeypatch)

    async def scenario():
        assert not client.resources.engine_dead
        engine.inventory.error = RuntimeError("inventory failed")
        await wait_until(lambda: client.resources.engine_dead)
        with pytest.raises(EngineDeadError):
            await client.add_request_async(make_request(request_id="late"))
        assert engine.submitted == []

    try:
        run(scenario())
    finally:
        client.shutdown()
    assert engine.close_calls == 1

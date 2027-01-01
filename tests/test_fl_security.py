"""Tests for the connection to Person C's security layer (Person B, Step 7).

The pq cases are skipped where liboqs is not installed. Keys are made in a
temporary folder, never in keys/.
"""

from __future__ import annotations

import importlib.util
import logging
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from flwr.app import ConfigRecord, MetricRecord, RecordDict
from hydra import compose, initialize_config_dir

from pq_fedids.data.loader import PROJECT_ROOT
from pq_fedids.fl.channel import (SecureClient, SecureServer, build_client_channel, build_server_channel,
                                  pack_reply, train_step, validate_step, weights_to_bytes)
from pq_fedids.fl.server import make_server_app
from pq_fedids.fl.strategies import build_strategy
from pq_fedids.pq import keystore
from pq_fedids.pq.envelope import SecurityError

needs_oqs = pytest.mark.skipif(importlib.util.find_spec("oqs") is None, reason="liboqs-python is not installed")
MODES = ["classical", pytest.param("pq", marks=needs_oqs)]


def make_cfg(*overrides: str):
    with initialize_config_dir(config_dir=str(PROJECT_ROOT / "configs"), version_base="1.3"):
        return compose("federated", overrides=["data=dummy", *overrides])


def make_keys(folder, mode: str, *names: str):
    keystore.main(["--mode", mode, "--dir", str(folder), *names])
    return folder


@pytest.fixture(params=MODES)
def parties(request, tmp_path):
    """A server and two clients that know each other, and the key folder."""
    keys = make_keys(tmp_path / "keys", request.param, "server", "client0", "client1", "client2")
    return SimpleNamespace(mode=request.param, keys=keys, server=SecureServer(request.param, 2, keys),
                           client=lambda k: SecureClient(request.param, k, keys))


def exchange(p, step: int, client_id: int = 0, payload: bytes = b"update") -> bytes:
    """One honest exchange. Returns the envelope, not opened yet."""
    client = p.client(client_id)
    assert client.accept(p.server.offer(step, b"model"), step, step - 1) == b"model"
    return client.seal(payload, step)


def test_steps_always_go_up():
    steps = [f(r) for r in range(1, 6) for f in (train_step, validate_step)]
    assert steps == list(range(1, 11))


def test_honest_exchange_and_the_update_is_not_readable(parties):
    envelope = exchange(parties, 1, 1, b"secret update " * 10)
    assert b"secret" not in envelope
    # The id comes from the signature, whatever the message claims.
    assert parties.server.open(envelope, claimed_id=0) == (1, b"secret update " * 10)


def test_changed_envelopes_are_refused(parties):
    envelope = exchange(parties, 1)
    for position in np.linspace(0, len(envelope) - 1, 40, dtype=int):
        changed = bytearray(envelope)
        changed[position] ^= 1
        with pytest.raises(SecurityError):
            parties.server.open(bytes(changed), 0)
    assert parties.server.open(envelope, 0) == (0, b"update")   # the original still works


def test_replayed_and_old_envelopes_are_refused(parties):
    envelope = exchange(parties, 1)
    parties.server.open(envelope, 0)
    with pytest.raises(SecurityError, match="replay"):
        parties.server.open(envelope, 0)
    parties.server.offer(2, b"model")
    with pytest.raises(SecurityError, match="wrong round"):
        parties.server.open(envelope, 0)


def test_unregistered_client_and_the_server_itself_are_refused(parties):
    offer = parties.server.offer(1, b"model")
    outsider = parties.client(2)   # has a key, but this run has only clients 0 and 1
    outsider.accept(offer, 1, 0)
    with pytest.raises(SecurityError, match="unknown client"):
        parties.server.open(outsider.seal(b"update", 1), 0)


def test_client_refuses_forged_and_old_offers(parties, tmp_path):
    offer = parties.server.offer(1, b"model")
    fake_keys = make_keys(tmp_path / "fake", parties.mode, "server", "client0", "client1")
    with pytest.raises(SecurityError, match="[Ss]ignature"):
        parties.client(0).accept(SecureServer(parties.mode, 2, fake_keys).offer(1, b"model"), 1, 0)
    changed = offer.replace(b"model", b"m0del")
    with pytest.raises(SecurityError, match="[Ss]ignature"):
        parties.client(0).accept(changed, 1, 0)
    with pytest.raises(SecurityError, match="already answered"):
        parties.client(0).accept(offer, 1, last_step=1)
    # The old, correctly signed offer sent again under a new step number.
    client = parties.client(0)
    client.accept(offer, 5, last_step=1)
    with pytest.raises(SecurityError, match="wrong round"):
        client.seal(b"update", 5)


def test_missing_keys_and_wrong_settings_stop_the_run(tmp_path):
    cfg = make_cfg("pq=classical", f"paths.signing_keys={tmp_path}")
    with pytest.raises(FileNotFoundError, match="keystore --mode classical .* server client0 client1"):
        make_server_app(cfg, 2, (None, None), {})
    assert not (tmp_path / "classical").exists()   # nothing is created silently
    for build in (build_server_channel, build_client_channel):
        with pytest.raises(ValueError, match="unknown"):
            build(make_cfg("pq=on"), 1)


def test_refused_update_is_left_out_of_the_average(parties, caplog):
    offer = parties.server.offer(1, b"model")
    strategy = build_strategy(make_cfg(), 2)
    strategy.setup(parties.server, 2, [(2,)], ["normal", "attack"])
    strategy._started = 0.0

    def reply(client_id, values, rows, damage=False):
        client = parties.client(client_id)
        client.accept(offer, 1, 0)
        envelope = client.seal(pack_reply({"num-examples": rows, "train-loss": 1.0},
                                          weights_to_bytes([np.array(values, dtype=np.float32)])), 1)
        envelope = envelope[:-1] + bytes([envelope[-1] ^ 1]) if damage else envelope
        return SimpleNamespace(has_error=lambda: False, content=RecordDict({
            "reply": ConfigRecord({"envelope": envelope}),
            "info": MetricRecord({"client-id": client_id, "security-seconds": 0.0})}))

    with caplog.at_level(logging.WARNING):
        arrays, _ = strategy.aggregate_train(1, [reply(0, [1, 2], 1), reply(1, [100, 100], 9, damage=True)])
    np.testing.assert_array_equal(arrays.to_numpy_ndarrays()[0], [1, 2])
    assert strategy._costs["rejected"] == 1 and "client 1 refused" in caplog.text
    parties.server.offer(2, b"model")
    with pytest.raises(RuntimeError, match="no reply passed"):
        strategy.aggregate_train(2, [reply(0, [1, 2], 1), reply(1, [1, 2], 1)])


@pytest.mark.parametrize("mode", MODES)
def test_full_run_gives_exactly_the_same_model_as_off(tmp_path, mode):
    keys = make_keys(tmp_path / "keys", mode, "server", "client0", "client1")
    models, histories = [], []
    for pq in ("off", mode):
        out = tmp_path / pq
        done = subprocess.run(
            [sys.executable, "scripts/run_federated.py", "data=dummy", "fl.rounds=2", f"pq={pq}",
             "partition.num_clients=2", f"paths.results={out}", f"paths.signing_keys={keys}", f"hydra.run.dir={out / 'hydra'}"],
            cwd=PROJECT_ROOT, capture_output=True, text=True, timeout=180)
        assert done.returncode == 0, done.stderr[-3000:]
        folder, = (out / "runs" / "federated").glob("*/seed42")
        models.append(torch.load(folder / "model.pt")["state_dict"])
        histories.append(pd.read_csv(folder / "history.csv"))
    assert all(torch.equal(models[0][k], models[1][k]) for k in models[0])
    off, secure = histories
    assert (off["security_bytes"] == 0).all() and (off["upload_bytes"] == 2 * 233_736).all()
    assert (secure["upload_bytes"] > off["upload_bytes"]).all() and (secure["rejected"] == 0).all()
    assert (secure["security_bytes"] > 0).all() and (off["val_f1_macro"] == secure["val_f1_macro"]).all()

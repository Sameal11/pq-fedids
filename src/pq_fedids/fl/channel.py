"""Message bytes and the security layer (Person B).

Every exchange has two parts:
    offer   server -> client: the global model
    reply   client -> server: metrics, plus the new weights after training

cfg.pq chooses how they are protected. Person C's code (pq_fedids.pq) does the
cryptography, this file only connects it to our client and server:
    off        nothing is protected and no bytes are added (the baseline)
    classical  X25519 + ECDSA P-256
    pq         ML-KEM-768 + ML-DSA-65

Each training round has two exchanges, training and validation. Person C's layer
wants a number that always goes up, so we count steps: round 1 has steps 1 and 2,
round 2 has steps 3 and 4, and so on. Person C's "round" is our step.
"""

from __future__ import annotations

import io
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from omegaconf import DictConfig

from pq_fedids.data.loader import resolve_path
from pq_fedids.pq.envelope import ClientPQ, SecurityError, ServerPQ, make_suite
from pq_fedids.pq.keystore import KeyStore


# --- bytes ------------------------------------------------------------------

def weights_to_bytes(weights: Sequence[np.ndarray]) -> bytes:
    """All arrays one after another in .npy format (keeps shape and dtype)."""
    buffer = io.BytesIO()
    for array in weights:
        np.save(buffer, array, allow_pickle=False)
    return buffer.getvalue()


def bytes_to_weights(data: bytes) -> list[np.ndarray]:
    """Reverse of weights_to_bytes. Raises ValueError if the bytes are damaged.

    allow_pickle=False matters: unpickling data from a client could run its code.
    """
    buffer, arrays = io.BytesIO(data), []
    try:
        while buffer.tell() < len(data):
            arrays.append(np.load(buffer, allow_pickle=False))
    except (ValueError, EOFError, OSError, SyntaxError) as err:
        raise ValueError(f"damaged model update: {err}") from err
    return arrays


def pack_reply(metrics: dict[str, Any], update: bytes = b"") -> bytes:
    """Metrics and update in one piece, so that the signature covers both.

    The number of rows decides a client's share in the average, so it needs the
    same protection as the weights. Layout: length of the metrics, metrics, update.
    """
    head = json.dumps(metrics).encode()
    return len(head).to_bytes(4, "big") + head + update


def unpack_reply(data: bytes) -> tuple[dict[str, Any], bytes]:
    end = 4 + int.from_bytes(data[:4], "big")
    try:
        metrics = json.loads(data[4:end])
    except ValueError as err:
        raise ValueError(f"damaged reply: {err}") from err
    if not isinstance(metrics, dict):
        raise ValueError("damaged reply: no metrics")
    return metrics, data[end:]


def train_step(server_round: int) -> int:
    return 2 * server_round - 1


def validate_step(server_round: int) -> int:
    return 2 * server_round


# --- the two ends of the channel ----------------------------------------------

class ServerChannel(Protocol):
    def offer(self, step: int, model: bytes) -> bytes: ...

    def open(self, envelope: bytes, claimed_id: int) -> tuple[int, bytes]:
        """(client id, payload). Raises SecurityError if the envelope is refused."""


class ClientChannel(Protocol):
    def accept(self, offer: bytes, step: int, last_step: int) -> bytes: ...

    def seal(self, payload: bytes, step: int) -> bytes: ...


class OpenServer:
    """pq=off: no encryption and no signature. The claimed client id is believed."""

    def offer(self, step: int, model: bytes) -> bytes:
        return model

    def open(self, envelope: bytes, claimed_id: int) -> tuple[int, bytes]:
        return claimed_id, envelope


class OpenClient:
    """pq=off."""

    def accept(self, offer: bytes, step: int, last_step: int) -> bytes:
        return offer

    def seal(self, payload: bytes, step: int) -> bytes:
        return payload


def _name(client_id: int) -> str:
    return f"client{client_id}"


def _registry(store: KeyStore, names: Sequence[str]) -> dict[str, bytes]:
    """Public keys of these parties. Missing keys are never created silently."""
    registry = store.registry()
    missing = [n for n in names if n not in registry]
    if missing:
        raise FileNotFoundError(
            f"no signing keys for {', '.join(missing)} in {store.dir}. Create them once with:\n"
            f"    python -m pq_fedids.pq.keystore --mode {store.suite.mode} "
            f"--dir {store.dir.parent} {' '.join(missing)}")
    return {n: registry[n] for n in names}


class SecureServer:
    """Signs the model, and opens only fresh envelopes signed by a known client."""

    def __init__(self, mode: str, num_clients: int, keys: Path) -> None:
        store = KeyStore(make_suite(mode), keys)
        clients = [_name(k) for k in range(num_clients)]
        registry = _registry(store, ["server", *clients])
        # The server's own key is not a client key, so it stays out of the client list.
        self._pq = ServerPQ(store.suite, store.load("server"), {n: registry[n] for n in clients})

    def offer(self, step: int, model: bytes) -> bytes:
        return self._pq.new_round(step, model)

    def open(self, envelope: bytes, claimed_id: int) -> tuple[int, bytes]:
        try:
            name, payload = self._pq.open_with_sender(envelope)
        except UnicodeDecodeError as err:
            raise SecurityError("client name is not valid text") from err
        return int(name.removeprefix("client")), payload   # the signed id, not the claimed one


class SecureClient:
    """Checks the server's signature, and encrypts and signs the reply.

    Flower gives no guarantee that a client object survives between messages, so
    this one lives for one message. The caller remembers last_step instead.
    """

    def __init__(self, mode: str, client_id: int, keys: Path) -> None:
        store = KeyStore(make_suite(mode), keys)
        self._name = _name(client_id)
        server_key = _registry(store, ["server", self._name])["server"]
        self._pq = ClientPQ(store.suite, self._name, store.load(self._name), server_key)

    def accept(self, offer: bytes, step: int, last_step: int) -> bytes:
        if step <= last_step:
            raise SecurityError(f"step {step} was already answered (last step: {last_step})")
        return self._pq.accept_offer(offer)

    def seal(self, payload: bytes, step: int) -> bytes:
        # Refuses if the signed offer was for another step, so an old offer sent
        # again under a new step number never gets an answer.
        return self._pq.seal(payload, step, self._name)


def _is_off(cfg: DictConfig) -> bool:
    if cfg.pq not in ("off", "classical", "pq"):
        # Never fall back to "off" silently: the run would look protected but not be.
        raise ValueError(f"pq={cfg.pq!r} is unknown, choose off, classical or pq")
    return cfg.pq == "off"


def build_server_channel(cfg: DictConfig, num_clients: int) -> ServerChannel:
    return OpenServer() if _is_off(cfg) else SecureServer(cfg.pq, num_clients, resolve_path(cfg.paths.signing_keys))


def build_client_channel(cfg: DictConfig, client_id: int) -> ClientChannel:
    return OpenClient() if _is_off(cfg) else SecureClient(cfg.pq, client_id, resolve_path(cfg.paths.signing_keys))

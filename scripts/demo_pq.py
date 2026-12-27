"""Three fake clients, two rounds, no ML needed. Shows B how to use the channel.

    python scripts/demo_pq.py            # pq
    python scripts/demo_pq.py off        # pass-through
    python scripts/demo_pq.py classical
"""

from __future__ import annotations

import io
import sys

import numpy as np

from pq_fedids.pq.envelope import ClientPQ, SecurityError, ServerPQ, make_suite


def to_bytes(weights: list[np.ndarray]) -> bytes:
    buffer = io.BytesIO()
    np.savez(buffer, *weights)
    return buffer.getvalue()


def from_bytes(data: bytes) -> list[np.ndarray]:
    with np.load(io.BytesIO(data), allow_pickle=False) as archive:
        return [archive[f"arr_{i}"] for i in range(len(archive.files))]


def _close_all(objs) -> None:
    for obj in objs:
        close_fn = getattr(obj, "close", None)
        if callable(close_fn):
            try:
                close_fn()
            except Exception:
                pass


def _sig_scheme(suite):
    return getattr(suite, "signature", None) or getattr(suite, "sig", None)


def main(mode: str = "pq") -> None:
    suite = make_suite(mode)
    names = ["client0", "client1", "client2"]

    signers: dict[str, object] = {}
    registry: dict[str, bytes] = {}
    if mode != "off":
        sig_scheme = _sig_scheme(suite)
        for name in names + ["server"]:
            signer = sig_scheme.generate()
            signers[name] = signer
            if name != "server":
                registry[name] = bytes(signer.public_key)

    server_signer = signers.get("server")
    server_pk = bytes(server_signer.public_key) if server_signer is not None else None

    server = ServerPQ(suite, server_signer, registry)
    clients = [
        ClientPQ(suite, name, signers.get(name), server_pk)
        for name in names
    ]

    weights = [
        np.zeros((4, 4), dtype=np.float32),
        np.zeros(4, dtype=np.float32),
    ]
    last_envelope: bytes | None = None

    try:
        for round_ in (1, 2):
            offer = server.new_round(round_, to_bytes(weights))
            updates: list[list[np.ndarray]] = []

            for step, client in enumerate(clients, start=1):
                global_model = from_bytes(client.accept_offer(offer))
                local_model = [w + step for w in global_model]  # simulated local update
                envelope = client.seal(to_bytes(local_model), round_, client.client_id)
                last_envelope = envelope
                try:
                    update_bytes = server.open_envelope(envelope)
                except SecurityError as exc:
                    print(f"round {round_}: rejected update from {client.client_id}: {exc}")
                    continue
                updates.append(from_bytes(update_bytes))

            if not updates:
                raise RuntimeError(f"No valid client updates accepted in round {round_}")

            weights = [
                np.mean(np.stack(layer, axis=0), axis=0).astype(np.float32)
                for layer in zip(*updates)
            ]
            print(f"round {round_}: mode={mode}, first weight = {weights[0][0, 0]:.1f}")

        if last_envelope is not None:
            try:
                server.open_envelope(last_envelope)
            except SecurityError as error:
                print("replayed message rejected:", error)
    finally:
        _close_all([server, *clients, *signers.values()])


if __name__ == "__main__":
    main(*sys.argv[1:2])
"""Measure what security costs: time per operation and extra bytes per round.

    python -m pq_fedids.evaluation.overhead --repeats 1000 --out results/overhead.md

Peak memory and real round time need the full federated run and are not measured here.
"""

from __future__ import annotations

import argparse
import os
import platform
import statistics
import time
from pathlib import Path

from pq_fedids.pq.envelope import ClientPQ, ServerPQ, make_suite


def median_ms(function, repeats: int) -> float:
    if repeats <= 0:
        raise ValueError("repeats must be positive")
    samples: list[float] = []
    for _ in range(repeats):
        start = time.perf_counter()
        function()
        samples.append((time.perf_counter() - start) * 1000.0)
    return statistics.median(samples)


def _close_if_possible(obj) -> None:
    if obj is None:
        return
    close_fn = getattr(obj, "close", None)
    if callable(close_fn):
        try:
            close_fn()
        except Exception:
            pass


def operation_times(mode: str, repeats: int) -> dict[str, float]:
    suite = make_suite(mode)
    if suite.kem is None or suite.signature is None:
        raise ValueError(f"Mode {mode!r} does not define KEM and signature schemes")

    kem_kp = suite.kem.generate()
    try:
        ciphertext, _ = suite.kem.encapsulate(kem_kp.public_key)
        signer = suite.signature.generate()
        try:
            message = os.urandom(1024)
            signature = signer.sign(message)
            pk = signer.public_key

            return {
                "KEM keygen": median_ms(suite.kem.generate, repeats),
                "Encapsulate": median_ms(lambda: suite.kem.encapsulate(kem_kp.public_key), repeats),
                "Decapsulate": median_ms(lambda: kem_kp.decapsulate(ciphertext), repeats),
                "Sign (1 KB)": median_ms(lambda: signer.sign(message), repeats),
                "Verify (1 KB)": median_ms(
                    lambda: suite.signature.verify(message, signature, pk), repeats
                ),
            }
        finally:
            _close_if_possible(signer)
    finally:
        _close_if_possible(kem_kp)


def round_cost(mode: str, payload_size: int, repeats: int) -> dict[str, float | int]:
    """One client, one round. Downlink and uplink each carry payload_size bytes."""
    if payload_size < 0:
        raise ValueError("payload_size must be non-negative")
    if repeats <= 0:
        raise ValueError("repeats must be positive")

    suite = make_suite(mode)
    server_signer = client_signer = None
    server_public_key = None
    registry = {"client0": b""}  # "off" mode still checks that the client is known
    if mode != "off":
        server_signer = suite.signature.generate()
        client_signer = suite.signature.generate()
        server_public_key = server_signer.public_key
        registry = {"client0": client_signer.public_key}

    server = ServerPQ(suite, server_signer, registry)
    client = ClientPQ(suite, "client0", client_signer, server_public_key)

    payload = os.urandom(payload_size)
    times: list[float] = []
    down_extra = up_extra = 0
    try:
        for round_ in range(1, repeats + 1):
            start = time.perf_counter()
            offer = server.new_round(round_, payload)
            assert client.accept_offer(offer) == payload
            envelope = client.seal(payload, round_, "client0")
            assert server.open_envelope(envelope) == payload
            times.append((time.perf_counter() - start) * 1000.0)
            down_extra = len(offer) - payload_size
            up_extra = len(envelope) - payload_size
    finally:
        server.close()
        _close_if_possible(server_signer)
        _close_if_possible(client_signer)

    return {"ms": statistics.median(times), "down": down_extra, "up": up_extra}


def report(repeats: int, payload_size: int) -> str:
    pq = operation_times("pq", repeats)
    classical = operation_times("classical", repeats)

    costs = {
        mode: round_cost(mode, payload_size, repeats)
        for mode in ("off", "classical", "pq")
    }

    lines = [
        f"Machine: {platform.platform()}, Python {platform.python_version()}",
        f"Median of {repeats} calls/rounds. Payload: {payload_size:,} bytes.",
        "",
        "## Cryptographic Operation Latency",
        "",
        "| Operation | ML-KEM-768 / ML-DSA-65 (ms) | ECDH / ECDSA P-256 (ms) |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {name} | {pq[name]:.3f} | {classical[name]:.3f} |" for name in pq]
    lines += [
        "",
        "## Per-Round Cost (Downlink + Uplink)",
        "",
        "| Mode | Round Time (ms) | Extra Downlink (bytes) | Extra Uplink (bytes) | Total Extra Bytes |",
        "| --- | --- | --- | --- | --- |",
    ]
    for mode in ("off", "classical", "pq"):
        row = costs[mode]
        total_extra = int(row["down"]) + int(row["up"])
        lines.append(
            f"| {mode} | {row['ms']:.3f} | {row['down']:,} | {row['up']:,} | {total_extra:,} |"
        )
    lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Measure PQ vs classical security overhead")
    parser.add_argument("--repeats", type=int, default=100, help="Number of repetitions per metric")
    parser.add_argument(
        "--payload-size",
        type=int,
        default=65536,
        help="Simulated model payload size in bytes (default: 65536)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=None,
        help="Optional output Markdown path (prints to stdout if omitted)",
    )
    args = parser.parse_args(argv)

    md = report(repeats=args.repeats, payload_size=args.payload_size)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
        print(f"Wrote overhead report to {args.out}")
    else:
        print(md)


if __name__ == "__main__":
    main()
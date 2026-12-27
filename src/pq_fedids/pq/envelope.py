"""Encrypts (AES-256-GCM) and signs; verifies and decrypts."""

from __future__ import annotations

import os
import struct
import threading
from dataclasses import dataclass

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives import hashes
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.hkdf import HKDF

from .kem import ECDHKEM, MLKEM
from .signature import ECDSA, MLDSA

VERSION = b"PQDEDIDS-v1"
NONCE_LEN = 12
KEY_LEN = 32
VALID_MODES = ("off", "classical", "pq")


class SecurityError(Exception):
    """Raised when a message fails authentication, framing, or replay/round checks."""


@dataclass(frozen=True)
class Suite:
    mode: str
    kem: object | None = None
    signature: object | None = None

    @property
    def sig(self) -> object | None:
        return self.signature


def make_suite(
    mode: str = "pq",
    kem: str = "ML-KEM-768",
    signature: str = "ML-DSA-65",
) -> Suite:
    if mode == "off":
        return Suite("off", signature=ECDSA())
    if mode == "classical":
        return Suite("classical", kem=ECDHKEM(), signature=ECDSA())
    if mode == "pq":
        return Suite("pq", kem=MLKEM(kem), signature=MLDSA(signature))
    raise ValueError(f"Unknown mode: {mode!r} (expected one of {VALID_MODES})")


def _pack(*fields: bytes) -> bytes:
    out = bytearray()
    for field in fields:
        if len(field) > 0xFFFFFFFF:
            raise ValueError("Field exceeds 32-bit length prefix limit")
        out.extend(struct.pack(">I", len(field)))
        out.extend(field)
    return bytes(out)


def _unpack(data: bytes, count: int, *, strict_end: bool = True) -> list[bytes]:
    fields: list[bytes] = []
    pos = 0
    total_len = len(data)
    for _ in range(count):
        if pos + 4 > total_len:
            raise SecurityError("Truncated message while reading field length")
        (size,) = struct.unpack_from(">I", data, pos)
        pos += 4
        if pos + size > total_len:
            raise SecurityError("Truncated message while reading field payload")
        fields.append(data[pos : pos + size])
        pos += size
    if strict_end and pos != total_len:
        raise SecurityError("Unexpected trailing bytes in message")
    return fields


def _round_bytes(round_: int) -> bytes:
    if isinstance(round_, bool) or not isinstance(round_, int) or not (0 <= round_ <= 0xFFFFFFFFFFFFFFFF):
        raise ValueError("round_ must be an unsigned 64-bit integer")
    return struct.pack(">Q", round_)


def _read_round(raw: bytes) -> int:
    if len(raw) != 8:
        raise SecurityError("Invalid round length")
    return struct.unpack_from(">Q", raw, 0)[0]


def _encode_client_id(client_id: str) -> bytes:
    if not isinstance(client_id, str) or not client_id:
        raise ValueError("client_id must be a non-empty string")
    return client_id.encode("utf-8")


def _derive_key(secret: bytes, round_: int, client_id: str) -> bytes:
    cid = _encode_client_id(client_id)
    info = _pack(VERSION, b"aes-256-gcm-key", _round_bytes(round_), cid)
    return HKDF(
        algorithm=hashes.SHA256(),
        length=KEY_LEN,
        salt=None,
        info=info,
    ).derive(secret)


def _aad(round_: int, client_id: str) -> bytes:
    cid = _encode_client_id(client_id)
    return _pack(VERSION, b"aad", _round_bytes(round_), cid)


class Client:
    """Thread-safe client that encrypts and signs outbound frames and verifies/decrypts inbound ones."""

    def __init__(
        self,
        suite: Suite,
        client_id: str,
        signer=None,
        server_public_key: bytes | None = None,
        initial_round: int = 0,
    ):
        _encode_client_id(client_id)
        _round_bytes(initial_round)
        if suite.mode not in VALID_MODES:
            raise ValueError(f"Unsupported suite mode: {suite.mode!r}")
        if suite.mode != "off":
            if suite.kem is None or suite.signature is None:
                raise ValueError(f"Mode {suite.mode!r} requires both kem and signature")
            if signer is None:
                raise ValueError(f"Mode {suite.mode!r} requires a signer")
            if server_public_key is None or len(server_public_key) == 0:
                raise ValueError(f"Mode {suite.mode!r} requires server_public_key")

        self._suite = suite
        self._client_id = client_id
        self._signer = signer
        self._server_public_key = bytes(server_public_key) if server_public_key is not None else b""
        self._lock = threading.Lock()
        self._send_round = initial_round

    def _next_round(self) -> int:
        with self._lock:
            current = self._send_round
            if current >= 0xFFFFFFFFFFFFFFFF:
                raise SecurityError("Round counter exhausted")
            self._send_round += 1
            return current

    def seal(self, plaintext: bytes) -> bytes:
        """Encrypts plaintext (when mode != 'off') and signs the resulting frame."""
        if not isinstance(plaintext, (bytes, bytearray, memoryview)):
            raise TypeError("plaintext must be bytes-like")
        pt = bytes(plaintext)
        round_ = self._next_round()
        r_bytes = _round_bytes(round_)

        if self._suite.mode == "off":
            return _pack(VERSION, r_bytes, _encode_client_id(self._client_id), b"", b"", pt)

        # KEM encapsulation -> shared secret + ciphertext
        encap = self._suite.kem.encapsulate(self._server_public_key)
        kem_ct = bytes(encap.ciphertext if hasattr(encap, "ciphertext") else encap[0])
        shared_secret = bytes(encap.shared_secret if hasattr(encap, "shared_secret") else encap[1])

        key = _derive_key(shared_secret, round_, self._client_id)
        nonce = os.urandom(NONCE_LEN)
        ciphertext = AESGCM(key).encrypt(nonce, pt, _aad(round_, self._client_id))

        body = _pack(
            VERSION,
            r_bytes,
            _encode_client_id(self._client_id),
            kem_ct,
            nonce,
            ciphertext,
        )
        sig = bytes(self._signer.sign(body))
        return _pack(body, sig)

    def open(self, packet: bytes, sender_public_key: bytes | None = None, min_round: int = 0) -> bytes:
        """Verifies signature (when mode != 'off') and decrypts the packet."""
        if not isinstance(packet, (bytes, bytearray, memoryview)):
            raise SecurityError("Packet must be bytes-like")
        raw = bytes(packet)

        if self._suite.mode == "off":
            version, r_bytes, cid_bytes, _, _, pt = _unpack(raw, 6)
            if version != VERSION:
                raise SecurityError("Unsupported protocol version")
            if cid_bytes.decode("utf-8", errors="strict") != self._client_id:
                raise SecurityError("Client ID mismatch")
            round_ = _read_round(r_bytes)
            if round_ < min_round:
                raise SecurityError("Stale round number")
            return pt

        body, sig = _unpack(raw, 2)
        pk = bytes(sender_public_key) if sender_public_key is not None else self._server_public_key
        if not pk or not self._suite.signature.verify(body, sig, pk):
            raise SecurityError("Signature verification failed")

        version, r_bytes, cid_bytes, kem_ct, nonce, ciphertext = _unpack(body, 6)
        if version != VERSION:
            raise SecurityError("Unsupported protocol version")
        if cid_bytes.decode("utf-8", errors="strict") != self._client_id:
            raise SecurityError("Client ID mismatch")
        if len(nonce) != NONCE_LEN:
            raise SecurityError("Invalid AES-GCM nonce length")

        round_ = _read_round(r_bytes)
        if round_ < min_round:
            raise SecurityError("Stale round number")

        shared_secret = bytes(self._suite.kem.decapsulate(kem_ct))
        key = _derive_key(shared_secret, round_, self._client_id)
        try:
            return AESGCM(key).decrypt(nonce, ciphertext, _aad(round_, self._client_id))
        except InvalidTag as exc:
            raise SecurityError("AEAD decryption failed") from exc


class ClientPQ:
    """Federated client with a verified offer, authenticated envelope, and round state."""

    def __init__(
        self,
        suite: Suite,
        client_id: str,
        signer=None,
        server_public_key: bytes | None = None,
    ):
        _encode_client_id(client_id)
        if suite.mode not in VALID_MODES:
            raise ValueError(f"Unsupported suite mode: {suite.mode!r}")
        if suite.mode != "off":
            if suite.signature is None or suite.kem is None:
                raise ValueError(f"Mode {suite.mode!r} requires both kem and signature")
            if signer is None:
                raise ValueError(f"Mode {suite.mode!r} requires a signer")
            if server_public_key is None or len(server_public_key) == 0:
                raise ValueError(f"Mode {suite.mode!r} requires server_public_key")

        self.suite = suite
        self.client_id = client_id
        self.signer = signer
        self.server_public_key = bytes(server_public_key) if server_public_key is not None else b""
        self._lock = threading.Lock()
        self._round = 0
        self._server_kem_public_key = b""

    def accept_offer(self, offer: bytes) -> bytes:
        if not isinstance(offer, (bytes, bytearray, memoryview)):
            raise SecurityError("Offer must be bytes-like")
        fields = _unpack(bytes(offer), 5 if self.suite.mode != "off" else 3)

        if self.suite.mode == "off":
            version, r_bytes, model = fields
            if version != VERSION:
                raise SecurityError("Unsupported protocol version")
            round_ = _read_round(r_bytes)
        else:
            version, r_bytes, kem_public_key, model, signature = fields
            if version != VERSION:
                raise SecurityError("Unsupported protocol version")
            body = _pack(version, r_bytes, kem_public_key, model)
            if not self.server_public_key or not self.suite.signature.verify(
                body, signature, self.server_public_key
            ):
                raise SecurityError("Signature verification failed")
            round_ = _read_round(r_bytes)
            if not kem_public_key:
                raise SecurityError("Offer has no server KEM public key")

        with self._lock:
            if round_ <= self._round:
                raise SecurityError("wrong round")
            self._round = round_
            if self.suite.mode != "off":
                self._server_kem_public_key = bytes(kem_public_key)
        return model

    def seal(self, plaintext: bytes, round_: int, client_id: str) -> bytes:
        if not isinstance(plaintext, (bytes, bytearray, memoryview)):
            raise TypeError("plaintext must be bytes-like")
        if client_id != self.client_id:
            raise ValueError("client_id does not match this client")
        r_bytes = _round_bytes(round_)
        pt = bytes(plaintext)

        if self.suite.mode == "off":
            return _pack(r_bytes, _encode_client_id(client_id), b"", b"", pt, b"")

        with self._lock:
            if round_ != self._round:
                raise SecurityError("wrong round")
            server_kem_public_key = self._server_kem_public_key

        encap = self.suite.kem.encapsulate(server_kem_public_key)
        kem_ct = bytes(encap.ciphertext if hasattr(encap, "ciphertext") else encap[0])
        shared_secret = bytes(encap.shared_secret if hasattr(encap, "shared_secret") else encap[1])
        nonce = os.urandom(NONCE_LEN)
        key = _derive_key(shared_secret, round_, client_id)
        ciphertext = AESGCM(key).encrypt(nonce, pt, _aad(round_, client_id))
        body = _pack(r_bytes, _encode_client_id(client_id), kem_ct, nonce, ciphertext)
        signature = bytes(self.signer.sign(body))
        return _pack(r_bytes, _encode_client_id(client_id), kem_ct, nonce, ciphertext, signature)


class ServerPQ:
    """Federated server that signs offers and authenticates, decrypts, and tracks updates."""

    def __init__(self, suite: Suite, signer=None, client_registry: dict[str, bytes] | None = None):
        if suite.mode not in VALID_MODES:
            raise ValueError(f"Unsupported suite mode: {suite.mode!r}")
        if suite.mode != "off":
            if suite.signature is None or suite.kem is None:
                raise ValueError(f"Mode {suite.mode!r} requires both kem and signature")
            if signer is None:
                raise ValueError(f"Mode {suite.mode!r} requires a signer")

        self.suite = suite
        self.signer = signer
        self._client_registry = dict(client_registry or {})
        self._lock = threading.Lock()
        self._round = 0
        self._has_round = False
        self._server_kem_keypair = None
        self._server_kem_public_key = b""
        self._seen_envelopes: set[bytes] = set()

    def new_round(self, round_: int, model: bytes) -> bytes:
        r_bytes = _round_bytes(round_)
        if not isinstance(model, (bytes, bytearray, memoryview)):
            raise TypeError("model must be bytes-like")
        model_bytes = bytes(model)

        with self._lock:
            if self._has_round and round_ < self._round:
                raise SecurityError("wrong round")
            if round_ == self._round and self._has_round:
                raise SecurityError("round already started")
            if self._server_kem_keypair is not None:
                close_fn = getattr(self._server_kem_keypair, "close", None)
                if callable(close_fn):
                    close_fn()
            self._server_kem_keypair = None
            self._server_kem_public_key = b""
            self._seen_envelopes.clear()
            self._round = round_
            self._has_round = True

            if self.suite.mode == "off":
                return _pack(VERSION, r_bytes, model_bytes)

            self._server_kem_keypair = self.suite.kem.generate()
            self._server_kem_public_key = bytes(self._server_kem_keypair.public_key)
            body = _pack(VERSION, r_bytes, self._server_kem_public_key, model_bytes)
            signature = bytes(self.signer.sign(body))
            return _pack(VERSION, r_bytes, self._server_kem_public_key, model_bytes, signature)

    def open_envelope(self, envelope: bytes) -> bytes:
        if not isinstance(envelope, (bytes, bytearray, memoryview)):
            raise SecurityError("Envelope must be bytes-like")
        raw = bytes(envelope)
        r_bytes, cid_bytes, kem_ct, nonce, ciphertext, signature = _unpack(raw, 6)
        cid = cid_bytes.decode("utf-8", errors="strict")
        round_ = _read_round(r_bytes)

        with self._lock:
            if not self._has_round:
                raise SecurityError("wrong round")
            if round_ != self._round:
                raise SecurityError("wrong round")
            if cid in self._seen_envelopes:
                raise SecurityError("replay")

            if self.suite.mode == "off":
                if cid not in self._client_registry:
                    raise SecurityError("unknown client")
                self._seen_envelopes.add(cid)
                return ciphertext

            public_key = self._client_registry.get(cid)
            if public_key is None:
                raise SecurityError("unknown client")
            body = _pack(r_bytes, cid_bytes, kem_ct, nonce, ciphertext)
            if not self.suite.signature.verify(body, signature, public_key):
                raise SecurityError("Signature verification failed")
            if len(nonce) != NONCE_LEN:
                raise SecurityError("Invalid AES-GCM nonce length")
            if self._server_kem_keypair is None:
                raise SecurityError("No server KEM key for this round")

            shared_secret = bytes(self._server_kem_keypair.decapsulate(kem_ct))
            key = _derive_key(shared_secret, round_, cid)
            try:
                plaintext = AESGCM(key).decrypt(nonce, ciphertext, _aad(round_, cid))
            except InvalidTag as exc:
                raise SecurityError("AEAD decryption failed") from exc
            self._seen_envelopes.add(cid)
            return plaintext

    def open_with_sender(self, envelope: bytes) -> tuple[str, bytes]:
        cid = _unpack(envelope, 6)[1].decode("utf-8", errors="strict")
        return cid, self.open_envelope(envelope)

    def close(self) -> None:
        keypair = self._server_kem_keypair
        self._server_kem_keypair = None
        if keypair is not None:
            close_fn = getattr(keypair, "close", None)
            if callable(close_fn):
                close_fn()


__all__ = [
    "Client",
    "ClientPQ",
    "KEY_LEN",
    "NONCE_LEN",
    "SecurityError",
    "ServerPQ",
    "Suite",
    "VALID_MODES",
    "VERSION",
    "make_suite",
]
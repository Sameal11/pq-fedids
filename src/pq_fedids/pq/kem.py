"""Key Encapsulation Mechanisms: ML-KEM-768 (post-quantum) and ECDH X25519 (classical).

    kem.encapsulate(public_key)          -> tuple[bytes, bytes]  # (ciphertext, shared_secret)
    keypair.public_key                   -> bytes
    keypair.decapsulate(ciphertext)      -> bytes                # shared_secret
    keypair.export_secret_key()          -> bytes
    keypair.close()                      -> None (supports context manager `with`)
"""

from __future__ import annotations

from dataclasses import dataclass

from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import x25519
from cryptography.hazmat.primitives.kdf.hkdf import HKDF


@dataclass(frozen=True)
class Encapsulated:
    ciphertext: bytes
    shared_secret: bytes

    def __iter__(self):
        yield self.ciphertext
        yield self.shared_secret


def _get_kem_class(oqs_mod):
    if hasattr(oqs_mod, "KeyEncapsulation"):
        return oqs_mod.KeyEncapsulation
    if hasattr(oqs_mod, "keyEncapsulation"):
        return oqs_mod.keyEncapsulation
    raise AttributeError("Installed oqs module does not expose KeyEncapsulation")


def _free_kem_obj(kem_obj) -> None:
    if kem_obj is not None:
        free_fn = getattr(kem_obj, "free", None)
        if callable(free_fn):
            free_fn()


class _MLKEMDecapsulator:
    """Holds an ML-KEM decapsulation (secret) key and decapsulates ciphertexts."""

    def __init__(self, kem_obj, public_key: bytes, secret_key: bytes | None = None):
        self._kem = kem_obj
        self.public_key: bytes = bytes(public_key)
        self._secret_key: bytes | None = bytes(secret_key) if secret_key is not None else None

    def decapsulate(self, ciphertext: bytes) -> bytes:
        if self._kem is None:
            raise ValueError("ML-KEM decapsulator has been closed")
        if not isinstance(ciphertext, (bytes, bytearray, memoryview)):
            raise TypeError("ciphertext must be bytes-like")
        ct_bytes = bytes(ciphertext)
        return bytes(self._kem.decap_secret(ct_bytes))

    def export_secret_key(self) -> bytes:
        if self._kem is None:
            raise ValueError("ML-KEM decapsulator has been closed")
        if self._secret_key is not None:
            return self._secret_key
        export_fn = getattr(self._kem, "export_secret_key", None)
        if callable(export_fn):
            self._secret_key = bytes(export_fn())
            return self._secret_key
        raise NotImplementedError("Secret key export is not supported by this oqs build")

    def close(self) -> None:
        if self._kem is not None:
            _free_kem_obj(self._kem)
            self._kem = None
        self._secret_key = None

    def __enter__(self) -> _MLKEMDecapsulator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class MLKEM:
    def __init__(self, name: str = "ML-KEM-768"):
        import oqs

        self._oqs = oqs
        self._kem_cls = _get_kem_class(oqs)
        self.name = name

    def generate(self) -> _MLKEMDecapsulator:
        kem = self._kem_cls(self.name)
        try:
            public_key = bytes(kem.generate_keypair())
            secret_key = None
            export_fn = getattr(kem, "export_secret_key", None)
            if callable(export_fn):
                secret_key = bytes(export_fn())
            return _MLKEMDecapsulator(kem, public_key, secret_key=secret_key)
        except Exception:
            _free_kem_obj(kem)
            raise

    def load(self, secret_key: bytes, public_key: bytes) -> _MLKEMDecapsulator:
        if not isinstance(secret_key, (bytes, bytearray, memoryview)) or len(secret_key) == 0:
            raise ValueError("secret_key must be non-empty bytes")
        if not isinstance(public_key, (bytes, bytearray, memoryview)) or len(public_key) == 0:
            raise ValueError("public_key must be non-empty bytes")

        sk_bytes = bytes(secret_key)
        pk_bytes = bytes(public_key)

        with self._kem_cls(self.name) as spec:
            expected_pk_len = spec.details.get("length_public_key")
            expected_sk_len = spec.details.get("length_secret_key")

        if expected_pk_len is not None and len(pk_bytes) != expected_pk_len:
            raise ValueError(
                f"Invalid {self.name} public key length: got {len(pk_bytes)}, expected {expected_pk_len}"
            )
        if expected_sk_len is not None and len(sk_bytes) != expected_sk_len:
            raise ValueError(
                f"Invalid {self.name} secret key length: got {len(sk_bytes)}, expected {expected_sk_len}"
            )

        kem = self._kem_cls(self.name, sk_bytes)
        try:
            return _MLKEMDecapsulator(kem, pk_bytes, secret_key=sk_bytes)
        except Exception:
            _free_kem_obj(kem)
            raise

    def encapsulate(self, public_key: bytes) -> Encapsulated:
        if not isinstance(public_key, (bytes, bytearray, memoryview)):
            raise TypeError("public_key must be bytes-like")
        pk_bytes = bytes(public_key)

        with self._kem_cls(self.name) as kem:
            expected_pk_len = kem.details.get("length_public_key")
            if expected_pk_len is not None and len(pk_bytes) != expected_pk_len:
                raise ValueError(
                    f"Invalid {self.name} public key length: got {len(pk_bytes)}, expected {expected_pk_len}"
                )
            ciphertext, shared_secret = kem.encap_secret(pk_bytes)
            return Encapsulated(bytes(ciphertext), bytes(shared_secret))


# --- Classical comparison KEM (ECDH X25519 + HKDF-SHA256) ---


class _ECDHDecapsulator:
    def __init__(self, private_key: x25519.X25519PrivateKey):
        self._private_key: x25519.X25519PrivateKey | None = private_key
        self.public_key: bytes = private_key.public_key().public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )

    def decapsulate(self, ciphertext: bytes) -> bytes:
        if self._private_key is None:
            raise ValueError("ECDH decapsulator has been closed")
        if not isinstance(ciphertext, (bytes, bytearray, memoryview)):
            raise TypeError("ciphertext must be bytes-like")
        peer_public = x25519.X25519PublicKey.from_public_bytes(bytes(ciphertext))
        dh_secret = self._private_key.exchange(peer_public)
        return HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"PQDEDIDS-v1-x25519-kem",
        ).derive(dh_secret)

    def export_secret_key(self) -> bytes:
        if self._private_key is None:
            raise ValueError("ECDH decapsulator has been closed")
        return self._private_key.private_bytes(
            serialization.Encoding.Raw,
            serialization.PrivateFormat.Raw,
            serialization.NoEncryption(),
        )

    def close(self) -> None:
        self._private_key = None

    def __enter__(self) -> _ECDHDecapsulator:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ECDHKEM:
    name = "X25519-HKDF-SHA256"

    def generate(self) -> _ECDHDecapsulator:
        return _ECDHDecapsulator(x25519.X25519PrivateKey.generate())

    def load(self, secret_key: bytes, public_key: bytes | None = None) -> _ECDHDecapsulator:
        priv = x25519.X25519PrivateKey.from_private_bytes(bytes(secret_key))
        decapsulator = _ECDHDecapsulator(priv)
        if public_key is not None and bytes(public_key) != decapsulator.public_key:
            decapsulator.close()
            raise ValueError("Provided public_key does not match the loaded X25519 secret_key")
        return decapsulator

    def encapsulate(self, public_key: bytes) -> Encapsulated:
        if not isinstance(public_key, (bytes, bytearray, memoryview)):
            raise TypeError("public_key must be bytes-like")
        peer_public = x25519.X25519PublicKey.from_public_bytes(bytes(public_key))
        ephemeral_key = x25519.X25519PrivateKey.generate()
        ciphertext = ephemeral_key.public_key().public_bytes(
            serialization.Encoding.Raw,
            serialization.PublicFormat.Raw,
        )
        dh_secret = ephemeral_key.exchange(peer_public)
        shared_secret = HKDF(
            algorithm=hashes.SHA256(),
            length=32,
            salt=None,
            info=b"PQDEDIDS-v1-x25519-kem",
        ).derive(dh_secret)
        return Encapsulated(ciphertext, shared_secret)


if __name__ == "__main__":
    kem = MLKEM("ML-KEM-768")
    with kem.generate() as kp:
        ct, ss_enc = kem.encapsulate(kp.public_key)
        ss_dec = kp.decapsulate(ct)
        assert ss_enc == ss_dec

    ec_kem = ECDHKEM()
    with ec_kem.generate() as ec_kp:
        ec_ct, ec_ss_enc = ec_kem.encapsulate(ec_kp.public_key)
        ec_ss_dec = ec_kp.decapsulate(ec_ct)
        assert ec_ss_enc == ec_ss_dec
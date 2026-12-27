"""Signatures: ML-DSA-65 (post-quantum) and ECDSA P-256 (classical, for comparison).

    signer.public_key            -> bytes
    signer.sign(message)         -> bytes
    signer.export_secret_key()   -> bytes (for the key store)
    signer.close()               -> None (also supports context manager `with`)
    scheme.verify(message, signature, public_key) -> bool
"""

from __future__ import annotations

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec


class _MLDSASigner:
    def __init__(self, sig_obj, public_key: bytes):
        self._sig = sig_obj
        self.public_key = bytes(public_key)

    def sign(self, message: bytes) -> bytes:
        if self._sig is None:
            raise ValueError("ML-DSA signer is closed")
        if not isinstance(message, (bytes, bytearray, memoryview)):
            raise TypeError("message must be bytes-like")
        return bytes(self._sig.sign(bytes(message)))

    def export_secret_key(self) -> bytes:
        if self._sig is None:
            raise ValueError("ML-DSA signer is closed")
        return bytes(self._sig.export_secret_key())

    def close(self) -> None:
        if self._sig is not None:
            free_fn = getattr(self._sig, "free", None)
            if callable(free_fn):
                free_fn()
            self._sig = None

    def __enter__(self) -> _MLDSASigner:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


class MLDSA:
    def __init__(self, name: str = "ML-DSA-65"):
        import oqs

        self._oqs = oqs
        self.name = name

    def generate(self) -> _MLDSASigner:
        sig = self._oqs.Signature(self.name)
        try:
            public_key = bytes(sig.generate_keypair())
            return _MLDSASigner(sig, public_key)
        except Exception:
            free_fn = getattr(sig, "free", None)
            if callable(free_fn):
                free_fn()
            raise

    def load(self, secret_key: bytes, public_key: bytes | None = None) -> _MLDSASigner:
        if not isinstance(secret_key, (bytes, bytearray, memoryview)) or len(secret_key) == 0:
            raise ValueError("secret_key must be non-empty bytes")

        sk_bytes = bytes(secret_key)
        with self._oqs.Signature(self.name) as spec:
            expected_pk_len = spec.details["length_public_key"]
            expected_sk_len = spec.details["length_secret_key"]

        if len(sk_bytes) != expected_sk_len:
            raise ValueError(
                f"Invalid {self.name} secret key length: got {len(sk_bytes)}, expected {expected_sk_len}"
            )

        sig = self._oqs.Signature(self.name, sk_bytes)
        try:
            if public_key is not None:
                pk_bytes = bytes(public_key)
                if len(pk_bytes) != expected_pk_len:
                    raise ValueError(
                        f"Invalid {self.name} public key length: got {len(pk_bytes)}, expected {expected_pk_len}"
                    )
            else:
                # Fallback if your oqs version exposes public key extraction; otherwise pass public_key explicitly.
                raise ValueError("public_key must be provided when loading an ML-DSA secret key")
            return _MLDSASigner(sig, pk_bytes)
        except Exception:
            free_fn = getattr(sig, "free", None)
            if callable(free_fn):
                free_fn()
            raise

    def verify(self, message: bytes, signature: bytes, public_key: bytes) -> bool:
        if not isinstance(message, (bytes, bytearray, memoryview)):
            return False
        if not isinstance(signature, (bytes, bytearray, memoryview)):
            return False
        if not isinstance(public_key, (bytes, bytearray, memoryview)):
            return False

        msg_bytes = bytes(message)
        sig_bytes = bytes(signature)
        pk_bytes = bytes(public_key)

        try:
            with self._oqs.Signature(self.name) as verifier:
                if len(pk_bytes) != verifier.details["length_public_key"]:
                    return False
                if len(sig_bytes) != verifier.details["length_signature"]:
                    return False
                return bool(verifier.verify(msg_bytes, sig_bytes, pk_bytes))
        except Exception:
            return False


class _ECDSASigner:
    def __init__(self, private_key: ec.EllipticCurvePrivateKey):
        self._key = private_key
        self.public_key: bytes = private_key.public_key().public_bytes(
            serialization.Encoding.X962,
            serialization.PublicFormat.UncompressedPoint,
        )

    def sign(self, message: bytes) -> bytes:
        if self._key is None:
            raise ValueError("ECDSA signer is closed")
        if not isinstance(message, (bytes, bytearray, memoryview)):
            raise TypeError("message must be bytes-like")
        return self._key.sign(bytes(message), ec.ECDSA(hashes.SHA256()))

    def export_secret_key(self) -> bytes:
        if self._key is None:
            raise ValueError("ECDSA signer is closed")
        return self._key.private_bytes(
            serialization.Encoding.DER,
            serialization.PrivateFormat.PKCS8,
            serialization.NoEncryption(),
        )

    def close(self) -> None:
        self._key = None

    def __enter__(self) -> _ECDSASigner:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class ECDSA:
    name = "ECDSA-P256"

    def generate(self) -> _ECDSASigner:
        return _ECDSASigner(ec.generate_private_key(ec.SECP256R1()))

    def load(self, secret_key: bytes, public_key: bytes | None = None) -> _ECDSASigner:
        private_key = serialization.load_der_private_key(bytes(secret_key), password=None)
        if not isinstance(private_key, ec.EllipticCurvePrivateKey) or not isinstance(
            private_key.curve, ec.SECP256R1
        ):
            raise ValueError("Expected an ECDSA P-256 private key")

        signer = _ECDSASigner(private_key)
        if public_key is not None and bytes(public_key) != signer.public_key:
            signer.close()
            raise ValueError("Provided public_key does not match the loaded ECDSA secret_key")
        return signer

    def verify(self, message: bytes, signature: bytes, public_key: bytes) -> bool:
        try:
            key = ec.EllipticCurvePublicKey.from_encoded_point(ec.SECP256R1(), bytes(public_key))
            key.verify(bytes(signature), bytes(message), ec.ECDSA(hashes.SHA256()))
            return True
        except (InvalidSignature, ValueError, TypeError):
            return False


if __name__ == "__main__":
    msg = b"Important payload to sign"

    mldsa = MLDSA("ML-DSA-65")
    with mldsa.generate() as signer:
        sig = signer.sign(msg)
        pk = signer.public_key
        sk = signer.export_secret_key()
        assert mldsa.verify(msg, sig, pk) is True
        assert mldsa.verify(b"tampered", sig, pk) is False

    with mldsa.load(sk, pk) as reloaded:
        assert reloaded.sign(msg) is not None

    ecdsa = ECDSA()
    with ecdsa.generate() as ec_signer:
        ec_sig = ec_signer.sign(msg)
        ec_pk = ec_signer.public_key
        ec_sk = ec_signer.export_secret_key()
        assert ecdsa.verify(msg, ec_sig, ec_pk) is True
        assert ecdsa.verify(b"tampered", ec_sig, ec_pk) is False

    with ecdsa.load(ec_sk, ec_pk) as ec_reloaded:
        assert ec_reloaded.sign(msg) is not None
"""Long-term signing keys on disk (keys/ is git-ignored).

    keys/<mode>/<name>.key        secret key, readable by the owner only (0600)
    keys/<mode>/registry.json     public keys of everyone allowed to take part

Create them once:
    python -m pq_fedids.pq.keystore server client0 client1 client2
"""

from __future__ import annotations

import argparse
import json
import os
import re
import tempfile
from pathlib import Path
from typing import Any

_NAME_RE = re.compile(r"^[A-Za-z0-9_-]+$")


def _resolve_signature_scheme(suite: Any):
    sig = getattr(suite, "signature", None)
    if sig is None:
        sig = getattr(suite, "sig", None)
    if sig is None:
        raise ValueError(f"Suite mode {getattr(suite, 'mode', None)!r} has no signature scheme")
    return sig


class KeyStore:
    def __init__(self, suite: Any, directory: str | os.PathLike = "keys"):
        mode = getattr(suite, "mode", None)
        if not isinstance(mode, str) or not mode:
            raise ValueError("suite must define a non-empty 'mode'")
        self.suite = suite
        self._sig_scheme = _resolve_signature_scheme(suite)
        self.dir = Path(directory) / mode
        self.registry_path = self.dir / "registry.json"

    @staticmethod
    def _check_name(name: str) -> str:
        if not isinstance(name, str) or not _NAME_RE.fullmatch(name):
            raise ValueError("Names must be non-empty and contain only letters, digits, '-' and '_'")
        return name

    def registry(self) -> dict[str, bytes]:
        if not self.registry_path.exists():
            return {}
        raw_text = self.registry_path.read_text(encoding="utf-8")
        if not raw_text.strip():
            return {}
        data = json.loads(raw_text)
        if not isinstance(data, dict):
            raise ValueError(f"Invalid registry format in {self.registry_path}")

        parsed: dict[str, bytes] = {}
        for name, hex_key in data.items():
            self._check_name(name)
            if not isinstance(hex_key, str):
                raise ValueError(f"Public key for {name!r} must be a hex string")
            try:
                parsed[name] = bytes.fromhex(hex_key)
            except ValueError as exc:
                raise ValueError(f"Invalid hex public key for {name!r}") from exc
        return parsed

    def _write_registry_atomic(self, public_map: dict[str, str]) -> None:
        self.dir.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(public_map, indent=2, sort_keys=True) + "\n"
        fd, tmp_name = tempfile.mkstemp(prefix=".registry-", suffix=".tmp", dir=str(self.dir))
        tmp_path = Path(tmp_name)
        try:
            os.fchmod(fd, 0o644)
            with os.fdopen(fd, "w", encoding="utf-8") as handle:
                handle.write(payload)
                handle.flush()
                os.fsync(handle.fileno())
            os.replace(tmp_path, self.registry_path)
        except Exception:
            if tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass
            raise

    def _write_secret_key_file(self, path: Path, secret_bytes: bytes) -> None:
        flags = os.O_WRONLY | os.O_CREAT | os.O_TRUNC
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        fd = os.open(path, flags, 0o600)
        try:
            os.fchmod(fd, 0o600)
            with os.fdopen(fd, "wb") as handle:
                handle.write(secret_bytes)
                handle.flush()
                os.fsync(handle.fileno())
        except Exception:
            raise

    def create(self, name: str, overwrite: bool = False):
        name = self._check_name(name)
        self.dir.mkdir(parents=True, exist_ok=True)
        key_path = self.dir / f"{name}.key"

        if key_path.exists() and not overwrite:
            raise FileExistsError(f"{key_path} already exists (use overwrite=True to rotate the key)")

        signer = self._sig_scheme.generate()
        try:
            secret_bytes = bytes(signer.export_secret_key())
            public_bytes = bytes(signer.public_key)
            self._write_secret_key_file(key_path, secret_bytes)

            updated_registry = {n: k.hex() for n, k in self.registry().items()}
            updated_registry[name] = public_bytes.hex()
            self._write_registry_atomic(updated_registry)
            return signer
        except Exception:
            close_fn = getattr(signer, "close", None)
            if callable(close_fn):
                try:
                    close_fn()
                except Exception:
                    pass
            raise

    def load(self, name: str):
        name = self._check_name(name)
        public_key = self.registry().get(name)
        if public_key is None:
            raise KeyError(f"{name!r} is not in the registry")

        key_path = self.dir / f"{name}.key"
        if not key_path.is_file():
            raise FileNotFoundError(f"Secret key file not found for {name!r}: {key_path}")

        secret_bytes = key_path.read_bytes()
        return self._sig_scheme.load(secret_bytes, public_key)


def main(argv: list[str] | None = None) -> None:
    from .envelope import make_suite

    parser = argparse.ArgumentParser(description="Create signing keys")
    parser.add_argument("names", nargs="+", help="Identity names (e.g., server client0 client1)")
    parser.add_argument("--mode", default="pq", choices=["pq", "classical"])
    parser.add_argument("--dir", default="keys", help="Base key directory (default: keys)")
    parser.add_argument("--overwrite", action="store_true", help="Overwrite existing keys")
    args = parser.parse_args(argv)

    suite = make_suite(args.mode)
    store = KeyStore(suite, args.dir)

    for name in args.names:
        signer = store.create(name, overwrite=args.overwrite)
        close_fn = getattr(signer, "close", None)
        if callable(close_fn):
            close_fn()
        print(f"created {args.mode} key for {name} in {store.dir}")


if __name__ == "__main__":
    main()
"""Create the demo's signing keys, one folder per party (Person B, Step 10).

    python demo/make_keys.py <folder> <pq|classical> <number of clients>

<folder>/server and <folder>/client0, client1, ... each get their own secret key
and the public keys of everyone. Nobody gets the secret key of another party.
Existing keys are kept.
"""

import shutil
import sys
import tempfile
from pathlib import Path

from pq_fedids.pq import keystore


def main(folder: str, mode: str, num_clients: str) -> None:
    names = ["server", *(f"client{k}" for k in range(int(num_clients)))]
    targets = {n: Path(folder) / n / mode for n in names}
    have = [n for n in names if (targets[n] / f"{n}.key").exists() and (targets[n] / "registry.json").exists()]
    if len(have) == len(names):
        print("keys exist already, nothing to do")
        return
    if have:   # new keys for some would not match the public keys the others hold
        raise SystemExit(f"only {', '.join(have)} have keys. Delete all key folders and start again.")
    with tempfile.TemporaryDirectory() as tmp:
        keystore.main(["--mode", mode, "--dir", tmp, *names])
        for name, target in targets.items():
            target.mkdir(parents=True, exist_ok=True)
            shutil.copy2(Path(tmp) / mode / f"{name}.key", target)   # copy2 keeps the 0600 permission
            shutil.copy2(Path(tmp) / mode / "registry.json", target)


if __name__ == "__main__":
    if len(sys.argv) != 4:
        raise SystemExit(__doc__)
    main(*sys.argv[1:])

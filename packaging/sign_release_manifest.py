"""Sign final release installers offline; never upload or commit the private key."""
import argparse
import base64
import getpass
import hashlib
import json
from pathlib import Path

from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--key", type=Path, required=True, help="Local encrypted Ed25519 PEM")
    parser.add_argument("--version", required=True)
    parser.add_argument("--expected-public-key", help="Refuse to sign with a different Ed25519 key")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("installers", type=Path, nargs="+")
    args = parser.parse_args()
    password = getpass.getpass("Signing key passphrase: ").encode()
    key = serialization.load_pem_private_key(args.key.read_bytes(), password=password)
    if not isinstance(key, Ed25519PrivateKey):
        raise ValueError("Expected an Ed25519 key")
    public_key = base64.b64encode(key.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw)).decode()
    if args.expected_public_key is not None and public_key != args.expected_public_key:
        raise ValueError("Private key does not match the pinned publisher public key")
    assets = {}
    for path in args.installers:
        if not path.name.startswith(f"ParaNAM-Trainer-{args.version}-") or path.name in assets:
            raise ValueError(f"Unexpected or duplicate installer: {path.name}")
        with path.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        assets[path.name] = {"size": path.stat().st_size, "digest": "sha256:" + digest}
    payload = json.dumps({"schema": 1, "repository": "DLC86/ParaNAM-Trainer",
                          "version": args.version, "assets": assets},
                         sort_keys=True, separators=(",", ":")).encode()
    args.output.write_text(json.dumps({"payload": base64.b64encode(payload).decode(),
                                       "signature": base64.b64encode(key.sign(payload)).decode()}),
                           encoding="utf-8")
    print("Publisher public key:", public_key)


if __name__ == "__main__":
    main()

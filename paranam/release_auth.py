"""Independent authentication for release installers.

The publisher key must be pinned in this source before signed automatic updates
are enabled. Never learn a key from release metadata or a downloaded manifest.
"""
import base64
import json

REPOSITORY = "DLC86/ParaNAM-Trainer"
MANIFEST_NAME = "release-manifest.json"
# Configure with the independently generated publisher's raw Ed25519 public key
# (base64, 32 bytes). Empty means automatic installation is disabled.
PUBLIC_KEY = "fxuYJMKgK4mfDhS6bz5bPEU1R88rJWV6Rs/vZfkGqc4="


def verify_asset(envelope, version, name, size, digest):
    if not PUBLIC_KEY:
        raise ValueError("Automatic updates require a configured publisher signing key")
    if not isinstance(envelope, str) or len(envelope) > 65536:
        raise ValueError("A signed release manifest is required")
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey

    try:
        outer = json.loads(envelope)
        payload = base64.b64decode(outer["payload"], validate=True)
        signature = base64.b64decode(outer["signature"], validate=True)
        key = Ed25519PublicKey.from_public_bytes(base64.b64decode(PUBLIC_KEY, validate=True))
        key.verify(signature, payload)
        document = json.loads(payload)
        if (document["schema"] != 1 or document["repository"] != REPOSITORY
                or document["version"] != version
                or document["assets"][name] != {"size": size, "digest": digest}):
            raise ValueError("Signed release metadata mismatch")
    except Exception as error:
        raise ValueError("Release publisher signature verification failed") from error

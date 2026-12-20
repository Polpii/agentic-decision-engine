"""Role-based access control with API keys.

``ADIE_API_KEYS`` holds comma-separated ``name:role:key`` entries. A key can be given as
``sha256=<hex digest>``, so that the configuration does not reveal it. When it is unset the service
runs in demo mode with the public keys below, and says so through ``/api/meta``.
"""

from __future__ import annotations

import hashlib
import hmac
import os
from dataclasses import dataclass
from enum import StrEnum


class Permission(StrEnum):
    READ = "runs:read"
    CREATE = "runs:create"
    AUTO_APPROVE = "runs:auto_approve"
    APPROVE = "runs:approve"
    INGEST = "data:ingest"
    AUDIT = "audit:read"


ROLES: dict[str, frozenset[Permission]] = {
    "viewer": frozenset({Permission.READ}),
    "analyst": frozenset(
        {Permission.READ, Permission.CREATE, Permission.AUTO_APPROVE, Permission.INGEST}
    ),
    "approver": frozenset({Permission.READ, Permission.APPROVE, Permission.AUDIT}),
    "admin": frozenset(Permission),
}

DEMO_KEYS = (
    "demo-viewer:viewer:demo-viewer,demo-analyst:analyst:demo-analyst,"
    "demo-approver:approver:demo-approver"
)


@dataclass(frozen=True)
class Principal:
    name: str
    role: str

    def can(self, permission: Permission) -> bool:
        return permission in ROLES[self.role]


class KeyRing:
    def __init__(self, spec: str) -> None:
        self._entries: list[tuple[bytes, Principal]] = []
        for entry in filter(None, (e.strip() for e in spec.split(","))):
            parts = entry.split(":", 2)
            if len(parts) != 3 or parts[1] not in ROLES or not parts[2]:
                raise ValueError(
                    "ADIE_API_KEYS entries must look like name:role:key, with a role among "
                    + ", ".join(ROLES)
                )
            secret, name = parts[2], parts[0]
            if any(p.name == name for _, p in self._entries):
                raise ValueError(f"ADIE_API_KEYS names {name!r} twice")  # names separate duties
            if secret.startswith("sha256="):
                digest = bytes.fromhex(secret.removeprefix("sha256="))
                if len(digest) != 32:
                    raise ValueError(f"the sha256 digest of {name!r} is incomplete")
            else:
                digest = hashlib.sha256(secret.encode()).digest()
            self._entries.append((digest, Principal(name, parts[1])))
        if not self._entries:
            raise ValueError("no API key configured")

    def authenticate(self, key: str) -> Principal | None:
        found, given = None, hashlib.sha256(key.encode()).digest()
        for known, principal in self._entries:  # constant time: always scan every key
            if hmac.compare_digest(known, given):
                found = principal
        return found


def load_keyring() -> tuple[KeyRing, bool]:
    """Return the key ring and whether the service runs in demo mode."""
    spec = os.environ.get("ADIE_API_KEYS", "").strip()
    return (KeyRing(spec), False) if spec else (KeyRing(DEMO_KEYS), True)

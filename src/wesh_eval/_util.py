"""Internal utilities: ULID generation and UTC timestamps.

Kept dependency-free (stdlib only) so the core package stays light (spec 04 §1.1).
"""

from __future__ import annotations

import os
import time
from datetime import datetime, timezone

# Crockford's Base32 (excludes I, L, O, U) — the ULID alphabet.
_CROCKFORD = "0123456789ABCDEFGHJKMNPQRSTVWXYZ"


def utcnow() -> datetime:
    """Timezone-aware UTC now. (Avoids datetime.UTC for 3.10 compatibility.)"""
    return datetime.now(timezone.utc)


def _encode(value: int, length: int) -> str:
    chars = []
    for _ in range(length):
        value, rem = divmod(value, 32)
        chars.append(_CROCKFORD[rem])
    return "".join(reversed(chars))


def new_ulid() -> str:
    """Generate a ULID: 48-bit millisecond timestamp + 80 bits of randomness.

    Lexicographically sortable by creation time — useful as a monotonic-ish id.
    """
    ms = int(time.time() * 1000)
    rand = int.from_bytes(os.urandom(10), "big")
    return _encode(ms, 10) + _encode(rand, 16)

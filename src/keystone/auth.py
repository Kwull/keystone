"""Shared credential verification, SHA-512 crypt, controller IP check, and auth rate limiting."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import ipaddress
import logging
import secrets
import socket
import time
from collections.abc import Callable, Iterable
from typing import Any
from urllib.parse import urlsplit

from aiohttp import web

from .peer_networks import parse_peer_network

LOG = logging.getLogger(__name__)

# Hashing cost grows with the input (quadratically for SHA-512 crypt), so an unauthenticated
# caller must not choose its size. Protect's generated credentials are far shorter.
MAX_CREDENTIAL_BYTES = 1024
# aiohttp keeps a connection that never sends a request for an hour by default, so a LAN
# device could hold sockets until Keystone has no file descriptors left for its own work.
HTTP_KEEPALIVE_TIMEOUT_S = 15.0
_PEER_REJECTION_LOG_INTERVAL_S = 10.0
_CRYPT64 = "./0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"
_SHA512_CRYPT_DEFAULT_ROUNDS = 5000
_SHA512_CRYPT_MIN_ROUNDS = 1000
_SHA512_CRYPT_MAX_ROUNDS = 1_000_000
_SCRAM_ITERATIONS = 4096  # PostgreSQL's own default (scram_iterations)
_SHA512_CRYPT_TRANSPOSE = (
    (0, 21, 42),
    (22, 43, 1),
    (44, 2, 23),
    (3, 24, 45),
    (25, 46, 4),
    (47, 5, 26),
    (6, 27, 48),
    (28, 49, 7),
    (50, 8, 29),
    (9, 30, 51),
    (31, 52, 10),
    (53, 11, 32),
    (12, 33, 54),
    (34, 55, 13),
    (56, 14, 35),
    (15, 36, 57),
    (37, 58, 16),
    (59, 17, 38),
    (18, 39, 60),
    (40, 61, 19),
    (62, 20, 41),
)


def _b64_from_24bit(b2: int, b1: int, b0: int, count: int) -> str:
    w = (b2 << 16) | (b1 << 8) | b0
    out: list[str] = []
    for _ in range(count):
        out.append(_CRYPT64[w & 0x3F])
        w >>= 6
    return "".join(out)


def sha512_crypt(password: str, salt: str, rounds: int | None = None) -> str:
    """Compute a glibc/Unix SHA-512 crypt ($6$) hash per Ulrich Drepper's specification."""
    pw = password.encode("utf-8")
    salt_str = salt[:16]
    salt_bytes = salt_str.encode("utf-8")
    custom_rounds = rounds is not None
    r = _SHA512_CRYPT_DEFAULT_ROUNDS if rounds is None else max(
        _SHA512_CRYPT_MIN_ROUNDS, min(_SHA512_CRYPT_MAX_ROUNDS, int(rounds))
    )

    # Alternate sum B
    b_digest = hashlib.sha512(pw + salt_bytes + pw).digest()

    # Digest A
    ctx_a = hashlib.sha512()
    ctx_a.update(pw)
    ctx_a.update(salt_bytes)
    n = len(pw)
    while n >= 64:
        ctx_a.update(b_digest)
        n -= 64
    ctx_a.update(b_digest[:n])
    cnt = len(pw)
    while cnt > 0:
        ctx_a.update(b_digest if (cnt & 1) else pw)
        cnt >>= 1
    digest_a = ctx_a.digest()

    # DP sequence (password repeated)
    ctx_dp = hashlib.sha512()
    for _ in range(len(pw)):
        ctx_dp.update(pw)
    dp_digest = ctx_dp.digest()
    p_bytes = (dp_digest * ((len(pw) // 64) + 1))[: len(pw)]

    # DS sequence (salt repeated)
    ctx_ds = hashlib.sha512()
    for _ in range(16 + digest_a[0]):
        ctx_ds.update(salt_bytes)
    ds_digest = ctx_ds.digest()
    s_bytes = (ds_digest * ((len(salt_bytes) // 64) + 1))[: len(salt_bytes)]

    digest_c = digest_a
    for i in range(r):
        ctx_c = hashlib.sha512()
        ctx_c.update(p_bytes if (i & 1) else digest_c)
        if i % 3:
            ctx_c.update(s_bytes)
        if i % 7:
            ctx_c.update(p_bytes)
        ctx_c.update(digest_c if (i & 1) else p_bytes)
        digest_c = ctx_c.digest()

    encoded = [
        _b64_from_24bit(digest_c[b2], digest_c[b1], digest_c[b0], 4)
        for b2, b1, b0 in _SHA512_CRYPT_TRANSPOSE
    ]
    encoded.append(_b64_from_24bit(0, 0, digest_c[63], 2))
    prefix = f"$6$rounds={r}$" if custom_rounds else "$6$"
    return f"{prefix}{salt_str}${''.join(encoded)}"


def verify_sha512_crypt(password: str, hashed: str) -> bool:
    """Verify a plaintext password against a glibc SHA-512 crypt ($6$) hash string."""
    if not isinstance(password, str) or not isinstance(hashed, str) or not hashed.startswith("$6$"):
        return False
    parts = hashed.split("$")
    # $6$<salt>$<hash> -> ["", "6", salt, hash]
    # $6$rounds=<N>$<salt>$<hash> -> ["", "6", "rounds=N", salt, hash]
    rounds: int | None = None
    if len(parts) == 4:
        salt, expected_digest = parts[2], parts[3]
    elif len(parts) == 5 and parts[2].startswith("rounds="):
        try:
            rounds = int(parts[2].split("=", 1)[1])
        except ValueError:
            return False
        if rounds < _SHA512_CRYPT_MIN_ROUNDS or rounds > _SHA512_CRYPT_MAX_ROUNDS:
            return False
        salt, expected_digest = parts[3], parts[4]
    else:
        return False
    if not salt or len(expected_digest) != 86:
        return False
    candidate = sha512_crypt(password, salt, rounds=rounds)
    return hmac.compare_digest(candidate, hashed)


def postgres_scram_verifier(password: str, *, salt: bytes | None = None) -> str:
    """Build the SCRAM-SHA-256 verifier PostgreSQL stores for ``password`` (RFC 5803 form).

    The verifier holds only base64 and ``$:`` characters, so it is safe to place in an
    ``ALTER ROLE ... PASSWORD`` literal and keeps the plaintext out of the server's logs.
    It is derived from the password's UTF-8 bytes as sent, without SASLprep, which is also
    what Protect's PostgreSQL client hashes when it logs in.
    """

    def b64(raw: bytes) -> str:
        return base64.b64encode(raw).decode("ascii")

    salt = secrets.token_bytes(16) if salt is None else salt
    salted = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, _SCRAM_ITERATIONS)
    stored_key = hashlib.sha256(hmac.digest(salted, b"Client Key", "sha256")).digest()
    server_key = hmac.digest(salted, b"Server Key", "sha256")
    return f"SCRAM-SHA-256${_SCRAM_ITERATIONS}:{b64(salt)}${b64(stored_key)}:{b64(server_key)}"


def hash_password_sync(username: str, new_password: str) -> dict[str, Any]:
    """Derive a salted PBKDF2-SHA256 credential record (CPU-bound; call off the event loop)."""
    salt = secrets.token_bytes(16)
    digest = hashlib.pbkdf2_hmac("sha256", new_password.encode("utf-8"), salt, 200_000)
    return {
        "username": username,
        "salt": salt.hex(),
        "hash": digest.hex(),
    }


def verify_credential_sync(
    username: str | None,
    password: str | None,
    *,
    stored_cred: dict[str, Any] | None,
    adopted: bool,
    config_username: str,
    config_password: str,
) -> bool:
    """Verify management credentials synchronously (call via asyncio.to_thread in HTTP handlers).

    Once adopted, factory/config credentials are permanently rejected; only a persisted rotated
    credential is accepted.
    """
    if not isinstance(username, str) or not isinstance(password, str):
        return False
    # compare_digest only takes ASCII strings, so compare the encoded bytes.
    try:
        user, secret = username.encode("utf-8"), password.encode("utf-8")
    except UnicodeEncodeError:
        return False
    if len(user) > MAX_CREDENTIAL_BYTES or len(secret) > MAX_CREDENTIAL_BYTES:
        return False

    if isinstance(stored_cred, dict):
        stored_user = str(stored_cred.get("username", "")).encode("utf-8")
        if stored_cred.get("scheme") == "sha512-crypt" and stored_cred.get("crypt_hash"):
            if not hmac.compare_digest(user, stored_user):
                return False
            return verify_sha512_crypt(password, str(stored_cred["crypt_hash"]))
        if stored_cred.get("salt") and stored_cred.get("hash"):
            if not hmac.compare_digest(user, stored_user):
                return False
            try:
                salt_bytes = bytes.fromhex(str(stored_cred["salt"]))
            except ValueError:
                return False
            derived = hashlib.pbkdf2_hmac("sha256", secret, salt_bytes, 200_000)
            return hmac.compare_digest(derived.hex(), str(stored_cred["hash"]))

    # Never fall back to factory or config enrollment credentials once adopted.
    if adopted:
        return False

    if hmac.compare_digest(user, config_username.encode("utf-8")) and hmac.compare_digest(
        secret, config_password.encode("utf-8")
    ):
        return True
    if (
        config_username in {"ui", "ubnt"}
        and config_password in {"ui", "ubnt"}
        and username in {"ui", "ubnt"}
        and password in {"ui", "ubnt"}
    ):
        return True
    return False


def normalize_ip(raw: str | None) -> str | None:
    """Return canonical IPv4/IPv6 string (unwrapping IPv4-mapped IPv6), or None if not an IP."""
    if not raw:
        return None
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    if "%" in cleaned:
        cleaned = cleaned.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return None
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        return str(addr.ipv4_mapped)
    return str(addr)


def resolve_controller_ips(controller_host: str) -> set[str]:
    """Return canonical IP addresses for a configured literal or hostname."""
    host = (controller_host or "").strip()
    if not host:
        return set()
    ctrl_ip = normalize_ip(host)
    if ctrl_ip is not None:
        return {ctrl_ip}
    try:
        infos = socket.getaddrinfo(host, None, type=socket.SOCK_STREAM)
    except OSError:
        return set()
    return {ip for info in infos if (ip := normalize_ip(info[4][0])) is not None}


def is_controller_peer(
    remote: str | None,
    controller_host: str,
    trusted_peers: Iterable[str] = (),
    *,
    controller_ips: set[str] | None = None,
) -> bool:
    """Check the TCP peer against the controller and any explicit trusted peer networks."""
    remote_ip = normalize_ip(remote)
    if remote_ip is None:
        return False
    if controller_ips is None:
        controller_ips = resolve_controller_ips(controller_host)
    if remote_ip in controller_ips:
        return True
    addr = ipaddress.ip_address(remote_ip)
    return any(addr in parse_peer_network(peer) for peer in trusted_peers)


class ControllerPeerGate:
    """Admits management requests from the controller or a trusted peer only.

    Protect is the sole client of the management ports. Turning every other address away
    before a body is read or a password is hashed leaves a LAN device nothing to work with.
    """

    def __init__(self, controller: Any, device: str = "") -> None:
        self._controller = controller  # ControllerConfig: host and trusted_peers
        self._device = f"{device} " if device else ""
        self._last_log = float("-inf")
        # The controller's last resolved addresses, for the synchronous connection check.
        self._ips: set[str] = set()

    async def refresh(self) -> set[str]:
        self._ips = await asyncio.to_thread(resolve_controller_ips, self._controller.host)
        return self._ips

    def _admits(self, remote: str | None, ips: set[str], what: str) -> bool:
        controller = self._controller
        if is_controller_peer(remote, controller.host, controller.trusted_peers, controller_ips=ips):
            return True
        now = time.monotonic()
        if now - self._last_log >= _PEER_REJECTION_LOG_INTERVAL_S:
            self._last_log = now
            LOG.warning(
                "Rejected %s%s from unauthorized peer %s (controller %s, trusted peers %s)",
                self._device,
                what,
                remote,
                controller.host,
                controller.trusted_peers,
            )
        return False

    async def controller_ips(self, remote: str | None, path: str) -> set[str] | None:
        """Return the controller's resolved addresses, or None if ``remote`` is turned away."""
        ips = await self.refresh()
        return ips if self._admits(remote, ips, path) else None

    def admits_connection(self, remote: str | None) -> bool:
        """Check a new TCP connection against the controller's last resolved addresses.

        Until a controller host name has resolved there is nothing to compare with, so the
        connection is let through to the per-request check.
        """
        return not self._ips or self._admits(remote, self._ips, "connection")


class _PeerFilter(asyncio.Protocol):
    """Hands a connection to the HTTP protocol only if the peer passes ``admits``."""

    def __init__(self, make: Callable[[], asyncio.Protocol], admits: Callable[[str | None], bool]):
        self._make = make
        self._admits = admits
        self._inner: asyncio.Protocol | None = None

    def connection_made(self, transport: asyncio.BaseTransport) -> None:
        peer = transport.get_extra_info("peername")
        if not self._admits(peer[0] if peer else None):
            transport.abort()  # type: ignore[attr-defined]
            return
        self._inner = self._make()
        self._inner.connection_made(transport)

    def connection_lost(self, exc: Exception | None) -> None:
        if self._inner is not None:
            self._inner.connection_lost(exc)

    def data_received(self, data: bytes) -> None:
        if self._inner is not None:
            self._inner.data_received(data)

    def eof_received(self) -> bool | None:
        return self._inner.eof_received() if self._inner is not None else None

    def pause_writing(self) -> None:
        if self._inner is not None:
            self._inner.pause_writing()

    def resume_writing(self) -> None:
        if self._inner is not None:
            self._inner.resume_writing()


class ControllerSite(web.BaseSite):
    """A management listener that drops connections from anyone but the controller.

    Protect is the only client of the AI Key and AI Port management ports. Closing other
    connections as they are accepted leaves a LAN device no request parsing, no idle
    connection slots and no file descriptors to use up. With TLS the check runs once the
    handshake is done, so a handshake is bounded by a short timeout instead.
    """

    def __init__(
        self,
        runner: web.BaseRunner,
        gate: ControllerPeerGate,
        *,
        host: str | None = None,
        port: int | None = None,
        sock: Any = None,
        ssl_context: Any = None,
    ) -> None:
        super().__init__(runner, ssl_context=ssl_context)
        self._gate = gate
        self._host = host
        self._port = port
        self._sock = sock

    @property
    def name(self) -> str:
        scheme = "https" if self._ssl_context else "http"
        if self._sock is not None:
            host, port = self._sock.getsockname()[:2]
        else:
            host, port = self._host or "0.0.0.0", self._port
        return f"{scheme}://{host}:{port}"

    async def start(self) -> None:
        await super().start()
        await self._gate.refresh()
        server = self._runner.server
        assert server is not None
        options: dict[str, Any] = {"ssl": self._ssl_context, "backlog": self._backlog}
        if self._ssl_context is not None:
            options["ssl_handshake_timeout"] = HTTP_KEEPALIVE_TIMEOUT_S
        if self._sock is not None:
            options["sock"] = self._sock
        else:
            options["host"], options["port"] = self._host, self._port
        self._server = await asyncio.get_running_loop().create_server(
            lambda: _PeerFilter(server, self._gate.admits_connection), **options
        )


def matches_controller_hosts(
    hosts: list[Any],
    controller_host: str,
    control_port: int,
    *,
    controller_ips: set[str] | None = None,
) -> bool:
    """Return True iff ``hosts`` contains an entry targeting ``controller_host:control_port``.

    For a hostname, also accept its DNS-resolved IPs. Callers can reuse the DNS result
    from the peer check. Trusted peer addresses are only used to authorize the TCP source.
    """
    host = (controller_host or "").strip()
    if not host:
        return False

    ctrl_ip = normalize_ip(host)
    if ctrl_ip is not None:
        allowed = {ctrl_ip}
    else:
        if controller_ips is None:
            controller_ips = resolve_controller_ips(host)
        allowed = {host.lower()} | controller_ips

    for entry in hosts:
        if not isinstance(entry, str):
            continue
        raw = entry.strip()
        if not raw:
            continue
        if "://" in raw:
            if not raw.lower().startswith("wss://"):
                continue
            candidate = raw
        elif ":" in raw and not raw.startswith("[") and normalize_ip(raw) is not None:
            candidate = f"wss://[{raw}]"
        else:
            candidate = f"wss://{raw}"
        try:
            parsed = urlsplit(candidate)
            port = parsed.port or 7442
        except ValueError:
            continue
        if (
            not parsed.hostname
            or parsed.username is not None
            or parsed.password is not None
            or parsed.path not in ("", "/")
            or parsed.query
            or parsed.fragment
            or port != control_port
        ):
            continue
        entry_host = normalize_ip(parsed.hostname) or parsed.hostname.lower()
        if entry_host in allowed:
            return True
    return False


class AuthRateLimiter:
    """Per-IP exponential backoff and concurrency cap for password-authenticated endpoints."""

    def __init__(
        self,
        *,
        max_failures: int = 3,
        base_backoff_s: float = 2.0,
        max_backoff_s: float = 60.0,
        max_concurrent_per_ip: int = 2,
        max_global_concurrent: int = 4,
        max_tracked_ips: int = 256,
    ) -> None:
        self._max_failures = max(1, max_failures)
        self._base_backoff_s = max(0.1, base_backoff_s)
        self._max_backoff_s = max(self._base_backoff_s, max_backoff_s)
        self._max_concurrent_per_ip = max(1, max_concurrent_per_ip)
        self._max_tracked_ips = max(16, max_tracked_ips)
        self._global_sem = asyncio.Semaphore(max(1, max_global_concurrent))
        # ip -> (consecutive_failures, blocked_until_monotonic, last_seen_monotonic)
        self._state: dict[str, tuple[int, float, float]] = {}
        self._in_flight: dict[str, int] = {}

    def _key(self, remote: str | None) -> str:
        return normalize_ip(remote) or (remote or "unknown")

    def _prune(self, now: float) -> None:
        if len(self._state) < self._max_tracked_ips:
            return
        stale_cutoff = now - max(self._max_backoff_s * 2, 120.0)
        stale = [ip for ip, (_, until, seen) in self._state.items() if until <= now and seen < stale_cutoff]
        for ip in stale:
            self._state.pop(ip, None)
        while len(self._state) >= self._max_tracked_ips:
            oldest = min(self._state, key=lambda ip: self._state[ip][2])
            self._state.pop(oldest, None)

    def check_blocked(self, remote: str | None) -> float:
        """Return seconds remaining in backoff if blocked, else 0.0."""
        key = self._key(remote)
        now = time.monotonic()
        entry = self._state.get(key)
        if entry is not None and entry[1] > now:
            return entry[1] - now
        if self._in_flight.get(key, 0) >= self._max_concurrent_per_ip:
            return 1.0
        return 0.0

    def record_failure(self, remote: str | None) -> float:
        key = self._key(remote)
        now = time.monotonic()
        self._prune(now)
        fails, _, _ = self._state.get(key, (0, 0.0, now))
        fails += 1
        backoff = 0.0
        if fails >= self._max_failures:
            exponent = min(10, fails - self._max_failures)
            backoff = min(self._max_backoff_s, self._base_backoff_s * (2**exponent))
        self._state[key] = (fails, now + backoff, now)
        return backoff

    def record_success(self, remote: str | None) -> None:
        self._state.pop(self._key(remote), None)

    async def verify_password(
        self,
        remote: str | None,
        username: str | None,
        password: str | None,
        *,
        stored_cred: dict[str, Any] | None,
        adopted: bool,
        config_username: str,
        config_password: str,
    ) -> tuple[bool, float]:
        """Verify credentials off the event loop with per-IP backoff and concurrency caps.

        Returns ``(matched, retry_after_seconds)``. When ``retry_after_seconds > 0``, the caller
        was rate-limited before running the hash and should receive HTTP 429.
        """
        retry_after = self.check_blocked(remote)
        if retry_after > 0:
            return False, retry_after

        key = self._key(remote)
        self._in_flight[key] = self._in_flight.get(key, 0) + 1
        try:
            async with self._global_sem:
                matched = await asyncio.to_thread(
                    verify_credential_sync,
                    username,
                    password,
                    stored_cred=stored_cred,
                    adopted=adopted,
                    config_username=config_username,
                    config_password=config_password,
                )
        finally:
            remaining = self._in_flight.get(key, 1) - 1
            if remaining <= 0:
                self._in_flight.pop(key, None)
            else:
                self._in_flight[key] = remaining

        if matched:
            self.record_success(remote)
        else:
            self.record_failure(remote)
        return matched, 0.0

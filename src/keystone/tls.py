"""Device identity certificates and pinned TLS transport for UniFi Protect.

Portions adapted from Olli0103/unifi-protect-local-ai (Apache-2.0); modified for Keystone.
"""

from __future__ import annotations

import datetime
import hashlib
import hmac
import ipaddress
import logging
import os
import socket
import ssl
from pathlib import Path

import aiohttp
from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from cryptography.x509.oid import NameOID

LOG = logging.getLogger(__name__)


def normalize_fingerprint(fp: str) -> str:
    cleaned = fp.replace(":", "").replace(" ", "").strip().lower()
    if len(cleaned) != 64 or any(c not in "0123456789abcdef" for c in cleaned):
        raise ValueError("TLS SHA-256 fingerprint must be 64 hex characters")
    return cleaned


def cert_fingerprint_sha256(der_bytes: bytes) -> str:
    return hashlib.sha256(der_bytes).hexdigest()


def _cert_matches_mac(cert_path: Path, mac: str) -> bool:
    try:
        cert = x509.load_pem_x509_certificate(cert_path.read_bytes())
        cns = [attr.value for attr in cert.subject.get_attributes_for_oid(NameOID.COMMON_NAME)]
    except (OSError, ValueError) as exc:
        LOG.warning("Could not read existing device certificate %s (%s); regenerating", cert_path, exc)
        return False
    expected = mac.upper()
    if cns != [expected]:
        LOG.warning(
            "Existing device certificate CN %r does not match MAC %s; regenerating",
            cns,
            expected,
        )
        return False
    return True


def ensure_device_certificate(state_dir: Path, mac: str, advertise_ip: str) -> tuple[Path, Path]:
    """Generate (or reuse) a self-signed RSA-2048 device cert + private key."""
    state_dir.mkdir(parents=True, exist_ok=True)
    cert_path = state_dir / "device.crt"
    key_path = state_dir / "device.key"
    if cert_path.is_file() and key_path.is_file() and _cert_matches_mac(cert_path, mac):
        return cert_path, key_path

    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    now = datetime.datetime.now(datetime.UTC)
    subject = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, mac.upper())])

    san_entries: list[x509.GeneralName] = [x509.DNSName(f"{mac.lower()}.local")]
    try:
        san_entries.append(x509.IPAddress(ipaddress.ip_address(advertise_ip)))
    except ValueError:
        pass

    cert = (
        x509.CertificateBuilder()
        .subject_name(subject)
        .issuer_name(subject)
        .public_key(key.public_key())
        .serial_number(x509.random_serial_number())
        .not_valid_before(now - datetime.timedelta(days=1))
        .not_valid_after(now + datetime.timedelta(days=3650))
        .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
        .add_extension(x509.SubjectAlternativeName(san_entries), critical=False)
        .sign(key, hashes.SHA256())
    )

    key_bytes = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.TraditionalOpenSSL,
        encryption_algorithm=serialization.NoEncryption(),
    )
    cert_bytes = cert.public_bytes(serialization.Encoding.PEM)

    fd = os.open(key_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as handle:
        # The mode above only applies to a new file; a replaced key keeps its old one.
        os.fchmod(handle.fileno(), 0o600)
        handle.write(key_bytes)
    cert_path.write_bytes(cert_bytes)
    os.chmod(cert_path, 0o644)
    LOG.info("Generated device certificate for MAC %s", mac.upper())
    return cert_path, key_path


def build_server_ssl_context(cert_path: Path, key_path: Path) -> ssl.SSLContext:
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.load_cert_chain(str(cert_path), str(key_path))
    return ctx


def fetch_peer_certificate_der(host: str, port: int, *, timeout: float = 10.0) -> bytes:
    """Connect over TLS without HTTP requests and return the peer leaf DER bytes."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.check_hostname = False
    ctx.verify_mode = ssl.CERT_NONE
    with socket.create_connection((host, port), timeout=timeout) as raw_sock:
        with ctx.wrap_socket(raw_sock, server_hostname=host) as tls_sock:
            der = tls_sock.getpeercert(binary_form=True)
            if not der:
                raise OSError(f"Peer {host}:{port} presented no TLS certificate")
            return der


def load_or_pin_fingerprint(
    state_dir: Path,
    channel: str,
    host: str,
    port: int,
    *,
    configured_fingerprint: str = "",
    auto_pin: bool = True,
) -> tuple[str, Path]:
    """Resolve the pinned SHA-256 fingerprint for a Protect controller channel.

    Protect 7.3+ can serve distinct self-signed certificates on control/media
    (7442/7444) vs. search (7443). Each channel pins its leaf cert independently.
    """
    state_dir.mkdir(parents=True, exist_ok=True)
    pin_file = state_dir / f"controller-{channel}.sha256"
    pem_file = state_dir / f"controller-{channel}.pem"

    if configured_fingerprint:
        expected = normalize_fingerprint(configured_fingerprint)
        pin_file.write_text(expected + "\n", encoding="ascii")
        return expected, pem_file

    if pin_file.is_file():
        expected = normalize_fingerprint(pin_file.read_text(encoding="ascii"))
        return expected, pem_file

    if not auto_pin:
        raise ValueError(
            f"No pinned TLS fingerprint for {channel} ({host}:{port}). "
            "Run `keystone trust` or set auto_pin_tls: true."
        )

    der = fetch_peer_certificate_der(host, port)
    actual = cert_fingerprint_sha256(der)
    pem_file.write_text(ssl.DER_cert_to_PEM_cert(der), encoding="ascii")
    pin_file.write_text(actual + "\n", encoding="ascii")
    LOG.info(
        "Pinned controller %s TLS certificate (%s:%d) SHA-256=%s",
        channel,
        host,
        port,
        actual,
    )
    return actual, pem_file


def build_client_ssl_context(cert_path: Path, key_path: Path) -> ssl.SSLContext:
    """Client SSLContext with device mTLS cert; peer verification is enforced by SHA-256 pin."""
    ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
    ctx.minimum_version = ssl.TLSVersion.TLSv1_2
    ctx.check_hostname = False
    # Self-signed Protect console certs are authenticated strictly via SHA-256 pin
    # inside PinnedTCPConnector before any HTTP/WebSocket bytes are transmitted.
    ctx.verify_mode = ssl.CERT_NONE
    ctx.load_cert_chain(str(cert_path), str(key_path))
    return ctx


async def read_limited(resp: aiohttp.ClientResponse, limit: int) -> bytes:
    """Read a response body, giving up with ValueError once it exceeds ``limit`` bytes."""
    too_large = ValueError(f"Response body exceeds the {limit}-byte limit")
    if (resp.content_length or 0) > limit:
        raise too_large
    size = 0
    chunks: list[bytes] = []
    async for chunk in resp.content.iter_chunked(64 * 1024):
        size += len(chunk)
        if size > limit:
            raise too_large
        chunks.append(chunk)
    return b"".join(chunks)


class PinnedTCPConnector(aiohttp.TCPConnector):
    """aiohttp connector that enforces an exact peer leaf SHA-256 fingerprint."""

    def __init__(self, *, ssl_context: ssl.SSLContext, expected_fingerprint: str, **kwargs):
        self._expected_fp = normalize_fingerprint(expected_fingerprint)
        super().__init__(ssl=ssl_context, **kwargs)

    async def _wrap_create_connection(self, *args, **kwargs):
        transport, protocol = await super()._wrap_create_connection(*args, **kwargs)
        ssl_obj = transport.get_extra_info("ssl_object")
        if ssl_obj is None:
            transport.close()
            raise ssl.SSLError("Expected TLS connection")
        der = ssl_obj.getpeercert(binary_form=True)
        if not der:
            transport.close()
            raise ssl.SSLError("Controller presented no TLS certificate")
        actual = cert_fingerprint_sha256(der)
        if not hmac.compare_digest(actual, self._expected_fp):
            transport.close()
            raise ssl.SSLError(
                f"Controller certificate pin mismatch: expected {self._expected_fp[:16]}..., "
                f"got {actual[:16]}..."
            )
        return transport, protocol

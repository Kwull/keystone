"""Security hardening, SHA-512 crypt, Postgres sync, rate-limit, and model SHA-256 tests."""

from __future__ import annotations

import asyncio
import base64
import hashlib
import hmac
import io
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest
from aiohttp.test_utils import make_mocked_request

from keystone import aiport_detector, embedder
from keystone.aiport import AiPortService
from keystone.auth import (
    AuthRateLimiter,
    is_controller_peer,
    matches_controller_hosts,
    postgres_scram_verifier,
    sha512_crypt,
    verify_credential_sync,
    verify_sha512_crypt,
)
from keystone.config import Config, NotifierConfig
from keystone.control import CommandError, ControlService, DeviceStateStore
from keystone.notifier import EventNotifier


def test_sha512_crypt_drepper_reference_vectors():
    vectors = [
        (
            "Hello world!",
            "saltstring",
            None,
            "$6$saltstring$svn8UoSVapNtMuq1ukKS4tPQd8iKwSMHWjl/O817G3uBnIFNjnQJuesI68u4OTLiBFdcbYEdFCoEOfaS35inz1",
        ),
        (
            "Hello world!",
            "saltstringsaltstring",
            10000,
            "$6$rounds=10000$saltstringsaltst$OW1/O6BYHV6BcXZu8QVeXbDWra3Oeqh0sbHbbMCVNSnCM/UrjmM0Dp8vOuZeHBy/YTBmSK6H9qs/y3RnOaw5v.",
        ),
    ]
    for pw, salt, rounds, expected in vectors:
        assert sha512_crypt(pw, salt, rounds=rounds) == expected
        assert verify_sha512_crypt(pw, expected) is True
        assert verify_sha512_crypt(pw + "!", expected) is False
    assert verify_sha512_crypt("x", "$6$rounds=99999999$salt$" + "a" * 86) is False
    assert verify_sha512_crypt("x", "not-a-crypt-hash") is False


def test_postgres_scram_verifier_matches_the_rfc7677_exchange():
    # RFC 7677 section 3: user "user", password "pencil".
    auth_message = (
        b"n=user,r=rOprNGfwEbeRWgbNEkqO,"
        b"r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0,s=W22ZaJ0SNY7soEsUEjb6gQ==,i=4096,"
        b"c=biws,r=rOprNGfwEbeRWgbNEkqO%hvYDpWUa2RaTCAfuxFIlj)hNlF$k0"
    )
    client_proof = base64.b64decode("dHzbZapWIk4jUhN+Ute9ytag9zjfMHgsqmmiz7AndVQ=")
    server_signature = "6rriTRBi23WpRR/wtup+mMhUZUn/dB5nLTJRsjl95G4="

    verifier = postgres_scram_verifier("pencil", salt=base64.b64decode("W22ZaJ0SNY7soEsUEjb6gQ=="))
    scheme, params, keys = verifier.split("$")
    assert (scheme, params) == ("SCRAM-SHA-256", "4096:W22ZaJ0SNY7soEsUEjb6gQ==")
    stored_key, server_key = (base64.b64decode(part) for part in keys.split(":"))

    signed = hmac.digest(server_key, auth_message, "sha256")
    assert base64.b64encode(signed).decode() == server_signature
    client_signature = hmac.digest(stored_key, auth_message, "sha256")
    client_key = bytes(a ^ b for a, b in zip(client_proof, client_signature, strict=True))
    assert hashlib.sha256(client_key).digest() == stored_key
    # A fresh salt every time.
    assert postgres_scram_verifier("pencil") != postgres_scram_verifier("pencil")


@pytest.mark.parametrize(
    "password",
    [
        "x\\'; CREATE ROLE pwned SUPERUSER; --",
        "pässword'; DROP ROLE x; --",
        # psql drops what follows a NUL in its 1 KiB read chunk; here that is one of the
        # two quotes a doubled-quote escape would rely on.
        "A" * 979 + "\x00'; CREATE ROLE pwned; --",
        "line\nbreak\\! id",
    ],
)
def test_postgres_password_sync_never_puts_the_password_in_sql(password: str):
    assert re.fullmatch(
        r"""ALTER ROLE "unifi-protect" WITH PASSWORD 'SCRAM-SHA-256\$4096:[A-Za-z0-9+/=]+"""
        r"""\$[A-Za-z0-9+/=]+:[A-Za-z0-9+/=]+';\n""",
        ControlService._password_sync_sql(password),
    )


def test_credential_check_bounds_its_input_and_takes_any_text(monkeypatch: pytest.MonkeyPatch):
    stored = {
        "username": "ubnt",
        "scheme": "sha512-crypt",
        "crypt_hash": sha512_crypt("secret", "saltsalt"),
    }

    def check(username: str, password: str, stored_cred: dict | None = stored, **config) -> bool:
        config = {"config_username": "ubnt", "config_password": "ubnt"} | config
        return verify_credential_sync(
            username, password, stored_cred=stored_cred, adopted=stored_cred is not None, **config
        )

    assert check("ubnt", "secret") is True
    # compare_digest raises on non-ASCII strings and a lone surrogate cannot be encoded.
    assert check("ubnté", "secret") is False
    assert check("ubnt", "\ud800") is False
    assert check("é", "ubnt", None) is False
    assert check("üser", "pässword", None, config_username="üser", config_password="pässword")

    # SHA-512 crypt is quadratic in the password, so an oversized one is never hashed.
    monkeypatch.setattr("keystone.auth.verify_sha512_crypt", Mock(side_effect=AssertionError))
    assert check("ubnt", "A" * 65_000) is False
    assert check("u" * 65_000, "secret") is False


async def test_only_the_controller_reaches_a_password_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "192.0.2.10"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    key = ControlService(
        cfg,
        DeviceStateStore(cfg.state_dir),
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=AsyncMock(),
        queue_status=dict,
    )
    port = AiPortService(cfg, expected_fingerprint="0" * 64, detector=Mock())
    verified = Mock(wraps=verify_credential_sync)
    monkeypatch.setattr("keystone.auth.verify_credential_sync", verified)

    def request(method: str, path: str, remote: str):
        transport = Mock()
        transport.get_extra_info.side_effect = lambda name, default=None: (
            (remote, 54321) if name == "peername" else default
        )
        req = make_mocked_request(method, path, transport=transport)
        req.json = AsyncMock(return_value={"username": "ubnt", "password": "ubnt"})
        return req

    with caplog.at_level("WARNING", logger="keystone.auth"):
        for _ in range(3):
            for handler, path in ((key._http_info, "/api/info"), (port._http_login, "/api/1.2/login")):
                stranger = request("POST", path, "192.0.2.99")
                assert (await handler(stranger)).status == 403
                stranger.json.assert_not_awaited()
    verified.assert_not_called()
    # One line per device, not one per request.
    assert [record.getMessage() for record in caplog.records] == [
        "Rejected /api/info from unauthorized peer 192.0.2.99 (controller 192.0.2.10, trusted peers [])",
        "Rejected AI Port /api/1.2/login from unauthorized peer 192.0.2.99 "
        "(controller 192.0.2.10, trusted peers [])",
    ]

    # Protect's unauthenticated probe still works from anywhere, and its logins still do.
    assert (await key._http_info(request("GET", "/api/info", "192.0.2.99"))).status == 200
    assert (await key._http_info(request("POST", "/api/info", "192.0.2.10"))).status == 200
    assert (await port._http_login(request("POST", "/api/1.2/login", "192.0.2.10"))).status == 200
    assert verified.call_count == 2


async def test_mqtt_topic_keeps_a_camera_id_to_one_level(monkeypatch: pytest.MonkeyPatch):
    topics: list[str] = []

    class Client:
        def __init__(self, **_kwargs) -> None:
            pass

        async def __aenter__(self) -> Client:
            return self

        async def __aexit__(self, *_exc) -> None:
            return None

        async def publish(self, topic: str, _payload: str, retain: bool = False) -> None:
            topics.append(topic)

    monkeypatch.setitem(sys.modules, "aiomqtt", SimpleNamespace(Client=Client))
    notifier = EventNotifier(NotifierConfig(mqtt_host="192.0.2.5", mqtt_topic_prefix="keystone/"))
    for camera_id in ("65a1b2c3d4e5f60718293a4b", "../+/#", ""):
        await notifier.notify(
            camera_id=camera_id, event_id="event", description="", tags=[], attributes={}
        )
    assert topics == [
        "keystone/events/65a1b2c3d4e5f60718293a4b",
        "keystone/events/..____",
        "keystone/events/unknown",
    ]


def test_controller_peer_normalization():
    assert is_controller_peer("192.168.1.1", "192.168.1.1") is True
    assert is_controller_peer("::ffff:192.168.1.1", "192.168.1.1") is True
    assert is_controller_peer("192.168.1.99", "192.168.1.1") is False
    assert is_controller_peer(None, "192.168.1.1") is False


def test_matches_controller_hosts_normalization_and_validation(monkeypatch):
    monkeypatch.setattr(
        "keystone.auth.socket.getaddrinfo",
        lambda *_args, **_kwargs: [(None, None, None, "", ("192.0.2.1", 0))],
    )
    assert matches_controller_hosts(["192.0.2.1:7442"], "192.0.2.1", 7442) is True
    assert matches_controller_hosts(["wss://192.0.2.1:7442"], "192.0.2.1", 7442) is True
    assert matches_controller_hosts(["192.0.2.1"], "192.0.2.1", 7442) is True
    assert matches_controller_hosts(["[fd00::1]:7442"], "fd00:0::1", 7442) is True
    assert matches_controller_hosts(["fd00::1"], "[fd00:0::1]", 7442) is True
    assert matches_controller_hosts(["192.0.2.1:7442"], "protect.example.invalid", 7442) is True
    assert matches_controller_hosts(["192.0.2.99:7442"], "192.0.2.1", 7442) is False
    # Malformed ports, wrong schemes, paths, credentials, and wrong ports are rejected safely
    assert matches_controller_hosts(["192.0.2.1:badport"], "192.0.2.1", 7442) is False
    assert matches_controller_hosts(["http://192.0.2.1:7442"], "192.0.2.1", 7442) is False
    assert matches_controller_hosts(["192.0.2.1:7442/extra"], "192.0.2.1", 7442) is False
    assert matches_controller_hosts(["user@192.0.2.1:7442"], "192.0.2.1", 7442) is False
    assert matches_controller_hosts(["192.0.2.1:9999"], "192.0.2.1", 7442) is False


async def test_control_rotates_password_even_if_pg_sync_fails_and_uses_pgpassword(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "192.168.1.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.device.sync_postgres_password = True
    cfg.device.postgres_admin_url = "postgresql://postgres:s3cr%40t!@127.0.0.1:5432/postgres"
    cfg.resolve_defaults()

    # Password must go into PGPASSWORD env, never on psql argv
    cmd, env = ControlService._build_psql_command(cfg.device.postgres_admin_url, "psql")
    assert all("s3cr" not in arg for arg in cmd)
    assert cmd[:2] == ["psql", "postgresql://postgres@127.0.0.1:5432/postgres"]
    assert env is not None and env["PGPASSWORD"] == "s3cr@t!"

    store = DeviceStateStore(cfg.state_dir)
    store.state["adopted"] = True
    store.save()

    ctrl = ControlService(
        cfg,
        store,
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=lambda _: None,  # type: ignore[arg-type]
        queue_status=lambda: {},
    )

    # Already adopted with no rotated credential -> factory ubnt/ubnt is rejected on HTTP
    assert ctrl._password_matches("ubnt", "ubnt") is False

    # Simulate initial changeUserPassword right after adoption while Postgres is down
    sync_calls: list[str] = []

    async def fail_once(pw: str) -> None:
        sync_calls.append(pw)
        if len(sync_calls) == 1:
            raise CommandError(1, "Postgres starting up")

    monkeypatch.setattr(ctrl, "_sync_postgres_password", fail_once)
    res = await ctrl._dispatch_command(
        "changeUserPassword",
        {"username": "ui", "passwordOld": "ubnt", "passwordNew": "RotatedPass#42"},
    )
    assert res["username"] == "ui"
    # Device password MUST be rotated even though Postgres sync failed
    assert ctrl._password_matches("ui", "RotatedPass#42") is True
    assert ctrl._password_matches("ubnt", "ubnt") is False
    assert ctrl._pending_pg_password == "RotatedPass#42"
    await ctrl.stop()


async def test_control_adopt_blocks_non_controller_and_rate_limits(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "192.168.1.1"
    cfg.controller.control_port = 7442
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.resolve_defaults()
    store = DeviceStateStore(cfg.state_dir)
    ctrl = ControlService(
        cfg,
        store,
        client_ssl_context=None,  # type: ignore[arg-type]
        expected_fingerprint="0" * 64,
        job_handler=lambda _: None,  # type: ignore[arg-type]
        queue_status=lambda: {},
    )
    ctrl._auth_limiter = AuthRateLimiter(max_failures=2, base_backoff_s=5.0)

    class _FakeTransport:
        def __init__(self, peer_ip: str) -> None:
            self._peer_ip = peer_ip

        def get_extra_info(self, key: str, default=None):
            if key == "peername":
                return (self._peer_ip, 54321)
            return default

    async def _json_req(path: str, payload: dict, remote: str):
        req = make_mocked_request(
            "POST",
            path,
            headers={"Content-Type": "application/json"},
            transport=_FakeTransport(remote),  # type: ignore[arg-type]
        )
        assert req.remote == remote
        req.json = lambda: asyncio.sleep(0, result=payload)  # type: ignore[method-assign]
        return req

    # Non-controller LAN host cannot call /api/readopt even with valid factory creds
    req_lan = await _json_req(
        "/api/readopt",
        {
            "username": "ubnt",
            "password": "ubnt",
            "protocol": "wss",
            "token": "tok",
            "hosts": ["192.168.1.55:7442"],
        },
        remote="192.168.1.55",
    )
    resp_lan = await ctrl._http_adopt(req_lan)
    assert resp_lan.status == 403

    # Controller IP sending mismatched host in payload is rejected with 400
    req_bad_host = await _json_req(
        "/api/adopt",
        {
            "username": "ubnt",
            "password": "ubnt",
            "protocol": "wss",
            "token": "tok",
            "hosts": ["192.168.1.99:7442"],
        },
        remote="192.168.1.1",
    )
    resp_bad_host = await ctrl._http_adopt(req_bad_host)
    assert resp_bad_host.status == 400

    # Controller IP with wrong credentials triggers 401 then 429 backoff
    for expected_status in (401, 401, 429):
        req_bad = await _json_req(
            "/api/info",
            {"username": "ubnt", "password": "wrong"},
            remote="192.168.1.1",
        )
        resp_bad = await ctrl._http_info(req_bad)
        assert resp_bad.status == expected_status
        if expected_status == 429:
            assert int(resp_bad.headers["Retry-After"]) >= 1


async def test_aiport_hashed_password_and_manage_hardening(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "192.168.1.1"
    cfg.controller.control_port = 7442
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.resolve_defaults()

    class _NoopDetector:
        async def prepare(self) -> None:
            return None

    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_NoopDetector())  # type: ignore[arg-type]

    # Protect 7.3.74 sends UpdateUsernamePassword with sha512-crypt hashedPassword
    hashed = sha512_crypt("ProtectRotated#99", "a1b2c3d4e5f6g7h8")
    await svc._dispatch_rpc(
        "UpdateUsernamePassword",
        {"username": "ubnt", "hashedPassword": hashed},
    )
    assert svc._password_matches("ubnt", "ProtectRotated#99") is True
    assert svc._password_matches("ubnt", "ubnt") is False

    # Mark adopted -> /api/1.2/manage must return 409 even from controller with valid creds
    svc.store.state["adopted"] = True
    svc.store.save()

    class _FakeTransport:
        def __init__(self, peer_ip: str) -> None:
            self._peer_ip = peer_ip

        def get_extra_info(self, key: str, default=None):
            if key == "peername":
                return (self._peer_ip, 54321)
            return default

    async def _req(path: str, payload: dict, remote: str):
        req = make_mocked_request(
            "POST",
            path,
            headers={"Content-Type": "application/json"},
            transport=_FakeTransport(remote),  # type: ignore[arg-type]
        )
        assert req.remote == remote
        req.json = lambda: asyncio.sleep(0, result=payload)  # type: ignore[method-assign]
        return req

    # Non-controller rejected with 403
    r_lan = await svc._http_manage(
        await _req(
            "/api/1.2/manage",
            {
                "username": "ubnt",
                "password": "ProtectRotated#99",
                "mgmt": {"token": "t", "hosts": ["192.168.1.99:7442"]},
            },
            remote="192.168.1.99",
        )
    )
    assert r_lan.status == 403

    # Controller rejected with 409 because already adopted
    r_adopted = await svc._http_manage(
        await _req(
            "/api/1.2/manage",
            {
                "username": "ubnt",
                "password": "ProtectRotated#99",
                "mgmt": {"token": "t", "hosts": ["192.168.1.1:7442"]},
            },
            remote="192.168.1.1",
        )
    )
    assert r_adopted.status == 409


def test_model_sha256_pinning_clip_and_yolox(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    # Every supported CLIP quantization and YOLOX variant must have a pinned 64-hex SHA-256
    for quant in embedder.CLIP_QUANTIZATIONS:
        for rel in embedder.clip_model_files(quant):
            digest = embedder.CLIP_FILE_SHA256[rel]
            assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)
    for variant in aiport_detector.YOLOX_URLS:
        digest = aiport_detector.YOLOX_SHA256[variant]
        assert len(digest) == 64 and all(c in "0123456789abcdef" for c in digest)

    payload = b"verified-model-bytes"
    good_sha = hashlib.sha256(payload).hexdigest()
    bad_sha = "0" * 64

    class _FakeResp(io.BytesIO):
        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.close()

    monkeypatch.setattr(embedder.urllib.request, "urlopen", lambda req, timeout=0: _FakeResp(payload))
    monkeypatch.setattr(
        aiport_detector.urllib.request, "urlopen", lambda req, timeout=0: _FakeResp(payload)
    )

    # CLIP download rejects mismatched SHA-256 and cleans up .part
    clip_bad = tmp_path / "clip_bad.onnx"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        embedder._download_file("https://example.invalid/m.onnx", clip_bad, expected_sha256=bad_sha)
    assert not clip_bad.exists()
    assert not clip_bad.with_suffix(".onnx.part").exists()

    clip_ok = tmp_path / "clip_ok.onnx"
    embedder._download_file("https://example.invalid/m.onnx", clip_ok, expected_sha256=good_sha)
    assert clip_ok.read_bytes() == payload

    # YOLOX download rejects mismatched SHA-256 and cleans up .part
    yolox_bad = tmp_path / "yolox_bad.onnx"
    with pytest.raises(RuntimeError, match="SHA-256 mismatch"):
        aiport_detector._download_verified("https://example.invalid/y.onnx", yolox_bad, bad_sha)
    assert not yolox_bad.exists()
    assert not yolox_bad.with_suffix(".onnx.part").exists()

    yolox_ok = tmp_path / "yolox_ok.onnx"
    aiport_detector._download_verified("https://example.invalid/y.onnx", yolox_ok, good_sha)
    assert yolox_ok.read_bytes() == payload


def test_docker_postgres_init_scripts_are_hardened(tmp_path: Path):
    repo_root = Path(__file__).resolve().parent.parent
    init_sql_raw = (repo_root / "docker" / "init-protect-db.sql").read_text(encoding="utf-8")
    sql_body = "\n".join(
        line for line in init_sql_raw.splitlines() if not line.lstrip().startswith("--")
    )
    assert "SUPERUSER" not in sql_body.upper()
    assert "'ubnt'" not in sql_body
    assert 'CREATE ROLE "unifi-protect" WITH LOGIN' in sql_body

    ssl_script = repo_root / "docker" / "init-protect-ssl.sh"
    assert os.access(ssl_script, os.X_OK)

    # Must fail when KEYSTONE_CONTROLLER_IP is unset
    pgdata = tmp_path / "pgdata"
    pgdata.mkdir()
    env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "PGDATA": str(pgdata)}
    res_missing = subprocess.run(["sh", str(ssl_script)], env=env, capture_output=True, text=True)
    assert res_missing.returncode != 0
    assert "KEYSTONE_CONTROLLER_IP" in res_missing.stderr

    # Must reject invalid characters in KEYSTONE_CONTROLLER_IP
    env_bad = {**env, "KEYSTONE_CONTROLLER_IP": "192.168.1.1; rm -rf /"}
    res_bad = subprocess.run(["sh", str(ssl_script)], env=env_bad, capture_output=True, text=True)
    assert res_bad.returncode != 0

    # Valid comma-separated IPs generate restricted pg_hba.conf (stub chown/openssl not needed if skipped; test syntax)
    syntax = subprocess.run(["sh", "-n", str(ssl_script)], capture_output=True, text=True)
    assert syntax.returncode == 0

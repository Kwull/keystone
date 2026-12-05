"""Tests for standalone AI-Port-only mode, per-AI-Port IP binding, and port conflict diagnostics."""

from __future__ import annotations

import argparse
import asyncio
import errno
import ipaddress
import logging
import socket
import struct
import sys
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml
from aiohttp import web
from aiohttp.test_utils import TestServer
from cryptography import x509

from keystone import aiport as aiport_mod
from keystone import app as app_mod
from keystone import doctor, macos_cli
from keystone.aiport import AiPortService, PairedCameraState
from keystone.app import KeystoneRuntime
from keystone.auth import ControllerSite
from keystone.config import CameraContextConfig, Config, load_config
from keystone.tls import build_server_ssl_context, ensure_device_certificate

REPO_ROOT = Path(__file__).resolve().parent.parent


class _DummyDetector:
    active_provider = "CPUExecutionProvider"

    async def prepare(self) -> None:
        return None


def test_config_rejects_both_devices_disabled_and_resolves_aiport_network_overrides(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.enabled = False
    cfg.aiport.enabled = False
    with pytest.raises(ValueError, match="At least one of device.enabled or aiport.enabled"):
        cfg.resolve_defaults()

    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "state_dir": str(tmp_path / "state"),
                "controller": {"host": "192.0.2.10"},
                "device": {"advertise_ip": "192.0.2.50", "bind_host": "192.0.2.50"},
                "aiport": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    loaded = load_config(cfg_path, use_env=False)
    assert loaded.effective_aiport_bind_host == "192.0.2.50"
    assert loaded.effective_aiport_advertise_ip == "192.0.2.50"

    monkeypatch.setenv("KEYSTONE_DEVICE_ENABLED", "false")
    monkeypatch.setenv("KEYSTONE_AIPORT_BIND_HOST", "192.0.2.61")
    monkeypatch.setenv("KEYSTONE_AIPORT_ADVERTISE_IP", "192.0.2.61")
    overridden = load_config(cfg_path, use_env=True)
    assert overridden.device.enabled is False
    assert overridden.effective_aiport_bind_host == "192.0.2.61"
    assert overridden.effective_aiport_advertise_ip == "192.0.2.61"


async def test_standalone_aiport_runtime_skips_aikey_and_uses_aiport_ip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "192.0.2.10"
    cfg.controller.control_fingerprint = "0" * 64
    cfg.device.enabled = False
    cfg.device.advertise_ip = "192.0.2.50"
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.discovery_enabled = True
    cfg.aiport.enabled = True
    cfg.aiport.hostname = "keystone-aiport-2"
    cfg.aiport.bind_host = "127.0.0.1"
    cfg.aiport.advertise_ip = "192.0.2.61"
    cfg.aiport.mgmt_port = 0
    cfg.web.enabled = True
    cfg.web.bind_host = "127.0.0.1"
    cfg.web.port = 0

    # Ensure AI Key embedder is never created or prepared in AI-Port-only mode.
    def _fail_embedder(*_args, **_kwargs):
        raise AssertionError("Embedder should not be constructed in AI-Port-only mode")

    monkeypatch.setattr(app_mod, "create_embedder", _fail_embedder)
    monkeypatch.setattr(aiport_mod, "YoloxDetector", lambda **_kw: _DummyDetector())

    captured_targets = []

    class _FakeDiscovery:
        def status(self):
            return {"datagramsReceived": 1, "replyAttempts": 1, "socketErrors": 0}

        def __init__(
            self,
            *,
            port: int,
            targets,
            unicast_controller_host: str = "",
            unicast_controller_port: int = 0,
        ):
            self.port = port
            self.unicast_controller_host = unicast_controller_host
            self.unicast_controller_port = unicast_controller_port
            captured_targets.extend(targets)

        async def start(self) -> None:
            return None

        async def stop(self) -> None:
            return None

    monkeypatch.setattr(app_mod, "DiscoveryService", _FakeDiscovery)

    runtime = KeystoneRuntime(cfg)
    assert runtime.store is None
    assert runtime.embedder is None
    assert runtime.vision is None
    assert runtime.enhancer is None
    assert runtime.stt is None

    await runtime.start()
    try:
        assert runtime.control is None
        assert runtime.worker is None
        assert runtime.search is None
        assert runtime.aiport is not None
        assert runtime.aiport._camera_names_task is None
        assert not (cfg.state_dir / "device-state.json").exists()
        assert (cfg.state_dir / "aiport" / "device-state.json").is_file()

        # AI Port cert SAN and WS headers carry aiport.advertise_ip, not device.advertise_ip.
        cert = x509.load_pem_x509_certificate((cfg.state_dir / "aiport" / "device.crt").read_bytes())
        san = cert.extensions.get_extension_for_class(x509.SubjectAlternativeName).value
        assert [str(ip) for ip in san.get_values_for_type(x509.IPAddress)] == ["192.0.2.61"]
        _, headers = runtime.aiport._ws_url_and_headers()
        assert headers["camera-ip"] == "192.0.2.61"

        # Discovery advertises only the AI Port at its dedicated IP.
        assert len(captured_targets) == 1
        assert captured_targets[0].hostname == "keystone-aiport-2"
        assert captured_targets[0].advertise_ip == "192.0.2.61"

        status = runtime.get_status()
        assert status["discovery"]["replyAttempts"] == 1
        assert status["control"]["enabled"] is False
        assert status["embeddings"]["enabled"] is False
        assert status["vision"]["provider"] == "disabled"
        assert status["aiport"]["enabled"] is True
        assert status["advertiseIp"] == "192.0.2.61"
        assert status["mac"] == runtime.aiport.mac
    finally:
        await runtime.stop()


async def test_aiport_reads_protect_names_by_mac(tmp_path, monkeypatch):
    responses = asyncio.Queue()
    requests = asyncio.Queue()
    redirected = []

    async def list_cameras(request):
        requests.put_nowait(request.headers.get("X-API-KEY"))
        return await responses.get()

    async def redirect_target(request):
        redirected.append(True)
        return web.json_response([])

    app = web.Application()
    app.router.add_get("/proxy/protect/integration/v1/cameras", list_cameras)
    app.router.add_get("/redirect", redirect_target)
    cert, key = ensure_device_certificate(tmp_path / "console", "020000000001", "127.0.0.1")
    server = TestServer(app)
    await server.start_server(ssl=build_server_ssl_context(cert, key))
    async with server:
        monkeypatch.setattr(aiport_mod, "PROTECT_API_PORT", server.port)
        monkeypatch.setattr(aiport_mod, "CAMERA_NAME_REFRESH_SECONDS", 0)
        monkeypatch.setenv("KEYSTONE_CONTROLLER_API_KEY", "example-key")
        monkeypatch.setenv("KEYSTONE_CONTROLLER_HOST", server.host)
        monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path / "state"))
        cfg = load_config()
        cfg.aiport.mgmt_port = 0
        cfg.aiport.bind_host = "127.0.0.1"
        svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_DummyDetector())
        camera = PairedCameraState(device_id="0211223344AA", stream_url="")
        svc._cameras[camera.device_id] = camera

        async def serve(response):
            responses.put_nowait(response)
            # Once the next poll starts, the previous response has been processed.
            assert await asyncio.wait_for(requests.get(), 3) == "example-key"
            return [(cam["deviceId"], cam["name"]) for cam in svc.status()["pairedCameras"]]

        await svc.start()
        try:
            assert await asyncio.wait_for(requests.get(), 3) == "example-key"
            cameras = [
                {"id": "camera-1", "mac": "02:11:22:33:44:aa", "name": "North Door"},
                {"mac": "02:11:22:33:44:bb", "name": "Other AI Port"},
            ]
            assert await serve(web.json_response(cameras)) == [(camera.device_id, "North Door")]
            assert await serve(web.Response(status=503)) == [(camera.device_id, "North Door")]
            assert await serve(web.Response(status=302, headers={"Location": "/redirect"})) == [
                (camera.device_id, "North Door")
            ]
            assert not redirected
            cameras[0]["name"] = "Driveway"
            assert await serve(web.json_response(cameras)) == [(camera.device_id, "Driveway")]
            cfg.cameras["camera-1"] = CameraContextConfig(name="Protect ID alias")
            for name in ("Driveway", "", None):
                cameras[0]["name"] = name
                assert await serve(web.json_response(cameras)) == [(camera.device_id, "Protect ID alias")]
            del cameras[0]["name"]
            assert await serve(web.json_response(cameras)) == [(camera.device_id, "Protect ID alias")]
            cfg.cameras["02-11-22-33-44-aa"] = CameraContextConfig(name="My alias")
            assert svc.status()["pairedCameras"][0]["name"] == "My alias"
            cfg.cameras.clear()
            assert await serve(web.json_response([])) == [(camera.device_id, "")]
        finally:
            await svc.stop()


async def test_aiport_port_443_conflict_gives_actionable_error_and_non_443_warns(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "192.0.2.10"
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.advertise_ip = "192.0.2.50"
    cfg.aiport.enabled = True
    cfg.aiport.mgmt_port = 443
    cfg.resolve_defaults()

    monkeypatch.setattr(aiport_mod, "activated_sockets", lambda _name: [])
    monkeypatch.setattr(
        ControllerSite,
        "start",
        AsyncMock(side_effect=OSError(errno.EADDRINUSE, "Address already in use")),
    )

    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_DummyDetector())  # type: ignore[arg-type]
    with pytest.raises(OSError) as exc_info:
        await svc.start()
    assert exc_info.value.errno == errno.EADDRINUSE
    assert "UniFi Protect hardcodes port 443" in str(exc_info.value)
    assert "macvlan" in str(exc_info.value)
    assert svc._mgmt_runner is not None and not svc._mgmt_runner.sites

    # Non-443 mgmt_port logs a clear warning before binding.
    cfg_alt = Config(state_dir=tmp_path / "state-alt")
    cfg_alt.controller.host = "192.0.2.10"
    cfg_alt.device.bind_host = "127.0.0.1"
    cfg_alt.device.advertise_ip = "192.0.2.50"
    cfg_alt.aiport.enabled = True
    cfg_alt.aiport.mgmt_port = 8443
    cfg_alt.resolve_defaults()
    monkeypatch.setattr(ControllerSite, "start", AsyncMock(return_value=None))

    svc_alt = AiPortService(cfg_alt, expected_fingerprint="0" * 64, detector=_DummyDetector())  # type: ignore[arg-type]
    with caplog.at_level(logging.WARNING, logger="keystone.aiport"):
        await svc_alt.start()
    try:
        assert "UniFi Protect hardcodes TCP 443" in caplog.text
    finally:
        await svc_alt.stop()


def test_doctor_aiport_only_and_linux_port_443_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "state_dir": str(tmp_path / "state"),
                "controller": {"host": "192.0.2.10"},
                "device": {"enabled": False, "sync_postgres_password": True, "discovery_enabled": False},
                "aiport": {"enabled": True, "bind_host": "192.0.2.61", "mgmt_port": 8443},
                "vision": {"provider": "ollama", "base_url": "http://192.0.2.20:11434"},
                "web": {"enabled": False},
            }
        ),
        encoding="utf-8",
    )

    probed_ports: list[int] = []
    listeners: list[tuple[str, str, int]] = []
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(doctor, "_probe_process", lambda *_a, **_kw: "ok")
    monkeypatch.setattr(doctor, "_tcp_open", lambda _host, port: (probed_ports.append(port) or True))
    monkeypatch.setattr(
        doctor,
        "ollama_reachable",
        lambda _url: pytest.fail("Ollama should not be probed in AI-Port-only mode"),
    )
    monkeypatch.setattr(
        doctor, "_listener", lambda label, host, port, _kind: listeners.append((label, host, port))
    )

    assert doctor.command(str(cfg_path)) == 0
    assert probed_ports == [7442, 7444]
    assert listeners == [("AI Port TCP", "192.0.2.61", 8443)]
    out = capsys.readouterr().out
    assert "AI-Port-only mode" in out
    assert "Protect hardcodes TCP 443" in out


def test_doctor_listener_linux_permission_error_and_proc_check(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    # Encode 192.0.2.50 in host-endian /proc/net/tcp format.
    packed_50 = struct.unpack("=I", ipaddress.IPv4Address("192.0.2.50").packed)[0]
    tcp_specific = tmp_path / "tcp_specific"
    tcp_specific.write_text(
        f"  sl  local_address rem_address   st\n   0: {packed_50:08X}:01BB 00000000:0000 0A\n",
        encoding="ascii",
    )
    tcp_wildcard = tmp_path / "tcp_wildcard"
    tcp_wildcard.write_text(
        "  sl  local_address rem_address   st\n   0: 00000000:01BB 00000000:0000 0A\n",
        encoding="ascii",
    )

    # Listener bound to 192.0.2.50:443 conflicts with 192.0.2.50 and 0.0.0.0, NOT 192.0.2.51.
    assert doctor._linux_tcp_port_in_use("192.0.2.50", 443, proc_files=(tcp_specific,)) is True
    assert doctor._linux_tcp_port_in_use("0.0.0.0", 443, proc_files=(tcp_specific,)) is True
    assert doctor._linux_tcp_port_in_use("192.0.2.51", 443, proc_files=(tcp_specific,)) is False
    # Listener bound to 0.0.0.0:443 conflicts with any specific IP too.
    assert doctor._linux_tcp_port_in_use("192.0.2.51", 443, proc_files=(tcp_wildcard,)) is True

    # On Linux, PermissionError checks /proc/net/tcp* and reports platform-accurate status.
    class _DeniedSocket:
        def __enter__(self):
            return self

        def __exit__(self, *_a):
            return False

        def bind(self, _addr):
            raise PermissionError("Permission denied")

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(socket, "socket", lambda *_a, **_kw: _DeniedSocket())
    monkeypatch.setattr(
        doctor, "_linux_tcp_port_in_use", lambda host, port: (host, port) == ("192.0.2.50", 443)
    )
    doctor._listener("AI Port TCP", "192.0.2.50", 443, socket.SOCK_STREAM)
    assert "already in use on this host" in capsys.readouterr().out

    doctor._listener("AI Port TCP", "192.0.2.51", 443, socket.SOCK_STREAM)
    out = capsys.readouterr().out
    assert "CAP_NET_BIND_SERVICE" in out
    assert "launchd" not in out


def test_macos_install_daemons_rejects_standalone_aiport_config(tmp_path: Path):
    cfg_path = tmp_path / "aiport.yaml"
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "state_dir": str(tmp_path / "state"),
                "controller": {"host": "192.0.2.10"},
                "device": {"enabled": False},
                "aiport": {"enabled": True},
            }
        ),
        encoding="utf-8",
    )
    args = argparse.Namespace(config=cfg_path, with_ollama=False, configure_power=False)
    with pytest.raises(RuntimeError, match="standalone AI Port"):
        macos_cli._install(args, tmp_path)


def test_compose_aiport_template_is_valid_standalone_macvlan_config():
    compose = yaml.safe_load((REPO_ROOT / "docker-compose.aiport.yml").read_text(encoding="utf-8"))
    assert compose["name"] == "keystone-aiport-2"
    svc = compose["services"]["keystone-aiport-2"]
    assert svc["image"].startswith("ghcr.io/kwull/keystone:")
    assert svc["cap_add"] == ["NET_BIND_SERVICE"]
    assert svc["environment"]["KEYSTONE_DEVICE_ENABLED"] == "false"
    assert svc["environment"]["KEYSTONE_AIPORT_ENABLED"] == "true"
    assert compose["networks"]["keystone_lan"]["driver"] == "macvlan"

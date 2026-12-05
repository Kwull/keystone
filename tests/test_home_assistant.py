import http.client
import json
import runpy
import socketserver
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest
import yaml

from keystone.config import load_config

APP_DIR = Path(__file__).resolve().parents[1] / "home-assistant" / "keystone"
launcher = runpy.run_path(str(APP_DIR / "run.py"))
app_environment = launcher["app_environment"]
dashboard_environment = launcher["dashboard_environment"]
CONSOLE_IP = "192.0.2.10"
FEATURE_ENV = {
    "speech_to_text": "KEYSTONE_STT_ENABLED",
    "license_plate_recognition": "KEYSTONE_LPR_ENABLED",
    "enhance_face": "KEYSTONE_ENHANCE_ENABLED",
    "face_recognition": "KEYSTONE_FACES_ENABLED",
    "ai_port": "KEYSTONE_AIPORT_ENABLED",
}
ENABLED_FEATURES = dict.fromkeys(FEATURE_ENV.values(), "true")
INGRESS_ENV = {
    "KEYSTONE_WEB_BIND_HOST": "172.30.32.1",
    "KEYSTONE_WEB_ALLOWED_CLIENTS": "172.30.32.2",
    "KEYSTONE_WEB_ALLOWED_HOSTS": "*",
}
INGRESS_PORT = 62123


class SupervisorInfo(BaseHTTPRequestHandler):
    """Answers /addons/self/info like Supervisor, recording each request."""

    def do_GET(self):
        self.server.requests.append((self.path, self.headers.get("Authorization")))
        body = json.dumps({"result": "ok", "data": {"ingress_port": INGRESS_PORT}}).encode()
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def address_string(self):
        return "client"  # Unix socket clients have no address

    def log_message(self, *args):
        pass


def serve(server):
    server.requests = []
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


@pytest.mark.parametrize("address", ["", "192.0.2.300", "192.0.2.10/24", "protect.example.com"])
def test_console_address_must_be_one_ipv4_address(address):
    with pytest.raises(ValueError, match="controller_ip"):
        app_environment({"controller_ip": address})


def test_vision_is_disabled_until_an_endpoint_is_configured():
    assert app_environment({"controller_ip": CONSOLE_IP, "vision_base_url": None}) == {
        **ENABLED_FEATURES,
        **INGRESS_ENV,
        "KEYSTONE_CONTROLLER_HOST": CONSOLE_IP,
        "KEYSTONE_VISION_PROVIDER": "disabled",
    }


def test_app_requests_gpu_access():
    # Supervisor mounts the host's /dev in every app, but its device cgroup
    # blocks /dev/dri unless the app requests video access.
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["video"] is True


def test_dashboard_uses_the_ingress_port_supervisor_assigned(monkeypatch):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["host_network"] and manifest["ingress"] and manifest["ingress_port"] == 0
    with tempfile.TemporaryDirectory(prefix="ks-") as directory:
        path = f"{directory}/api.sock"
        with serve(socketserver.ThreadingUnixStreamServer(path, SupervisorInfo)) as server:
            monkeypatch.setenv("SUPERVISOR_SOCKET", path)
            monkeypatch.delenv("SUPERVISOR_TOKEN", raising=False)
            env = app_environment({"controller_ip": CONSOLE_IP}) | dashboard_environment()
            server.shutdown()
    assert server.requests == [("/addons/self/info", None)]

    for name, value in env.items():
        monkeypatch.setenv(name, value)
    web = load_config().web
    assert (web.enabled, web.port, web.bind_host) == (True, INGRESS_PORT, "172.30.32.1")
    assert web.allowed_clients == ["172.30.32.2/32"]
    # Ingress forwards the name Home Assistant is opened by, which can be a public one.
    assert web.allowed_hosts == ["*"]


def test_dashboard_port_comes_from_the_supervisor_tcp_api_without_a_socket(monkeypatch):
    connect = http.client.HTTPConnection
    hosts = []
    with serve(ThreadingHTTPServer(("127.0.0.1", 0), SupervisorInfo)) as server:
        def supervisor(host, timeout):
            hosts.append(host)
            return connect("127.0.0.1", server.server_port, timeout=timeout)

        monkeypatch.setattr(http.client, "HTTPConnection", supervisor)
        monkeypatch.delenv("SUPERVISOR_SOCKET", raising=False)
        monkeypatch.setenv("SUPERVISOR_TOKEN", "example-token")
        assert dashboard_environment() == {"KEYSTONE_WEB_PORT": str(INGRESS_PORT)}
        server.shutdown()
    assert hosts == ["supervisor"]
    assert server.requests == [("/addons/self/info", "Bearer example-token")]


def test_dashboard_turns_off_when_supervisor_is_unreachable(monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("SUPERVISOR_SOCKET", str(tmp_path / "missing.sock"))
    assert dashboard_environment() == {"KEYSTONE_WEB_ENABLED": "false"}
    assert "Dashboard off" in capsys.readouterr().err


@pytest.mark.parametrize(("option", "variable"), FEATURE_ENV.items())
def test_each_feature_defaults_on_and_can_be_disabled(option, variable):
    manifest = yaml.safe_load((APP_DIR / "config.yaml").read_text(encoding="utf-8"))
    assert manifest["schema"][option] == "bool"
    assert manifest["options"][option] is True

    options = {**manifest["options"], "controller_ip": CONSOLE_IP, option: False}
    env = app_environment(options)
    assert {key: env[key] for key in FEATURE_ENV.values()} == ENABLED_FEATURES | {variable: "false"}


@pytest.mark.parametrize(
    ("provider", "url", "model", "key"),
    [
        ("ollama", "http://192.0.2.20:11434", "", ""),
        ("openai-compatible", "http://192.0.2.20:1234/v1", "my-model", ""),
        ("openai", "", "gpt-4o", "example-key"),
        ("anthropic", "", "my-model", "example-key"),
        ("disabled", "http://192.0.2.20:11434", "my-model", "example-key"),
    ],
)
def test_options_map_to_aio_environment(provider, url, model, key):
    env = app_environment(
        {
            "controller_ip": CONSOLE_IP,
            "vision_provider": provider,
            "vision_base_url": url,
            "vision_model": model,
            "vision_api_key": key,
        }
    )
    expected = {
        **ENABLED_FEATURES,
        **INGRESS_ENV,
        "KEYSTONE_CONTROLLER_HOST": CONSOLE_IP,
        "KEYSTONE_VISION_PROVIDER": provider,
    }
    if provider != "disabled":
        if url:
            expected["KEYSTONE_VISION_BASE_URL"] = url
        if model:
            expected["KEYSTONE_VISION_MODEL"] = model
        if key:
            expected["KEYSTONE_VISION_API_KEY"] = key
    assert env == expected


@pytest.mark.parametrize(
    ("options", "error"),
    [
        ({"vision_base_url": "gopher://192.0.2.20"}, "vision_base_url"),
        ({"vision_base_url": "https://user:example-key@192.0.2.20"}, "vision_base_url"),
        ({"vision_provider": "openai-compatible"}, "vision_base_url"),
        ({"vision_provider": "openai", "vision_api_key": "example-key"}, "vision_model"),
        ({"vision_provider": "anthropic", "vision_model": "my-model"}, "vision_api_key"),
    ],
)
def test_invalid_vision_options_report_the_field_without_secrets(options, error):
    with pytest.raises(ValueError, match=error) as caught:
        app_environment({"controller_ip": CONSOLE_IP, **options})
    assert "example-key" not in str(caught.value)

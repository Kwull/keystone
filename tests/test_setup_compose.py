"""Tests for clone-free scripts/setup-compose.py and standalone Docker Compose files."""

from __future__ import annotations

import importlib.util
import io
import os
import stat
import urllib.error
from pathlib import Path

import pytest
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "setup-compose.py"
EXAMPLE_YAML = (REPO_ROOT / "config.example.yaml").read_text(encoding="utf-8")
COMPOSE_YAML = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")


@pytest.fixture(autouse=True)
def _clean_setup_env(monkeypatch: pytest.MonkeyPatch):
    for name in (
        "KEYSTONE_CONTROLLER_IP",
        "KEYSTONE_VISION_PROVIDER",
        "KEYSTONE_VISION_BASE_URL",
        "KEYSTONE_VISION_MODEL",
        "KEYSTONE_VISION_API_KEY",
        "KEYSTONE_OLLAMA_URL",
        "KEYSTONE_STT_ENABLED",
        "KEYSTONE_LPR_ENABLED",
        "KEYSTONE_ENHANCE_ENABLED",
        "KEYSTONE_FACES_ENABLED",
        "KEYSTONE_AIPORT_ENABLED",
        "KEYSTONE_WEB_BIND_HOST",
        "KEYSTONE_REF",
        "KEYSTONE_RAW_BASE_URL",
    ):
        monkeypatch.delenv(name, raising=False)


def _load_setup_module():
    spec = importlib.util.spec_from_file_location("setup_compose", SCRIPT_PATH)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _stub_privileged_cmds(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    calls: list[list[str]] = []

    def fake_run(cmd, check=False, **_kwargs):
        calls.append([str(part) for part in cmd])
        # Emulate `install -d ... <state>` creating the state directory
        if "install" in cmd:
            Path(cmd[-1]).mkdir(parents=True, exist_ok=True)
        return None

    monkeypatch.setattr("subprocess.run", fake_run)
    return calls


def test_compose_files_separate_prebuilt_and_build_override():
    compose = yaml.safe_load(COMPOSE_YAML)
    for name in ("postgres", "keystone"):
        svc = compose["services"][name]
        assert "image" in svc
        assert "build" not in svc
        assert svc["environment"]["KEYSTONE_CONTROLLER_TRUSTED_PEERS"] == (
            "${KEYSTONE_CONTROLLER_TRUSTED_PEERS:-}"
        )

    override = yaml.safe_load((REPO_ROOT / "docker-compose.build.yml").read_text(encoding="utf-8"))
    assert override["services"]["postgres"]["build"] == {
        "context": ".",
        "dockerfile": "docker/Dockerfile.postgres",
    }
    assert override["services"]["keystone"]["build"] == "."


def test_resolve_target_dir_modes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_setup_module()

    # In a repo checkout, scripts/setup-compose.py resolves to the repo root regardless of cwd.
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)
    assert mod.resolve_target_dir() == REPO_ROOT.resolve()

    # Standalone script downloaded into a working directory uses cwd, not its parent.
    standalone = tmp_path / "keystone"
    standalone.mkdir()
    script_copy = standalone / "setup-compose.py"
    script_copy.write_text("# stub\n", encoding="utf-8")
    monkeypatch.chdir(standalone)
    monkeypatch.setattr(mod, "__file__", str(script_copy))
    assert mod.resolve_target_dir() == standalone.resolve()

    # Running via `python3 -c "$(curl ...)"` has no __file__ and uses cwd.
    monkeypatch.delattr(mod, "__file__")
    assert mod.resolve_target_dir() == standalone.resolve()

    # A script under an unrelated scripts/ folder (no config.example.yaml) uses cwd.
    unrelated = tmp_path / "other" / "scripts" / "setup-compose.py"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("# stub\n", encoding="utf-8")
    monkeypatch.setattr(mod, "__file__", str(unrelated), raising=False)
    assert mod.resolve_target_dir() == standalone.resolve()


def test_github_ref_validation(monkeypatch: pytest.MonkeyPatch):
    mod = _load_setup_module()

    assert mod.github_ref() == "main"

    for valid in ("main", "v0.1.1", "release/0.2"):
        monkeypatch.setenv("KEYSTONE_REF", valid)
        assert mod.github_ref() == valid

    for invalid in ("../evil", "main/../../evil", "/main", "main//x", "main?foo=bar", "main#x"):
        monkeypatch.setenv("KEYSTONE_REF", invalid)
        with pytest.raises(SystemExit, match="Invalid KEYSTONE_REF"):
            mod.github_ref()


def test_clone_free_setup_with_existing_compose_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_setup_module()
    calls = _stub_privileged_cmds(monkeypatch)
    monkeypatch.setattr(mod, "DRI_DIR", tmp_path / "absent-dri")

    existing_compose = "services:\n  # custom\n"
    (tmp_path / "docker-compose.yml").write_text(existing_compose, encoding="utf-8")

    fetched_urls: list[str] = []

    def fake_urlopen(req, timeout=30):
        fetched_urls.append(req.full_url)
        assert req.full_url == "https://raw.githubusercontent.com/Kwull/keystone/main/config.example.yaml"
        return io.BytesIO(EXAMPLE_YAML.encode("utf-8"))

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    # Controller IP, skip vision (5), defaults for the 5 optional features + LAN dashboard (N).
    answers = iter(["192.0.2.10", "5", "", "", "", "", "", ""])
    monkeypatch.setattr("builtins.input", lambda _prompt: next(answers))

    mod.main(target=tmp_path)

    assert fetched_urls == [
        "https://raw.githubusercontent.com/Kwull/keystone/main/config.example.yaml"
    ]
    assert (tmp_path / "docker-compose.yml").read_text(encoding="utf-8") == existing_compose
    env_text = (tmp_path / ".env").read_text(encoding="utf-8")
    assert "KEYSTONE_CONTROLLER_IP=192.0.2.10\n" in env_text
    assert f"KEYSTONE_CONFIG_GID={os.getgid() or '10001'}\n" in env_text
    assert "KEYSTONE_RENDER_GID" not in env_text
    assert stat.S_IMODE((tmp_path / ".env").stat().st_mode) == 0o600
    config_text = (tmp_path / "config.yaml").read_text(encoding="utf-8")
    assert '  host: "192.0.2.10"' in config_text
    assert "  provider: disabled" in config_text
    parsed = yaml.safe_load(config_text)
    assert parsed["stt"]["enabled"] is True
    assert parsed["lpr"]["enabled"] is True
    assert parsed["enhance"]["enabled"] is True
    assert parsed["faces"]["enabled"] is False
    assert parsed["aiport"]["enabled"] is False
    assert parsed["web"]["bind_host"] == "127.0.0.1"
    assert (tmp_path / "state").is_dir()
    assert len(calls) == 3

    # Rerun makes zero network calls and preserves existing files.
    fetched_urls.clear()
    mod.main(target=tmp_path)
    assert fetched_urls == []
    assert (tmp_path / ".env").read_text(encoding="utf-8") == env_text
    assert (tmp_path / "config.yaml").read_text(encoding="utf-8") == config_text


def test_render_device_gid_uses_first_character_device(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_setup_module()
    monkeypatch.setattr(mod, "DRI_DIR", tmp_path)
    (tmp_path / "card0").symlink_to("/dev/null")
    (tmp_path / "renderD128").touch()
    (tmp_path / "renderD129").symlink_to("/dev/zero")
    assert mod.render_device_gid() == Path("/dev/zero").stat().st_gid


@pytest.mark.parametrize("existing_env", [False, True])
def test_setup_records_render_gid(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, existing_env: bool):
    mod = _load_setup_module()
    _stub_privileged_cmds(monkeypatch)
    monkeypatch.setattr(mod, "render_device_gid", lambda: 109)
    monkeypatch.setenv("KEYSTONE_CONTROLLER_IP", "192.0.2.10")
    (tmp_path / "docker-compose.yml").write_text(COMPOSE_YAML)
    (tmp_path / "config.yaml").write_text(EXAMPLE_YAML)
    env_file = tmp_path / ".env"
    previous = "KEYSTONE_CONFIG_GID=1000\n# Retain the existing password and settings\nKEYSTONE_PG_ADMIN_PASSWORD=test"
    if existing_env:
        env_file.write_text(previous)

    mod.main(target=tmp_path)
    contents = env_file.read_text()
    assert contents.endswith("\nKEYSTONE_RENDER_GID=109\n")
    if existing_env:
        assert contents == f"{previous}\nKEYSTONE_RENDER_GID=109\n"
    assert stat.S_IMODE(env_file.stat().st_mode) == 0o600

    # Preserve an established GID on later runs, including operator overrides.
    monkeypatch.setattr(mod, "render_device_gid", lambda: 110)
    mod.main(target=tmp_path)
    assert env_file.read_text() == contents

    # Also preserve Compose's `export KEY=VALUE` dotenv syntax.
    exported = "KEYSTONE_CONFIG_GID=1000\nexport KEYSTONE_RENDER_GID=450\nKEYSTONE_PG_ADMIN_PASSWORD=test\n"
    env_file.write_text(exported)
    mod.main(target=tmp_path)
    assert env_file.read_text() == exported


def test_clone_free_setup_fetches_missing_compose_file_and_uses_env_ip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = _load_setup_module()
    _stub_privileged_cmds(monkeypatch)
    monkeypatch.setenv("KEYSTONE_CONTROLLER_IP", "192.0.2.25")
    monkeypatch.setenv("KEYSTONE_VISION_BASE_URL", "")
    monkeypatch.setenv("KEYSTONE_REF", "v0.1.1")

    fetched: list[str] = []

    def fake_urlopen(req, timeout=30):
        fetched.append(req.full_url)
        if req.full_url.endswith("/config.example.yaml"):
            return io.BytesIO(EXAMPLE_YAML.encode("utf-8"))
        if req.full_url.endswith("/docker-compose.yml"):
            return io.BytesIO(COMPOSE_YAML.encode("utf-8"))
        raise AssertionError(f"Unexpected URL: {req.full_url}")

    monkeypatch.setattr(mod.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr("builtins.input", lambda _prompt: pytest.fail("Should not prompt"))

    mod.main(target=tmp_path)

    assert fetched == [
        "https://raw.githubusercontent.com/Kwull/keystone/v0.1.1/config.example.yaml",
        "https://raw.githubusercontent.com/Kwull/keystone/v0.1.1/docker-compose.yml",
    ]
    compose_path = tmp_path / "docker-compose.yml"
    assert compose_path.read_text(encoding="utf-8") == COMPOSE_YAML
    assert stat.S_IMODE(compose_path.stat().st_mode) == 0o644
    assert '  host: "192.0.2.25"' in (tmp_path / "config.yaml").read_text(encoding="utf-8")


def test_setup_respects_alternate_compose_filename_and_local_example(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = _load_setup_module()
    _stub_privileged_cmds(monkeypatch)
    monkeypatch.setenv("KEYSTONE_CONTROLLER_IP", "192.0.2.30")
    monkeypatch.setenv("KEYSTONE_VISION_BASE_URL", "")

    (tmp_path / "compose.yaml").write_text("services: {}\n", encoding="utf-8")
    (tmp_path / "config.example.yaml").write_text(EXAMPLE_YAML, encoding="utf-8")

    def fail_urlopen(_req, timeout=30):
        raise AssertionError("No network calls should happen when files exist locally")

    monkeypatch.setattr(mod.urllib.request, "urlopen", fail_urlopen)

    mod.main(target=tmp_path)
    assert not (tmp_path / "docker-compose.yml").exists()
    assert '  host: "192.0.2.30"' in (tmp_path / "config.yaml").read_text(encoding="utf-8")


def test_setup_error_and_safety_checks(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    mod = _load_setup_module()
    _stub_privileged_cmds(monkeypatch)
    monkeypatch.setenv("KEYSTONE_VISION_BASE_URL", "")

    # Invalid controller IP fails cleanly.
    monkeypatch.setattr("builtins.input", lambda _prompt: "not-an-ip")
    with pytest.raises(SystemExit, match="IPv4"):
        mod.main(target=tmp_path)

    # Disallowed URL scheme in KEYSTONE_RAW_BASE_URL is rejected.
    monkeypatch.setenv("KEYSTONE_CONTROLLER_IP", "192.0.2.40")
    monkeypatch.setenv("KEYSTONE_RAW_BASE_URL", "file:///etc")
    with pytest.raises(SystemExit, match="Invalid KEYSTONE_RAW_BASE_URL"):
        mod.main(target=tmp_path)
    monkeypatch.delenv("KEYSTONE_RAW_BASE_URL", raising=False)

    # Network error when fetching config.example.yaml fails with a clear message.
    def boom(_req, timeout=30):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(mod.urllib.request, "urlopen", boom)
    with pytest.raises(SystemExit, match="Could not download config.example.yaml"):
        mod.main(target=tmp_path)

    # Dangling symlink at docker-compose.yml is rejected when no compose file exists.
    (tmp_path / "config.example.yaml").write_text(EXAMPLE_YAML, encoding="utf-8")
    (tmp_path / "docker-compose.yml").symlink_to(tmp_path / "nonexistent")
    with pytest.raises(SystemExit, match="regular local path for docker-compose.yml"):
        mod.main(target=tmp_path)


def test_docker_compose_cmd_detects_inaccessible_docker_sock(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    mod = _load_setup_module()
    sock = tmp_path / "docker.sock"
    sock.write_text("", encoding="utf-8")
    missing_cfg = tmp_path / "missing-config.json"
    monkeypatch.setattr(Path, "is_socket", lambda self: self == sock)
    monkeypatch.setattr(os, "access", lambda path, _mode: path != sock)

    assert (
        mod.docker_compose_cmd({}, euid=1000, docker_sock=sock, docker_config=missing_cfg)
        == "sudo docker compose"
    )
    assert (
        mod.docker_compose_cmd({}, euid=0, docker_sock=sock, docker_config=missing_cfg)
        == "docker compose"
    )
    assert (
        mod.docker_compose_cmd(
            {"DOCKER_HOST": "tcp://127.0.0.1:2375"},
            euid=1000,
            docker_sock=sock,
            docker_config=missing_cfg,
        )
        == "docker compose"
    )
    assert (
        mod.docker_compose_cmd(
            {"DOCKER_CONTEXT": "rootless"},
            euid=1000,
            docker_sock=sock,
            docker_config=missing_cfg,
        )
        == "docker compose"
    )

    # Non-default currentContext in Docker config.json also opts out of sudo.
    custom_cfg = tmp_path / "config.json"
    custom_cfg.write_text('{"currentContext": "rootless"}\n', encoding="utf-8")
    assert (
        mod.docker_compose_cmd({}, euid=1000, docker_sock=sock, docker_config=custom_cfg)
        == "docker compose"
    )
    custom_cfg.write_text('{"currentContext": "default"}\n', encoding="utf-8")
    assert (
        mod.docker_compose_cmd({}, euid=1000, docker_sock=sock, docker_config=custom_cfg)
        == "sudo docker compose"
    )

    monkeypatch.setattr(os, "access", lambda _path, _mode: True)
    assert (
        mod.docker_compose_cmd({}, euid=1000, docker_sock=sock, docker_config=missing_cfg)
        == "docker compose"
    )


def test_tcp_port_in_use_parses_proc_net_tcp(tmp_path: Path):
    mod = _load_setup_module()
    tcp = tmp_path / "tcp"
    tcp6 = tmp_path / "tcp6"
    # 01BB = 443, state 0A = LISTEN, state 01 = ESTABLISHED
    tcp.write_text(
        "  sl  local_address rem_address   st\n"
        "   0: 00000000:1F90 00000000:0000 0A\n"
        "   1: 0100007F:01BB 0100007F:C000 01\n",
        encoding="ascii",
    )
    tcp6.write_text(
        "  sl  local_address rem_address   st\n"
        "   0: 00000000000000000000000000000000:01BB 00000000000000000000000000000000:0000 0A\n",
        encoding="ascii",
    )

    assert mod.tcp_port_in_use(443, proc_files=(tcp,)) is False
    assert mod.tcp_port_in_use(8080, proc_files=(tcp,)) is True
    assert mod.tcp_port_in_use(443, proc_files=(tcp, tcp6)) is True
    assert mod.tcp_port_in_use(443, proc_files=(tmp_path / "missing",)) is False

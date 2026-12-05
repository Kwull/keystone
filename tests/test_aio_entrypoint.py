import inspect
import json
import os
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest
import yaml

from keystone import doctor
from keystone.brand import env_var
from keystone.config import load_config

ROOT = Path(__file__).resolve().parents[1]
ENTRYPOINT = ROOT / "docker/aio-entrypoint.sh"
EXAMPLE_CONFIG = ROOT / "config.example.yaml"
UNRAID_TEMPLATE = ROOT / "unraid/keystone.xml"
VISION_URL = "http://192.0.2.50:11434"
POSTGRES_SETUP = ROOT / "docker/init-protect-db.sql"
TEST_PG_PASSWORD = "test-only !@:/% password"


def test_aio_entrypoint_bash_syntax():
    subprocess.run(["bash", "-n", ENTRYPOINT], check=True)


def test_unraid_template_variables():
    container = ET.parse(UNRAID_TEMPLATE).getroot()
    assert container.tag == "Container"
    assert container.get("version") == "2"

    fields = container.findall("Config")
    attributes = {
        "Name",
        "Target",
        "Default",
        "Mode",
        "Description",
        "Type",
        "Display",
        "Required",
        "Mask",
    }
    for field in fields:
        assert attributes <= field.attrib.keys()
    assert len({field.attrib["Target"] for field in fields}) == len(fields)

    variables = {
        field.attrib["Target"]: field for field in fields if field.get("Type") == "Variable"
    }
    config_env = {
        env_var(suffix)
        for suffix in re.findall(r'\(\s*"([A-Z0-9_]+)",\s*cfg\.', inspect.getsource(load_config))
    }
    entrypoint_env = set(re.findall(r"\bKEYSTONE_[A-Z0-9_]+\b", ENTRYPOINT.read_text()))
    assert variables.keys() <= config_env | entrypoint_env
    assert variables["KEYSTONE_CONTROLLER_HOST"].get("Required") == "true"

    provider = variables["KEYSTONE_VISION_PROVIDER"]
    assert provider.attrib["Default"].split("|") == [
        "",
        "ollama",
        "openai-compatible",
        "openai",
        "anthropic",
        "disabled",
    ]
    assert not provider.text

    for target in ("PROVIDER", "BASE_URL", "MODEL", "API_KEY"):
        assert variables[f"KEYSTONE_VISION_{target}"].get("Required") == "false"
    for target in ("BASE_URL", "MODEL", "API_KEY"):
        field = variables[f"KEYSTONE_VISION_{target}"]
        assert field.get("Default") == ""
        assert not field.text
    api_key = variables["KEYSTONE_VISION_API_KEY"]
    assert api_key.get("Mask") == "true"
    assert api_key.get("Display") == "advanced"

    for suffix, default in {"HOST": "", "PORT": "5432", "USER": "keystone", "PASSWORD": ""}.items():
        field = variables[f"KEYSTONE_POSTGRES_{suffix}"]
        assert field.get("Default") == default
        assert field.get("Display") == "advanced"
        assert field.get("Required") == "false"
        assert field.get("Mask") == ("true" if suffix == "PASSWORD" else "false")

    for target in ("KEYSTONE_STT_ENABLED", "KEYSTONE_LPR_ENABLED", "KEYSTONE_ENHANCE_ENABLED"):
        field = variables[target]
        assert field.get("Default") == "true|false"
        assert field.text == "true"
        assert field.get("Required") == "false"

    faces = variables["KEYSTONE_FACES_ENABLED"]
    assert faces.get("Default") == "false|true"
    assert faces.text == "false"
    assert "non-commercial" in faces.get("Description", "")

    aiport = variables["KEYSTONE_AIPORT_ENABLED"]
    assert aiport.get("Default") == "false|true"
    assert aiport.text == "false"

    for target, default in {
        "PROVIDER": "|auto|openvino|migraphx|cpu",
        "OPENVINO_DEVICE": "",
        "FFMPEG_HWACCEL": "|auto|vaapi|none",
    }.items():
        field = variables[f"KEYSTONE_ACCEL_{target}"]
        assert field.get("Default") == default
        assert field.get("Display") == "advanced"
        assert field.get("Required") == "false"
        assert not field.text

    assert container.findtext("Repository") == "ghcr.io/kwull/keystone-aio:latest"
    assert "ghcr.io/kwull/keystone-aio:latest-intel" in container.findtext("Overview", "")
    assert not container.findall("./Config[@Type='Device']")


@pytest.fixture(scope="module")
def aio_bash():
    # The entrypoint uses wait -n with explicit child PIDs, supported since Bash 5.1.
    bash = shutil.which("bash")
    assert bash
    result = subprocess.run(
        [bash, "-c", "(( BASH_VERSINFO[0] * 100 + BASH_VERSINFO[1] >= 501 ))"],
        check=False,
    )
    if result.returncode != 0:
        pytest.skip("AIO startup tests require Bash 5.1 or newer")
    return bash


@pytest.fixture
def aio_run(tmp_path, aio_bash):
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    pgdata = tmp_path / "postgres"
    pgdata.mkdir()
    (pgdata / "PG_VERSION").write_text("17\n")
    config_path = tmp_path / "config.yaml"
    # Point the real startup script at test devices without touching host GPU devices.
    entrypoint = tmp_path / ENTRYPOINT.name
    script = ENTRYPOINT.read_text().replace("/dev/dri/", f"{tmp_path}/dri/")
    entrypoint.write_text(script.replace("/dev/kfd", f"{tmp_path}/kfd"))
    stubs = {
        "install": """printf 'install %s\n' "$*" >> "$ARGV_LOG"
if [ "$1" != "-d" ]; then cp "$EXAMPLE_CONFIG" "$KEYSTONE_CONFIG"; fi
""",
        "chown": "exit 0",
        "setpriv": r"""printf 'setpriv %s\n' "$*" >> "$ARGV_LOG"
is_keystone=false
if [ "$1" = "--reuid=keystone" ]; then is_keystone=true; fi
while [ "$#" -gt 0 ] && [ "$1" != "--" ]; do
    if "$is_keystone"; then printf '%s\n' "$1" >> "$SETPRIV_LOG"; fi
    shift
done
test "$#" -gt 0 || exit 1
shift
exec "$@"
""",
        "id": 'test "$*" = "-G keystone" && echo "10001 78 107"',
        "stat": """case "${3##*/}" in
    renderD128|card1) echo 109 ;;
    card0) echo 107 ;;
    kfd) echo 110 ;;
    renderD129) echo 111 ;;
    *) exit 1 ;;
esac
""",
        "postgres": 'echo "$$" > "$PGDATA/test.pid"; exec sleep 15',
        "initdb": "exit 99",
        "pg_isready": 'while [ ! -s "$PGDATA/test.pid" ]; do sleep 0.01; done',
        "psql": r"""printf 'psql %s\n' "$*" >> "$ARGV_LOG"
if [ "$1" = "-h" ]; then
    if [ "${6:-}" = "-c" ]; then echo 1; fi
    exit 0
fi
test "$PGPASSWORD" = "$TEST_PG_PASSWORD" || exit 1
test -z "${KEYSTONE_POSTGRES_PASSWORD+x}" || exit 1
test "$HOME" = "$KEYSTONE_STATE_DIR" || exit 1
case "$(cat)" in
    *ROLLBACK*) test "${TEST_PG_FAIL:-}" != role ;;
    *pg_extension*) if [ "${TEST_PG_FAIL:-}" != extensions ]; then echo 3; fi ;;
    *) exit 1 ;;
esac
""",
        "pg_ctl": 'kill "$(cat "$PGDATA/test.pid")"; rm "$PGDATA/test.pid"',
        "python3": """if [ "$*" = "-I -" ]; then
    exec "$TEST_PYTHON" -I -c '
import os
import sys
from keystone import doctor

def probe(name, result):
    def check(host, port):
        with open(os.environ["ARGV_LOG"], "a") as log:
            log.write(f"{name} probe {host} {port}\\n")
        return result
    return check

state = os.environ["TEST_PG_TLS"]
doctor._postgres_accepting = probe("Ready", state != "unreachable")
doctor._postgres_tls = probe("TLS", state == "ready")
doctor.time.sleep = lambda _: None
exec(sys.stdin.read())
'
fi
if [ "$*" = "-I -m keystone.pg_forward" ]; then
    test -z "${PGPASSWORD+x}${KEYSTONE_POSTGRES_PASSWORD+x}" || exit 10
    trap 'exit 0' TERM
    printf '%s:%s\n' "$KEYSTONE_POSTGRES_HOST" "$KEYSTONE_POSTGRES_PORT" > "$FORWARDER_LOG"
    while :; do sleep 0.01; done
fi
exec "$TEST_PYTHON" "$@"
""",
        "keystone": """test "$1" = run || exit 1
if [ -n "${KEYSTONE_POSTGRES_HOST:-}" ]; then
    test "$PGPASSWORD" = "$TEST_PG_PASSWORD" || exit 1
    test -z "${KEYSTONE_POSTGRES_PASSWORD+x}" || exit 1
    test "$HOME" = "$KEYSTONE_STATE_DIR" || exit 1
    while [ ! -s "$FORWARDER_LOG" ]; do sleep 0.01; done
fi
exec python3 - <<'PY'
import json
from dataclasses import asdict
from pathlib import Path
import os
from keystone.config import load_config
from keystone.vlm import VisionClient

cfg = load_config()
Path(os.environ["ADMIN_URL_LOG"]).write_text(cfg.device.postgres_admin_url)
vision = cfg.vision
print(json.dumps(dict(asdict(vision), enabled=VisionClient(vision).enabled)))
PY
""",
    }
    for name, body in stubs.items():
        path = bin_dir / name
        path.write_text(f"#!/bin/sh\n{body}\n")
        path.chmod(0o755)
    env = {
        "PATH": f"{bin_dir}{os.pathsep}{os.defpath}",
        "EXAMPLE_CONFIG": str(EXAMPLE_CONFIG),
        "TEST_PYTHON": sys.executable,
        "TEST_PG_TLS": "ready",
        "TEST_PG_PASSWORD": TEST_PG_PASSWORD,
        "ARGV_LOG": str(tmp_path / "argv.log"),
        "FORWARDER_LOG": str(tmp_path / "forwarder.log"),
        "ADMIN_URL_LOG": str(tmp_path / "admin-url.log"),
        "SETPRIV_LOG": str(tmp_path / "setpriv.log"),
        "PGDATA": str(pgdata),
        "KEYSTONE_CONFIG": str(config_path),
        "KEYSTONE_STATE_DIR": str(tmp_path / "state"),
        "KEYSTONE_CONTROLLER_HOST": "192.0.2.10",
        "KEYSTONE_DEVICE_ADVERTISE_IP": "192.0.2.11",
        "KEYSTONE_DEVICE_POSTGRES_ADMIN_URL": "postgresql:///postgres?host=/run/postgresql",
    }

    def run(**overrides):
        return subprocess.run(
            [aio_bash, entrypoint],
            env={**env, **overrides},
            capture_output=True,
            text=True,
            timeout=20,
        )

    return run, config_path


@pytest.fixture
def aio_start(aio_run):
    run, config_path = aio_run

    def start(**overrides):
        result = run(**overrides)
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout.splitlines()[-1])

    return start, config_path


def test_aio_bundled_postgres_keeps_socket_url_and_ensures_role(aio_run):
    run, config_path = aio_run
    result = run(KEYSTONE_POSTGRES_HOST="")
    assert result.returncode == 0, result.stderr
    args = config_path.with_name("argv.log").read_text()
    assert (
        "--reuid=postgres --regid=postgres --init-groups --no-new-privs --bounding-set=-all -- postgres -D"
        in args
    )
    assert "psql -h /run/postgresql -v ON_ERROR_STOP=1 -qtA -v keystone_roles_only=1 -f" in args
    assert "pg_forward" not in args
    assert config_path.with_name("admin-url.log").read_text() == "postgresql:///postgres?host=/run/postgresql"
    assert "hostssl unifi-protect   unifi-protect   192.0.2.10/32" in (
        config_path.with_name("postgres") / "pg_hba.conf"
    ).read_text()


def test_aio_external_postgres_requires_password_before_setup(aio_run):
    run, config_path = aio_run
    result = run(KEYSTONE_POSTGRES_HOST="192.0.2.20")
    assert result.returncode != 0
    assert "Set KEYSTONE_POSTGRES_PASSWORD for external PostgreSQL" in result.stderr
    assert not config_path.exists()
    assert not config_path.with_name("argv.log").exists()


@pytest.mark.parametrize(
    ("host", "settings", "server", "forward_target", "user"),
    [
        ("postgres.example.invalid", {}, "postgres.example.invalid:5432", "postgres.example.invalid:5432", "keystone"),
        (
            "2001:db8::20",
            {"KEYSTONE_POSTGRES_PORT": "15432", "KEYSTONE_POSTGRES_USER": "keystone@db"},
            "[2001:db8::20]:15432",
            "2001:db8::20:15432",
            "keystone%40db",
        ),
        ("[2001:db8::20]", {}, "[2001:db8::20]:5432", "[2001:db8::20]:5432", "keystone"),
    ],
)
def test_aio_external_postgres_starts_forwarder_without_local_cluster(
    aio_run, host, settings, server, forward_target, user
):
    run, config_path = aio_run
    pgdata = config_path.with_name("postgres")
    hba = pgdata / "pg_hba.conf"
    hba.write_text("bundled cluster marker\n")
    result = run(
        KEYSTONE_POSTGRES_HOST=host,
        KEYSTONE_POSTGRES_PASSWORD=TEST_PG_PASSWORD,
        KEYSTONE_DEVICE_POSTGRES_ADMIN_URL="postgresql://ignored.example.invalid/postgres",
        **settings,
    )
    assert result.returncode == 0, result.stderr
    assert f"Using external PostgreSQL at {server}." in result.stderr
    args = config_path.with_name("argv.log").read_text()
    dsn = f"postgresql://{user}@{server}/postgres?sslmode=require"
    assert config_path.with_name("admin-url.log").read_text() == dsn
    assert f"psql {dsn} -X -w " in args
    assert "--reuid=keystone --regid=keystone --init-groups -- python3 -I -m keystone.pg_forward" in args
    assert config_path.with_name("forwarder.log").read_text().strip() == forward_target
    assert "--reuid=postgres" not in args
    assert "-o postgres" not in args
    assert "initdb" not in args
    assert "init-protect-db.sql" not in args
    assert hba.read_text() == "bundled cluster marker\n"
    assert {p.name for p in pgdata.iterdir()} == {"PG_VERSION", "pg_hba.conf"}
    assert TEST_PG_PASSWORD not in args + result.stdout + result.stderr


@pytest.mark.parametrize(
    ("host", "port", "setting"),
    [
        ("192.0.2.20?sslmode=disable", "5432", "KEYSTONE_POSTGRES_HOST"),
        ("192.0.2.20,192.0.2.21", "5432", "KEYSTONE_POSTGRES_HOST"),
        ("192.0.2.20", "65536", "KEYSTONE_POSTGRES_PORT"),
    ],
)
def test_aio_external_postgres_rejects_unsafe_endpoint(aio_run, host, port, setting):
    run, config_path = aio_run
    result = run(
        KEYSTONE_POSTGRES_HOST=host,
        KEYSTONE_POSTGRES_PORT=port,
        KEYSTONE_POSTGRES_PASSWORD=TEST_PG_PASSWORD,
    )
    assert result.returncode != 0
    assert f"ERROR: {setting}: " in result.stderr
    assert " probe " not in config_path.with_name("argv.log").read_text()
    assert not config_path.exists()


@pytest.mark.parametrize(
    ("tls", "failure", "message"),
    [
        ("unavailable", "", "needs TLS 1.2 or newer"),
        ("ready", "role", "could not rotate"),
        ("ready", "extensions", "vector, pg_trgm and intarray"),
    ],
)
def test_aio_external_postgres_exits_when_a_requirement_fails(aio_run, tls, failure, message):
    run, config_path = aio_run
    result = run(
        KEYSTONE_POSTGRES_HOST="192.0.2.20",
        KEYSTONE_POSTGRES_PASSWORD=TEST_PG_PASSWORD,
        TEST_PG_TLS=tls,
        TEST_PG_FAIL=failure,
    )
    assert result.returncode != 0
    assert "ERROR:" in result.stderr
    assert message in result.stderr
    assert TEST_PG_PASSWORD not in result.stdout + result.stderr
    assert not config_path.exists()
    assert not config_path.with_name("forwarder.log").exists()


def test_aio_external_postgres_starts_after_bounded_retry(aio_run):
    run, config_path = aio_run
    result = run(
        KEYSTONE_POSTGRES_HOST="192.0.2.20",
        KEYSTONE_POSTGRES_PASSWORD=TEST_PG_PASSWORD,
        PGDATA=str(config_path.with_name("unused-postgres")),
        TEST_PG_TLS="unreachable",
    )
    assert result.returncode == 0, result.stderr
    assert "External PostgreSQL is not accepting connections after 10 attempts" in result.stderr
    args = config_path.with_name("argv.log").read_text()
    assert args.count("Ready probe") == 10
    assert "TLS probe" not in args
    assert "psql " not in args
    assert "pg_forward" in args
    assert not config_path.with_name("unused-postgres").exists()



def test_external_postgres_check_waits_for_a_server_that_is_starting(monkeypatch):
    # PostgreSQL completes TLS while still rejecting sessions during startup.
    accepting = iter([False, False, True])
    calls = []
    monkeypatch.setattr(doctor, "_postgres_accepting", lambda *_: calls.append("ready") or next(accepting))
    monkeypatch.setattr(doctor, "_postgres_tls", lambda *_: True)
    monkeypatch.setattr(doctor, "_postgres_permissions", lambda *_: calls.append("permissions") or (True, True))
    monkeypatch.setattr(doctor.time, "sleep", lambda _: None)
    doctor.check_external_postgres("postgresql://keystone@192.0.2.20:5432/postgres?sslmode=require")
    assert calls == ["ready", "ready", "ready", "permissions"]


def test_doctor_checks_the_external_postgres_server(tmp_path, monkeypatch):
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump({
        "state_dir": str(tmp_path / "state"),
        "controller": {"host": "192.0.2.10"},
        "device": {
            "sync_postgres_password": True,
            "discovery_enabled": False,
            "postgres_admin_url": "postgresql:///postgres?host=/run/postgresql",
        },
        "embeddings": {"enabled": False},
        "vision": {"provider": "disabled"},
        "web": {"enabled": False},
    }))
    monkeypatch.setenv("KEYSTONE_POSTGRES_HOST", "postgres.example.invalid")
    monkeypatch.setenv("KEYSTONE_POSTGRES_PASSWORD", TEST_PG_PASSWORD)
    monkeypatch.setenv("KEYSTONE_CONTROLLER_HOST", "192.0.2.10")
    for var in ("PGPASSWORD", "KEYSTONE_POSTGRES_USER", "KEYSTONE_POSTGRES_PORT"):
        monkeypatch.setenv(var, "")  # Restored on teardown, including PGPASSWORD set by doctor.
        monkeypatch.delenv(var)
    seen = {}

    def checks(cfg, _psql):
        seen.update(url=cfg.device.postgres_admin_url, password=os.environ.get("PGPASSWORD"))
        return True, True, True

    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(doctor, "_postgres_checks", checks)
    monkeypatch.setattr(doctor, "_probe_process", lambda *_a, **_kw: "ok")
    monkeypatch.setattr(doctor, "_tcp_open", lambda *_a: True)
    monkeypatch.setattr(doctor, "_listener", lambda *_a: None)
    doctor.command(str(cfg_path))
    assert seen == {
        "url": "postgresql://keystone@postgres.example.invalid:5432/postgres?sslmode=require",
        "password": TEST_PG_PASSWORD,
    }

def test_postgres_setup_sql_is_shared_and_safe_to_rerun():
    sql = POSTGRES_SETUP.read_text()
    statements = "\n".join(line for line in sql.splitlines() if not line.startswith("--"))
    assert "PASSWORD" not in statements.upper()
    assert 'GRANT "unifi-protect" TO keystone WITH ADMIN TRUE, INHERIT FALSE, SET FALSE;' in statements
    assert statements.count("WHERE NOT EXISTS") == 3  # Two roles and the database
    assert statements.count("CREATE EXTENSION IF NOT EXISTS") == 3
    assert "COPY docker/init-protect-db.sql " in (ROOT / "docker/Dockerfile.aio").read_text()
    assert "COPY docker/init-protect-db.sql " in (ROOT / "docker/Dockerfile.postgres").read_text()


@pytest.mark.parametrize(
    ("has_dri", "has_kfd", "groups"),
    [
        (False, False, "--init-groups"),
        (True, False, "--groups=78,107,109,10001"),
        (False, True, "--groups=78,107,110,10001"),
        (True, True, "--groups=78,107,109,110,10001"),
    ],
)
def test_aio_keystone_supplementary_groups(aio_start, has_dri, has_kfd, groups):
    start, config_path = aio_start
    if has_dri:
        dri = config_path.parent / "dri"
        dri.mkdir()
        (dri / "renderD129").touch()  # A regular file should never supply a group.
        for name in ("renderD128", "card0", "card1"):
            (dri / name).symlink_to("/dev/null")
    if has_kfd:
        (config_path.parent / "kfd").symlink_to("/dev/null")

    start()

    assert (config_path.parent / "setpriv.log").read_text().splitlines() == [
        "--reuid=keystone",
        "--regid=keystone",
        groups,
    ]


@pytest.mark.parametrize("provider", [None, "", "ollama"])
def test_aio_enables_ollama_after_adding_url(aio_start, provider):
    start, config_path = aio_start
    env = (
        {}
        if provider is None
        else {
            "KEYSTONE_VISION_PROVIDER": provider,
            "KEYSTONE_VISION_BASE_URL": "",
        }
    )
    assert not start(**env)["enabled"]
    assert config_path.read_bytes() == EXAMPLE_CONFIG.read_bytes()

    vision = start(**(env | {"KEYSTONE_VISION_BASE_URL": VISION_URL}))
    assert vision["enabled"]
    assert vision["provider"] == "ollama"
    assert vision["base_url"] == VISION_URL
    assert config_path.read_bytes() == EXAMPLE_CONFIG.read_bytes()


@pytest.mark.parametrize(
    ("provider", "url", "expected_url"),
    [
        ("openai-compatible", VISION_URL, VISION_URL),
        ("openai", "", "https://api.openai.com"),
        ("anthropic", "", "https://api.anthropic.com"),
        ("openai", VISION_URL, VISION_URL),
        ("anthropic", VISION_URL, VISION_URL),
    ],
)
def test_aio_configures_non_ollama_provider(aio_start, provider, url, expected_url):
    start, _ = aio_start
    vision = start(
        KEYSTONE_VISION_PROVIDER=provider,
        KEYSTONE_VISION_BASE_URL=url,
        KEYSTONE_VISION_API_KEY="test-api-key",
        KEYSTONE_VISION_MODEL="test-vision-model",
    )
    assert vision["enabled"]
    assert vision["provider"] == provider
    assert vision["base_url"] == expected_url
    assert vision["api_key"] == "test-api-key"
    assert vision["model"] == "test-vision-model"


@pytest.mark.parametrize(("provider", "url"), [("openai-compatible", ""), ("disabled", VISION_URL)])
def test_aio_disables_vision_without_usable_provider(aio_start, provider, url):
    start, _ = aio_start
    vision = start(KEYSTONE_VISION_PROVIDER=provider, KEYSTONE_VISION_BASE_URL=url)
    assert not vision["enabled"]


@pytest.mark.parametrize("env", [{}, {"KEYSTONE_VISION_PROVIDER": ""}])
@pytest.mark.parametrize(
    ("edits", "provider", "enabled"),
    [
        ({"base_url": VISION_URL}, "ollama", True),
        ({"provider": "disabled"}, "disabled", False),
        ({"provider": "openai-compatible", "base_url": VISION_URL}, "openai-compatible", True),
    ],
)
def test_aio_preserves_manual_config(aio_start, env, edits, provider, enabled):
    start, config_path = aio_start
    assert not start()["enabled"]
    config = yaml.safe_load(config_path.read_text())
    config["vision"].update(edits)
    contents = yaml.safe_dump(config)
    config_path.write_text(contents)

    vision = start(**env)
    assert vision["enabled"] == enabled
    assert vision["provider"] == provider
    assert vision["base_url"] == config["vision"]["base_url"]
    assert config_path.read_text() == contents


@pytest.mark.parametrize(
    ("yaml_provider", "expected_enabled", "expected_url"),
    [
        ("openai", True, "https://api.openai.com"),
        ("anthropic", True, "https://api.anthropic.com"),
        ("openai-compatible", False, "http://192.0.2.20:11434"),
    ],
)
def test_aio_handles_yaml_provider_with_example_url(
    aio_start, yaml_provider, expected_enabled, expected_url
):
    start, config_path = aio_start
    assert not start()["enabled"]
    config = yaml.safe_load(config_path.read_text())
    config["vision"]["provider"] = yaml_provider
    config_path.write_text(yaml.safe_dump(config))

    vision = start(KEYSTONE_VISION_PROVIDER="", KEYSTONE_VISION_BASE_URL="")
    assert vision["enabled"] == expected_enabled
    assert vision["base_url"] == expected_url


@pytest.mark.parametrize("provider", ["openai-compatible", "openai", "anthropic"])
def test_aio_uses_yaml_url_with_explicit_provider(aio_start, provider):
    start, config_path = aio_start
    config_path.write_text(yaml.safe_dump({"vision": {"base_url": VISION_URL}}))

    vision = start(KEYSTONE_VISION_PROVIDER=provider, KEYSTONE_VISION_BASE_URL="")
    assert vision["enabled"]
    assert vision["provider"] == provider
    assert vision["base_url"] == VISION_URL

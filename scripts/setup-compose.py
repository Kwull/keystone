"""Prepare the local files used by docker-compose.yml on a Linux Docker host.

Works either inside a cloned repository (scripts/setup-compose.py) or standalone
in an empty directory without cloning. When config.example.yaml or a Compose
file is not present locally, it downloads them from GitHub (override the branch
or tag with KEYSTONE_REF).

For non-interactive setup, set KEYSTONE_CONTROLLER_IP and either
KEYSTONE_VISION_PROVIDER or KEYSTONE_VISION_BASE_URL (empty disables event
descriptions), plus optional KEYSTONE_VISION_MODEL, KEYSTONE_VISION_API_KEY,
KEYSTONE_STT_ENABLED, KEYSTONE_LPR_ENABLED, KEYSTONE_ENHANCE_ENABLED,
KEYSTONE_FACES_ENABLED, KEYSTONE_AIPORT_ENABLED, and KEYSTONE_WEB_BIND_HOST.
"""

from __future__ import annotations

import getpass
import ipaddress
import json
import os
import re
import secrets
import stat
import subprocess
import sys
import urllib.request
from collections.abc import Mapping
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import NamedTuple

KEYSTONE_ID = "10001"  # UID and GID of the keystone user in the image
DRI_DIR = Path("/dev/dri")
RAW_BASE_URL = "https://raw.githubusercontent.com/Kwull/keystone"
COMPOSE_FILENAMES = ("docker-compose.yml", "docker-compose.yaml", "compose.yml", "compose.yaml")

VISION_PROVIDERS = ("ollama", "openai-compatible", "openai", "anthropic", "disabled")
CLOUD_BASE_URLS = {
    "openai": "https://api.openai.com/v1",
    "anthropic": "https://api.anthropic.com/v1",
}
DEFAULT_MODELS = {
    "ollama": "qwen3.5:9b",
    "openai": "gpt-4o-mini",
    "anthropic": "claude-haiku-4-5",
}
OPTIONAL_FEATURES = (
    (
        "stt",
        "KEYSTONE_STT_ENABLED",
        True,
        "Speech-to-Text event transcripts (local Whisper, ~0.3 GB RAM; transcribes camera mic audio)",
    ),
    (
        "lpr",
        "KEYSTONE_LPR_ENABLED",
        True,
        "License plate recognition (local OCR, ~0.15 GB RAM; adds plates to Known Vehicles)",
    ),
    (
        "enhance",
        "KEYSTONE_ENHANCE_ENABLED",
        True,
        "Enhance Face (GFPGAN; loads only when you click Enhance in Protect)",
    ),
    (
        "faces",
        "KEYSTONE_FACES_ENABLED",
        False,
        "Face recognition (InsightFace weights — non-commercial research license; ~0.4 GB RAM; check local biometric laws)",
    ),
    (
        "aiport",
        "KEYSTONE_AIPORT_ENABLED",
        False,
        "Virtual AI Port for third-party ONVIF / Scrypted / legacy UniFi cameras (binds port 443)",
    ),
)


class VisionChoice(NamedTuple):
    provider: str
    base_url: str | None = None
    model: str | None = None
    api_key: str | None = None


def resolve_target_dir() -> Path:
    script = globals().get("__file__")
    if script:
        script_path = Path(script).resolve()
        if (
            script_path.parent.name == "scripts"
            and (script_path.parents[1] / "config.example.yaml").is_file()
        ):
            return script_path.parents[1]
    return Path.cwd().resolve()


REPO = resolve_target_dir()


def github_ref() -> str:
    ref = os.environ.get("KEYSTONE_REF", "main").strip() or "main"
    if (
        not re.fullmatch(r"[A-Za-z0-9._-]+(?:/[A-Za-z0-9._-]+)*", ref)
        or ".." in ref.split("/")
    ):
        raise SystemExit(f"Invalid KEYSTONE_REF: {ref!r}")
    return ref


def fetch_repo_file(rel_path: str) -> str:
    base = (os.environ.get("KEYSTONE_RAW_BASE_URL", RAW_BASE_URL).strip() or RAW_BASE_URL).rstrip("/")
    if not base.startswith(("https://", "http://")):
        raise SystemExit(f"Invalid KEYSTONE_RAW_BASE_URL: {base!r}")
    url = f"{base}/{github_ref()}/{rel_path}"
    request = urllib.request.Request(url, headers={"User-Agent": "keystone-setup-compose"})
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return response.read().decode("utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        raise SystemExit(f"Could not download {rel_path} from {url}: {exc}") from exc


def create_file(path: Path, contents: str, *, mode: int = 0o600) -> None:
    # Publish a complete file atomically. An existing file always wins.
    with NamedTemporaryFile(mode="w", dir=path.parent, encoding="utf-8") as temp:
        temp.write(contents)
        temp.flush()
        if mode != 0o600:
            os.chmod(temp.name, mode)
        try:
            os.link(temp.name, path)
        except FileExistsError:
            pass


def parse_env(text: str) -> dict[str, str]:
    values = {}
    for line in text.splitlines():
        stripped = line.lstrip()
        if not stripped or stripped.startswith("#"):
            continue
        key, sep, value = stripped.partition("=")
        if sep:
            name = key.strip()
            if name.startswith("export") and len(name) > 6 and name[6].isspace():
                name = name[6:].lstrip()
            if name:
                values[name] = value.strip().strip("'\"")
    return values


def render_device_gid() -> int | None:
    for device in sorted(DRI_DIR.glob("renderD*")):
        try:
            info = device.stat()
        except OSError:
            continue
        if stat.S_ISCHR(info.st_mode):
            return info.st_gid
    return None


def yaml_quote(value: str) -> str:
    # JSON quoting plus YAML's escapes for non-ASCII characters, without a PyYAML dependency.
    encoded = json.dumps(value, ensure_ascii=False).encode("ascii", "backslashreplace").decode("ascii")
    return encoded.replace("\x7f", r"\x7f")


def set_yaml_field(
    contents: str, section: str, field: str, value: str, *, insert_if_missing: bool = False
) -> str:
    pattern = rf"(?m)^({section}:\n(?:  .*\n)*?  {field}:) .+$"
    updated, count = re.subn(pattern, lambda m: f"{m[1]} {value}", contents)
    if count == 1:
        return updated
    if insert_if_missing:
        commented = rf"(?m)^({section}:\n(?:  .*\n)*?)  # {field}:.*$"
        updated, count = re.subn(commented, lambda m: f"{m[1]}  {field}: {value}", contents)
        if count == 1:
            return updated
        inserted = rf"(?m)^({section}:\n)"
        updated, count = re.subn(inserted, lambda m: f"{m[1]}  {field}: {value}\n", contents)
        if count == 1:
            return updated
    raise SystemExit(f"Could not find {section}.{field} in config.example.yaml.")


def get_yaml_field(contents: str, section: str, field: str) -> str | None:
    match = re.search(rf"(?m)^{section}:\n(?:  .*\n)*?  {field}:[ \t]+(.+?)(?:[ \t]+#.*)?$", contents)
    if not match:
        return None
    raw = match.group(1).strip()
    if len(raw) >= 2 and raw[0] == '"' and raw[-1] == '"':
        try:
            decoded = json.loads(raw)
        except ValueError:
            return raw
        if isinstance(decoded, str):
            return decoded
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        return raw[1:-1].replace("''", "'")
    return raw


def parse_bool_env(name: str, raw: str) -> bool:
    cleaned = raw.strip().lower()
    if cleaned in {"1", "true", "yes", "on", "y"}:
        return True
    if cleaned in {"0", "false", "no", "off", "n"}:
        return False
    raise SystemExit(f"Invalid boolean for {name}: {raw!r} (expected true or false).")


def _validate_url(url: str) -> str:
    if not url.startswith(("http://", "https://")):
        raise SystemExit("The vision server URL must start with http:// or https://.")
    return url


def _prompt_line(prompt: str, *, secret: bool = False) -> tuple[str, bool]:
    try:
        raw = getpass.getpass(prompt) if secret and sys.stdin.isatty() else input(prompt)
    except EOFError:
        return "", True
    return raw.strip(), False


def prompt_yes_no(label: str, *, default: bool) -> bool:
    hint = "Y/n" if default else "y/N"
    while True:
        raw, eof = _prompt_line(f"  {label} [{hint}]: ")
        if eof or not raw:
            return default
        lower = raw.lower()
        if lower in {"y", "yes"}:
            return True
        if lower in {"n", "no"}:
            return False
        print("  Please enter y or n.")


def controller_address(env: Mapping[str, str]) -> ipaddress.IPv4Address:
    # Reuse the value from an earlier setup if only config.yaml is missing.
    try:
        return ipaddress.IPv4Address(env.get("KEYSTONE_CONTROLLER_IP", ""))
    except ValueError:
        pass  # Unset, or a custom pg_hba allowlist with several IPs or CIDRs.
    try:
        return ipaddress.IPv4Address(input("UniFi Protect controller IPv4 address: ").strip())
    except (EOFError, ValueError) as exc:
        raise SystemExit("Enter a single IPv4 address for LAN discovery.") from exc


def _has_vision_env(environ: Mapping[str, str]) -> bool:
    return any(
        key in environ
        for key in ("KEYSTONE_VISION_PROVIDER", "KEYSTONE_VISION_BASE_URL", "KEYSTONE_OLLAMA_URL")
    )


def resolve_vision(environ: Mapping[str, str]) -> tuple[VisionChoice, bool]:
    if _has_vision_env(environ):
        raw_provider = environ.get("KEYSTONE_VISION_PROVIDER", "").strip().lower()
        # Only fall back to legacy KEYSTONE_OLLAMA_URL when using Ollama (or default provider),
        # never for cloud/OpenAI-compatible providers so cloud keys can't leak to an Ollama URL.
        if raw_provider in {"", "ollama"}:
            raw_url = environ.get("KEYSTONE_VISION_BASE_URL", environ.get("KEYSTONE_OLLAMA_URL"))
        else:
            raw_url = environ.get("KEYSTONE_VISION_BASE_URL")
        url = raw_url.strip() if raw_url is not None else ""
        model = environ.get("KEYSTONE_VISION_MODEL", "").strip()
        api_key = environ.get("KEYSTONE_VISION_API_KEY", "").strip() or None

        if raw_provider and raw_provider not in VISION_PROVIDERS:
            raise SystemExit(
                f"Invalid KEYSTONE_VISION_PROVIDER: {raw_provider!r} "
                f"(expected one of {', '.join(VISION_PROVIDERS)})."
            )
        if raw_provider == "disabled":
            return VisionChoice(provider="disabled"), False
        if raw_provider in CLOUD_BASE_URLS:
            if not api_key:
                raise SystemExit(
                    f"KEYSTONE_VISION_API_KEY is required when KEYSTONE_VISION_PROVIDER is {raw_provider!r}."
                )
            resolved_url = _validate_url(url) if url else CLOUD_BASE_URLS[raw_provider]
            return (
                VisionChoice(
                    provider=raw_provider,
                    base_url=resolved_url,
                    model=model or DEFAULT_MODELS[raw_provider],
                    api_key=api_key,
                ),
                False,
            )
        if not url:
            return VisionChoice(provider="disabled"), False
        _validate_url(url)
        return (
            VisionChoice(
                provider=raw_provider or "ollama",
                base_url=url,
                model=model or None,
                api_key=api_key,
            ),
            False,
        )

    print("\nEvent descriptions (AI Summary in Protect) need a vision model:")
    print("  1) Ollama (local/LAN server)")
    print("  2) OpenAI-compatible (LM Studio, oMLX, llama.cpp, vLLM)")
    print("  3) OpenAI API (cloud)")
    print("  4) Anthropic API (cloud)")
    print("  5) Skip for now (Find Anything search still works without descriptions)")
    choice, eof = _prompt_line("Vision provider [1-5, default 1]: ")
    if eof:
        return VisionChoice(provider="disabled"), True

    # Allow pasting an Ollama URL directly at the provider prompt.
    if choice.startswith(("http://", "https://")):
        url = _validate_url(choice)
        model, eof = _prompt_line(f"  Vision model [{DEFAULT_MODELS['ollama']}]: ")
        return VisionChoice(provider="ollama", base_url=url, model=model or DEFAULT_MODELS["ollama"]), eof

    menu = {
        "": "ollama",
        "1": "ollama",
        "ollama": "ollama",
        "2": "openai-compatible",
        "openai-compatible": "openai-compatible",
        "3": "openai",
        "openai": "openai",
        "4": "anthropic",
        "anthropic": "anthropic",
        "5": "disabled",
        "skip": "disabled",
        "disabled": "disabled",
        "none": "disabled",
    }
    provider = menu.get(choice.lower())
    if provider is None:
        raise SystemExit("Enter 1-5 to choose a vision provider (or 5 to skip descriptions).")
    if provider == "disabled":
        return VisionChoice(provider="disabled"), False

    if provider == "ollama":
        url, eof = _prompt_line(
            "  Ollama URL (e.g. http://192.0.2.20:11434; Enter to skip descriptions): "
        )
        if eof or not url:
            return VisionChoice(provider="disabled"), eof
        _validate_url(url)
        model, eof = _prompt_line(f"  Vision model [{DEFAULT_MODELS['ollama']}]: ")
        return VisionChoice(provider="ollama", base_url=url, model=model or DEFAULT_MODELS["ollama"]), eof

    if provider == "openai-compatible":
        url, eof = _prompt_line(
            "  Server base URL (e.g. http://192.0.2.20:1234/v1; Enter to skip descriptions): "
        )
        if eof or not url:
            return VisionChoice(provider="disabled"), eof
        _validate_url(url)
        model, eof = _prompt_line("  Model ID served by your server: ")
        if not model:
            raise SystemExit("Enter the model ID served by your OpenAI-compatible server.")
        api_key, eof = _prompt_line("  API key (Enter if not required): ", secret=True)
        return (
            VisionChoice(provider="openai-compatible", base_url=url, model=model, api_key=api_key or None),
            eof,
        )

    # Cloud APIs: openai or anthropic
    label = "OpenAI" if provider == "openai" else "Anthropic"
    api_key, eof = _prompt_line(f"  {label} API key (Enter to skip descriptions): ", secret=True)
    if eof or not api_key:
        return VisionChoice(provider="disabled"), eof
    default_model = DEFAULT_MODELS[provider]
    model, eof = _prompt_line(f"  {label} model [{default_model}]: ")
    return (
        VisionChoice(
            provider=provider,
            base_url=CLOUD_BASE_URLS[provider],
            model=model or default_model,
            api_key=api_key,
        ),
        eof,
    )


def resolve_features(environ: Mapping[str, str], *, interactive: bool) -> dict[str, bool]:
    features: dict[str, bool] = {}
    printed_header = False
    for section, env_name, default_interactive, label in OPTIONAL_FEATURES:
        raw = environ.get(env_name)
        if raw is not None and raw.strip() != "":
            features[section] = parse_bool_env(env_name, raw)
        elif interactive:
            if not printed_header:
                print("\nOptional features (run locally on CPU; change anytime in config.yaml):")
                printed_header = True
            features[section] = prompt_yes_no(label, default=default_interactive)
        else:
            features[section] = False
    return features


def resolve_web_bind_host(environ: Mapping[str, str], *, interactive: bool) -> str:
    raw = environ.get("KEYSTONE_WEB_BIND_HOST")
    if raw is not None and raw.strip() != "":
        candidate = raw.strip()
        try:
            return str(ipaddress.ip_address(candidate))
        except ValueError as exc:
            raise SystemExit(
                f"Invalid KEYSTONE_WEB_BIND_HOST: {raw!r} (expected an IP address such as 127.0.0.1 or 0.0.0.0)."
            ) from exc
    if interactive:
        expose = prompt_yes_no(
            "Expose status dashboard on LAN (0.0.0.0:8088; no login, shows recent events)",
            default=False,
        )
        return "0.0.0.0" if expose else "127.0.0.1"
    return "127.0.0.1"


def docker_compose_cmd(
    environ: Mapping[str, str] | None = None,
    *,
    euid: int | None = None,
    docker_sock: Path = Path("/var/run/docker.sock"),
    docker_config: Path | None = None,
) -> str:
    env = os.environ if environ is None else environ
    uid = os.geteuid() if euid is None else euid
    if uid == 0 or env.get("DOCKER_HOST") or env.get("DOCKER_CONTEXT"):
        return "docker compose"
    config_path = docker_config
    if config_path is None:
        config_dir = Path(env["DOCKER_CONFIG"]) if env.get("DOCKER_CONFIG") else Path.home() / ".docker"
        config_path = config_dir / "config.json"
    try:
        data = json.loads(config_path.read_text(encoding="utf-8"))
        ctx = data.get("currentContext") if isinstance(data, dict) else None
        if isinstance(ctx, str) and ctx.strip() and ctx.strip() != "default":
            return "docker compose"
    except (OSError, ValueError):
        pass
    try:
        if docker_sock.is_socket() and not os.access(docker_sock, os.R_OK | os.W_OK):
            return "sudo docker compose"
    except OSError:
        pass
    return "docker compose"


def tcp_port_in_use(
    port: int,
    *,
    proc_files: tuple[Path, ...] = (Path("/proc/net/tcp"), Path("/proc/net/tcp6")),
) -> bool:
    """Non-destructively check Linux /proc/net/tcp* for any listening socket on ``port``."""
    target_hex = f"{port:04X}"
    for proc_file in proc_files:
        try:
            lines = proc_file.read_text(encoding="ascii").splitlines()[1:]
        except OSError:
            continue
        for line in lines:
            parts = line.split()
            if len(parts) < 4 or parts[3].upper() != "0A":
                continue
            _, _, hex_port = parts[1].rpartition(":")
            if hex_port.upper() == target_hex:
                return True
    return False


def render_config(
    template: str,
    controller: ipaddress.IPv4Address,
    vision: VisionChoice,
    features: Mapping[str, bool],
    *,
    web_bind_host: str = "127.0.0.1",
) -> str:
    contents = set_yaml_field(template, "controller", "host", f'"{controller}"')
    contents = set_yaml_field(contents, "vision", "provider", vision.provider)
    if vision.base_url:
        contents = set_yaml_field(contents, "vision", "base_url", yaml_quote(vision.base_url))
    if vision.model:
        contents = set_yaml_field(contents, "vision", "model", yaml_quote(vision.model))
    if vision.api_key:
        contents = set_yaml_field(
            contents, "vision", "api_key", yaml_quote(vision.api_key), insert_if_missing=True
        )
    for section, enabled in features.items():
        contents = set_yaml_field(contents, section, "enabled", "true" if enabled else "false")
    bind_yaml = yaml_quote(web_bind_host) if ":" in web_bind_host else web_bind_host
    if re.search(r"(?m)^web:\n", contents):
        contents = set_yaml_field(contents, "web", "bind_host", bind_yaml, insert_if_missing=True)
    elif web_bind_host != "127.0.0.1":
        separator = "" if contents.endswith("\n") else "\n"
        contents = f"{contents}{separator}\nweb:\n  bind_host: {bind_yaml}\n"
    return contents


def print_summary(
    vision: VisionChoice,
    features: Mapping[str, bool],
    *,
    written_model: str | None = None,
    web_bind_host: str = "127.0.0.1",
    web_port: str = "8088",
    compose_cmd: str = "docker compose",
    warn_aiport_port_conflict: bool = False,
) -> None:
    vision_on = vision.provider != "disabled"
    vision_model = vision.model or written_model or DEFAULT_MODELS.get(vision.provider, "qwen3.5:9b")
    rows = (
        (True, "Find Anything search", "CLIP on CPU", ""),
        (
            vision_on,
            "Event descriptions",
            f"{vision.provider} / {vision_model}",
            "off — set vision.provider, base_url, and model in config.yaml",
        ),
        (
            bool(features.get("stt")),
            "Speech-to-Text transcripts",
            "local Whisper; transcribes camera mic audio",
            "off — set stt.enabled: true in config.yaml",
        ),
        (
            bool(features.get("lpr")),
            "License plate recognition",
            "local OCR",
            "off — set lpr.enabled: true in config.yaml",
        ),
        (
            bool(features.get("enhance")),
            "Enhance Face",
            "GFPGAN; loads on demand",
            "off — set enhance.enabled: true in config.yaml",
        ),
        (
            bool(features.get("faces")),
            "Face recognition",
            "InsightFace; feeds Protect Faces",
            "off — set faces.enabled: true in config.yaml",
        ),
        (
            bool(features.get("aiport")),
            "Virtual AI Port",
            "for ONVIF / Scrypted / legacy UniFi cameras",
            "off — set aiport.enabled: true in config.yaml",
        ),
    )
    print("\nWhat's enabled (edit config.yaml anytime):")
    for enabled, name, on_note, off_note in rows:
        mark = "✓" if enabled else "✗"
        note = on_note if enabled else off_note
        print(f"  {mark} {name:<28}({note})")

    if warn_aiport_port_conflict:
        print("\nWarning: TCP port 443 is already in use on this host.")
        print("  UniFi Protect hardcodes port 443 for AI Port adoption (changing aiport.mgmt_port")
        print("  alone will fail adoption). Move the conflicting service off 443 (e.g. TrueNAS Web UI")
        print("  HTTPS port -> 9443, leaving HTTP->HTTPS redirect off if you run HTTP apps), or run")
        print("  Keystone on a dedicated LAN IP (macvlan) before starting.")

    intel = ["Basic Object Recognition"]
    if vision_on:
        intel.append("AI Summary")
    if features.get("stt"):
        intel.append("Speech-to-Text")

    print("\nNext steps:")
    print(f"  1. Start Keystone: {compose_cmd} up -d")
    print('  2. In UniFi Protect → UniFi Devices, adopt the AI Key "keystone" (ubnt / ubnt).')
    if features.get("aiport"):
        print("     Also adopt the AI Port and pair your ONVIF / legacy UniFi cameras to it.")
    print(f"  3. In Protect → Settings → Intelligence, enable: {', '.join(intel)}.")
    if vision_on or features.get("stt"):
        print(
            "     (On Protect 7.4+, these live inside Basic Understanding — toggle it Off then On "
            "and click Apply Changes, or switch to Selected Only to pick features per camera.)"
        )
    else:
        print("     (On Protect 7.4+, this lives inside Basic Understanding → Object Indexing.)")
    if not vision_on:
        print(
            "     (Event descriptions are disabled until you configure vision.* in config.yaml and enable AI Summary.)"
        )
    step = 4
    legacy = [
        label
        for key, label in (("faces", "Face Recognition"), ("lpr", "License Plate Recognition"))
        if features.get(key)
    ]
    if legacy:
        print(f"  {step}. On G4/G5 cameras, enable Legacy Camera Enhancement → {' and '.join(legacy)}.")
        step += 1
    host_disp = f"[{web_bind_host}]" if ":" in web_bind_host else web_bind_host
    if web_bind_host in {"127.0.0.1", "::1"}:
        print(f"  {step}. Status dashboard: http://{host_disp}:{web_port} (SSH tunnel on a headless host).")
    elif web_bind_host in {"0.0.0.0", "::"}:
        print(f"  {step}. Status dashboard: http://<host-ip>:{web_port} (exposed on LAN without login).")
    else:
        print(f"  {step}. Status dashboard: http://{host_disp}:{web_port} (no login).")


def main(target: Path | None = None) -> None:
    work_dir = target if target is not None else REPO
    env_file = work_dir / ".env"
    config = work_dir / "config.yaml"
    state = work_dir / "state"
    for path in (env_file, config, state):
        if path.is_symlink():
            raise SystemExit(f"Setup requires a regular local path for {path.name}.")
    if config.is_dir():
        raise SystemExit(
            "config.yaml is a directory, which Docker creates if Compose starts before setup. "
            "Remove it with 'sudo rmdir config.yaml' and rerun setup."
        )
    if not env_file.exists() and (work_dir / "pgdata").exists():
        raise SystemExit("Existing pgdata found. Restore its .env with the original database password.")

    env_controller = "KEYSTONE_CONTROLLER_IP" in os.environ or env_file.exists()
    env_vision = _has_vision_env(os.environ)

    group_defaults = {"KEYSTONE_CONFIG_GID": str(os.getgid() or KEYSTONE_ID)}
    render_gid = render_device_gid()
    if render_gid is not None:
        group_defaults["KEYSTONE_RENDER_GID"] = str(render_gid)
    if not env_file.exists():
        if config.exists():
            print("Use the controller.host address from your existing config.yaml.")
        group_settings = "".join(f"{key}={value}\n" for key, value in group_defaults.items())
        create_file(
            env_file,
            f"KEYSTONE_CONTROLLER_IP={controller_address(os.environ)}\n"
            f"KEYSTONE_PG_ADMIN_PASSWORD={secrets.token_hex(32)}\n"
            f"{group_settings}",
        )
    env_text = env_file.read_text(encoding="utf-8")
    env = parse_env(env_text)
    missing_groups = {key: value for key, value in group_defaults.items() if key not in env}
    if missing_groups:
        separator = "\n" if env_text and not env_text.endswith("\n") else ""
        with env_file.open("a", encoding="utf-8") as f:
            f.write(separator + "".join(f"{key}={value}\n" for key, value in missing_groups.items()))
        env.update(missing_groups)

    created: tuple[VisionChoice, dict[str, bool], str | None, str, str] | None = None
    if not config.exists():
        example_path = work_dir / "config.example.yaml"
        if example_path.is_file():
            template = example_path.read_text(encoding="utf-8")
        else:
            template = fetch_repo_file("config.example.yaml")
        controller = controller_address(env)
        vision, saw_eof = resolve_vision(os.environ)
        # Skip interactive feature prompts when controller and vision came from env or stdin hit EOF.
        interactive = not saw_eof and not (env_controller and env_vision)
        features = resolve_features(os.environ, interactive=interactive)
        web_bind_host = resolve_web_bind_host(os.environ, interactive=interactive)
        contents = render_config(
            template, controller, vision, features, web_bind_host=web_bind_host
        )
        written_model = get_yaml_field(contents, "vision", "model")
        web_port = get_yaml_field(contents, "web", "port") or "8088"
        create_file(config, contents)
        created = (vision, features, written_model, web_bind_host, web_port)

    compose_file = work_dir / "docker-compose.yml"
    if not any((work_dir / name).is_file() for name in COMPOSE_FILENAMES):
        if compose_file.is_symlink() or compose_file.exists():
            raise SystemExit(f"Setup requires a regular local path for {compose_file.name}.")
        create_file(compose_file, fetch_repo_file("docker-compose.yml"), mode=0o644)

    # The operator edits the config and Keystone reads it. Keystone owns state.
    privileged = [] if os.geteuid() == 0 else ["sudo"]
    env_file.chmod(0o600)
    subprocess.run(
        [*privileged, "install", "-d", "-m", "0700", "-o", KEYSTONE_ID, "-g", KEYSTONE_ID, state],
        check=True,
    )
    subprocess.run([*privileged, "chgrp", env["KEYSTONE_CONFIG_GID"], config], check=True)
    subprocess.run([*privileged, "chmod", "0640", config], check=True)
    compose_cmd = docker_compose_cmd(os.environ)
    if created is not None:
        vision, features, written_model, web_bind_host, web_port = created
        print_summary(
            vision,
            features,
            written_model=written_model,
            web_bind_host=web_bind_host,
            web_port=web_port,
            compose_cmd=compose_cmd,
            warn_aiport_port_conflict=bool(features.get("aiport")) and tcp_port_in_use(443),
        )
    else:
        print(f"Existing config.yaml kept. Run {compose_cmd} up -d to start Keystone.")


if __name__ == "__main__":
    main()

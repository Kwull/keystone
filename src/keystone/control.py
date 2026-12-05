"""AI Key device state, HTTPS management server, and outbound UCP4 control WebSocket.

Portions adapted from Olli0103/unifi-protect-local-ai (Apache-2.0); modified for Keystone.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import shlex
import ssl
import sys
import time
from collections.abc import Awaitable, Callable, Coroutine
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit, urlunsplit

import aiohttp
from aiohttp import web

from .auth import (
    AuthRateLimiter,
    hash_password_sync,
    is_controller_peer,
    matches_controller_hosts,
    postgres_scram_verifier,
    resolve_controller_ips,
    verify_credential_sync,
)
from .config import Config, generate_unicast_mac, normalize_mac
from .homebrew import resolve_tool
from .macos_metrics import memory_percent
from .tls import PinnedTCPConnector
from .ucp4 import (
    MAX_RECORD_BYTES,
    UCP4Error,
    decode_message,
    make_request,
    make_response,
    now_ms,
)

LOG = logging.getLogger(__name__)

_QUEUE_FIELDS = (
    "UI_AUDIO_RAM",
    "UI_AUTO_FACE_ENHANCE",
    "UI_AUTO_RAM",
    "UI_AUTO_STT",
    "UI_MANUAL_FACE_ENHANCE",
    "UI_TASK_NUM",
)

_PROTECT_AI_SETTING_KEYS: tuple[tuple[str, str], ...] = (
    ("enableRAM", "ram"),
    ("enableSTT", "stt"),
    ("enableFaceRecognize", "faceRecognition"),
    ("enableLprRecognize", "lpr"),
    ("enableFaceEnhance", "faceEnhance"),
)

# Protect 7.3.74 runRetroactiveProcessing dispatches min(remaining, 50 * aiprocessors -
# UI_TASK_NUM) multipleImages jobs per batch and waits 10s whenever that budget is <= 0.
PROTECT_RETRO_BUDGET_PER_PROCESSOR = 50
_WS_HANDSHAKE_TIMEOUT_S = 15.0


def build_task_queue_info(counts: dict[str, int], *, retroactive_enabled: bool) -> dict[str, int]:
    """Answer getTaskQueueInfo from WorkerService.status() counters.

    UI_AUTO_RAM is the true backlog (queued + running). UI_TASK_NUM is what Protect subtracts
    from its retroactive budget, so with retroactive processing on it is raised until
    ``50 - UI_TASK_NUM`` equals the free retroactive slots: Protect's next batch then fits in
    the retroactive queue exactly instead of being rejected. While live jobs are waiting it
    reports the full budget, so Protect pauses the backfill (10s re-poll) until they drain.
    """
    backlog = int(counts.get("queued", 0)) + int(counts.get("active", 0))
    enhance = min(backlog, max(0, int(counts.get("enhance", 0))))
    stt = min(max(0, backlog - enhance), max(0, int(counts.get("stt", 0))))
    ram = max(0, backlog - enhance - stt)
    task_num = backlog
    if retroactive_enabled and "retroactiveCapacity" in counts:
        free = max(0, int(counts["retroactiveCapacity"]) - int(counts.get("retroactiveQueued", 0)))
        if int(counts.get("liveQueued", 0)) > 0:
            free = 0
        task_num = max(backlog, PROTECT_RETRO_BUDGET_PER_PROCESSOR - free)
    out = dict.fromkeys(_QUEUE_FIELDS, 0)
    out["UI_AUTO_RAM"] = ram
    out["UI_AUTO_FACE_ENHANCE"] = enhance
    out["UI_AUTO_STT"] = stt
    out["UI_TASK_NUM"] = task_num
    return out


class CommandError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


async def join_cancelled_task(task: asyncio.Task[Any]) -> None:
    """Await a canceled child task; re-raise only when the caller itself is cancelling."""
    try:
        await task
    except asyncio.CancelledError:
        current = asyncio.current_task()
        if current is not None and current.cancelling():
            raise


class DeviceStateStore:
    """Atomic JSON persistence for MAC identity, adoption status, and rotated credentials."""

    def __init__(self, state_dir: Path, configured_mac: str = "") -> None:
        self.path = state_dir / "device-state.json"
        self.state: dict[str, Any] = {}
        if self.path.is_file():
            self.state = json.loads(self.path.read_text(encoding="utf-8"))
        if configured_mac:
            self.state["mac"] = normalize_mac(configured_mac)
        elif not self.state.get("mac"):
            self.state["mac"] = generate_unicast_mac()
        self.save()

    @property
    def mac(self) -> str:
        return str(self.state["mac"]).upper()

    @property
    def adopted(self) -> bool:
        return bool(self.state.get("adopted", False))

    @property
    def timezone(self) -> str:
        return str(self.state.get("timezone") or "UTC")

    def clear_adoption(self) -> None:
        """Forget the controller link and rotated credential, keeping the device identity."""
        new_state = dict(self.state)
        new_state["adopted"] = False
        new_state.pop("management", None)
        new_state.pop("credential", None)
        new_state.pop("protectFaceRecognitionUpdatedAtMs", None)
        # Persist before publishing: a failed write must not leave RAM unadopted while disk
        # still holds the adopted identity.
        self._save_state(new_state)
        self.state = new_state

    def save(self) -> None:
        self._save_state(self.state)

    def _save_state(self, state: dict[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(state, handle, indent=2)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, self.path)


class ControlService:
    """Handles Protect adoption (/api/info, /api/adopt) and the WSS :7442 control socket."""

    def __init__(
        self,
        config: Config,
        store: DeviceStateStore,
        *,
        client_ssl_context: ssl.SSLContext,
        expected_fingerprint: str,
        job_handler: Callable[[dict[str, Any]], Awaitable[dict[str, Any]]],
        queue_status: Callable[[], dict[str, int]],
        on_adopted: Callable[[], Awaitable[None]] | None = None,
        on_reset: Callable[[], Awaitable[None]] | None = None,
        on_reset_notify: Callable[[], None] | None = None,
    ) -> None:
        self.config = config
        self.store = store
        self.client_ssl_context = client_ssl_context
        self.expected_fingerprint = expected_fingerprint
        self.job_handler = job_handler
        self.queue_status = queue_status
        self.on_adopted = on_adopted
        self.on_reset = on_reset
        self.on_reset_notify = on_reset_notify

        self._started_at = time.monotonic()
        self._lock = asyncio.Lock()
        self._wake = asyncio.Event()
        self._task: asyncio.Task[None] | None = None
        self._reset_cleanup_task: asyncio.Task[None] | None = None
        self._adoption_task: asyncio.Task[None] | None = None
        self._pg_sync_task: asyncio.Task[None] | None = None
        self._pending_pg_password: str | None = None
        self._auth_limiter = AuthRateLimiter()
        self._session: aiohttp.ClientSession | None = None
        self._ws: aiohttp.ClientWebSocketResponse | None = None
        self._time_sync_id: str | None = None
        self._time_sync_t0: int | None = None
        self._pending_token: str | None = None
        self._adoption_generation = 0
        self._state_epoch = 0
        self._resetting = False
        self._stopping = False
        self._reannounce = False

        self.connected = False
        self.last_error: str | None = None
        self.connections = 0
        self.command_counts: dict[str, int] = {}
        self._last_protect_stt_enabled: bool | None = None
        self._post_vlm_by_camera: dict[str, bool] = {}

    @property
    def control_url(self) -> str:
        host = self.config.controller.host
        if ":" in host and not host.startswith("["):
            host = f"[{host}]"
        return f"wss://{host}:{self.config.controller.control_port}/"

    def _credential_snapshot(self) -> tuple[dict[str, Any] | None, bool]:
        cred = self.store.state.get("credential")
        return (dict(cred) if isinstance(cred, dict) else None), self.store.adopted

    def _password_matches(self, username: str | None, password: str | None) -> bool:
        stored_cred, adopted = self._credential_snapshot()
        return verify_credential_sync(
            username,
            password,
            stored_cred=stored_cred,
            adopted=adopted,
            config_username=self.config.device.username,
            config_password=self.config.device.password,
        )

    def _set_password(self, username: str, new_password: str) -> None:
        self.store.state["credential"] = hash_password_sync(username, new_password)
        self.store.save()

    @property
    def retroactive_enabled(self) -> bool:
        emb = self.config.embeddings
        return bool(emb.enabled and emb.backend.lower() == "clip" and emb.retroactive_processing)

    @property
    def _post_vlm_summary(self) -> bool | None:
        if not self._post_vlm_by_camera:
            return None
        return any(self._post_vlm_by_camera.values())

    @property
    def protect_ai_settings(self) -> dict[str, bool]:
        """Sanitized snapshot of Protect-side AI feature toggles reported to this AI Key."""
        if not self.store.adopted:
            return {}
        out: dict[str, bool] = {}
        raw = self.store.state.get("changeAiInferAgentSettings")
        if isinstance(raw, dict):
            for protect_key, out_key in _PROTECT_AI_SETTING_KEYS:
                val = raw.get(protect_key)
                if isinstance(val, bool):
                    out[out_key] = val
        post_vlm = self._post_vlm_summary
        if post_vlm is not None:
            out["aiSummary"] = post_vlm
        return out

    @property
    def protect_face_recognition_updated_at_ms(self) -> int | None:
        value = self.store.state.get("protectFaceRecognitionUpdatedAtMs")
        if type(value) is int and "faceRecognition" in self.protect_ai_settings:
            return value
        return None

    def get_info(self) -> dict[str, Any]:
        vision_on = self.config.vision.captions_enabled
        emb_on = self.config.embeddings.enabled
        clip_on = emb_on and self.config.embeddings.backend.lower() == "clip"
        flags: dict[str, Any] = {
            "supportAiSummary": {"enabled": vision_on, "version": "v1"},
            "supportRecognizeAnything": {"enabled": emb_on or vision_on, "version": "v1"},
            "supportImageSearch": {"enabled": clip_on, "version": "v1"},
            "supportRetroactiveProcessing": {
                "enabled": self.retroactive_enabled,
                "version": "v1",
            },
            "supportFaceEnhancement": {
                "enabled": bool(self.config.enhance.enabled),
                "version": "v1",
            },
            "supportFaceRecognition": {
                "enabled": bool(self.config.faces.enabled and self.config.faces.native_protect),
                "version": "v1",
            },
            "supportLicensePlateRecognition": {
                "enabled": bool(self.config.lpr.enabled and self.config.lpr.native_protect),
                "version": "v1",
            },
            # Protect 7.3 mapped AI_FEATURE.SPEECH_TO_TEXT to "supportTts";
            # Protect 7.4 split "supportStt" out and defaults an omitted supportStt to enabled.
            "supportTts": {"enabled": bool(self.config.stt.enabled), "version": "v1"},
            "supportStt": {"enabled": bool(self.config.stt.enabled), "version": "v1"},
            "supportPersonReId": {"enabled": clip_on, "version": "v1"},
            # Stay in Basic Understanding (legacy dispatch, aiSched omitted/0): Protect 7.4+ gates
            # Deep Understanding to internal Ubiquiti accounts and deep mode replaces
            # recognizeKeyFrames/CLIP search with a separate dedup/describe/embed pipeline.
            "supportDeepMode": False,
            "supportVlm": False,
            "aiMode": "basic",
        }
        return {
            "type": self.config.device.model,
            "sysid": self.config.device.sysid,
            "version": self.config.device.firmware_version,
            "mac": self.store.mac,
            "adopted": self.store.adopted,
            "uptime": int(time.monotonic() - self._started_at),
            "poeType": "unknown",
            "storageSize": 0,
            "featureFlags": flags,
        }

    def create_mgmt_app(self) -> web.Application:
        @web.middleware
        async def _log_unexpected(request: web.Request, handler) -> web.StreamResponse:
            try:
                return await handler(request)
            except web.HTTPException as exc:
                if exc.status in (404, 405):
                    LOG.warning(
                        "Unexpected management request %s %r from %s (HTTP %d)",
                        request.method,
                        request.path,
                        request.remote,
                        exc.status,
                    )
                raise

        app = web.Application(client_max_size=64 * 1024, middlewares=[_log_unexpected])
        app.router.add_get("/api/info", self._http_info)
        app.router.add_post("/api/info", self._http_info)
        app.router.add_post("/api/adopt", self._http_adopt)
        app.router.add_post("/api/readopt", self._http_adopt)
        return app

    async def _parse_and_authenticate(
        self, request: web.Request
    ) -> tuple[dict[str, Any] | None, web.Response | None]:
        """Parse a JSON object body and verify management credentials with rate limiting."""
        try:
            body = await request.json()
        except ValueError:
            LOG.warning("Rejected %s from %s: invalid JSON body", request.path, request.remote)
            return None, web.json_response({"error": "Invalid JSON"}, status=422)
        if not isinstance(body, dict):
            LOG.warning("Rejected %s from %s: JSON object required", request.path, request.remote)
            return None, web.json_response({"error": "JSON object required"}, status=422)

        async with self._lock:
            stored_cred, adopted = self._credential_snapshot()
            epoch = self._state_epoch
        matched, retry_after = await self._auth_limiter.verify_password(
            request.remote,
            body.get("username"),
            body.get("password"),
            stored_cred=stored_cred,
            adopted=adopted,
            config_username=self.config.device.username,
            config_password=self.config.device.password,
        )
        if retry_after > 0:
            LOG.warning("Rate-limited %s from %s (retry in %.0fs)", request.path, request.remote, retry_after)
            return None, web.json_response(
                {"error": "Too many authentication attempts"},
                status=429,
                headers={"Retry-After": str(max(1, math.ceil(retry_after)))},
            )
        if not matched:
            LOG.warning("Rejected %s from %s: invalid credentials", request.path, request.remote)
            return None, web.json_response({"error": "Invalid credentials"}, status=401)
        async with self._lock:
            if self._resetting:
                LOG.warning(
                    "Rejected %s from %s: device reset in progress",
                    request.path,
                    request.remote,
                )
                return None, web.json_response({"error": "Device reset in progress"}, status=409)
            if epoch != self._state_epoch:
                LOG.warning(
                    "Rejected %s from %s: device reset during authentication",
                    request.path,
                    request.remote,
                )
                return None, web.json_response({"error": "Device reset"}, status=409)
        return body, None

    async def _http_info(self, request: web.Request) -> web.Response:
        if request.method == "POST":
            _, err_resp = await self._parse_and_authenticate(request)
            if err_resp is not None:
                return err_resp
        if not self.store.adopted:
            LOG.info("Answered %s %s from %s (unadopted)", request.method, request.path, request.remote)
        return web.json_response(self.get_info())

    async def _http_adopt(self, request: web.Request) -> web.Response:
        controller = self.config.controller
        controller_ips = await asyncio.to_thread(resolve_controller_ips, controller.host)
        if not is_controller_peer(
            request.remote, controller.host, controller.trusted_peers, controller_ips=controller_ips
        ):
            LOG.warning(
                "Rejected %s from unauthorized peer %s (controller %s, trusted peers %s)",
                request.path,
                request.remote,
                controller.host,
                controller.trusted_peers,
            )
            return web.json_response({"error": "Controller host not allowed"}, status=403)

        async with self._lock:
            epoch = self._state_epoch
        body, err_resp = await self._parse_and_authenticate(request)
        if err_resp is not None:
            return err_resp
        assert body is not None

        async with self._lock:
            if self._resetting:
                LOG.warning("Rejected %s from %s: device reset in progress", request.path, request.remote)
                return web.json_response({"error": "Device reset in progress"}, status=409)
            if epoch != self._state_epoch:
                LOG.warning("Rejected %s from %s: device reset during adoption", request.path, request.remote)
                return web.json_response({"error": "Device reset"}, status=409)
            is_readopt = request.path.rstrip("/").endswith("/readopt")
            if self.store.adopted and not is_readopt:
                LOG.warning("Rejected %s from %s: device is already adopted", request.path, request.remote)
                return web.json_response({"error": "Already adopted"}, status=409)

            protocol = body.get("protocol")
            token = body.get("token")
            hosts = body.get("hosts")
            if (
                not isinstance(protocol, str)
                or protocol.strip().lower() != "wss"
                or not isinstance(token, str)
                or not token
            ):
                LOG.warning(
                    "Rejected %s from %s: invalid adoption payload (protocol=%r, has_token=%s)",
                    request.path,
                    request.remote,
                    protocol,
                    isinstance(token, str) and bool(token),
                )
                return web.json_response({"error": "Invalid adoption payload"}, status=400)
            if not isinstance(hosts, list) or not hosts:
                LOG.warning("Rejected %s from %s: missing adoption hosts list", request.path, request.remote)
                return web.json_response({"error": "Adoption hosts list required"}, status=400)

            if not matches_controller_hosts(
                hosts,
                controller.host,
                controller.control_port,
                controller_ips=controller_ips,
            ):
                LOG.warning("Rejected %s: controller host mismatch (%r)", request.path, hosts)
                return web.json_response({"error": "Controller host mismatch"}, status=400)

            if is_readopt:
                self.store.state["adopted"] = False
            self.store.state.pop("changeAiInferAgentSettings", None)
            self.store.state.pop("protectFaceRecognitionUpdatedAtMs", None)
            self._last_protect_stt_enabled = None
            self._post_vlm_by_camera.clear()
            self.store.state["management"] = {
                "hosts": [f"{self.config.controller.host}:{self.config.controller.control_port}"],
                "protocol": "wss",
                "mode": 0,
                "token": token,
            }
            self.store.save()
            self.last_error = None
            self._adoption_generation += 1
            self._wake.set()
            ws_to_close = self._ws
            LOG.info("Accepted Protect adoption request from %s; connecting control socket", request.remote)

        if ws_to_close is not None and not ws_to_close.closed:
            await ws_to_close.close()
        return web.json_response({"status": "ok"})

    def _ws_headers(self) -> dict[str, str]:
        headers = {
            "x-ident": self.store.mac,
            "x-type": self.config.device.model,
            "x-sysid": self.config.device.sysid,
            "x-ip": self.config.device.advertise_ip,
            "x-version": self.config.device.firmware_version,
            "x-mode": "0",
            "x-adopted": "true" if self.store.adopted else "false",
        }
        token = (self.store.state.get("management") or {}).get("token")
        if token and not self.store.adopted:
            headers["x-token"] = str(token)
        return headers

    async def start(self) -> None:
        if self._task is not None:
            return
        self._stopping = False
        self._reannounce = False
        connector = PinnedTCPConnector(
            ssl_context=self.client_ssl_context,
            expected_fingerprint=self.expected_fingerprint,
        )
        self._session = aiohttp.ClientSession(
            connector=connector,
            timeout=aiohttp.ClientTimeout(total=None, sock_connect=15),
        )
        self._task = asyncio.create_task(self._run_loop(), name="keystone-control")

    async def stop(self) -> None:
        # Invalidate in-flight command mutations before canceling their handlers: a password
        # rotation awaiting hashing/verification must not write or schedule a retry afterwards.
        self._stopping = True
        self._reannounce = False
        async with self._lock:
            self._state_epoch += 1
        self._wake.set()
        if self._task is not None:
            self._task.cancel()
            await join_cancelled_task(self._task)
            self._task = None
        if self._reset_cleanup_task is not None:
            self._reset_cleanup_task.cancel()
            await join_cancelled_task(self._reset_cleanup_task)
            self._reset_cleanup_task = None
        if self._adoption_task is not None:
            self._adoption_task.cancel()
            try:
                await join_cancelled_task(self._adoption_task)
            except Exception:
                LOG.exception("Adoption callback failed during shutdown")
            self._adoption_task = None
        await self._cancel_pending_pg_sync()
        if self._ws is not None and not self._ws.closed:
            await self._ws.close()
        self._ws = None
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None
        self.connected = False

    async def _cancel_pending_pg_sync(self) -> None:
        """Stop a queued PostgreSQL password sync and forget the password it carried."""
        async with self._lock:
            self._pending_pg_password = None
            task = self._pg_sync_task
            self._pg_sync_task = None
        if task is not None:
            task.cancel()
            try:
                await join_cancelled_task(task)
            except Exception:
                LOG.exception("PostgreSQL retry task failed during cancellation")

    async def _run_until_wake(self, coro: Coroutine[Any, Any, None]) -> bool:
        """Run a control-socket attempt until it exits or ``_wake`` signals an adoption change."""
        task = asyncio.create_task(coro)
        wake_task = asyncio.create_task(self._wake.wait())
        try:
            done, _ = await asyncio.wait(
                {task, wake_task},
                return_when=asyncio.FIRST_COMPLETED,
            )
            if wake_task in done:
                if not task.done():
                    task.cancel()
                (res,) = await asyncio.gather(task, return_exceptions=True)
                if isinstance(res, BaseException) and not isinstance(
                    res, (asyncio.CancelledError, Exception)
                ):
                    raise res
                return True
            wake_task.cancel()
            await asyncio.gather(wake_task, return_exceptions=True)
            task.result()
            return False
        except BaseException:
            for pending in (task, wake_task):
                if not pending.done():
                    pending.cancel()
            await asyncio.gather(task, wake_task, return_exceptions=True)
            raise

    async def _run_loop(self) -> None:
        backoff = 1.0
        while not self._stopping:
            async with self._lock:
                self._wake.clear()
                ready = self.store.adopted or bool(
                    (self.store.state.get("management") or {}).get("token")
                )
            if not ready:
                LOG.info(
                    "Waiting for Protect adoption on %s://%s:%d (MAC=%s, controller=%s); "
                    "Protect discovers AI Keys via UDP 10001 — if Protect is on another VLAN, "
                    "nothing will appear in Protect until you relay UDP 10001 or run "
                    "`keystone announce --port <port>` (or set "
                    "KEYSTONE_DEVICE_DISCOVERY_CONTROLLER_PORT=<port>), where <port> is from "
                    "`ss -ulpn | grep unifi-protect` on the Protect console",
                    "https" if self.config.device.mgmt_use_tls else "http",
                    self.config.device.advertise_ip,
                    self.config.device.mgmt_port,
                    self.store.mac,
                    self.config.controller.host,
                )
                await self._wake.wait()
                backoff = 1.0
                continue
            try:
                interrupted = await self._run_until_wake(self._connect_once())
                if interrupted:
                    self._reannounce = False
                    backoff = 1.0
                    continue
                if self._reannounce:
                    self._reannounce = False
                    backoff = 1.0
                    continue
                backoff = 1.0
                wait_s = backoff
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.connected = False
                self.last_error = f"{type(exc).__name__}: {exc}"
                LOG.warning(
                    "Control WSS disconnected (%s); retrying in %.0fs",
                    self.last_error,
                    backoff,
                )
                wait_s = backoff
                backoff = min(30.0, backoff * 2)
            try:
                await asyncio.wait_for(self._wake.wait(), timeout=wait_s)
                backoff = 1.0
            except TimeoutError:
                pass

    async def _connect_once(self) -> None:
        assert self._session is not None
        async with self._lock:
            headers = self._ws_headers()
            self._pending_token = headers.get("x-token")
            generation = self._adoption_generation
            epoch = self._state_epoch

        profile = self.config.controller.control_profile
        handlers: set[asyncio.Task[None]] = set()
        try:
            ws = await asyncio.wait_for(
                self._session.ws_connect(
                    self.control_url,
                    protocols=("ucp4",),
                    headers=headers,
                    heartbeat=20,
                    max_msg_size=MAX_RECORD_BYTES + 64,
                    autoclose=True,
                    autoping=True,
                ),
                timeout=_WS_HANDSHAKE_TIMEOUT_S,
            )
        except TimeoutError:
            raise TimeoutError(
                f"Control WSS handshake timed out after {_WS_HANDSHAKE_TIMEOUT_S:.0f}s"
            ) from None
        async with ws:

            resp = getattr(ws, "_response", None)
            raw_proto = resp.headers.get("Sec-WebSocket-Protocol") if resp is not None else None
            accepted_ds = (
                profile == "device-service"
                and ws.protocol is None
                and raw_proto is None
                and (bool(headers.get("x-token")) or headers.get("x-adopted") == "true")
            )
            if ws.protocol != "ucp4" and not accepted_ds:
                if raw_proto is not None:
                    raise UCP4Error(f"Unexpected WebSocket subprotocol: {raw_proto!r}")
                if profile != "device-service":
                    raise UCP4Error(
                        "Unexpected WebSocket subprotocol: None "
                        f"(controller.control_profile={profile!r}; use 'device-service' for Protect 7.3+)"
                    )
                raise UCP4Error(f"Unexpected WebSocket subprotocol: {ws.protocol!r}")

            superseded = False
            async with self._lock:
                if generation != self._adoption_generation or epoch != self._state_epoch:
                    superseded = True
                else:
                    self._ws = ws
                    self.connected = True
                    self.last_error = None
                    self.connections += 1
            if superseded:
                await ws.close()
                return
            try:
                LOG.info(
                    "Connected control WSS to %s (adopted=%s, subprotocol=%s)",
                    self.control_url,
                    self.store.adopted,
                    ws.protocol or "device-service",
                )

                self._time_sync_t0 = now_ms()
                self._time_sync_id, wire = make_request("timeSync", {"t0": self._time_sync_t0})
                await ws.send_bytes(wire)

                async for frame in ws:
                    if frame.type == aiohttp.WSMsgType.BINARY:
                        try:
                            msg = decode_message(frame.data)
                        except UCP4Error as exc:
                            LOG.warning("Invalid UCP4 frame: %s", exc)
                            await ws.close(code=1002, message=b"Invalid UCP4 frame")
                            break
                        if (
                            msg.header.get("type") == "request"
                            and msg.header.get("action") == "factoryReset"
                        ):
                            # Commit the reset inline: a following CLOSE must not cancel the
                            # handler before it persists the unadopted state. A failed or
                            # superseded reset leaves the connection alive.
                            if await self._handle_message(ws, msg, epoch, generation):
                                break
                            continue
                        task = asyncio.create_task(
                            self._handle_message(ws, msg, epoch, generation)
                        )
                        handlers.add(task)
                        task.add_done_callback(handlers.discard)
                    elif frame.type == aiohttp.WSMsgType.TEXT:
                        await ws.close(code=1003, message=b"Binary UCP4 required")
                        raise UCP4Error("Unexpected text frame on UCP4 control socket")
                    elif frame.type == aiohttp.WSMsgType.ERROR:
                        raise ConnectionError(f"Control WSS error (close_code={ws.close_code})")
                if ws.close_code not in (None, 1000, 1001):
                    raise ConnectionError(f"Control WSS closed (close_code={ws.close_code})")
            finally:
                try:
                    for task in handlers:
                        task.cancel()
                    if handlers:
                        await asyncio.gather(*handlers, return_exceptions=True)
                finally:
                    if self._ws is ws:
                        self._ws = None
                    self.connected = False

    async def _handle_message(
        self, ws: aiohttp.ClientWebSocketResponse, msg: Any, epoch: int, generation: int
    ) -> bool:
        msg_type = msg.header.get("type")
        if msg_type == "response":
            await self._handle_response(msg.header, msg.body, epoch)
            return False
        if msg_type != "request":
            LOG.debug("Ignoring UCP4 message type=%r", msg_type)
            return False

        req_id = str(msg.header.get("id") or "")
        action = str(msg.header.get("action") or "")
        self.command_counts[action] = self.command_counts.get(action, 0) + 1
        LOG.debug("Control command: %s (id=%s)", action, req_id)

        reset_committed = False
        try:
            try:
                result = await self._dispatch_command(action, msg.body, epoch, generation)
                reply = make_response(req_id, result, error=None, error_code=0)
                reset_committed = action == "factoryReset"
            except CommandError as exc:
                LOG.warning("Command %s rejected (%d): %s", action, exc.code, exc.message)
                reply = make_response(req_id, {}, error=exc.message, error_code=exc.code)
            except Exception as exc:
                LOG.exception("Command %s failed: %s", action, exc)
                reply = make_response(req_id, {}, error=str(exc), error_code=5)

            try:
                if not ws.closed:
                    await ws.send_bytes(reply)
            except (aiohttp.ClientError, ConnectionError):
                LOG.debug("Control reply not delivered: peer closed")
        finally:
            if action == "factoryReset":
                # Hold the enrollment barrier through the reply attempt; a failed or
                # superseded reset never reaches this commit flag.
                self._resetting = False
            if reset_committed:
                self._restart_after_factory_reset()
        return reset_committed

    async def _handle_response(
        self, header: dict[str, Any], body: dict[str, Any], epoch: int | None = None
    ) -> None:
        if epoch is None:
            epoch = self._state_epoch
        if header.get("id") != self._time_sync_id:
            return
        if header.get("errorCode", 0) != 0:
            LOG.warning("timeSync returned errorCode=%r", header.get("errorCode"))
            return
        newly_adopted = False
        async with self._lock:
            if epoch != self._state_epoch:
                return
            mgmt = self.store.state.get("management")
            if (
                not self.store.adopted
                and self._pending_token
                and isinstance(mgmt, dict)
                and mgmt.get("token") == self._pending_token
            ):
                self.store.state["adopted"] = True
                mgmt.pop("token", None)
                self.store.save()
                self._pending_token = None
                newly_adopted = True
                LOG.info("Adoption confirmed by Protect timeSync response!")
        if newly_adopted:
            old = self._adoption_task
            if old is not None and not old.done():
                old.cancel()
            self._adoption_task = asyncio.create_task(
                self._run_adoption_callback(epoch), name="keystone-adoption"
            )

    async def _run_adoption_callback(self, epoch: int) -> None:
        cleanup = self._reset_cleanup_task
        if cleanup is not None and not cleanup.done():
            await asyncio.shield(cleanup)
        async with self._lock:
            if epoch != self._state_epoch or not self.store.adopted:
                return
        if self.on_adopted is not None:
            try:
                await self.on_adopted()
            except Exception:
                LOG.exception("Adoption callback failed")

    def _ensure_current(self, epoch: int) -> None:
        """Reject a command whose connection predates an adoption reset."""
        if epoch != self._state_epoch:
            raise CommandError(409, "Device reset; command discarded")

    async def _dispatch_command(
        self,
        action: str,
        body: dict[str, Any],
        epoch: int | None = None,
        generation: int | None = None,
    ) -> dict[str, Any]:
        if epoch is None:
            epoch = self._state_epoch
        if generation is None:
            generation = self._adoption_generation
        if action == "getInfo":
            return self.get_info()

        if action == "getTaskQueueInfo":
            return build_task_queue_info(
                self.queue_status(), retroactive_enabled=self.retroactive_enabled
            )

        if action == "setConsoleInfo":
            controller_info = body.get("controller")
            if isinstance(controller_info, dict):
                async with self._lock:
                    self._ensure_current(epoch)
                    self.store.state["console_info"] = controller_info
                    self.store.save()
                LOG.info(
                    "Console linked: %s (Protect %s)",
                    controller_info.get("consoleName", "?"),
                    controller_info.get("protectVersion", "?"),
                )
            return body

        if action == "setInfo":
            hostname = body.get("hostname")
            if isinstance(hostname, str) and hostname:
                async with self._lock:
                    self._ensure_current(epoch)
                    self.store.state["name"] = hostname
                    self.store.save()
            return body

        if action == "updateTimezone":
            tz = body.get("timezone")
            if isinstance(tz, str) and tz:
                async with self._lock:
                    self._ensure_current(epoch)
                    self.store.state["timezone"] = tz
                    self.store.save()
            return body

        if action == "diskInfo":
            return {"storageSize": "128"}

        if action == "systemMetrics":
            return self._collect_system_metrics()

        if action in {"firmwareState", "sshService"}:
            return {}

        if action == "changeAiInferAgentSettings":
            if "modelMode" in body and body.get("modelMode") != "basic":
                raise CommandError(95, f"Unsupported AI mode: {body.get('modelMode')!r}")
            enable_face = body.get("enableFaceRecognize")
            async with self._lock:
                self._ensure_current(epoch)
                if generation != self._adoption_generation:
                    raise CommandError(409, "Connection superseded; settings update ignored")
                existing = self.store.state.get(action)
                merged = dict(existing) if isinstance(existing, dict) else {}
                previous_face = merged.get("enableFaceRecognize")
                merged.update(body)
                self.store.state[action] = merged
                if isinstance(enable_face, bool):
                    self.store.state["protectFaceRecognitionUpdatedAtMs"] = int(time.time() * 1000)
                self.store.save()
            if isinstance(enable_face, bool) and enable_face is not previous_face:
                LOG.info("Protect reports Face Recognition %s", "on" if enable_face else "off")
            enable_stt = body.get("enableSTT")
            if isinstance(enable_stt, bool):
                if self.config.stt.enabled and not enable_stt and self._last_protect_stt_enabled is not False:
                    LOG.warning(
                        "Protect reports Speech-to-Text disabled (enableSTT=false) while "
                        "stt.enabled=true; Protect will not dispatch speechToText tasks until "
                        "enabled in Protect → Settings → Intelligence (on Protect 7.4+, Basic "
                        "Understanding can show On/All while Speech to Text is still off "
                        "underneath — toggle Basic Understanding Off then On and click Apply "
                        "Changes, or switch it to Selected Only to enable Speech to Text per camera)"
                    )
                elif self.config.stt.enabled and enable_stt and self._last_protect_stt_enabled is False:
                    LOG.info("Protect enabled Speech-to-Text (enableSTT=true)")
                self._last_protect_stt_enabled = enable_stt
            return body

        if action in {"updateLcmSettings", "networkStatus"}:
            async with self._lock:
                self._ensure_current(epoch)
                self.store.state[action] = body
                self.store.save()
            return body

        if action == "changeUserPassword":
            username = body.get("username")
            old_pw = body.get("passwordOld")
            new_pw = body.get("passwordNew")
            if not all(isinstance(v, str) and v for v in (username, old_pw, new_pw)):
                raise CommandError(22, "Missing username/password fields")
            async with self._lock:
                self._ensure_current(epoch)
                stored_cred, adopted = self._credential_snapshot()
            # Protect invokes changeUserPassword immediately after timeSync marks adopted=True,
            # while still presenting the factory password for the first rotation. Allow the
            # pre-rotation factory credential only when no rotated credential has been saved yet.
            allow_initial = stored_cred is None
            matched = await asyncio.to_thread(
                verify_credential_sync,
                username,
                old_pw,
                stored_cred=stored_cred,
                adopted=adopted and not allow_initial,
                config_username=self.config.device.username,
                config_password=self.config.device.password,
            )
            if not matched:
                raise CommandError(13, "Invalid current credentials")
            new_cred = await asyncio.to_thread(hash_password_sync, username, new_pw)
            async with self._lock:
                # Always persist the rotated device credential first so factory credentials
                # can never outlive adoption even if PostgreSQL is temporarily unreachable.
                self._ensure_current(epoch)
                self.store.state["credential"] = new_cred
                self.store.save()
            LOG.info("Rotated management password for user %s", username)
            if self.config.device.sync_postgres_password:
                try:
                    await self._sync_postgres_password(new_pw)
                    self._pending_pg_password = None
                except CommandError as exc:
                    async with self._lock:
                        stale = epoch != self._state_epoch
                    if stale:
                        LOG.info("Password rotation superseded by reset; not scheduling PostgreSQL retry")
                        return body
                    LOG.warning(
                        "Device password rotated, but PostgreSQL sync failed (%s); scheduling retry",
                        exc.message,
                    )
                    await self._schedule_pg_sync_retry(new_pw, epoch)
            return body

        if action == "factoryReset":
            await self._factory_reset(generation)
            return {}

        if action == "recognizeKeyFrames":
            self._ensure_current(epoch)
            post_vlm = body.get("postVLM")
            if isinstance(post_vlm, bool):
                prev_summary = self._post_vlm_summary
                self._post_vlm_by_camera[str(body.get("camera") or "")] = post_vlm
                new_summary = self._post_vlm_summary
                vision_on = self.config.vision.captions_enabled
                if vision_on and new_summary is False and prev_summary is not False:
                    LOG.info(
                        "Protect sent recognizeKeyFrames with postVLM=false (AI Summary is off "
                        "in Protect); Keystone still captions and uploads descriptions (click "
                        "the NeXT AI Summary icon in Protect's event player to view them). On "
                        "Protect 7.4+, toggle Settings → Intelligence → Basic Understanding Off "
                        "then On and click Apply Changes (or use Selected Only) to enable AI Summary"
                    )
                elif vision_on and new_summary is True and prev_summary is False:
                    LOG.info("Protect sent recognizeKeyFrames with postVLM=true (AI Summary enabled)")
            return await self.job_handler({"command": "recognizeKeyFrames", "payload": body})

        if action == "speechToText":
            if not self.config.stt.enabled:
                raise CommandError(95, "Speech-to-text is disabled")
            self._ensure_current(epoch)
            return await self.job_handler({"command": "speechToText", "payload": body})

        if action == "RequestAI":
            self._ensure_current(epoch)
            return await self.job_handler({"command": "RequestAI", "payload": body})

        if action == "enhanceImage":
            if not self.config.enhance.enabled:
                raise CommandError(95, "Face enhancement is disabled")
            self._ensure_current(epoch)
            return await self.job_handler({"command": "enhanceImage", "payload": body})

        LOG.info("Unhandled Protect control action=%s (returning code 95)", action)
        raise CommandError(95, f"Unsupported command: {action}")

    async def _factory_reset(self, generation: int | None = None) -> None:
        """Clear adoption state so Protect can adopt this AI Key again after Remove.

        Protect sends ``factoryReset`` when the operator removes the device. A real
        AI Key wipes its adoption state and reboots; Keystone forgets the controller
        link and rotated credential in place, then returns to the adoption wait. The
        MAC is deliberately kept: Protect matches the device record by MAC, so
        re-adoption reuses the same identity instead of leaving a stale entry behind.
        """
        try:
            async with self._lock:
                if generation is not None and generation != self._adoption_generation:
                    raise CommandError(409, "Connection superseded; reset ignored")
                self._resetting = True
                # Publish only after the synchronous save succeeds. A failed write keeps the
                # existing epoch/connection valid so the reader can continue on this socket.
                self.store.clear_adoption()
                self._state_epoch += 1
                self._pending_token = None
                self._started_at = time.monotonic()
        except BaseException:
            self._resetting = False
            raise
        try:
            await self._cancel_pending_pg_sync()
        except Exception:
            LOG.exception("Post-reset PostgreSQL cleanup failed; retained for shutdown")
        except BaseException:
            self._resetting = False
            raise
        LOG.info(
            "Factory reset requested by Protect: cleared adoption state; waiting for Protect to re-adopt"
        )

    def _restart_after_factory_reset(self) -> None:
        """Request an immediate control-loop restart and run post-reset cleanup."""
        self._adoption_generation += 1
        self._reannounce = True
        if self.on_reset_notify is not None:
            try:
                self.on_reset_notify()
            except Exception:
                LOG.exception("Reset notification failed")
        if self.on_reset is not None and (
            self._reset_cleanup_task is None or self._reset_cleanup_task.done()
        ):
            self._reset_cleanup_task = asyncio.create_task(
                self._run_reset_cleanup(), name="keystone-reset-cleanup"
            )

    async def _run_reset_cleanup(self) -> None:
        if self.on_reset is None:
            return
        try:
            await self.on_reset()
        except Exception:
            LOG.exception("Post-reset cleanup failed")

    def _collect_system_metrics(self) -> dict[str, Any]:
        """Return lightweight host/container metrics for Protect's systemMetrics poll."""
        mem_pct = 0.0
        try:
            if sys.platform == "darwin":
                mem_pct = memory_percent()
            else:
                meminfo: dict[str, int] = {}
                for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
                    parts = line.split()
                    if len(parts) >= 2 and parts[0].endswith(":"):
                        meminfo[parts[0][:-1]] = int(parts[1])
                total = meminfo.get("MemTotal", 0)
                avail = meminfo.get("MemAvailable", meminfo.get("MemFree", 0))
                if total > 0:
                    mem_pct = round(100.0 * (total - avail) / total, 1)
        except OSError:
            pass

        cpu_pct = 0.0
        try:
            load1 = os.getloadavg()[0]
            cpus = os.cpu_count() or 1
            cpu_pct = round(min(100.0, (load1 / cpus) * 100.0), 1)
        except OSError:
            pass

        return {
            "systemMetrics": [
                {"name": "CPU", "value": cpu_pct},
                {"name": "Memory", "value": mem_pct},
                {"name": "GPU", "value": 0.0},
                {"name": "PsqlUsage", "value": 0.0},
            ]
        }

    async def _schedule_pg_sync_retry(self, new_password: str, epoch: int) -> None:
        async with self._lock:
            if epoch != self._state_epoch:
                return
            self._pending_pg_password = new_password
            if self._pg_sync_task is None or self._pg_sync_task.done():
                self._pg_sync_task = asyncio.create_task(
                    self._retry_postgres_sync_loop(), name="keystone-pg-sync-retry"
                )

    async def _retry_postgres_sync_loop(self) -> None:
        backoff = 5.0
        while self._pending_pg_password is not None:
            await asyncio.sleep(backoff)
            pw = self._pending_pg_password
            if pw is None:
                return
            try:
                await self._sync_postgres_password(pw)
            except CommandError as exc:
                backoff = min(60.0, backoff * 2)
                LOG.warning(
                    "PostgreSQL password sync retry failed (%s); retrying in %.0fs",
                    exc.message,
                    backoff,
                )
                continue
            if self._pending_pg_password == pw:
                self._pending_pg_password = None
            return

    @staticmethod
    def _build_psql_command(admin_url: str, psql_path: str = "") -> tuple[list[str], dict[str, str] | None]:
        """Build psql argv without exposing any password on the command line (uses PGPASSWORD)."""
        cleaned = admin_url.strip()
        psql = psql_path or (resolve_tool("psql") if sys.platform == "darwin" else None) or "psql"
        flags = ["-X", "-w", "-v", "ON_ERROR_STOP=1", "-q"]
        if not cleaned:
            if sys.platform == "darwin":
                return [psql, "-h", "/tmp", "-d", "postgres", *flags], None
            return ["su", "-s", "/bin/sh", "postgres", "-c", shlex.join([psql, *flags])], None

        parsed = urlsplit(cleaned)
        if parsed.scheme in {"postgres", "postgresql"} and parsed.password is not None:
            env = dict(os.environ)
            env["PGPASSWORD"] = unquote(parsed.password)
            host = parsed.hostname or ""
            if ":" in host and not host.startswith("["):
                host = f"[{host}]"
            netloc = host
            if parsed.port is not None:
                netloc = f"{netloc}:{parsed.port}"
            if parsed.username is not None:
                netloc = f"{parsed.username}@{netloc}"
            sanitized_url = urlunsplit(
                (parsed.scheme, netloc, parsed.path, parsed.query, parsed.fragment)
            )
            return [psql, sanitized_url, *flags], env

        return [psql, cleaned, *flags], None

    @staticmethod
    async def _terminate_process(proc: asyncio.subprocess.Process) -> None:
        """Terminate and reap a psql client left running by cancellation or timeout."""
        if proc.returncode is not None:
            return
        with contextlib.suppress(ProcessLookupError):
            proc.terminate()
        try:
            await asyncio.wait_for(proc.wait(), timeout=2)
        except TimeoutError:
            pass
        finally:
            # Cancellation during the TERM grace must still KILL and reap the client.
            if proc.returncode is None:
                with contextlib.suppress(ProcessLookupError):
                    proc.kill()
                await proc.wait()

    @staticmethod
    def _password_sync_sql(new_password: str) -> str:
        """Build the psql script that gives the unifi-protect role the rotated password."""
        if new_password.isascii() and new_password.isprintable():
            secret = postgres_scram_verifier(new_password)
            return f"ALTER ROLE \"unifi-protect\" WITH PASSWORD '{secret}';\n"
        # SASLprep can rewrite a non-ASCII password, so the server has to derive that verifier
        # from the plaintext. Doubled quotes are only a complete escape with standard strings.
        escaped = new_password.replace("'", "''")
        return (
            "SET standard_conforming_strings = on;\n"
            f"ALTER ROLE \"unifi-protect\" WITH PASSWORD '{escaped}';\n"
        )

    async def _sync_postgres_password(self, new_password: str) -> None:
        """Sync rotated Protect device password to PostgreSQL unifi-protect role."""
        sql = self._password_sync_sql(new_password)
        cmd, env = self._build_psql_command(
            self.config.device.postgres_admin_url, self.config.device.psql_path
        )
        proc: asyncio.subprocess.Process | None = None
        try:
            proc = await asyncio.create_subprocess_exec(
                *cmd,
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
                env=env,
            )
            _, stderr = await asyncio.wait_for(proc.communicate(sql.encode("utf-8")), timeout=10)
        except asyncio.CancelledError:
            if proc is not None:
                await self._terminate_process(proc)
            raise
        except Exception as exc:
            if proc is not None:
                await self._terminate_process(proc)
            LOG.error("PostgreSQL password sync failed (%s)", type(exc).__name__)
            raise CommandError(1, f"PostgreSQL password sync failed ({type(exc).__name__})") from exc
        if proc.returncode != 0:
            err = stderr.decode("utf-8", errors="replace").strip()[:160]
            LOG.error("PostgreSQL password sync exited %d: %s", proc.returncode, err)
            raise CommandError(1, f"PostgreSQL password sync exited {proc.returncode}")
        LOG.info("Synced rotated password to PostgreSQL role unifi-protect")

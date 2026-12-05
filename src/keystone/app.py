"""Main runtime orchestrator wiring discovery, HTTPS mgmt, WSS control, worker, search, and UI."""

from __future__ import annotations

import asyncio
import errno
import logging
import time
from typing import Any

from aiohttp import web

from .acceleration import acceleration_diagnostics
from .aiport import AiPortService
from .auth import HTTP_KEEPALIVE_TIMEOUT_S, ControllerSite
from .brand import APP_NAME, APP_VERSION
from .config import Config
from .control import ControlService, DeviceStateStore
from .discovery import DiscoveryService, DiscoveryTarget
from .embedder import Embedder, create_embedder
from .enhancer import FaceEnhancer
from .face import FaceRecognizer
from .history import HistoryStore
from .lpr import LicensePlateRecognizer
from .notifier import EventNotifier
from .ort_runtime import (
    GPU_WATCHDOG,
    coreml_available,
    cuda_available,
    inference_health,
    migraphx_available,
    openvino_available,
)
from .ram_tags import RamTagVocabulary
from .search import SearchService
from .stt import Transcriber, create_transcriber
from .tls import (
    build_client_ssl_context,
    build_server_ssl_context,
    ensure_device_certificate,
    load_or_pin_fingerprint,
)
from .vlm import VisionClient
from .web_ui import create_status_app
from .worker import ACTIVITY_MAX_ITEMS, WorkerService

LOG = logging.getLogger(__name__)

# How long a status request may serve the last hardware report before it is probed again.
_ACCEL_DIAGNOSTICS_TTL_S = 60.0


class KeystoneRuntime:
    """Top-level lifecycle manager for all Keystone services."""

    def __init__(
        self,
        config: Config,
        *,
        embedder: Embedder | None = None,
        vision: VisionClient | None = None,
        stt: Transcriber | None = None,
        lpr: LicensePlateRecognizer | None = None,
    ) -> None:
        self.config = config.resolve_defaults()
        ai_key = self.config.device.enabled
        self.store: DeviceStateStore | None = (
            DeviceStateStore(self.config.state_dir, self.config.device.mac) if ai_key else None
        )
        self.history = HistoryStore(self.config.state_dir / "activity.sqlite3")
        self.vocab = RamTagVocabulary()
        self.vision: VisionClient | None = (
            vision if vision is not None else (VisionClient(self.config.vision) if ai_key else None)
        )
        accel = self.config.acceleration
        # Before any model loads: may put every model on the CPU after repeated GPU losses.
        GPU_WATCHDOG.configure(
            self.config.state_dir,
            enabled=accel.restart_on_gpu_loss,
            max_restarts=accel.gpu_loss_max_restarts,
            window_minutes=accel.gpu_loss_window_minutes,
        )
        self.embedder: Embedder | None = (
            embedder
            if embedder is not None
            else (create_embedder(self.config.embeddings, acceleration=accel) if ai_key else None)
        )
        self.notifier = EventNotifier(self.config.notifier)
        self.faces: FaceRecognizer | None = (
            FaceRecognizer(self.config.faces, acceleration=accel)
            if self.config.faces.enabled
            else None
        )
        self.enhancer: FaceEnhancer | None = (
            FaceEnhancer(self.config.enhance, acceleration=accel)
            if ai_key and self.config.enhance.enabled
            else None
        )
        self.stt: Transcriber | None = (
            (stt or create_transcriber(self.config.stt, acceleration=accel))
            if ai_key and self.config.stt.enabled
            else None
        )
        # One shared recognizer (one copy of the weights) for the AI Key worker and the AI Port.
        self.lpr: LicensePlateRecognizer | None = (
            (lpr or LicensePlateRecognizer(self.config.lpr, acceleration=accel))
            if self.config.lpr.enabled
            else None
        )

        self.control: ControlService | None = None
        self.worker: WorkerService | None = None
        self.search: SearchService | None = None
        self.aiport: AiPortService | None = None
        self.discovery: DiscoveryService | None = None
        self._mgmt_runner: web.AppRunner | None = None
        self._web_runner: web.AppRunner | None = None
        self._accel_report: dict[str, Any] | None = None
        self._accel_report_at = 0.0
        self._accel_refresh: asyncio.Task[None] | None = None

    def get_status(self) -> dict[str, Any]:
        ai_key = self.config.device.enabled
        console_info = (self.store.state.get("console_info") or {}) if self.store else {}
        vision_auth_error = getattr(self.vision, "auth_error", None) if ai_key else None
        emb_enabled = ai_key and self.config.embeddings.enabled and self.embedder is not None
        protect_ai = self.control.protect_ai_settings if self.control else {}
        inference = inference_health()
        return {
            "app": APP_NAME,
            "version": APP_VERSION,
            "mac": self.store.mac if self.store else (self.aiport.mac if self.aiport else ""),
            "advertiseIp": (
                self.config.device.advertise_ip if ai_key else self.config.effective_aiport_advertise_ip
            ),
            "discovery": self.discovery.status() if self.discovery else None,
            "controllerHost": self.config.controller.host,
            "control": {
                "enabled": ai_key,
                "adopted": self.store.adopted if self.store else False,
                "connected": self.control.connected if self.control else False,
                "connections": self.control.connections if self.control else 0,
                "lastError": self.control.last_error if self.control else None,
                "consoleName": console_info.get("consoleName"),
                "protectVersion": console_info.get("protectVersion"),
                "protectAiSettings": protect_ai,
                "protectFaceRecognitionUpdatedAtMs": (
                    self.control.protect_face_recognition_updated_at_ms if self.control else None
                ),
                "commands": dict(self.control.command_counts) if self.control else {},
            },
            "search": {
                "connected": self.search.connected if self.search else False,
                "lastError": self.search.last_error if self.search else None,
                "queriesServed": self.search.queries_served if self.search else 0,
                "imageQueriesServed": self.search.image_queries_served if self.search else 0,
                "semanticIndex": (
                    self.search.semantic_index.status()
                    if self.search
                    else {"ready": False, "supported": False}
                ),
            },
            "aiport": self.aiport.status() if self.aiport else {"enabled": False},
            "worker": self.worker.status() if self.worker else {},
            "vision": {
                "provider": self.config.vision.provider if ai_key else "disabled",
                "model": self.config.vision.model if ai_key else "",
                "baseUrl": self.config.vision.base_url if ai_key else "",
                "frameLayout": self.config.vision.frame_layout,
                "maxFrames": self.config.vision.max_frames,
                "ready": ai_key and getattr(self.vision, "enabled", False) and not vision_auth_error,
                "lastError": vision_auth_error,
                **(
                    {"protectAiSummary": protect_ai["aiSummary"]}
                    if ai_key and "aiSummary" in protect_ai
                    else {}
                ),
            },
            "cameras": {
                cid: cam.name for cid, cam in self.config.cameras.items() if cam.name
            },
            "acceleration": self._acceleration_status(inference),
            "inference": inference,
            "faces": self.faces.status() if self.faces else {"enabled": False},
            "enhance": self.enhancer.status() if self.enhancer else {"enabled": False},
            "stt": self._stt_status(protect_ai),
            "lpr": self._lpr_status(),
            "embeddings": (
                {
                    "enabled": True,
                    "backend": self.config.embeddings.backend,
                    "provider": getattr(self.embedder, "active_provider", "ready"),
                    "retroactiveProcessing": bool(
                        self.control.retroactive_enabled if self.control else False
                    ),
                    "retroactiveMaxQueued": self.config.embeddings.retroactive_max_queued,
                    "retroactiveBatchDelayMs": self.config.embeddings.retroactive_batch_delay_ms,
                    **(self.embedder.status() if hasattr(self.embedder, "status") else {}),
                }
                if emb_enabled
                else {"enabled": False}
            ),
        }

    def _acceleration_status(self, inference: dict[str, dict[str, Any]]) -> dict[str, Any]:
        accel = self.config.acceleration
        active: dict[str, str] = {}
        if self.config.device.enabled and self.config.embeddings.enabled and self.embedder is not None:
            active["embeddingsVision"] = str(getattr(self.embedder, "active_provider", "unloaded"))
            text_prov = getattr(self.embedder, "text_active_provider", None)
            if text_prov is not None:
                active["embeddingsText"] = str(text_prov)
        if self.aiport is not None:
            det = getattr(self.aiport, "detector", None)
            if det is not None:
                active["aiportDetector"] = str(getattr(det, "active_provider", "unloaded"))
        if self.faces is not None:
            active["faceDetector"] = str(
                getattr(self.faces.analyzer, "detector_provider", "unloaded")
            )
            active["faceRecognizer"] = str(
                getattr(self.faces.analyzer, "recognizer_provider", "unloaded")
            )
        if self.lpr is not None:
            active["lprDetector"] = str(getattr(self.lpr, "detector_provider", "unloaded"))
            active["lprOcr"] = str(getattr(self.lpr, "ocr_provider", "unloaded"))
        if self.enhancer is not None:
            active["faceEnhancer"] = str(getattr(self.enhancer, "active_provider", "unloaded"))
        if self.stt is not None:
            enc_prov = getattr(self.stt, "encoder_provider", None)
            dec_prov = getattr(self.stt, "decoder_provider", None)
            if enc_prov is not None:
                active["sttEncoder"] = str(enc_prov)
            if dec_prov is not None:
                active["sttDecoder"] = str(dec_prov)
        return {
            "enabled": accel.enabled,
            "provider": accel.provider,
            "openvinoAvailable": openvino_available(),
            "openvinoDevice": accel.openvino_device,
            "cacheDir": accel.openvino_cache_dir,
            "precision": accel.openvino_precision,
            "gpuLargeAllocations": accel.openvino_gpu_large_allocations,
            "coremlAvailable": coreml_available(),
            "coremlComputeUnits": accel.coreml_compute_units,
            "coremlModelFormat": accel.coreml_model_format,
            "coremlCacheDir": accel.coreml_cache_dir,
            "cudaAvailable": cuda_available(),
            "migraphxAvailable": migraphx_available(),
            "migraphxPrecision": accel.migraphx_precision,
            "migraphxCacheDir": accel.migraphx_cache_dir,
            "ffmpegHwaccel": accel.ffmpeg_hwaccel,
            "ffmpegDevice": accel.ffmpeg_device,
            "activeProviders": active,
            "fallbacks": {
                label: {
                    "requestedProvider": model["requestedProvider"],
                    "reason": model["fallbackReason"],
                }
                for label, model in inference.items() if model["fellBack"]
            },
            **self._acceleration_report(),
            "gpuWatchdog": GPU_WATCHDOG.status(),
        }

    def _probe_acceleration(self) -> None:
        self._accel_report = acceleration_diagnostics(self.config.acceleration, self.config.ffmpeg_path)
        self._accel_report_at = time.monotonic()

    def _acceleration_report(self) -> dict[str, Any]:
        """Hardware diagnostics for the status page, kept off the event loop.

        A probe can run ffmpeg or a Python child for several seconds, and a failed VA-API
        probe is retried every minute. Status requests therefore serve the last report and
        refresh a stale one on a worker thread.
        """
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            loop = None
        if self._accel_report is None or loop is None:
            self._probe_acceleration()
        elif (
            time.monotonic() - self._accel_report_at >= _ACCEL_DIAGNOSTICS_TTL_S
            and (self._accel_refresh is None or self._accel_refresh.done())
        ):
            self._accel_refresh = loop.create_task(
                self._refresh_acceleration(), name="keystone-accel-diagnostics"
            )
        assert self._accel_report is not None
        return self._accel_report

    async def _refresh_acceleration(self) -> None:
        try:
            await asyncio.to_thread(self._probe_acceleration)
        except Exception:
            LOG.exception("Hardware diagnostics refresh failed; keeping the last report")
            self._accel_report_at = time.monotonic()

    def get_activity(self) -> list[dict[str, Any]]:
        return self.history.latest_activity()

    def _live_activity(self) -> list[dict[str, Any]]:
        items = list(self.worker.recent_activity) if self.worker else []
        if self.aiport:
            items.extend(self.aiport.recent_activity)
        items.sort(key=lambda item: item.get("timestamp", 0), reverse=True)
        return items[:ACTIVITY_MAX_ITEMS]

    def _lpr_status(self) -> dict[str, Any]:
        if self.lpr is None:
            return {"enabled": False}
        worker = self.worker.status() if self.worker else {}
        return {
            **self.lpr.status(),
            "aiKeyEvents": worker.get("lprEvents", 0),
            "aiKeyPlates": worker.get("lprPlates", 0),
            "aiKeyUploads": worker.get("lprUploads", 0),
        }

    def _stt_status(self, protect_ai: dict[str, bool]) -> dict[str, Any]:
        if self.stt is None:
            return {"enabled": False}
        worker = self.worker.status() if self.worker else {}
        return {
            "enabled": True,
            **self.stt.status(),
            **(
                {"protectEnabled": protect_ai["stt"]}
                if "stt" in protect_ai
                else {}
            ),
            "queued": worker.get("sttQueued", 0),
            "active": worker.get("sttActive", 0),
            "completed": worker.get("sttCompleted", 0),
            "failed": worker.get("sttFailed", 0),
            "segments": worker.get("sttSegments", 0),
            "empty": worker.get("sttEmpty", 0),
        }

    async def start(self) -> None:
        if self.config.controller.trusted_peers:
            LOG.warning(
                "controller.trusted_peers allows these additional Protect adoption sources: %s. "
                "Behind a shared NAT gateway, any host on that network arrives with the same IP.",
                ", ".join(self.config.controller.trusted_peers),
            )
        ai_key = self.config.device.enabled

        # Pin controller TLS fingerprints (control/media share :7442/:7444; search :7443 may differ)
        control_fp, _ = await asyncio.to_thread(
            load_or_pin_fingerprint,
            self.config.state_dir,
            "control",
            self.config.controller.host,
            self.config.controller.control_port,
            configured_fingerprint=self.config.controller.control_fingerprint,
            auto_pin=self.config.controller.auto_pin_tls,
        )

        search_fp: str | None = None
        client_ssl = None
        server_ssl = None
        if ai_key:
            assert self.store is not None
            assert self.embedder is not None
            cert_path, key_path = ensure_device_certificate(
                self.config.state_dir, self.store.mac, self.config.device.advertise_ip
            )
            client_ssl = build_client_ssl_context(cert_path, key_path)
            server_ssl = (
                build_server_ssl_context(cert_path, key_path)
                if self.config.device.mgmt_use_tls
                else None
            )
            if self.config.embeddings.enabled:
                try:
                    search_fp, _ = await asyncio.to_thread(
                        load_or_pin_fingerprint,
                        self.config.state_dir,
                        "search",
                        self.config.controller.host,
                        self.config.controller.search_port,
                        configured_fingerprint=self.config.controller.search_fingerprint,
                        auto_pin=self.config.controller.auto_pin_tls,
                    )
                except Exception as exc:
                    LOG.warning(
                        "Could not fetch search port :%d cert at startup (%s); will retry pinning when connecting",
                        self.config.controller.search_port,
                        exc,
                    )
                # Warm up CLIP embedder in background or upfront so Find Anything answers immediately
                await self.embedder.prepare()

        # Face models + gallery. Failures degrade to "no identities" instead of blocking captions.
        if self.faces is not None:
            try:
                await self.faces.prepare()
            except Exception as exc:
                self.faces.last_error = str(exc)
                LOG.error("Face recognition disabled: %s", exc)

        # Face enhancement loads lazily on the first enhanceImage unless preload is requested.
        if self.enhancer is not None and self.config.enhance.preload:
            try:
                await self.enhancer.prepare()
            except Exception as exc:
                self.enhancer.last_error = str(exc)
                LOG.error("Face enhancer preload failed (will retry on demand): %s", exc)

        # Whisper model download/load. Failures are logged; jobs still answer Protect with an
        # empty transcript (the transcriber retries prepare() lazily on the next job).
        if self.stt is not None:
            try:
                await self.stt.prepare()
            except Exception as exc:
                LOG.error("Speech-to-text model not ready: %s", exc)

        # License plate models. A failure leaves LPR off for the AI Port (which only runs a
        # ready recognizer); AI Key jobs retry prepare() lazily on the next vehicle event.
        if self.lpr is not None:
            try:
                await self.lpr.prepare()
            except Exception as exc:
                LOG.error("License plate recognition not ready: %s", exc)

        if ai_key:
            assert self.store is not None
            assert self.vision is not None
            assert self.embedder is not None
            assert client_ssl is not None
            self.worker = WorkerService(
                self.config,
                self.store,
                self.vision,
                self.embedder,
                self.vocab,
                self.notifier,
                client_ssl_context=client_ssl,
                media_fingerprint=control_fp,
                faces=self.faces,
                enhancer=self.enhancer,
                stt=self.stt,
                lpr=self.lpr,
                history=self.history,
            )
            self.search = SearchService(
                self.config,
                self.store,
                self.embedder,
                self.vocab,
                client_ssl_context=client_ssl,
                search_fingerprint=search_fp,
                media_fingerprint=control_fp,
            )

            async def _on_adopted() -> None:
                if self.search is not None:
                    await self.search.start()

            def _on_reset_notify() -> None:
                if self.discovery is not None:
                    self.discovery.ensure_unicast_announce_loop()

            async def _on_reset() -> None:
                if self.search is not None:
                    await self.search.stop()

            self.control = ControlService(
                self.config,
                self.store,
                client_ssl_context=client_ssl,
                expected_fingerprint=control_fp,
                job_handler=self.worker.submit,
                queue_status=self.worker.status,
                on_adopted=_on_adopted,
                on_reset=_on_reset,
                on_reset_notify=_on_reset_notify,
            )

            # 1. Start HTTPS management API (/api/info, /api/adopt)
            mgmt_app = self.control.create_mgmt_app()
            self._mgmt_runner = web.AppRunner(
                mgmt_app, access_log=None, keepalive_timeout=HTTP_KEEPALIVE_TIMEOUT_S
            )
            await self._mgmt_runner.setup()
            mgmt_site = ControllerSite(
                self._mgmt_runner,
                self.control.peer_gate,
                host=self.config.device.bind_host,
                port=self.config.device.mgmt_port,
                ssl_context=server_ssl,
            )
            try:
                await mgmt_site.start()
            except OSError as exc:
                await self._mgmt_runner.cleanup()
                self._mgmt_runner = None
                if exc.errno == errno.EADDRINUSE:
                    msg = (
                        f"AI Key management listener failed to bind "
                        f"{self.config.device.bind_host}:{self.config.device.mgmt_port} "
                        "(address already in use). Free that port, set device.bind_host to a dedicated "
                        "LAN IP, or run Keystone on a dedicated IP (Docker macvlan)."
                    )
                    LOG.error("%s", msg)
                    raise OSError(exc.errno, msg) from exc
                raise
            LOG.info(
                "Management %s listening on %s:%d",
                "HTTPS" if server_ssl else "HTTP",
                self.config.device.bind_host,
                self.config.device.mgmt_port,
            )

        # 2. Start optional status web UI
        if self.config.web.enabled:
            await asyncio.to_thread(self._probe_acceleration)
            ui_app = create_status_app(
                self.get_status,
                lambda: list(self.worker.recent_events) if self.worker else [],
                self._live_activity,
                history=self.history,
                allowed_clients=self.config.web.allowed_clients,
                allowed_hosts=self.config.web.allowed_hosts,
            )
            self._web_runner = web.AppRunner(
                ui_app, access_log=None, keepalive_timeout=HTTP_KEEPALIVE_TIMEOUT_S
            )
            await self._web_runner.setup()
            ui_site = web.TCPSite(
                self._web_runner,
                host=self.config.web.bind_host,
                port=self.config.web.port,
            )
            try:
                await ui_site.start()
            except OSError as exc:
                await self._web_runner.cleanup()
                self._web_runner = None
                if exc.errno == errno.EADDRINUSE:
                    msg = (
                        f"Status UI failed to bind {self.config.web.bind_host}:{self.config.web.port} "
                        "(address already in use). Change web.port or set web.enabled: false."
                    )
                    LOG.error("%s", msg)
                    raise OSError(exc.errno, msg) from exc
                raise
            LOG.info(
                "Status UI listening on http://%s:%d",
                self.config.web.bind_host,
                self.config.web.port,
            )

        # 3. Start worker, optional AI Port X, UDP discovery, control WSS, and search WSS
        if self.worker is not None:
            await self.worker.start()

        if self.config.aiport.enabled:
            def _on_aiport_reset() -> None:
                if self.discovery is not None:
                    self.discovery.ensure_unicast_announce_loop()

            self.aiport = AiPortService(
                self.config,
                expected_fingerprint=control_fp,
                history=self.history,
                face_recognizer=self.faces,  # shared instance: zero duplicate model RAM
                lpr=self.lpr,  # shared instance: zero duplicate model RAM
                embedder=self.embedder if self.config.embeddings.enabled else None,
                on_reset=_on_aiport_reset,
            )
            if self.worker is not None:
                self.worker.detector = getattr(self.aiport, "detector", None)
                self.worker.wait_for_live_detection = self.aiport.wait_for_detection_idle
            await self.aiport.start()

        if self.config.device.discovery_enabled:
            targets: list[DiscoveryTarget] = []
            if self.control is not None and self.store is not None:
                store = self.store
                targets.append(
                    DiscoveryTarget(
                        mac=store.mac,
                        advertise_ip=self.config.device.advertise_ip,
                        hostname=self.config.device.hostname,
                        info_provider=self.control.get_info,
                        adopted_provider=lambda: store.adopted,
                    )
                )
            if self.aiport is not None:
                aiport = self.aiport
                targets.append(
                    DiscoveryTarget(
                        mac=aiport.mac,
                        advertise_ip=aiport.advertise_ip,
                        hostname=self.config.aiport.hostname,
                        info_provider=aiport.get_discovery_info,
                        adopted_provider=lambda: aiport.adopted,
                    )
                )
            self.discovery = DiscoveryService(
                port=self.config.device.discovery_port,
                targets=targets,
                unicast_controller_host=self.config.controller.host,
                unicast_controller_port=self.config.device.discovery_controller_port,
            )
            await self.discovery.start()

        if self.control is not None:
            await self.control.start()
        if self.search is not None and self.config.embeddings.enabled:
            await self.search.start()

        if self.store is not None:
            LOG.info(
                "%s v%s ready (MAC=%s, IP=%s, controller=%s, adopted=%s, aiport=%s)",
                APP_NAME,
                APP_VERSION,
                self.store.mac,
                self.config.device.advertise_ip,
                self.config.controller.host,
                self.store.adopted,
                self.aiport.mac if self.aiport else "disabled",
            )
        else:
            LOG.info(
                "%s v%s ready (AI-Port-only mode, IP=%s, controller=%s, aiport=%s)",
                APP_NAME,
                APP_VERSION,
                self.config.effective_aiport_advertise_ip,
                self.config.controller.host,
                self.aiport.mac if self.aiport else "disabled",
            )

    async def stop(self) -> None:
        aiport_cleanup_ok = True
        if self.discovery is not None:
            await self.discovery.stop()
            self.discovery = None
        if self.aiport is not None:
            aiport_cleanup_ok = await self.aiport.stop()
            if aiport_cleanup_ok:
                self.aiport = None
        # Stop control first: its adoption/reset callbacks must be drained before the
        # final search stop, or a queued callback can recreate the search task.
        if self.control is not None:
            await self.control.stop()
        if self.search is not None:
            await self.search.stop()
        if self.worker is not None:
            await self.worker.stop()
        if self._mgmt_runner is not None:
            await self._mgmt_runner.cleanup()
            self._mgmt_runner = None
        if self._web_runner is not None:
            await self._web_runner.cleanup()
            self._web_runner = None
        if self._accel_refresh is not None:
            # The probe thread cannot be interrupted; it ends on its own subprocess timeouts.
            await asyncio.gather(self._accel_refresh, return_exceptions=True)
            self._accel_refresh = None
        if self.enhancer is not None:
            await self.enhancer.close()
        if self.vision is not None:
            await self.vision.close()
        if self.embedder is not None:
            await self.embedder.close()
        if self.stt is not None:
            await self.stt.close()
        await self.notifier.close()
        self.history.close()
        if not aiport_cleanup_ok:
            LOG.error(
                "AI Port shutdown left camera retirements incomplete; service retained for retry"
            )

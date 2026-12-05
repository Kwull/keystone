"""Optional rich event notifications via HTTP webhook and/or MQTT."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import Any

import aiohttp

from .brand import APP_SLUG, USER_AGENT
from .config import NotifierConfig

LOG = logging.getLogger(__name__)

# A camera ID becomes one MQTT topic level: "/" would add levels, "+" and "#" are wildcards.
_MQTT_LEVEL_UNSAFE = re.compile(r"[^A-Za-z0-9_.:-]")


class EventNotifier:
    """Publishes rich VLM captions and structured attributes to webhooks / MQTT."""

    def __init__(self, config: NotifierConfig) -> None:
        self.config = config
        self._session: aiohttp.ClientSession | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.config.webhook_url or self.config.mqtt_host)

    async def close(self) -> None:
        if self._session is not None and not self._session.closed:
            await self._session.close()
        self._session = None

    async def notify(
        self,
        *,
        camera_id: str,
        event_id: str,
        description: str,
        tags: list[str],
        attributes: dict[str, Any],
        identities: list[dict[str, Any]] | None = None,
    ) -> None:
        if not self.enabled:
            return
        payload = {
            "source": APP_SLUG,
            "timestamp": int(time.time() * 1000),
            "cameraId": camera_id,
            "eventId": event_id,
            "description": description,
            "tags": tags,
            "attributes": attributes,
            # Verified identities: [{"name", "source": face|protect|propagated, "similarity", ...}]
            "identities": identities or [],
            "people": [str(i.get("name")) for i in identities or [] if i.get("name")],
        }
        if self.config.webhook_url:
            await self._send_webhook(payload)
        if self.config.mqtt_host:
            await self._send_mqtt(camera_id, payload)

    async def _send_webhook(self, payload: dict[str, Any]) -> None:
        try:
            if self._session is None or self._session.closed:
                self._session = aiohttp.ClientSession(
                    timeout=aiohttp.ClientTimeout(total=10),
                    headers={"User-Agent": USER_AGENT},
                )
            # A redirect would carry webhook_headers, which can hold a token, to another host.
            async with self._session.post(
                self.config.webhook_url,
                json=payload,
                headers=self.config.webhook_headers,
                allow_redirects=False,
            ) as resp:
                if resp.status >= 300:
                    LOG.warning("Webhook returned HTTP %d", resp.status)
        except Exception as exc:
            LOG.warning("Webhook notification failed: %s", exc)

    async def _send_mqtt(self, camera_id: str, payload: dict[str, Any]) -> None:
        try:
            import aiomqtt  # type: ignore[import-not-found]
        except ImportError:
            LOG.warning("MQTT configured but aiomqtt is not installed (`pip install -e \".[mqtt]\"`)")
            return
        level = _MQTT_LEVEL_UNSAFE.sub("_", camera_id) or "unknown"
        topic = f"{self.config.mqtt_topic_prefix.rstrip('/')}/events/{level}"
        try:
            async with aiomqtt.Client(
                hostname=self.config.mqtt_host,
                port=self.config.mqtt_port,
                username=self.config.mqtt_username or None,
                password=self.config.mqtt_password or None,
            ) as client:
                await client.publish(topic, json.dumps(payload), retain=False)
        except Exception as exc:
            LOG.warning("MQTT notification failed: %s", exc)

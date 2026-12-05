"""Unit and synthetic loopback tests for Keystone virtual AI Port X (0xa5f5)."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import shutil
import socket
import ssl
import sys
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import AsyncMock, Mock

import aiohttp
import pytest
from aiohttp import web
from aiohttp.test_utils import make_mocked_request
from PIL import Image

from keystone import aiport, hw_probe
from keystone.aiport import AiPortService, PairedCameraState
from keystone.aiport_detector import (
    Detection,
    MotionGate,
    SmartDetectTracker,
    SnapshotRingBuffer,
)
from keystone.aiport_flv import (
    build_clock_sync_tag,
    normalize_avc_sequence_header,
    parse_flv_destination,
    redact_credentials,
)
from keystone.auth import ControllerSite
from keystone.config import Config
from keystone.discovery import build_discovery_response, parse_discovery_query
from keystone.lpr import PlateDetection
from keystone.tls import (
    build_server_ssl_context,
    cert_fingerprint_sha256,
    ensure_device_certificate,
)


def _make_jpeg(color: tuple[int, int, int] = (200, 40, 40)) -> bytes:
    img = Image.new("RGB", (320, 180), color)
    buf = BytesIO()
    img.save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _FakeDetector:
    async def prepare(self) -> None:
        return None

    async def detect(self, image_bytes: bytes) -> list[Detection]:
        return []


def test_flv_clock_sync_and_destination_parser():
    import struct

    tag = build_clock_sync_tag(12500, 1796144558972)
    assert tag[0] == 0x12
    assert b"onClockSync" in tag
    assert b"streamClock" in tag
    assert b"streamClockBase" in tag
    assert b"wallClock" in tag
    # Verify 16-byte Protect extendedFlv trailer: (clockrate=1000, cts=0, dts=12500)
    data_size = (tag[1] << 16) | (tag[2] << 8) | tag[3]
    assert len(tag) == 11 + data_size + 4 + 16
    assert struct.unpack(">IIq", tag[-16:]) == (1000, 0, 12500)

    host, port, enc = parse_flv_destination("tcp://192.168.1.1:7550?retryInterval=1&connectTimeout=5")
    assert (host, port, enc) == ("192.168.1.1", 7550, False)

    host2, port2, enc2 = parse_flv_destination("tcp://192.168.1.1:7551?encrypted=true")
    assert (host2, port2, enc2) == ("192.168.1.1", 7551, True)

    assert (
        redact_credentials("Error opening rtsp://camera:examplepass@192.0.2.50:554/stream")
        == "Error opening rtsp://camera:***@192.0.2.50:554/stream"
    )

    # Multi-SPS / multi-PPS AVC sequence header (as emitted by Scrypted Nest ONVIF)
    dup_avc = bytes.fromhex(
        "170000000001640028ffe2"
        "001067640028acd201e0089f9601b4284d40"
        "001067640028acd201e0089f9601b4284d40"
        "02000568ee06e0c0000668ee06e0c000fdf8f800"
    )
    canon = normalize_avc_sequence_header(dup_avc)
    assert len(canon) == 37
    assert canon[10] == 0xE1  # single SPS
    assert canon[29] == 0x01  # single PPS
    assert normalize_avc_sequence_header(canon) == canon


@pytest.mark.parametrize(
    ("first_ms", "second_ms", "first_epoch", "second_epoch"),
    [
        (40_000, 8_000, None, None),
        (40_000, 8_000, None, object()),
        (8_000, 40_333, object(), None),
        (16_000, 37_000, object(), object()),
    ],
)
def test_tracker_preserves_tracks_across_clock_changes(
    first_ms, second_ms, first_epoch, second_epoch,
):
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (first,) = tracker.update(
        [person], frame, wall_ms=1_000_000 + first_ms, stream_ms=first_ms,
        clock_epoch=first_epoch, frame_timeline_ms=10_000,
    )
    leave, second = tracker.update(
        [person], frame, wall_ms=1_000_000 + second_ms, stream_ms=second_ms,
        clock_epoch=second_epoch, frame_timeline_ms=10_333,
        box_motion_fn=lambda _: False,
    )
    assert tracker.active
    assert second["descriptors"][0]["trackerID"] == first["descriptors"][0]["trackerID"]
    assert first["edgeType"] == second["edgeType"] == "enter"
    assert leave["edgeType"] == "leave"
    assert leave["clockWall"] == first["clockWall"] == 1_000_000 + first_ms
    assert leave["clockStream"] == first["clockStream"] == first_ms
    (end,) = tracker.update(
        [], frame, wall_ms=1_004_000 + second_ms, stream_ms=second_ms + 4_000,
        clock_epoch=second_epoch,
    )
    assert end["edgeType"] == "leave"
    assert end["clockWall"] >= second["clockWall"]


def test_tracker_expires_missing_track_after_outage_during_clock_switch():
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (enter,) = tracker.update(
        [person], frame, wall_ms=1_008_000, stream_ms=8_000,
        clock_epoch=object(), frame_timeline_ms=40_000,
    )

    (leave,) = tracker.update(
        [], frame, wall_ms=1_070_000, stream_ms=70_000, frame_timeline_ms=70_000,
    )
    assert leave["edgeType"] == "leave"
    assert leave["clockWall"] == enter["clockWall"]
    assert not tracker.active


def test_tracker_ignores_small_backward_wall_clock_adjustment():
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer(), allowed_types={"vehicle", "licensePlate"},
    )
    frame = _make_jpeg()
    vehicle = Detection("vehicle", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (enter,) = tracker.update([vehicle], frame, wall_ms=1_000_000, stream_ms=1000)
    assert enter["edgeType"] == "enter"
    assert tracker.update([vehicle], frame, wall_ms=999_995, stream_ms=995) == []
    assert tracker.active
    assert tracker.last_frame_wall_ms == 1_000_000
    assert tracker.lpr_candidates(tracker.last_frame_wall_ms, lock_conf=0.99)
    # A subsequent forced leave must still use the original clock floor.
    tracker._tracks.clear()
    (leave,) = tracker.update([], frame, wall_ms=999_996, stream_ms=996)
    assert (leave["clockWall"], leave["clockStream"]) == (1_000_000, 1000)


def test_tracker_clamps_small_stream_regression_when_wall_time_advances():
    tracker = SmartDetectTracker(device_id="GATE", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    (enter,) = tracker.update([person], frame, wall_ms=1_000_000, stream_ms=1000)
    (moving,) = tracker.update([person], frame, wall_ms=1_000_500, stream_ms=995)
    assert moving["edgeType"] == "moving"
    assert moving["clockWall"] == 1_000_500
    assert moving["clockStream"] == enter["clockStream"] == 1000


def test_motion_gate_and_smart_detect_tracker_lifecycle():
    gate = MotionGate(threshold=3.0)
    dark = _make_jpeg((10, 10, 10))
    bright = _make_jpeg((180, 180, 180))
    assert gate.has_motion(dark) is True  # first frame initializes baseline
    assert gate.has_motion(dark) is False  # static scene
    assert gate.has_motion(bright) is True  # motion

    snaps = SnapshotRingBuffer(max_items=16)
    tracker = SmartDetectTracker(
        device_id="AABBCCDDEEFF",
        snapshots=snaps,
        confirm_hits=2,
        leave_grace_ms=2000,
        moving_interval_ms=400,
    )
    det = Detection(
        object_type="vehicle",
        confidence=0.62,
        box_1000=(200, 200, 300, 250),
        box_norm=(0.2, 0.2, 0.5, 0.45),
        vehicle_type="car",
    )

    # First hit (below instant_confirm) does not emit enter yet
    assert tracker.update([det], bright, wall_ms=1000, stream_ms=100) == []

    # Second hit confirms track and emits enter
    ev_enter = tracker.update([det], bright, wall_ms=1500, stream_ms=600)
    assert len(ev_enter) == 1
    assert ev_enter[0]["edgeType"] == "enter"
    assert ev_enter[0]["deviceID"] == "AABBCCDDEEFF"
    assert ev_enter[0]["zonesStatus"] == {"1": {"level": 62, "status": "enter"}}
    desc = ev_enter[0]["descriptors"][0]
    assert desc["trackerID"] == 1000
    assert desc["confidenceLevel"] == 62
    assert "id" not in desc and "confidence" not in desc
    assert all(type(v) is int for v in desc["coord"])
    assert all(type(v) is int for v in desc["coord3d"])

    # Moving update after interval
    ev_move = tracker.update([det], bright, wall_ms=2100, stream_ms=1200)
    assert len(ev_move) == 1
    assert ev_move[0]["edgeType"] == "moving"

    # Object disappears past leave_grace_ms -> emits leave with cached crop + full-FoV JPEGs
    ev_leave = tracker.update([], bright, wall_ms=4500, stream_ms=3600)
    assert len(ev_leave) == 1
    leave = ev_leave[0]
    assert leave["edgeType"] == "leave"
    assert leave["zonesStatus"] == {"1": {"level": 62, "status": "leave"}}
    assert len(leave["smartDetectSnapshots"]) == 1
    snap_entry = leave["smartDetectSnapshots"][0]
    assert snap_entry["trackerID"] == 1000
    assert "trackerId" not in snap_entry
    assert snap_entry["smartDetectSnapshotType"] == "vehicle"
    assert snap_entry["boundingBox"] == [200, 200, 300, 250]
    assert "smartDetectSnapshotName" not in snap_entry
    assert leave["trackerIDAttrMap"]["1000"]["trackerId"] == 1000
    assert leave["trackerIDAttrMap"]["1000"]["confidence"] == 62
    assert leave["trackerIDAttrMap"]["1000"]["zone"] == [1]
    assert "trackerIdAttrMap" not in leave
    assert leave["smartDetectSnapshotFullFoVWidth"] == 320
    assert leave["smartDetectSnapshotFullFoVHeight"] == 180
    crop_jpg = snaps.get(snap_entry["smartDetectSnapshot"])
    assert crop_jpg is not None and crop_jpg.startswith(b"\xff\xd8\xff")
    full_jpg = snaps.get(leave["smartDetectSnapshotFullFoV"])
    assert full_jpg is not None and full_jpg.startswith(b"\xff\xd8\xff")


def test_aiport_discovery_tlv():
    mac = "02AABBCCDDEE"
    assert parse_discovery_query(b"\x01\x00\x00\x00", mac) == 0
    pkt = build_discovery_response(
        {"mac": mac, "type": "UP AI PORT X", "sysid": "0xa5f5", "version": "5.0.0", "uptime": 12},
        ip="192.0.2.10",
        hostname="keystone-aiport",
        adopted=False,
    )
    assert b"UP AI PORT X" in pkt
    assert b"\xf5\xa5" in pkt  # 0xa5f5 little-endian


async def test_aiport_adopt_pair_and_snapshot_upload(tmp_path: Path):
    ctrl_dir = tmp_path / "ctrl"
    ctrl_cert, ctrl_key = ensure_device_certificate(ctrl_dir, "021122334455", "127.0.0.1")
    ctrl_ssl = build_server_ssl_context(ctrl_cert, ctrl_key)
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    ctrl_der = x509.load_pem_x509_certificate(ctrl_cert.read_bytes()).public_bytes(
        serialization.Encoding.DER
    )
    ctrl_fp = cert_fingerprint_sha256(ctrl_der)

    ctrl_port = _free_port()
    upload_port = _free_port()
    mgmt_port = _free_port()

    hello_seen = asyncio.Event()
    ready_seen = asyncio.Event()
    flags_seen = asyncio.Event()
    flags_payloads: list[dict] = []
    upload_seen = asyncio.Event()
    uploaded_bytes: list[bytes] = []
    ws_holder: dict[str, web.WebSocketResponse] = {}
    responses: dict[int, dict] = {}

    async def ws_avclient(request: web.Request) -> web.WebSocketResponse:
        assert request.headers.get("camera-model") == "0xa5f5"
        assert request.query.get("token") == "aiport-adopt-token"
        ws = web.WebSocketResponse(protocols=("secure_transfer",))
        await ws.prepare(request)
        ws_holder["ws"] = ws
        async for msg in ws:
            if msg.type != aiohttp.WSMsgType.TEXT:
                continue
            data = json.loads(msg.data)
            fn = data.get("functionName")
            in_resp = int(data.get("inResponseTo") or 0)
            if in_resp:
                responses[in_resp] = data
                continue
            if fn == "ubnt_avclient_hello":
                await ws.send_bytes(
                    json.dumps(
                        {
                            "from": "UniFiVideo",
                            "to": "ubnt_avclient",
                            "responseExpected": False,
                            "functionName": "ubnt_avclient_hello",
                            "inResponseTo": data["messageId"],
                            "messageId": 100,
                            "payload": {"controllerName": "MockHome", "controllerVersion": "7.3.74"},
                        }
                    ).encode("utf-8")
                )
                await ws.send_bytes(
                    json.dumps(
                        {
                            "from": "UniFiVideo",
                            "to": "ubnt_avclient",
                            "responseExpected": True,
                            "functionName": "ubnt_avclient_paramAgreement",
                            "inResponseTo": 0,
                            "messageId": 101,
                            "payload": {"enableStatusCodes": True},
                        }
                    ).encode("utf-8")
                )
                hello_seen.set()
            elif fn == "EventFeatureFlagsUpdated":
                flags_payloads.append(data["payload"])
                flags_seen.set()
            elif fn == "EventAIPortStatus":
                if data["payload"].get("isStreaming") and data["payload"].get("isSmartDetectReady"):
                    ready_seen.set()
        return ws

    async def snapshot_upload(request: web.Request) -> web.Response:
        reader = await request.multipart()
        part = await reader.next()
        assert part is not None and part.name == "payload"
        uploaded_bytes.append(await part.read())
        upload_seen.set()
        return web.json_response({"success": True})

    ctrl_app = web.Application()
    ctrl_app.router.add_get("/camera/1.0/ws", ws_avclient)
    up_app = web.Application()
    up_app.router.add_post("/upload/snap1", snapshot_upload)

    runners = []
    for app, port in ((ctrl_app, ctrl_port), (up_app, upload_port)):
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        await web.TCPSite(runner, "127.0.0.1", port, ssl_context=ctrl_ssl).start()
        runners.append(runner)

    cfg = Config(state_dir=tmp_path / "state")
    cfg.controller.host = "127.0.0.1"
    cfg.controller.control_port = ctrl_port
    cfg.device.bind_host = "127.0.0.1"
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.aiport.mgmt_port = mgmt_port
    cfg.resolve_defaults()

    svc = AiPortService(cfg, expected_fingerprint=ctrl_fp, detector=_FakeDetector())  # type: ignore[arg-type]
    await svc.start()

    try:
        insecure_ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT)
        insecure_ctx.check_hostname = False
        insecure_ctx.verify_mode = ssl.CERT_NONE
        async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(ssl=insecure_ctx)) as sess:
            # Unauthenticated /api/1.2/manage without cookie or credentials must be rejected
            async with sess.post(
                f"https://127.0.0.1:{mgmt_port}/api/1.2/manage",
                json={
                    "mgmt": {
                        "token": "unauth-token",
                        "hosts": [f"127.0.0.1:{ctrl_port}"],
                        "protocol": "wss",
                    }
                },
            ) as r_unauth:
                assert r_unauth.status == 401

            async with sess.post(
                f"https://127.0.0.1:{mgmt_port}/api/1.2/manage",
                json={
                    "username": "ubnt",
                    "password": "ubnt",
                    "mgmt": {
                        "token": "aiport-adopt-token",
                        "hosts": [f"127.0.0.1:{ctrl_port}"],
                        "protocol": "wss",
                    },
                },
            ) as r:
                assert r.status == 200

        await asyncio.wait_for(hello_seen.wait(), timeout=10)
        for _ in range(40):
            if 101 in responses:
                break
            await asyncio.sleep(0.05)
        assert 101 in responses
        assert svc.adopted is True
        assert svc.authenticated is True

        # Verify GetStreamList & ChangeVideoSettings provisioning responses
        ws = ws_holder["ws"]
        for mid, fn in ((199, "GetStreamList"), (200, "ChangeVideoSettings")):
            await ws.send_bytes(
                json.dumps(
                    {
                        "from": "UniFiVideo",
                        "to": "ubnt_avclient",
                        "responseExpected": True,
                        "functionName": fn,
                        "inResponseTo": 0,
                        "messageId": mid,
                        "payload": {},
                    }
                ).encode("utf-8")
            )
        for _ in range(40):
            if 199 in responses and 200 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[199]["payload"] == {"list": []}
        assert "audio" in responses[200]["payload"]
        assert set(responses[200]["payload"]["video"].keys()) == {"video1", "video2", "video3"}

        # Pair a mock ONVIF camera
        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "OnvifStreamControl",
                    "inResponseTo": 0,
                    "messageId": 201,
                    "payload": {
                        "streamUrl": "rtsp://127.0.0.1:1/unused",
                        "width": 1920,
                        "height": 1080,
                        "fps": 25,
                        "audio": False,
                        "streaming": True,
                        "deviceID": "AABBCCDDEEFF",
                    },
                }
            ).encode("utf-8")
        )
        await asyncio.wait_for(flags_seen.wait(), timeout=10)
        await asyncio.wait_for(ready_seen.wait(), timeout=10)
        assert responses[201]["payload"]["status"] == "started"
        assert responses[201]["payload"]["usedPoints"] == 3
        assert flags_payloads[0]["deviceID"] == "AABBCCDDEEFF"
        assert flags_payloads[0]["smartDetect"] == [
            "person",
            "vehicle",
            "animal",
            "lineCrossing",
            "lineCrossingCounting",
            "package",
            "packageMaincam",
        ]
        assert flags_payloads[0]["audio"] == []

        # GetStreamList now lists the paired camera, and ResetAIPortStreams clears it
        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "GetStreamList",
                    "inResponseTo": 0,
                    "messageId": 203,
                    "payload": {},
                }
            ).encode("utf-8")
        )
        for _ in range(40):
            if 203 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[203]["payload"]["list"][0]["deviceID"] == "AABBCCDDEEFF"

        # Trigger GetRequest snapshot upload
        sample_jpg = _make_jpeg((40, 120, 220))
        svc.snapshots.put("smartdetectsnap_zone_1000_1234.jpg", sample_jpg)
        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "GetRequest",
                    "inResponseTo": 0,
                    "messageId": 202,
                    "payload": {
                        "what": "smartDetectZoneSnapshot",
                        "filename": "smartdetectsnap_zone_1000_1234.jpg",
                        "uri": f"https://127.0.0.1:{upload_port}/upload/snap1",
                        "deviceID": "AABBCCDDEEFF",
                    },
                }
            ).encode("utf-8")
        )
        await asyncio.wait_for(upload_seen.wait(), timeout=10)
        assert uploaded_bytes[0] == sample_jpg
        for _ in range(40):
            if 202 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[202]["payload"]["statusCode"] == 200

        await ws.send_bytes(
            json.dumps(
                {
                    "from": "UniFiVideo",
                    "to": "ubnt_avclient",
                    "responseExpected": True,
                    "functionName": "ResetAIPortStreams",
                    "inResponseTo": 0,
                    "messageId": 204,
                    "payload": {},
                }
            ).encode("utf-8")
        )
        for _ in range(40):
            if 204 in responses:
                break
            await asyncio.sleep(0.05)
        assert responses[204]["payload"]["status"] == "ok"
        assert svc._cameras == {}
    finally:
        await svc.stop()
        for runner in runners:
            await runner.cleanup()


async def test_aiport_review_hardening_edge_cases(tmp_path: Path):
    """Regression coverage for auth, token redaction, video channels, zones, snapshots, rollover."""
    from keystone.aiport import PairedCameraState
    from keystone.aiport_detector import parse_protect_zones

    # Token redaction (#6)
    assert (
        redact_credentials("WSServerHandshakeError: wss://192.0.2.1:7442/camera/1.0/ws?token=secret123")
        == "WSServerHandshakeError: wss://192.0.2.1:7442/camera/1.0/ws?token=***"
    )

    # Zone polygon filtering & 60s rollover snapshot reset (#11, #18)
    snaps = SnapshotRingBuffer()
    zones = parse_protect_zones(
        {
            "2": {
                "coord": [500, 0, 1000, 0, 1000, 1000, 500, 1000],
                "objectTypes": ["person"],
            }
        }
    )
    tracker = SmartDetectTracker(
        device_id="AABBCCDDEEFF",
        snapshots=snaps,
        zones=zones,
        confirm_hits=1,
        max_event_ms=5_000,
    )
    frame_a = _make_jpeg((10, 20, 30))
    frame_b = _make_jpeg((200, 210, 220))
    # Person on left half (outside zone 2) -> ignored
    det_outside = Detection("person", 0.9, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    assert tracker.update([det_outside], frame_a, wall_ms=1_000, stream_ms=100) == []

    # Person on right half (inside zone 2) -> enters zone 2 with high conf
    det_in_hi = Detection("person", 0.95, (600, 200, 200, 600), (0.6, 0.2, 0.8, 0.8))
    ev1 = tracker.update([det_in_hi], frame_a, wall_ms=2_000, stream_ms=1_100)
    assert len(ev1) == 1 and ev1[0]["edgeType"] == "enter"
    assert ev1[0]["descriptors"][0]["zones"] == [2]
    assert "2" in ev1[0]["zonesStatus"]

    # Rollover at +6s with lower confidence -> leave uses t=2000, new event resets best to t=8000
    det_in_lo = Detection("person", 0.72, (600, 200, 200, 600), (0.6, 0.2, 0.8, 0.8))
    ev2 = tracker.update([det_in_lo], frame_b, wall_ms=8_000, stream_ms=7_100)
    assert [e["edgeType"] for e in ev2] == ["leave", "enter"]
    assert ev2[0]["smartDetectSnapshots"][0]["clockBestWall"] == 2_000

    # End second event -> must use t=8000, NOT t=2000 from first event
    ev3 = tracker.update([], frame_b, wall_ms=13_000, stream_ms=12_100)
    assert len(ev3) == 1 and ev3[0]["edgeType"] == "leave"
    assert ev3[0]["smartDetectSnapshots"][0]["clockBestWall"] == 8_000

    # Custom enrollment password disables factory ubnt/ubnt fallback (#4)
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.aiport.password = "CustomSecret99!"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    assert svc._password_matches("ubnt", "CustomSecret99!") is True
    assert svc._password_matches("ubnt", "ubnt") is False
    assert svc._password_matches("ui", "ui") is False

    # Empty objectTypes genuinely disables detections (#12)
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = tracker
    svc._cameras["CAM1"] = cam
    svc._handle_smart_detect_settings({"deviceID": "CAM1", "objectTypes": []})
    assert cam.enabled_types == set()
    assert tracker.allowed_types == set()

    # Missing named snapshot or empty requested camera returns 404, not another camera's frame (#8)
    cam.latest_frame = frame_a
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://127.0.0.1/s2")
    svc._cameras["CAM2"] = cam2
    miss_named = await svc._handle_get_request(
        {"what": "smartDetectZoneSnapshot", "filename": "missing.jpg", "uri": "https://127.0.0.1/u", "deviceID": "CAM1"}
    )
    assert miss_named["statusCode"] == 404
    miss_cam2 = await svc._handle_get_request(
        {"what": "snapshot", "filename": "", "uri": "https://127.0.0.1/u", "deviceID": "CAM2"}
    )
    assert miss_cam2["statusCode"] == 404

    # Secondary video2 disable must not stop active video1 destination (#9)
    res = await svc._handle_change_video_settings(
        {
            "deviceID": "CAM1",
            "video": {
                "video1": {
                    "avSerializer": {
                        "destinations": ["tcp://127.0.0.1:7550"],
                        "parameters": {"streamName": "CAM1_high"},
                    }
                },
                "video2": {
                    "avSerializer": {
                        "destinations": ["file:///dev/null"],
                        "parameters": {"streamName": "CAM1_med"},
                    }
                },
            },
        }
    )
    assert cam.destination == "tcp://127.0.0.1:7550"
    assert res["video"]["video1"]["avSerializer"]["destinations"] == ["tcp://127.0.0.1:7550"]
    await svc._stop_camera_pipelines(cam)


def test_stationary_parked_vehicle_suppression_and_wakeup():
    """Parked vehicles must close cleanly once stationary and stay silent until they move."""
    snaps = SnapshotRingBuffer(max_items=16)
    tracker = SmartDetectTracker(
        device_id="AABBCCDDEEFF",
        snapshots=snaps,
        confirm_hits=1,
        leave_grace_ms=3_500,
        max_event_ms=60_000,
        moving_interval_ms=2_000,
        stationary_timeout_ms=10_000,
    )
    frame_a = _make_jpeg((40, 80, 120))
    frame_b = _make_jpeg((160, 180, 200))

    # Car drives down the driveway (box moves across frames)
    det_arrive_1 = Detection("vehicle", 0.91, (400, 100, 250, 200), (0.40, 0.10, 0.65, 0.30), "car")
    det_arrive_2 = Detection("vehicle", 0.95, (250, 150, 270, 220), (0.25, 0.15, 0.52, 0.37), "car")
    det_parked = Detection("vehicle", 0.95, (108, 190, 285, 235), (0.108, 0.190, 0.393, 0.425), "car")
    det_parked_jitter = Detection("vehicle", 0.95, (109, 190, 285, 235), (0.109, 0.190, 0.394, 0.425), "car")

    ev_enter = tracker.update([det_arrive_1], frame_a, wall_ms=1_000, stream_ms=1_000)
    assert [e["edgeType"] for e in ev_enter] == ["enter"]
    assert tracker.active is True

    # Moves into parking spot at t=4s (best arrival frame)
    tracker.update([det_arrive_2], frame_a, wall_ms=2_500, stream_ms=2_500)
    tracker.update([det_parked], frame_a, wall_ms=4_000, stream_ms=4_000)

    # Sits stationary until t=14s (10s motionless) -> closes arrival event with arrival timestamp
    tracker.update([det_parked_jitter], frame_b, wall_ms=9_000, stream_ms=9_000)
    ev_leave = tracker.update([det_parked], frame_b, wall_ms=14_000, stream_ms=14_000)
    assert [e["edgeType"] for e in ev_leave] == ["leave"]
    assert ev_leave[0]["smartDetectSnapshots"][0]["clockBestWall"] == 4_000
    assert ev_leave[0]["descriptors"][0]["timestamp"] == 4_000
    assert tracker.active is False

    # Stays silent past 60s+ and across brief 1-frame occlusion (no 60s rollover spam!)
    assert tracker.update([det_parked_jitter], frame_b, wall_ms=75_000, stream_ms=75_000) == []
    assert tracker.update([], frame_b, wall_ms=76_000, stream_ms=76_000) == []
    assert tracker.update([det_parked], frame_b, wall_ms=135_000, stream_ms=135_000) == []
    assert tracker.active is False

    # Car starts backing out -> wakes up with a fresh trackerID and emits enter
    det_backing_1 = Detection("vehicle", 0.92, (210, 175, 280, 230), (0.210, 0.175, 0.490, 0.405), "car")
    det_backing_2 = Detection("vehicle", 0.92, (320, 150, 270, 220), (0.320, 0.150, 0.590, 0.370), "car")
    ev_wake_1 = tracker.update([det_backing_1], frame_a, wall_ms=200_000, stream_ms=200_000)
    ev_wake_2 = tracker.update([det_backing_2], frame_a, wall_ms=201_000, stream_ms=201_000)
    woke = ev_wake_1 + ev_wake_2
    assert any(e["edgeType"] == "enter" for e in woke)
    enter_ev = next(e for e in woke if e["edgeType"] == "enter")
    assert enter_ev["descriptors"][0]["trackerID"] != 1000

    # Startup baseline seeding suppresses an already-parked vehicle on restart
    fresh = SmartDetectTracker(device_id="AABBCCDDEEFF", snapshots=snaps, confirm_hits=1)
    fresh.seed_baseline([det_parked], wall_ms=1_000)
    assert fresh.active is False
    assert fresh.update([det_parked_jitter], frame_b, wall_ms=2_000, stream_ms=2_000) == []
    assert fresh.active is False


def test_inbox_motion_gate_blocks_static_ir_false_positives():
    """Uniform IR/exposure shift must not confirm static background boxes; real local motion passes."""
    from PIL import ImageDraw

    def _jpeg_with_box(bg: int, rect: tuple[int, int, int, int] | None = None, fg: int = 220) -> bytes:
        img = Image.new("RGB", (320, 180), (bg, bg, bg))
        if rect is not None:
            ImageDraw.Draw(img).rectangle(rect, fill=(fg, fg, fg))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    gate = MotionGate(threshold=2.0)
    base = _jpeg_with_box(50)
    ir_brighter = _jpeg_with_box(85)  # uniform +35 exposure/IR shift, nothing moved locally
    person_frame = _jpeg_with_box(85, rect=(220, 40, 290, 160), fg=230)

    assert gate.has_motion(base) is True
    assert gate.has_motion(ir_brighter) is True
    # Exposure-compensated box_has_motion rejects static background regions
    assert gate.box_has_motion((0.35, 0.08, 0.50, 0.28)) is False

    snaps = SnapshotRingBuffer(max_items=8)
    tracker = SmartDetectTracker(device_id="AABBCCDDEEFF", snapshots=snaps, confirm_hits=2)
    static_shed = Detection("vehicle", 0.59, (368, 83, 131, 195), (0.368, 0.083, 0.499, 0.278), "car")
    static_tree = Detection("person", 0.71, (749, 284, 56, 301), (0.749, 0.284, 0.805, 0.585))
    assert tracker.update(
        [static_shed, static_tree], ir_brighter, wall_ms=1000, stream_ms=1000, box_motion_fn=gate.box_has_motion
    ) == []
    assert tracker.active is False

    # Real person walks into right side of frame -> local motion inside person box passes, static shed still blocked
    assert gate.has_motion(person_frame) is True
    assert gate.box_has_motion((0.68, 0.20, 0.92, 0.90)) is True
    assert gate.box_has_motion((0.35, 0.08, 0.50, 0.28)) is False

    real_person = Detection("person", 0.88, (690, 220, 210, 670), (0.69, 0.22, 0.90, 0.89))
    ev = tracker.update(
        [static_shed, real_person], person_frame, wall_ms=2000, stream_ms=2000, box_motion_fn=gate.box_has_motion
    )
    assert [e["edgeType"] for e in ev] == ["enter"]
    assert [d["objectType"] for d in ev[0]["descriptors"]] == ["person"]

    # Once confirmed, pausing briefly motionless keeps the active track alive
    assert gate.has_motion(person_frame) is False
    assert gate.box_has_motion((0.69, 0.22, 0.90, 0.89)) is False
    ev_move = tracker.update(
        [real_person], person_frame, wall_ms=3000, stream_ms=3000, box_motion_fn=gate.box_has_motion
    )
    assert [e["edgeType"] for e in ev_move] == ["moving"]


def test_weak_person_needs_consecutive_evidence_before_enter():
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    person = Detection("person", 0.71, (600, 600, 200, 350), (0.6, 0.6, 0.8, 0.95))

    # Motion in the same patch can coincide with intermittent weak person boxes.
    samples = [
        ([person], True),
        ([], True),
        ([person], True),
        ([person], True),
        ([person], False),
        ([person], True),
        ([person], True),
    ]
    for i, (detections, motion) in enumerate(samples):
        assert tracker.update(
            detections, frame, wall_ms=1000 + i * 500, stream_ms=i * 500,
            box_motion_fn=Mock(return_value=motion),
        ) == []

    # A sustained observation still confirms a person standing in place.
    events = tracker.update([person], frame, wall_ms=4500, stream_ms=3500, box_motion_fn=lambda _: True)
    assert [event["edgeType"] for event in events] == ["enter"]
    assert events[0]["descriptors"][0]["firstShownTimeMs"] == 3500


def test_weak_person_moving_between_samples_confirms_on_second_hit():
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    first = Detection("person", 0.65, (300, 300, 200, 500), (0.3, 0.3, 0.5, 0.8))
    moved = Detection("person", 0.67, (360, 300, 200, 500), (0.36, 0.3, 0.56, 0.8))
    assert tracker.update([first], frame, wall_ms=1000, stream_ms=0) == []
    events = tracker.update([moved], frame, wall_ms=1500, stream_ms=500)
    assert [event["edgeType"] for event in events] == ["enter"]


def test_motion_gate_box_has_foreground_rejects_streak_over_static_patch():
    from PIL import ImageDraw

    def _scene(
        *,
        bg: int = 35,
        streak_x: int | None = None,
        person_rect: tuple[int, int, int, int] | None = None,
        lit_right: bool = False,
    ) -> bytes:
        img = Image.new("RGB", (320, 180), (bg, bg, bg))
        draw = ImageDraw.Draw(img)
        if lit_right:
            draw.rectangle((140, 0, 319, 179), fill=(120, 120, 120))
        # Static object permanently present in the bottom-right corner
        draw.rectangle((276, 134, 316, 178), fill=(150, 150, 150))
        if streak_x is not None:
            # Diagonal IR spiderweb strand across the scene clipping the top-right edge of the static patch
            draw.line((streak_x - 180, 0, streak_x + 15, 165), fill=(245, 245, 245), width=5)
        if person_rect is not None:
            draw.rectangle(person_rect, fill=(215, 215, 215))
        buf = BytesIO()
        img.save(buf, format="JPEG", quality=85)
        return buf.getvalue()

    static_box = (0.86, 0.74, 0.99, 0.99)
    person_box = (0.20, 0.25, 0.40, 0.85)
    gate = MotionGate(threshold=1.8)
    base = _scene()
    for _ in range(6):
        gate.has_motion(base)

    # Oscillating bright streak crosses the static object -> motion fires, foreground stays False
    for streak_x in (304, 310, 304, 310):
        assert gate.has_motion(_scene(streak_x=streak_x)) is True
        assert gate.box_has_motion(static_box) is True
        assert gate.box_has_foreground(static_box) is False

    # Newly arrived person passes foreground even after pausing motionless
    with_person = _scene(person_rect=(64, 45, 128, 153))
    assert gate.has_motion(with_person) is True
    assert gate.box_has_foreground(person_box) is True
    assert gate.has_motion(with_person) is False
    assert gate.box_has_motion(person_box) is False
    assert gate.box_has_foreground(person_box) is True

    # Non-uniform lighting switch that settles fast-adapts the background model
    lit = _scene(lit_right=True)
    gate.has_motion(lit)
    for _ in range(8):
        gate.has_motion(lit)
    assert gate.box_has_foreground(static_box) is False

    # Close object covering >50% of the frame must not cancel its own foreground contrast,
    # while a uniform global exposure shift still reports False.
    close_gate = MotionGate(threshold=1.8)
    empty = _scene(bg=40)
    for _ in range(6):
        close_gate.has_motion(empty)
    uniform_shift = _scene(bg=75)
    close_gate.has_motion(uniform_shift)
    assert close_gate.box_has_foreground((0.10, 0.10, 0.85, 0.90)) is False

    close_gate = MotionGate(threshold=1.8)
    for _ in range(6):
        close_gate.has_motion(empty)
    close_box = (0.05, 0.05, 0.90, 0.95)  # ~76% of the frame
    close_person_frame = _scene(bg=40, person_rect=(16, 9, 288, 171))
    assert close_gate.has_motion(close_person_frame) is True
    assert close_gate.box_has_foreground(close_box) is True
    assert close_gate.box_has_foreground((0.0, 0.0, 1.0, 1.0)) is True

    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    close_det = Detection("person", 0.90, (50, 50, 850, 900), close_box)
    ev = tracker.update(
        [close_det],
        close_person_frame,
        wall_ms=1000,
        stream_ms=0,
        box_motion_fn=lambda _: True,
        box_foreground_fn=close_gate.box_has_foreground,
    )
    assert [e["edgeType"] for e in ev] == ["enter"]
    # Pausing motionless after confirmation keeps the track active
    close_gate.has_motion(close_person_frame)
    ev_pause = tracker.update(
        [close_det],
        close_person_frame,
        wall_ms=1500,
        stream_ms=500,
        box_motion_fn=close_gate.box_has_motion,
        box_foreground_fn=close_gate.box_has_foreground,
    )
    assert [e["edgeType"] for e in ev_pause] == ["moving"]


def test_static_background_patch_never_confirms_without_foreground_or_translation():
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    boxes = [
        (0.876, 0.783, 0.999, 0.995),
        (0.876, 0.752, 0.998, 0.995),  # slight top-edge jitter (IoU ~0.86, shift < 0.02)
        (0.875, 0.771, 0.998, 0.996),
    ]
    # Sustained consecutive hits, including a spike above instant_confirm_conf, stay unconfirmed
    for i in range(10):
        box = boxes[i % len(boxes)]
        conf = 0.88 if i == 4 else 0.62
        det = Detection("person", conf, (876, 760, 122, 235), box)
        events = tracker.update(
            [det],
            frame,
            wall_ms=1000 + i * 500,
            stream_ms=i * 500,
            box_motion_fn=lambda _: True,
            box_foreground_fn=lambda _: False,
        )
        assert events == []

    # Intermittent foreground glitches separated by background-matching frames must reset
    # the confirmation streak rather than accumulating into an enter event.
    for offset, fg in enumerate((True, False, False, True, True, False, True, True)):
        transient = Detection("person", 0.64, (876, 760, 122, 235), boxes[0])
        assert (
            tracker.update(
                [transient],
                frame,
                wall_ms=6000 + offset * 500,
                stream_ms=5000 + offset * 500,
                box_motion_fn=lambda _: True,
                box_foreground_fn=lambda _, ok=fg: ok,
            )
            == []
        )

    # Separate single-frame foreground glitches (even separated by motionless frames)
    # cannot confirm a stationary vehicle, and motionless unconfirmed tracks clear active state.
    veh_tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    veh = Detection("vehicle", 0.62, (100, 300, 300, 300), (0.1, 0.3, 0.4, 0.6), "car")
    for offset, (motion, fg) in enumerate(
        (
            (True, False),
            (True, True),
            (True, False),
            (True, True),
            (True, False),
            (False, False),
            (True, True),
        )
    ):
        assert (
            veh_tracker.update(
                [veh],
                frame,
                wall_ms=1000 + offset * 500,
                stream_ms=offset * 500,
                box_motion_fn=lambda _, m=motion: m,
                box_foreground_fn=lambda _, ok=fg: ok,
            )
            == []
        )
        if not motion:
            assert veh_tracker.active is False

    # Foreground-rejected unconfirmed tracks must never transition to stationary after
    # stationary_timeout_ms and bypass foreground checks on minor box-resize jitter.
    timeout_tracker = SmartDetectTracker(
        device_id="camera", snapshots=SnapshotRingBuffer(), stationary_timeout_ms=2_000
    )
    anchor_det = Detection("person", 0.70, (200, 200, 200, 200), (0.20, 0.20, 0.40, 0.40))
    # Resize to IoU ~0.70, center shift 0.03 (triggers wake_iou < 0.72, but below clear_move)
    jitter_det = Detection("person", 0.70, (200, 200, 200, 286), (0.20, 0.20, 0.40, 0.486))
    for i in range(6):
        assert (
            timeout_tracker.update(
                [anchor_det],
                frame,
                wall_ms=1000 + i * 500,
                stream_ms=i * 500,
                box_motion_fn=lambda _: True,
                box_foreground_fn=lambda _: False,
            )
            == []
        )
    for j in range(3):
        assert (
            timeout_tracker.update(
                [jitter_det],
                frame,
                wall_ms=4000 + j * 500,
                stream_ms=3000 + j * 500,
                box_motion_fn=lambda _: True,
                box_foreground_fn=lambda _: False,
            )
            == []
        )


@pytest.mark.parametrize("conf", [0.65, 0.85])
def test_low_contrast_moving_person_confirms_once_box_translates(conf):
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    frame = _make_jpeg()
    # Both weak and high-confidence dark-on-dark detections wait for translation before
    # confirming, preserving their initial anchor across sub-threshold steps.
    steps = [
        Detection("person", conf, (100, 480, 200, 480), (0.10, 0.48, 0.30, 0.96)),
        Detection("person", conf, (130, 480, 200, 480), (0.13, 0.48, 0.33, 0.96)),
        Detection("person", conf, (160, 480, 200, 480), (0.16, 0.48, 0.36, 0.96)),
    ]
    assert (
        tracker.update(
            [steps[0]], frame, wall_ms=1000, stream_ms=0,
            box_motion_fn=lambda _: True, box_foreground_fn=lambda _: False,
        )
        == []
    )
    assert (
        tracker.update(
            [steps[1]], frame, wall_ms=1500, stream_ms=500,
            box_motion_fn=lambda _: True, box_foreground_fn=lambda _: False,
        )
        == []
    )
    events = tracker.update(
        [steps[2]], frame, wall_ms=2000, stream_ms=1000,
        box_motion_fn=lambda _: True, box_foreground_fn=lambda _: False,
    )
    assert [event["edgeType"] for event in events] == ["enter"]


def test_stationary_person_with_foreground_and_exempt_types_still_confirm():
    frame = _make_jpeg()
    # Weak stationary person WITH real foreground confirms on the 3rd consecutive hit
    tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    person = Detection("person", 0.68, (300, 300, 200, 500), (0.3, 0.3, 0.5, 0.8))
    for i in range(2):
        assert (
            tracker.update(
                [person], frame, wall_ms=1000 + i * 500, stream_ms=i * 500,
                box_motion_fn=lambda _: True, box_foreground_fn=lambda _: True,
            )
            == []
        )
    events = tracker.update(
        [person], frame, wall_ms=2000, stream_ms=1000,
        box_motion_fn=lambda _: True, box_foreground_fn=lambda _: True,
    )
    assert [event["edgeType"] for event in events] == ["enter"]

    # High-confidence person WITH real foreground still instant-confirms on hit 1
    instant_tracker = SmartDetectTracker(device_id="camera", snapshots=SnapshotRingBuffer())
    strong = Detection("person", 0.85, (300, 300, 200, 500), (0.3, 0.3, 0.5, 0.8))
    instant_events = instant_tracker.update(
        [strong], frame, wall_ms=1000, stream_ms=0,
        box_motion_fn=lambda _: True, box_foreground_fn=lambda _: True,
    )
    assert [event["edgeType"] for event in instant_events] == ["enter"]

    # Packages and license-plate detections bypass foreground gating
    exempt_tracker = SmartDetectTracker(
        device_id="camera",
        snapshots=SnapshotRingBuffer(),
        allowed_types={"package", "vehicle", "licensePlate"},
    )
    pkg = Detection("package", 0.60, (400, 700, 120, 120), (0.4, 0.7, 0.52, 0.82))
    plate = PlateDetection(
        text="ABC1234", confidence=0.9, det_score=0.9,
        box_norm=(0.2, 0.5, 0.3, 0.55), box_1000=(200, 500, 100, 50),
    )
    veh = Detection("vehicle", 0.62, (100, 300, 300, 300), (0.1, 0.3, 0.4, 0.6), "car", plate=plate)
    exempt_events = exempt_tracker.update(
        [pkg, veh], frame, wall_ms=1000, stream_ms=0,
        box_motion_fn=lambda _: False, box_foreground_fn=lambda _: False,
    )
    assert [event["edgeType"] for event in exempt_events] == ["enter"]
    assert {d["objectType"] for d in exempt_events[0]["descriptors"]} == {"package", "vehicle"}


async def test_aiport_send_msg_handles_closing_transport_and_terminate_process(tmp_path: Path):
    import sys

    from keystone.aiport_flv import terminate_process

    # _send_msg must swallow ClientConnectionResetError cleanly when transport closes mid-RPC
    class _ClosingWS:
        closed = False

        async def send_str(self, _data: str) -> None:
            raise aiohttp.ClientConnectionResetError("Cannot write to closing transport")

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._ws = _ClosingWS()  # type: ignore[assignment]
    assert await svc._send_msg("GetStreamList", {"list": []}) == 0

    # terminate_process must reap a subprocess cleanly without leaving zombies
    proc = await asyncio.create_subprocess_exec(sys.executable, "-c", "import time; time.sleep(30)")
    await terminate_process(proc, timeout=0.5)
    assert proc.returncode is not None


def test_rewrite_metadata_stream_name_handles_arbitrary_lengths():
    import struct

    from keystone.aiport_flv import (
        _STREAM_NAME_PLACEHOLDER,
        _amf0_string,
        _rewrite_metadata_stream_name,
        encode_amf0_object,
    )

    # Simulate ffmpeg's lowercase "streamname" key in onMetaData alongside other keys
    orig = _amf0_string("onMetaData") + encode_amf0_object(
        {"width": 1920.0, "streamname": _STREAM_NAME_PLACEHOLDER, "height": 1080.0}
    )
    for target in ("short", "kZMQtniKeq7jKYtq", "a_much_longer_stream_name_than_placeholder_12345"):
        rewritten = _rewrite_metadata_stream_name(orig, target)
        expected_entry = b"\x00\x0astreamName\x02" + struct.pack(">H", len(target)) + target.encode()
        assert expected_entry in rewritten
        assert b"streamname" not in rewritten
        assert b"width" in rewritten and b"height" in rewritten

    # Fallback when no streamName key exists in metadata
    bare = _amf0_string("onMetaData") + encode_amf0_object({"width": 1920.0})
    fallback = _rewrite_metadata_stream_name(bare, "NEW_STREAM")
    assert b"\x00\x0astreamName\x02\x00\x0aNEW_STREAM" in fallback


async def test_flv_relay_multichannel_fanout_and_isolation(tmp_path: Path):
    """One ffmpeg RTSP reader fans out to video1 + mid-stream video2 without restarting."""
    import stat
    import struct
    import sys

    from keystone.aiport_flv import (
        FlvStreamRelay,
        _amf0_string,
        build_flv_tag,
        encode_amf0_object,
    )

    # Tiny fake ffmpeg script emitting a valid FLV stream on stdout
    avc_seq = bytes.fromhex(
        "170000000001640028ffe100046764002801000468ee06e0"
    )
    aac_seq = bytes.fromhex("af001190")
    keyframe = b"\x17\x01\x00\x00\x00\x00\x00\x00\x04\x65\x88\x84\x21"
    pframe = b"\x27\x01\x00\x00\x00\x00\x00\x00\x04\x41\x9a\x22\x10"
    audio_pkt = b"\xaf\x01\xde\xad\xbe\xef"
    meta_body = _amf0_string("onMetaData") + encode_amf0_object(
        {"width": 1920.0, "streamname": "__KEYSTONE_STREAM__"}
    )

    fake_ffmpeg = tmp_path / "fake_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import sys, time",
                f"meta = {build_flv_tag(0x12, meta_body, 0, extended=False)!r}",
                f"avc = {build_flv_tag(0x09, avc_seq, 0, extended=False)!r}",
                f"aac = {build_flv_tag(0x08, aac_seq, 0, extended=False)!r}",
                f"kf = {keyframe!r}",
                f"pf = {pframe!r}",
                f"au = {audio_pkt!r}",
                "def tag(t, payload, ts):",
                "    sz = len(payload)",
                "    hdr = bytes([t, (sz>>16)&255, (sz>>8)&255, sz&255, (ts>>16)&255, (ts>>8)&255, ts&255, (ts>>24)&255, 0, 0, 0])",
                "    return hdr + payload + (11 + sz).to_bytes(4, 'big')",
                "out = sys.stdout.buffer",
                "out.write(b'FLV\\x01\\x05\\x00\\x00\\x00\\x09\\x00\\x00\\x00\\x00')",
                "out.write(meta + avc + aac)",
                "out.flush()",
                "ts = 0",
                "for i in range(400):",
                "    out.write(tag(0x09, kf if i % 20 == 0 else pf, ts))",
                "    out.write(tag(0x08, au, ts + 10))",
                "    out.flush()",
                "    ts += 40",
                "    time.sleep(0.02)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(fake_ffmpeg.stat().st_mode | stat.S_IXUSR)

    received: list[bytearray] = []
    writers: list[asyncio.StreamWriter] = []
    closed_flags: list[asyncio.Event] = []

    async def handle_ingest(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        buf = bytearray()
        done = asyncio.Event()
        received.append(buf)
        writers.append(writer)
        closed_flags.append(done)
        try:
            while True:
                chunk = await reader.read(8192)
                if not chunk:
                    break
                buf.extend(chunk)
        finally:
            done.set()
            writer.close()

    server = await asyncio.start_server(handle_ingest, "127.0.0.1", 0)
    port = server.sockets[0].getsockname()[1]
    dest = f"tcp://127.0.0.1:{port}?retryInterval=1"

    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="025219A24DD8",
        rtsp_url="rtsp://127.0.0.1/mock",
        destination=dest,
        stream_name="HIGH_REC_001",
        channel="video1",
        include_audio=True,
    )
    try:
        relay.start()
        for _ in range(80):
            if received and len(received[0]) > 200:
                break
            await asyncio.sleep(0.05)
        assert len(received) == 1
        assert bytes(received[0][:4]) == b"FLV\x01"
        assert received[0][4] & 0x02  # Protect extendedFormat bit
        assert b"HIGH_REC_001" in received[0]
        assert b"onClockSync" in received[0]
        assert avc_seq in received[0]
        assert aac_seq in received[0]
        assert keyframe in received[0]

        # Mid-stream: Protect opens video2 (live view) while video1 is recording!
        v1_bytes_before = len(received[0])
        assert relay.set_channel("video2", dest, "MED_LIVE_002_LONGER") is True
        # Identical set_channel is a no-op
        assert relay.set_channel("video2", dest, "MED_LIVE_002_LONGER") is False

        for _ in range(80):
            if len(received) >= 2 and len(received[1]) > 200:
                break
            await asyncio.sleep(0.05)

        assert len(received) == 2
        assert relay.restarts == 0  # ffmpeg was NEVER restarted!
        assert not closed_flags[0].is_set()  # video1 NEVER disconnected!
        assert len(received[0]) > v1_bytes_before  # video1 kept streaming!
        # video2 received its own streamName, extended header, seq headers, clock sync & IDR GOP
        assert bytes(received[1][:4]) == b"FLV\x01"
        assert received[1][4] & 0x02
        assert b"MED_LIVE_002_LONGER" in received[1]
        assert b"HIGH_REC_001" not in received[1]
        assert b"onClockSync" in received[1]
        assert avc_seq in received[1]
        assert aac_seq in received[1]
        assert keyframe in received[1]
        # Verify 16-byte extendedFlv trailer structure is present on tags
        assert struct.pack(">II", 1000, 0) in received[1]

        # Closing video2 must NOT disrupt video1
        assert relay.remove_channel("video2") is True
        await asyncio.wait_for(closed_flags[1].wait(), timeout=2.0)
        assert not closed_flags[0].is_set()
        v1_after_remove = len(received[0])
        await asyncio.sleep(0.15)
        assert len(received[0]) > v1_after_remove
        assert relay.restarts == 0
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


async def test_aiport_change_video_settings_keeps_multichannel_sinks_alive(tmp_path: Path):
    """Separate ChangeVideoSettings RPCs for video1/video2/video3 share one relay without thrashing."""
    from keystone.aiport import PairedCameraState

    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_NEST", stream_url="rtsp://127.0.0.1/nest")
    svc._cameras["CAM_NEST"] = cam

    try:
        # 1. Protect opens video1 (High / recording)
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video1": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "stream_high"},
                        }
                    }
                },
            }
        )
        relay_obj = cam.relay
        assert relay_obj is not None
        assert cam.channels == {"video1": ("tcp://127.0.0.1:7550", "stream_high")}
        assert relay_obj.active_channels == ["video1"]

        # 2. Protect opens video2 (Medium / live grid) in a separate RPC -> must NOT replace relay or drop video1
        res2 = await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video2": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "stream_med"},
                        }
                    }
                },
            }
        )
        assert cam.relay is relay_obj
        assert set(relay_obj.active_channels) == {"video1", "video2"}
        assert res2["video"]["video1"]["avSerializer"]["parameters"]["streamName"] == "stream_high"
        assert res2["video"]["video2"]["avSerializer"]["parameters"]["streamName"] == "stream_med"

        # 3. Protect opens video3 (Low) -> all 3 channels live concurrently on the same relay
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video3": {
                        "avSerializer": {
                            "destinations": ["tcp://127.0.0.1:7550"],
                            "parameters": {"streamName": "stream_low"},
                        }
                    }
                },
            }
        )
        assert cam.relay is relay_obj
        assert set(relay_obj.active_channels) == {"video1", "video2", "video3"}

        # 4. Protect closes video2 -> video1 and video3 remain untouched on the same relay
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video2": {
                        "avSerializer": {
                            "destinations": ["file:///dev/null"],
                            "parameters": {"streamName": "stream_med"},
                        }
                    }
                },
            }
        )
        assert cam.relay is relay_obj
        assert set(relay_obj.active_channels) == {"video1", "video3"}

        # 5. Closing all remaining channels stops and clears the relay
        await svc._handle_change_video_settings(
            {
                "deviceID": "CAM_NEST",
                "video": {
                    "video1": {"avSerializer": {"destinations": ["file:///dev/null"]}},
                    "video3": {"avSerializer": {"destinations": ["file:///dev/null"]}},
                },
            }
        )
        assert cam.channels == {}
        assert cam.relay is None
    finally:
        await svc._stop_camera_pipelines(cam)


def _analyzer_camera(tmp_path, lpr=None):
    cfg = Config(state_dir=tmp_path)
    cfg.aiport.enabled = True
    cfg.lpr.enabled = cfg.lpr.native_protect = True
    cfg.acceleration.ffmpeg_hwaccel = "vaapi"
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector(), lpr=lpr)
    cam = PairedCameraState(device_id="GATE", stream_url="rtsp://localhost/gate")
    cam.tracker = SmartDetectTracker(device_id=cam.device_id, snapshots=svc.snapshots)
    svc._cameras[cam.device_id] = cam
    return svc, cam


async def test_camera_clock_retries_after_transient_rtsp_failure(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.aiport.camera_clock = "ALL"
    launch = asyncio.create_subprocess_exec
    used_probe = []

    async def fake_exec(*args, **kwargs):
        used_probe.append("-write_prft" in args)
        if len(used_probe) == 1:
            raise TimeoutError
        if len(used_probe) == 2:
            return await launch(
                sys.executable, "-c", "import sys; sys.exit('Connection refused')", **kwargs
            )
        if len(used_probe) == 3:
            return await launch(
                sys.executable, "-c", "import sys; sys.exit('Unrecognized option stats_mux_pre')", **kwargs
            )
        svc._cameras.clear()
        raise OSError("test finished")

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=10)
    assert used_probe == [True, True, True, False]


async def test_stderr_retains_only_last_4k():
    stream = asyncio.StreamReader()
    stream.feed_data(b"a" * 12000 + b"end")
    stream.feed_eof()
    assert await aiport._stderr_tail(stream) == b"a" * 4093 + b"end"


@pytest.mark.parametrize("backend", ["vaapi", "videotoolbox"])
@pytest.mark.parametrize(
    ("diagnostics", "expected"),
    [
        (
            [
                "Connection refused",
                "RTSP timeout",
                "Server returned 503",
                "I/O error",
                "End of file",
                "rtsp://camera/vaapi: Connection reset by peer",
            ],
            True,
        ),
        (["Invalid decoder"] * 2 + ["Server returned 401"] + ["Invalid decoder"] * 2, True),
        (["Invalid decoder"] * 3, False),
        (["Invalid decoder"] * 2 + ["READ_TIMEOUT"] + ["Invalid decoder"] * 2, True),
        (["Cannot load libva"], False),
        (["/dev/dri/renderD128 unavailable"], False),
        (["Device creation failed"], False),
        (["Impossible to convert between the formats"], False),
        (["Failed to initialise VAAPI"], False),
        (["VTDecoder session failed to allocate CVPixelBuffer"], False),
        (["Hardware accelerator failed to decode picture"], False),
        (["Invalid decoder"] * 2 + ["FRAME"] + ["Invalid decoder"] * 2, True),
        (["CLEAN_EOF"] * 3, True),
    ],
)
async def test_analyzer_hardware_reconnect_policy(tmp_path, monkeypatch, backend, diagnostics, expected):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = backend
    if backend == "videotoolbox":
        monkeypatch.setattr(aiport.sys, "platform", "darwin")
        monkeypatch.setattr(hw_probe, "probe_videotoolbox", lambda _path: True)
    else:
        monkeypatch.setattr(aiport.sys, "platform", "linux")
        monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _device: True)
    launch = asyncio.create_subprocess_exec
    hw = []
    script = (
        "import os, sys; "
        "os.write(2, b' ' * 150000 + sys.argv[1].encode()); "
        "os.write(1, bytes.fromhex(sys.argv[2])); sys.exit(int(sys.argv[3]))"
    )

    async def fake_exec(*args, **kwargs):
        hw.append(args[args.index("-hwaccel") + 1] if "-hwaccel" in args else None)
        if len(hw) > len(diagnostics):
            svc._cameras.clear()
            raise OSError("test finished")
        msg = diagnostics[len(hw) - 1]
        if msg == "READ_TIMEOUT":
            raise TimeoutError
        jpeg = _make_jpeg().hex() if msg == "FRAME" else ""
        return await launch(
            sys.executable,
            "-c",
            script,
            msg,
            jpeg,
            "0" if msg in {"FRAME", "CLEAN_EOF"} else "1",
            **kwargs,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=10)
    assert hw == [backend] * len(diagnostics) + [backend if expected else None]
    assert cam.hwaccel_disabled is (not expected)


async def test_videotoolbox_auto_selection_and_status(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "auto"
    monkeypatch.setattr(aiport.sys, "platform", "darwin")
    probe = Mock(return_value=True)
    monkeypatch.setattr(hw_probe, "probe_videotoolbox", probe)
    assert await svc._analyzer_hwaccel(cam) == ("videotoolbox", None)
    probe.assert_called_once_with(svc.config.ffmpeg_path)
    probe.return_value = False
    assert await svc._analyzer_hwaccel(cam) == (None, None)
    cam.hwaccel_backend = "videotoolbox"
    status = svc.status()["pairedCameras"][0]
    assert status["hwaccelBackend"] == "videotoolbox"
    assert status["vaapiActive"] is False
    cam.hwaccel_backend = "vaapi"
    status = svc.status()["pairedCameras"][0]
    assert status["hwaccelBackend"] == "vaapi"
    assert status["vaapiActive"] is True


async def test_videotoolbox_falls_back_after_decoder_stalls(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "videotoolbox"
    monkeypatch.setattr(aiport.sys, "platform", "darwin")
    monkeypatch.setattr(hw_probe, "probe_videotoolbox", lambda _path: True)
    stderr = asyncio.StreamReader()
    stderr.feed_data(b"VideoToolbox hardware accelerator failed to decode picture\n")
    stderr.feed_eof()
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=AsyncMock(side_effect=TimeoutError)),
        stderr=stderr,
        returncode=1,
    )
    launch = AsyncMock(side_effect=[proc, asyncio.CancelledError])
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)

    with pytest.raises(asyncio.CancelledError):
        await svc._analyze_camera_loop(cam)

    assert launch.await_count == 2
    assert "videotoolbox" in launch.await_args_list[0].args
    assert "-hwaccel" not in launch.await_args_list[1].args
    assert cam.hwaccel_disabled


@pytest.mark.parametrize("alternate_works", [True, False])
async def test_videotoolbox_retries_with_p010_before_using_software(
    tmp_path, monkeypatch, alternate_works
):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "videotoolbox"
    monkeypatch.setattr(aiport.sys, "platform", "darwin")
    monkeypatch.setattr(hw_probe, "probe_videotoolbox", lambda _path: True)

    def decoder(*, pixel_format=None):
        stdout, stderr = asyncio.StreamReader(), asyncio.StreamReader()
        if pixel_format:
            stderr.feed_data(f"Invalid output format {pixel_format} for hwframe download.\n".encode())
        else:
            stdout.feed_data(_make_jpeg())
        stdout.feed_eof()
        stderr.feed_eof()
        returncode = int(bool(pixel_format))
        return SimpleNamespace(
            stdout=stdout, stderr=stderr, returncode=returncode, wait=AsyncMock(return_value=returncode)
        )

    launch = AsyncMock(
        side_effect=[
            decoder(pixel_format="nv12"),
            decoder(pixel_format=None if alternate_works else "p010le"),
            asyncio.CancelledError,
        ]
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launch)
    monkeypatch.setattr(asyncio, "sleep", AsyncMock())

    with pytest.raises(asyncio.CancelledError):
        await svc._analyze_camera_loop(cam)

    commands = [call.args for call in launch.await_args_list]
    assert "format=nv12" in commands[0][commands[0].index("-filter_complex") + 1]
    assert "format=p010le" in commands[1][commands[1].index("-filter_complex") + 1]
    assert ("-hwaccel" in commands[2]) == alternate_works
    if alternate_works:
        assert commands[2] == commands[1]
        assert cam.frames_analyzed == 1
    assert cam.hwaccel_disabled == (not alternate_works)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires ffmpeg")
async def test_max_snapshot_upload_preserves_source_resolution(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.latest_frame = _make_jpeg()
    payload = {"deviceID": cam.device_id, "uri": "https://localhost/upload", "what": "snapshot"}
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)
    launch = asyncio.create_subprocess_exec

    async def synthetic_source(*args, **kwargs):
        start = args.index("-rtsp_transport")
        assert args[start : start + 4] == ("-rtsp_transport", "tcp", "-i", cam.stream_url)
        return await launch(
            *args[:start],
            "-f",
            "lavfi",
            "-i",
            "color=blue:s=1920x1080",
            *args[start + 4 :],
            **kwargs,
        )

    monkeypatch.setattr(asyncio, "create_subprocess_exec", synthetic_source)
    assert svc._features_payload()["fullHdSnapshot"] is True
    assert svc._features_payload()["supportAccessLPOnly"] is True
    reply = await svc._handle_get_request({**payload, "quality": "max"})
    assert reply["statusCode"] == 200
    with Image.open(BytesIO(upload.await_args.args[1])) as image:
        assert image.format == "JPEG" and image.size == (1920, 1080)
        image.load()
    await svc._handle_get_request({**payload, "quality": "medium"})
    assert upload.await_args.args[1] == cam.latest_frame


async def test_analyzer_keeps_elapsed_time_when_restarted_with_the_same_tracker(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    monkeypatch.setattr(
        aiport, "MotionGate",
        lambda **_kwargs: SimpleNamespace(
            has_motion=lambda _: True, box_has_motion=lambda _: True, box_has_foreground=lambda _: True,
        ),
    )
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    waiting_for_frame = asyncio.Event()
    never = asyncio.Event()
    frame = _make_jpeg()
    first_frames = iter([frame, frame])
    next_frames = iter([frame, frame])

    async def first_read(_size):
        chunk = next(first_frames, None)
        if chunk is not None:
            return chunk
        waiting_for_frame.set()
        await never.wait()

    async def next_read(_size):
        chunk = next(next_frames, b"")
        if not chunk:
            svc._cameras.clear()
        return chunk

    sources = [
        SimpleNamespace(stdout=SimpleNamespace(read=read), stderr=None, returncode=0, wait=AsyncMock(return_value=0))
        for read in (first_read, next_read)
    ]
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(side_effect=sources))
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))
    monkeypatch.setattr(svc.detector, "detect", AsyncMock(side_effect=[[], [person], [], []]))

    task = asyncio.create_task(svc._analyze_camera_loop(cam))
    try:
        await asyncio.wait_for(waiting_for_frame.wait(), timeout=2)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    now += 30
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=2)
    assert [call.args[1]["edgeType"] for call in send.await_args_list] == ["enter", "leave"]
    assert not cam.tracker.active


@pytest.mark.parametrize(("wall_step", "leave_at", "leave_wall_ms"), [
    (0, 109.0, 109_000),
    (2.0, 107.0, 105_000),
    (-3.0, 107.0, 105_000),
])
async def test_analyzer_closes_quiet_reentry_hold_without_inference(
    tmp_path, monkeypatch, wall_step, leave_at, leave_wall_ms,
):
    svc, cam = _analyzer_camera(tmp_path)
    cam.tracker.reentry_ms = 8000
    svc.config.aiport.snapshot_max_width = 0
    frame = _make_jpeg()
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(
        monotonic=lambda: now, time=lambda: now + (wall_step if now >= 107.0 else 0),
    ))
    monkeypatch.setattr(aiport, "MotionGate", lambda **_kwargs: SimpleNamespace(
        has_motion=lambda _: now == 101.0,
        box_has_motion=lambda _: True,
        box_has_foreground=lambda _: True,
    ))

    samples = iter([100.0, 101.0, 105.0, 106.0, 107.0, 108.0, 109.0, 110.0])
    infer_times = []
    emitted = []
    person = Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))

    async def next_frame(_size):
        nonlocal now
        sample = next(samples, None)
        if sample is None:
            svc._cameras.clear()
            return b""
        now = sample
        return frame

    async def detect(_frame):
        infer_times.append(now)
        return [person] if now == 101.0 else []

    async def emit(_cam, payload):
        emitted.append((now, payload["edgeType"], payload["clockWall"]))

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(svc, "_emit_smart_event", emit)
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame), stderr=None, returncode=0, wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    await svc._analyze_camera_loop(cam)

    assert infer_times == [100.0, 101.0, 105.0]
    assert emitted == [(101.0, "enter", 101_000), (leave_at, "leave", leave_wall_ms)]
    assert not cam.tracker.active


@pytest.mark.parametrize("with_relay", [False, True])
@pytest.mark.parametrize("input_stall_s", [0, 15])
async def test_analyzer_stamps_detection_before_slow_inference(tmp_path, monkeypatch, with_relay, input_stall_s):
    svc, cam = _analyzer_camera(tmp_path)
    cam.tracker.stationary_timeout_ms = 120_000
    svc._started_at = 90.0
    svc._clock_offset_ms = 250
    now = 100.0
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    if with_relay:
        cam.relay = SimpleNamespace(
            current_clocks=lambda: (int(now * 1000) + svc._clock_offset_ms, int((now - 80) * 1000)),
        )
    send = AsyncMock(return_value=True)
    monkeypatch.setattr(svc, "_send_msg", send)
    # Use local motion inside the detection box so the real tracker opens an event.
    image = Image.new("RGB", (320, 180), "black")
    image.paste("white", (32, 36, 96, 144))
    frame = BytesIO()
    image.save(frame, format="JPEG")
    burst_frames = 3 if input_stall_s else 1
    frames = iter([_make_jpeg((0, 0, 0)), frame.getvalue() * burst_frames])

    async def next_frame(_size):
        nonlocal now
        frame = next(frames, b"")
        if frame and now == 120.0:
            now += input_stall_s
        if not frame:
            svc._cameras.clear()
        return frame

    async def detect(_frame):
        nonlocal now
        if now == 100.0:
            now += 20
            return []
        if input_stall_s and now == 120 + input_stall_s:
            svc._clock_offset_ms += 32_000
        now += 20
        return [Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))]

    monkeypatch.setattr(svc.detector, "detect", detect)
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame),
        stderr=None,
        returncode=0,
        wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))

    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "update", update)
    await svc._analyze_camera_loop(cam)

    assert [call.kwargs["frame_timeline_ms"] for call in update.call_args_list] == (
        [max(1000, input_stall_s * 1000)] * burst_frames
    )
    fn, event = send.await_args_list[0].args
    assert fn == "EventSmartDetect"
    assert event["edgeType"] == "enter"
    assert now == 120.0 + input_stall_s + 20 * burst_frames
    assert event["clockWall"] == 120_250 + input_stall_s * 1000
    assert event["clockStream"] == (40_000 if with_relay else 30_000) + input_stall_s * 1000
    if input_stall_s:
        old, corrected = [call.kwargs["clock_epoch"] for call in update.call_args_list[:2]]
        assert corrected is not old
        events = [call.args[1] for call in send.await_args_list]
        assert [event["edgeType"] for event in events[:3]] == ["enter", "leave", "enter"]
        assert events[0]["descriptors"][0]["trackerID"] == events[2]["descriptors"][0]["trackerID"]


async def test_analyzer_skips_frames_queued_too_long(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "none"
    monkeypatch.setattr(svc, "_send_msg", AsyncMock(return_value=True))
    # The first frame seeds the baseline. Ten more then arrive at once, as after a slow
    # detection: at 1 fps the four more than five seconds old are skipped.
    chunks = iter([_make_jpeg((0, 0, 0)), b"".join(_make_jpeg((i * 20, 0, 0)) for i in range(10))])

    async def next_frame(_size):
        chunk = next(chunks, b"")
        if not chunk:
            svc._cameras.clear()
        return chunk

    analyzed: list[bytes] = []

    async def detect(frame):
        analyzed.append(frame)
        return []

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(aiport.MotionGate, "has_motion", lambda self, frame: True)
    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame), stderr=None, returncode=0, wait=AsyncMock(return_value=0)
    )
    launched = AsyncMock(return_value=proc)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", launched)
    await svc._analyze_camera_loop(cam)

    assert launched.await_args.kwargs["limit"] == aiport.ANALYZER_READ_LIMIT
    assert len(analyzed) == 1 + 6
    assert analyzed[-1] == _make_jpeg((180, 0, 0))
    assert (cam.frames_analyzed, cam.frames_skipped) == (11, 4)


async def test_analyzer_tracks_snapshot_resolution_frames(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    svc.config.acceleration.ffmpeg_hwaccel = "none"
    monkeypatch.setattr(svc, "_send_msg", AsyncMock(return_value=True))
    small = [_make_jpeg((0, 0, 0)), _make_jpeg((255, 255, 255))]
    big = []
    for color in ("black", "white"):
        buf = BytesIO()
        Image.new("RGB", (1280, 720), color).save(buf, format="JPEG")
        big.append(buf.getvalue())
    frames = iter(zip(small, big, strict=True))
    writer = None

    async def next_frame(_size):
        item = next(frames, None)
        if item is None:
            svc._cameras.clear()
            return b""
        os.write(writer, item[1])  # ffmpeg writes both outputs for every sampled frame
        return item[0]

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame), stderr=None, returncode=0, wait=AsyncMock(return_value=0)
    )

    async def fake_exec(*args, **kwargs):
        nonlocal writer
        (fd,) = kwargs["pass_fds"]
        assert f"pipe:{fd}" in args
        writer = os.dup(fd)  # the analyzer closes its own copy once ffmpeg has started
        return proc

    async def detect(_frame):
        return [Detection("person", 0.95, (100, 200, 200, 600), (0.1, 0.2, 0.3, 0.8))]

    monkeypatch.setattr(svc.detector, "detect", detect)
    monkeypatch.setattr(asyncio, "create_subprocess_exec", fake_exec)
    update = Mock(wraps=cam.tracker.update)
    monkeypatch.setattr(cam.tracker, "update", update)
    try:
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)
    finally:
        os.close(writer)
    # The first frame only seeds the baseline; the second is tracked with its 1280px twin.
    assert [call.args[1] for call in update.call_args_list] == [big[1]]


@pytest.mark.parametrize("enabled", [False, True])
async def test_analyzer_motion_only_lpr_emits_plate_and_throttles(tmp_path, monkeypatch, enabled):
    plate = PlateDetection(
        "ABC123", 0.93, 0.95, (0, 0.4, 0.2, 0.5), (0, 400, 200, 100), candidates=[("ABC123", 0.93)]
    )
    reads = AsyncMock(side_effect=[[plate], []])
    svc, cam = _analyzer_camera(tmp_path, SimpleNamespace(ready=True, detect_plates_in_frame=reads))
    svc._handle_smart_detect_settings(
        {"deviceID": cam.device_id, "objectTypes": ["licensePlate"] if enabled else []}
    )
    send = AsyncMock()
    monkeypatch.setattr(svc, "_send_msg", send)
    now = 100
    monkeypatch.setattr(aiport, "time", SimpleNamespace(monotonic=lambda: now, time=lambda: now))
    # Baseline, moving edge (plate), more motion within cooldown, motion after cooldown,
    # then a static frame late enough to close the event but never eligible for a scan.
    frames = iter([(100, "black"), (101, "red"), (102, "green"), (104, "blue"), (109, "blue")])

    async def next_frame(_size):
        nonlocal now
        item = next(frames, None)
        if item is None:
            svc._cameras.clear()
            return b""
        now, color = item
        return _make_jpeg(color)

    proc = SimpleNamespace(
        stdout=SimpleNamespace(read=next_frame),
        stderr=None,
        returncode=0,
        wait=AsyncMock(return_value=0),
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    await svc._analyze_camera_loop(cam)
    assert reads.await_count == (2 if enabled else 0)
    if enabled:
        assert [call.kwargs["timestamp_ms"] for call in reads.await_args_list] == [101000, 104000]
        assert all(call.args[1] is None for call in reads.await_args_list)
        events = [call.args[1] for call in send.await_args_list]
        assert events[0]["descriptors"][0]["objectType"] == "licensePlate"
        assert events[0]["descriptors"][0]["name"] == "ABC123"
        assert events[-1]["edgeType"] == "leave"
        (snapshot,) = events[-1]["smartDetectSnapshots"]
        assert snapshot["smartDetectSnapshotName"] == "ABC123"
        attrs = events[-1]["trackerIDAttrMap"][str(snapshot["trackerID"])]
        assert attrs["matchedName"] == "ABC123" and attrs["objectType"] == "licensePlate"
        assert cam.plates_recognized == 1
    else:
        send.assert_not_awaited()


async def test_max_snapshot_failed_capture_does_not_upload_cached_thumbnail(tmp_path, monkeypatch):
    svc, cam = _analyzer_camera(tmp_path)
    cam.latest_frame = _make_jpeg()
    proc = SimpleNamespace(
        communicate=AsyncMock(return_value=(b"partial JPEG", None)), returncode=1
    )
    monkeypatch.setattr(asyncio, "create_subprocess_exec", AsyncMock(return_value=proc))
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)
    reply = await svc._handle_get_request(
        {
            "deviceID": cam.device_id,
            "quality": "max",
            "what": "snapshot",
            "uri": "https://localhost/u",
        }
    )
    assert reply["statusCode"] == 404
    upload.assert_not_awaited()


async def test_get_request_smart_detect_zone_snapshot_fallback_and_uri_matching(
    tmp_path, monkeypatch
):
    from keystone.aiport import PairedCameraState

    svc, cam1 = _analyzer_camera(tmp_path)
    cam1.latest_frame = _make_jpeg("red")
    upload = AsyncMock()
    monkeypatch.setattr(svc, "_upload_snapshot", upload)

    # Single paired camera + generic URI falls back unambiguously to that camera's latest_frame
    reply = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/zone-snapshot",
        }
    )
    assert reply["statusCode"] == 200
    assert upload.await_args.args[1] == cam1.latest_frame

    # With multiple paired cameras, a generic URI is ambiguous and must return 404 (not guess)
    cam2 = PairedCameraState(device_id="AABBCCDDEEFF", stream_url="rtsp://127.0.0.1/s2")
    svc._cameras[cam2.device_id] = cam2
    upload.reset_mock()
    ambiguous = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/zone-snapshot",
        }
    )
    assert ambiguous["statusCode"] == 404
    upload.assert_not_awaited()

    # URI naming an unpaired/unknown camera returns 404 instead of serving another camera's frame
    unpaired = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/camera/DEADBEEFCAFE/snapshot",
        }
    )
    assert unpaired["statusCode"] == 404
    upload.assert_not_awaited()

    # URI naming paired cam2 (which has no frame yet) returns 404 instead of leaking cam1's frame
    miss = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/camera/aabbccddeeff/snapshot",
        }
    )
    assert miss["statusCode"] == 404
    upload.assert_not_awaited()

    # Once cam2 has a frame, URI matching selects cam2 specifically over cam1
    cam2.latest_frame = _make_jpeg("blue")
    hit = await svc._handle_get_request(
        {
            "what": "smartDetectZoneSnapshot",
            "filename": "",
            "deviceID": "",
            "uri": "https://192.0.2.1:7442/internal/camera/aabbccddeeff/snapshot",
        }
    )
    assert hit["statusCode"] == 200
    assert upload.await_args.args[1] == cam2.latest_frame


async def _start_discard_ingest_server() -> tuple[asyncio.Server, int]:
    async def _discard(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            while await reader.read(8192):
                pass
        finally:
            writer.close()

    server = await asyncio.start_server(_discard, "127.0.0.1", 0)
    return server, server.sockets[0].getsockname()[1]


async def test_flv_relay_stop_logs_no_warning_and_keeps_error_clean(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
):
    import logging

    from keystone.aiport_flv import FlvStreamRelay, build_flv_tag

    avc_seq = bytes.fromhex("170000000001640028ffe100046764002801000468ee06e0")
    keyframe = b"\x17\x01\x00\x00\x00\x00\x00\x00\x04\x65\x88\x84\x21"
    fake_ffmpeg = tmp_path / "fake_stop_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import sys, time",
                f"avc = {build_flv_tag(0x09, avc_seq, 0, extended=False)!r}",
                f"kf = {build_flv_tag(0x09, keyframe, 100, extended=False)!r}",
                "out = sys.stdout.buffer",
                "out.write(b'FLV\\x01\\x01\\x00\\x00\\x00\\x09\\x00\\x00\\x00\\x00' + avc + kf)",
                "out.flush()",
                "time.sleep(30)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    server, port = await _start_discard_ingest_server()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_STOP",
        rtsp_url="rtsp://127.0.0.1/s",
        destination=f"tcp://127.0.0.1:{port}",
        stream_name="STOP_0",
        include_audio=False,
    )
    try:
        with caplog.at_level(logging.WARNING, logger="keystone.aiport_flv"):
            relay.start()
            for _ in range(60):
                if relay._stream_established:
                    break
                await asyncio.sleep(0.05)
            assert relay._stream_established is True
            caplog.clear()
            await relay.stop()

        assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
        assert relay.last_error is None
        assert relay.restarts == 0
    finally:
        server.close()
        await server.wait_closed()


async def test_flv_relay_resets_backoff_throttles_outage_and_captures_redacted_stderr(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    import logging

    import keystone.aiport_flv as flv_mod
    from keystone.aiport_flv import FlvStreamRelay

    relay = FlvStreamRelay(
        ffmpeg_path="/usr/bin/ffmpeg",
        device_id="CAM_OUTAGE",
        rtsp_url="rtsp://user:secret@192.0.2.10/stream",
        destination="tcp://127.0.0.1:7550",
        stream_name="OUTAGE_0",
        include_audio=False,
    )

    sleeps: list[float] = []
    now = 1000.0
    monkeypatch.setattr(flv_mod.time, "monotonic", lambda: now)

    async def fake_sleep(delay: float) -> None:
        nonlocal now
        sleeps.append(delay)
        now += delay
        if len(sleeps) >= 6:
            relay._stopped = True

    monkeypatch.setattr(flv_mod.asyncio, "sleep", fake_sleep)
    monkeypatch.setattr(flv_mod, "_OUTAGE_WARN_INTERVAL_SECONDS", 20.0)

    attempt = 0

    async def fake_stream_once() -> None:
        nonlocal attempt
        attempt += 1
        if attempt <= 3:
            # Repeated identical errors with changing ffmpeg pointer addresses and credentials
            relay._last_stderr = flv_mod.redact_credentials(
                f"[rtsp @ 0x55a{attempt:04x}] Connection refused rtsp://user:secret@192.0.2.10/stream"
            )
            raise asyncio.IncompleteReadError(b"", 13)
        if attempt == 4:
            # Outage exceeds _OUTAGE_WARN_INTERVAL_SECONDS -> triggers periodic summary warning
            nonlocal now
            now += 25.0
            relay._last_stderr = flv_mod.redact_credentials(
                "[rtsp @ 0x55a9999] Connection refused rtsp://user:secret@192.0.2.10/stream"
            )
            raise asyncio.IncompleteReadError(b"", 13)
        if attempt == 5:
            # Healthy stream establishes media, then later drops -> backoff must reset to 1.0!
            relay._stream_established = True
            relay._consecutive_failures = 0
            raise asyncio.IncompleteReadError(b"", 11)
        relay._last_stderr = "503 Service Unavailable"
        raise asyncio.IncompleteReadError(b"", 13)

    monkeypatch.setattr(relay, "_stream_once", fake_stream_once)
    with caplog.at_level(logging.WARNING, logger="keystone.aiport_flv"):
        await relay._run_loop()

    # Backoff grew 1 -> 2 -> 4 -> 8 -> 15? Check: attempt 1->sleep 1, 2->sleep 2, 3->sleep 4,
    # 4->sleep 8, 5 (established then dropped!)->resets backoff to 1.0 before sleeping, 6->sleep 2.0
    assert sleeps == [1.0, 2.0, 4.0, 8.0, 1.0, 2.0]
    warnings = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    # Attempt 1 warns; attempts 2 & 3 throttled; attempt 4 warns after interval;
    # attempt 5 warns after established stream dropped; attempt 6 warns because stderr changed.
    assert len(warnings) == 4
    assert "rtsp://192.0.2.10/***" in warnings[0]
    assert "secret" not in " ".join(warnings)
    assert "4 consecutive failures" in warnings[1]
    assert "503 Service Unavailable" in warnings[3]


async def test_flv_relay_subprocess_stderr_redacts_path_keys_and_credentials(tmp_path: Path):
    from keystone.aiport_flv import FlvStreamRelay

    fake_ffmpeg = tmp_path / "fake_fail_ffmpeg.py"
    fake_ffmpeg.write_text(
        "\n".join(
            [
                f"#!{sys.executable}",
                "import sys",
                "sys.stderr.write("
                "'Error opening input rtsp://camuser:topsecret@192.0.2.5:34567/scrypted-secret-key?token=tok1: "
                "503 Service Unavailable\\n')",
                "sys.stderr.flush()",
                "sys.exit(1)",
            ]
        ),
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    server, port = await _start_discard_ingest_server()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_STDERR",
        rtsp_url="rtsp://camuser:topsecret@192.0.2.5:34567/scrypted-secret-key?token=tok1",
        destination=f"tcp://127.0.0.1:{port}",
        stream_name="STDERR_0",
        include_audio=False,
    )
    try:
        relay.start()
        for _ in range(60):
            if relay.restarts >= 1 and relay.last_error:
                break
            await asyncio.sleep(0.05)
        assert relay.last_error is not None
        assert "503 Service Unavailable" in relay.last_error
        assert "rtsp://192.0.2.5:34567/***" in relay.last_error
        assert "topsecret" not in relay.last_error
        assert "scrypted-secret-key" not in relay.last_error
        assert "tok1" not in relay.last_error
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


@pytest.mark.parametrize("include_audio", [False, True])
async def test_flv_relay_reports_h264_requirement(tmp_path: Path, include_audio: bool):
    from keystone.aiport_flv import FlvStreamRelay

    fake_ffmpeg = tmp_path / "fake_codec_error_ffmpeg.py"
    fake_ffmpeg.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "assert sys.argv[sys.argv.index('-tag:v') + 1] == '7'\n"
        "print(\"[flv @ 0x123] Tag [7][0][0][0] incompatible with output codec id '173'\","
        " file=sys.stderr)\n"
        "print('Error initializing output stream 0:0 --', file=sys.stderr)\n"
        "sys.exit(1)\n",
        encoding="utf-8",
    )
    fake_ffmpeg.chmod(0o755)

    server, port = await _start_discard_ingest_server()
    relay = FlvStreamRelay(
        ffmpeg_path=str(fake_ffmpeg),
        device_id="CAM_CODEC",
        rtsp_url="rtsp://192.0.2.10/stream",
        destination=f"tcp://127.0.0.1:{port}",
        include_audio=include_audio,
    )
    try:
        relay.start()
        async with asyncio.timeout(3):
            while relay.last_error is None:
                await asyncio.sleep(0.05)
        assert "Set the camera's main stream encoding to H.264" in relay.last_error
        assert "incompatible with output codec id" in relay.last_error
        assert relay.audio_active is include_audio
        assert not relay.running
    finally:
        await relay.stop()
        server.close()
        await server.wait_closed()


async def test_flv_relay_start_ignored_while_stop_in_progress():
    from keystone.aiport_flv import FlvStreamRelay

    started = asyncio.Event()
    release_cleanup = asyncio.Event()

    async def slow_stream() -> None:
        started.set()
        try:
            await asyncio.sleep(60)
        finally:
            await release_cleanup.wait()

    relay = FlvStreamRelay(
        ffmpeg_path="/usr/bin/ffmpeg",
        device_id="CAM_RACE",
        rtsp_url="rtsp://192.0.2.1/live",
        destination="tcp://127.0.0.1:7550",
        stream_name="RACE_0",
        include_audio=False,
    )
    relay._stream_once = slow_stream  # type: ignore[method-assign]
    relay.start()
    await asyncio.wait_for(started.wait(), timeout=2.0)

    stop_task = asyncio.create_task(relay.stop())
    await asyncio.sleep(0)
    # Concurrent ChangeVideoSettings calling start() mid-shutdown must not spawn an orphan task
    relay.start()
    release_cleanup.set()
    await asyncio.wait_for(stop_task, timeout=2.0)
    assert relay._task is None
    assert relay._stopping is False


async def test_ui_stream_control_pairs_unifi_camera_from_protect_restream(
    tmp_path: Path, monkeypatch
):
    """Non-AI UniFi cameras pair via UiStreamControl, which carries ip/port/uri, not a URL."""
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    monkeypatch.setattr(svc, "_ensure_analyzer", lambda cam: None)
    monkeypatch.setattr(svc, "_sync_audio_vad", AsyncMock())
    monkeypatch.setattr(svc, "_emit_camera_ready", AsyncMock())

    pair = {
        "streaming": True,
        "ip": "192.0.2.1",
        "port": "7447",
        "uri": "streamtoken",
        "deviceID": "aabbccddeeff",
        "width": 1920,
        "height": 1080,
        "fps": 30,
    }
    reply = await svc._dispatch_rpc("UiStreamControl", pair)
    assert reply == {"status": "started", "usedPoints": 3}
    cam = svc._cameras["AABBCCDDEEFF"]
    assert cam.stream_url == "rtsp://192.0.2.1:7447/streamtoken"
    assert (cam.width, cam.height, cam.fps) == (1920, 1080, 30)

    listed = (await svc._dispatch_rpc("GetStreamList", {}))["list"]
    assert listed == [
        {
            "deviceID": "AABBCCDDEEFF",
            "points": 3,
            "streamUrl": "rtsp://192.0.2.1:7447/streamtoken",
            "type": "ui",
            "ip": "192.0.2.1",
            "port": "7447",
            "uri": "streamtoken",
        }
    ]

    # ONVIF cameras paired alongside keep their own type
    await svc._dispatch_rpc(
        "OnvifStreamControl",
        {"deviceID": "112233445566", "streaming": True, "streamUrl": "rtsp://192.0.2.2/live"},
    )
    types = {e["deviceID"]: e["type"] for e in (await svc._dispatch_rpc("GetStreamList", {}))["list"]}
    assert types == {"AABBCCDDEEFF": "ui", "112233445566": "onvif"}

    # IPv6 restream addresses are bracketed
    await svc._dispatch_rpc(
        "UiStreamControl", {**pair, "deviceID": "AABBCCDDEE00", "ip": "2001:db8::1"}
    )
    assert svc._cameras["AABBCCDDEE00"].stream_url == "rtsp://[2001:db8::1]:7447/streamtoken"

    # Unpairing stops it like an ONVIF camera
    reply = await svc._dispatch_rpc(
        "UiStreamControl", {"streaming": False, "deviceID": "AABBCCDDEEFF"}
    )
    assert reply == {"status": "stopped", "usedPoints": 6}
    assert "AABBCCDDEEFF" not in svc._cameras

    # Without a restream address there is nothing to pull, so it errors instead of pairing
    reply = await svc._dispatch_rpc(
        "UiStreamControl", {"streaming": True, "deviceID": "AABBCCDDEE11"}
    )
    assert reply == {"status": "error", "description": "missing streamUrl"}
    assert "AABBCCDDEE11" not in svc._cameras


@pytest.mark.parametrize("controller", ["127.0.0.1", "192.0.2.10"])
async def test_aiport_accepts_launchd_socket(tmp_path, monkeypatch, controller):
    cfg = Config(state_dir=tmp_path)
    cfg.controller.host = controller
    cfg.device.advertise_ip = "127.0.0.1"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())
    monkeypatch.setattr(svc, "_run_loop", AsyncMock())
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        listener.listen()
        port = listener.getsockname()[1]
        monkeypatch.setattr(aiport, "activated_sockets", lambda name: [listener])
        await svc.start()
        try:
            async with aiohttp.ClientSession() as session:
                if controller == "127.0.0.1":
                    async with session.get(f"https://127.0.0.1:{port}/", ssl=False) as response:
                        assert response.status == 404
                else:
                    # Anyone but the controller is disconnected before a request is read.
                    with pytest.raises(aiohttp.ServerDisconnectedError):
                        await session.get(f"https://127.0.0.1:{port}/api/info", ssl=False)
        finally:
            await svc.stop()
        assert listener.fileno() == -1


async def test_aiport_macos_privileged_port_reports_launchd_guidance(tmp_path, monkeypatch):
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())
    monkeypatch.setattr(aiport, "activated_sockets", lambda name: [])
    monkeypatch.setattr(sys, "platform", "darwin")
    monkeypatch.setattr(ControllerSite, "start", AsyncMock(side_effect=PermissionError))
    with pytest.raises(PermissionError, match="macos install-daemons"):
        await svc.start()
    assert not svc._mgmt_runner.sites


async def test_factory_reset_rpc_clears_adoption_pairings_and_sessions(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]

    svc.store.state.update(
        {
            "adopted": True,
            "management": {
                "token": "tok",
                "hosts": ["192.0.2.10:7442"],
                "protocol": "wss",
            },
            "credential": {"username": "ui", "scheme": "sha512-crypt", "crypt_hash": "$6$abc"},
        }
    )
    svc.store.save()
    svc._sessions["session-id"] = 0.0
    svc.authenticated = True

    analyzer = asyncio.create_task(asyncio.sleep(3600))
    svc._cameras["CAM1"] = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/stream"
    )
    svc._cameras["CAM1"].analyzer_task = analyzer

    reply = await svc._dispatch_rpc("factoryReset", {})
    assert reply.pop("_resetCommitted") is True
    assert reply == {"status": "ok"}
    assert svc.store.adopted is False
    assert "management" not in svc.store.state
    assert "credential" not in svc.store.state
    assert svc._cameras == {}
    assert analyzer.cancelled()
    assert svc._sessions == {}
    assert svc.authenticated is False
    await svc.stop()


async def test_factory_reset_reply_wire_shape_and_wake(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()

    sent: list[dict[str, Any]] = []
    send_started = asyncio.Event()
    release_send = asyncio.Event()

    class _GatedWS:
        closed = False

        async def send_str(self, data: str) -> None:
            send_started.set()
            await release_send.wait()
            sent.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

    svc._ws = _GatedWS()  # type: ignore[assignment]
    task = asyncio.create_task(
        svc._handle_msg(
            {
                "functionName": "factoryReset",
                "messageId": 7,
                "responseExpected": True,
                "payload": {},
            },
            svc._state_epoch,
            svc._adoption_generation,
        )
    )
    await asyncio.wait_for(send_started.wait(), timeout=2)
    # State is committed before the reply is attempted.
    assert svc.store.adopted is False
    release_send.set()
    await asyncio.wait_for(task, timeout=2)

    assert len(sent) == 1
    frame = sent[0]
    assert frame["functionName"] == "factoryReset"
    assert frame["inResponseTo"] == 7
    assert frame["responseExpected"] is False
    assert frame["payload"] == {"status": "ok"}
    assert svc._wake.is_set()
    await svc.stop()


async def test_factory_reset_without_response_or_failed_send_still_wakes(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]

    class _QuietWS:
        closed = False

        async def send_str(self, data: str) -> None:
            raise AssertionError("unexpected send")

        async def close(self) -> None:
            self.closed = True

    svc.store.state["adopted"] = True
    svc.store.save()
    svc._ws = _QuietWS()  # type: ignore[assignment]
    await svc._handle_msg(
        {"functionName": "factoryReset", "messageId": 7, "responseExpected": False, "payload": {}},
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert svc.store.adopted is False
    assert svc._wake.is_set()

    class _FailingWS:
        closed = False

        async def send_str(self, data: str) -> None:
            raise ConnectionResetError("closed")

        async def close(self) -> None:
            self.closed = True

    svc.store.state["adopted"] = True
    svc.store.save()
    svc._wake.clear()
    svc._ws = _FailingWS()  # type: ignore[assignment]
    await svc._handle_msg(
        {"functionName": "factoryReset", "messageId": 7, "responseExpected": True, "payload": {}},
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert svc.store.adopted is False
    assert svc._wake.is_set()
    await svc.stop()


async def test_factory_reset_notifies_on_reset_callback(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    called = 0

    def on_reset() -> None:
        nonlocal called
        called += 1

    svc = AiPortService(
        cfg,
        expected_fingerprint="0" * 64,
        detector=_FakeDetector(),  # type: ignore[arg-type]
        on_reset=on_reset,
    )

    class _QuietWS:
        closed = False

        async def send_str(self, data: str) -> None:
            pass

        async def close(self) -> None:
            self.closed = True

    svc.store.state["adopted"] = True
    svc.store.save()
    svc._ws = _QuietWS()  # type: ignore[assignment]
    await svc._handle_msg(
        {"functionName": "factoryReset", "messageId": 7, "responseExpected": False, "payload": {}},
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert called == 1
    await svc.stop()


async def test_factory_reset_reader_commits_before_close(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()

    send_started = asyncio.Event()
    release_send = asyncio.Event()

    class _FrameWS:
        def __init__(self, frames: list[Any]) -> None:
            self.frames = list(frames)
            self.closed = False
            self.protocol = "secure_transfer"
            self.sent: list[dict[str, Any]] = []
            self.peer_eof = asyncio.Event()

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc: Any) -> None:
            self.closed = True

        def __aiter__(self):
            return self

        async def __anext__(self):
            if self.frames:
                return self.frames.pop(0)
            await self.peer_eof.wait()
            raise StopAsyncIteration

        async def send_str(self, data: str) -> None:
            frame = json.loads(data)
            self.sent.append(frame)
            if frame.get("functionName") == "factoryReset":
                send_started.set()
                await release_send.wait()

        async def close(self) -> None:
            self.closed = True

    frame = SimpleNamespace(
        type=aiohttp.WSMsgType.TEXT,
        data=json.dumps(
            {
                "functionName": "factoryReset",
                "messageId": 7,
                "responseExpected": True,
                "payload": {},
            }
        ),
    )
    ws = _FrameWS([frame])

    class _FakeSession:
        closed = False

        def ws_connect(self, *args: Any, **kwargs: Any) -> _FrameWS:
            return ws

        async def close(self) -> None:
            self.closed = True

    svc._session = _FakeSession()  # type: ignore[assignment]
    task = asyncio.create_task(svc._connect_once())
    await asyncio.wait_for(send_started.wait(), timeout=2)
    # The reader is blocked on the reply send, not on peer EOF.
    assert not task.done()
    assert svc.store.adopted is False
    release_send.set()
    await asyncio.wait_for(task, timeout=2)

    assert ws.closed is True
    replies = [frame for frame in ws.sent if frame.get("inResponseTo") == 7]
    assert replies and replies[0]["payload"] == {"status": "ok"}
    await svc.stop()


async def test_factory_reset_rejects_stale_rpc_mutations(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state.update(
        {
            "adopted": True,
            "management": {"token": "tok", "hosts": ["192.0.2.10:7442"], "protocol": "wss"},
            "credential": {"username": "ui", "scheme": "sha512-crypt", "crypt_hash": "$6$abc"},
        }
    )
    svc.store.save()
    stale_epoch = svc._state_epoch
    await svc._factory_reset()
    assert svc.store.adopted is False

    reply = await svc._dispatch_rpc("ubnt_avclient_paramAgreement", {}, stale_epoch)
    assert reply == {"status": "error", "description": "device reset"}
    assert svc.store.adopted is False

    reply = await svc._dispatch_rpc(
        "OnvifStreamControl",
        {"deviceID": "CAM1", "streaming": True, "streamUrl": "rtsp://192.0.2.5/live"},
        stale_epoch,
    )
    assert reply == {"status": "error", "description": "device reset"}
    assert svc._cameras == {}

    reply = await svc._dispatch_rpc(
        "UpdateUsernamePassword",
        {"username": "ui", "password": "Stale#123"},
        stale_epoch,
    )
    assert reply == {"status": "error", "description": "device reset"}
    assert "credential" not in svc.store.state
    await svc.stop()


async def test_factory_reset_cleanup_retains_cameras_until_stopped(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    task = asyncio.create_task(svc._factory_reset())
    await asyncio.wait_for(started.wait(), timeout=2)
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(cam)] is cam
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(cam)] is cam
    assert svc._resetting is False
    release.set()
    await svc.stop()
    assert svc._retiring_cameras == {}
    assert "CAM1" not in svc._cameras


async def test_factory_reset_cleanup_keeps_fresh_pairing_for_same_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    svc._cameras["CAM1"] = old

    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    task = asyncio.create_task(svc._factory_reset())
    await asyncio.wait_for(started.wait(), timeout=2)
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(old)] is old

    fresh = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/new")
    svc._cameras["CAM1"] = fresh
    release.set()
    await asyncio.wait_for(task, timeout=2)
    assert svc._cameras["CAM1"] is fresh
    assert id(old) not in svc._retiring_cameras
    await svc.stop()
    assert svc._retiring_cameras == {}
    assert svc._cameras == {}


async def test_aiport_login_rejects_epoch_change_during_auth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    req = make_mocked_request(
        "POST", "/api/1.2/login", headers={"Content-Type": "application/json"}
    )
    req.json = lambda: asyncio.sleep(0, result={"username": "ubnt", "password": "ubnt"})  # type: ignore[method-assign]

    async def stale_verify(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        svc._state_epoch += 1
        return True, 0

    monkeypatch.setattr(svc._auth_limiter, "verify_password", stale_verify)
    monkeypatch.setattr("keystone.auth.is_controller_peer", lambda *a, **kw: True)
    resp = await svc._http_login(req)
    assert resp.status == 409
    assert svc._sessions == {}
    await svc.stop()


async def test_aiport_login_rejects_while_reset_in_progress(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    req = make_mocked_request(
        "POST", "/api/1.2/login", headers={"Content-Type": "application/json"}
    )
    req.json = lambda: asyncio.sleep(0, result={"username": "ubnt", "password": "ubnt"})  # type: ignore[method-assign]

    async def valid_verify(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        return True, 0

    monkeypatch.setattr(svc._auth_limiter, "verify_password", valid_verify)
    monkeypatch.setattr("keystone.auth.is_controller_peer", lambda *a, **kw: True)
    svc._resetting = True
    resp = await svc._http_login(req)
    assert resp.status == 409
    assert svc._sessions == {}
    await svc.stop()


async def test_failed_port_reset_keeps_connection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    epoch = svc._state_epoch
    generation = svc._adoption_generation
    sent: list[dict[str, Any]] = []

    class _WS:
        closed = False

        async def send_str(self, data: str) -> None:
            sent.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

    def fail(_state: dict) -> None:
        raise OSError("disk full")

    monkeypatch.setattr(svc.store, "_save_state", fail)
    svc._ws = _WS()  # type: ignore[assignment]
    committed = await svc._handle_msg(
        {
            "functionName": "factoryReset",
            "messageId": 7,
            "responseExpected": True,
            "payload": {},
        },
        epoch,
        generation,
    )
    assert committed is False
    assert svc._state_epoch == epoch
    assert svc._adoption_generation == generation
    assert svc._resetting is False
    assert not svc._wake.is_set()
    assert sent
    assert sent[0]["payload"]["status"] == "error"
    await svc.stop()


async def test_camera_cleanup_attempts_all_after_one_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam1 = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/one")
    cam2 = PairedCameraState(device_id="CAM2", stream_url="rtsp://192.0.2.5/two")
    svc._cameras["CAM1"] = cam1
    svc._cameras["CAM2"] = cam2
    calls: list[str] = []

    async def failing_stop(camera: PairedCameraState) -> None:
        calls.append(camera.device_id)
        if camera.device_id == "CAM1":
            raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    assert await svc._clear_camera_pipelines() is False
    assert sorted(calls) == ["CAM1", "CAM2"]
    # CAM1 failed and remains registered for retry; CAM2 succeeded and was removed.
    assert svc._retiring_cameras.get(id(cam1)) is cam1
    assert id(cam2) not in svc._retiring_cameras
    assert svc._retiring_tasks.get(id(cam1)) is not None

    async def working_stop(camera: PairedCameraState) -> None:
        calls.append(camera.device_id)

    monkeypatch.setattr(svc, "_stop_camera_pipelines", working_stop)
    await svc._clear_camera_pipelines()
    assert svc._retiring_cameras == {}
    assert svc._retiring_tasks == {}
    await svc.stop()


async def test_unpair_cancellation_retains_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    task = asyncio.create_task(
        svc._dispatch_rpc("OnvifStreamControl", {"deviceID": "CAM1", "streaming": False})
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    assert "CAM1" not in svc._cameras
    assert svc._retiring_cameras[id(cam)] is cam
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    # The service-owned retirement survives the canceled RPC.
    assert svc._retiring_cameras[id(cam)] is cam
    release.set()
    await svc.stop()
    assert svc._retiring_cameras == {}
    assert svc._retiring_tasks == {}


async def test_ready_emitter_skips_replaced_pairing(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    replacement = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/new", audio=False
    )
    svc._cameras["CAM1"] = old
    sent: list[tuple[str, dict[str, Any]]] = []

    async def fake_send(fn: str, payload: dict[str, Any] | None = None, **_kw: Any) -> int:
        sent.append((fn, dict(payload or {})))
        return 1

    svc._send_msg = fake_send  # type: ignore[method-assign]
    task = asyncio.create_task(svc._emit_camera_ready(old))
    svc._cameras["CAM1"] = replacement
    await task
    assert sent == []


async def test_superseded_param_agreement_keeps_replacement_token(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state.update(
        {
            "adopted": False,
            "management": {
                "token": "replacement",
                "hosts": ["192.0.2.10:7442"],
                "protocol": "wss",
            },
        }
    )
    svc.store.save()
    old_generation = svc._adoption_generation
    svc._adoption_generation += 1
    reply = await svc._dispatch_rpc(
        "ubnt_avclient_paramAgreement", {}, svc._state_epoch, old_generation
    )
    assert reply == {"status": "error", "description": "connection superseded"}
    assert svc.store.adopted is False
    assert svc.store.state["management"]["token"] == "replacement"
    assert svc.authenticated is False
    await svc.stop()


async def test_superseded_port_reset_is_ignored(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    old_generation = svc._adoption_generation
    svc._adoption_generation += 1
    reply = await svc._dispatch_rpc("factoryReset", {}, svc._state_epoch, old_generation)
    assert reply == {"status": "error", "description": "connection superseded"}
    assert svc.store.adopted is True
    assert svc._state_epoch == 0
    assert svc._resetting is False
    await svc.stop()


async def test_concurrent_camera_cleanups_share_one_task(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._cameras["CAM1"] = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/live"
    )
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    first = asyncio.create_task(svc._clear_camera_pipelines())
    await asyncio.wait_for(started.wait(), timeout=2)
    second = asyncio.create_task(svc._clear_camera_pipelines())
    await asyncio.sleep(0)
    release.set()
    await asyncio.gather(first, second)
    assert calls == 1
    assert svc._retiring_cameras == {}
    assert svc._retiring_tasks == {}
    await svc.stop()


async def test_stop_flushes_cameras_before_closing_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._cameras["CAM1"] = PairedCameraState(
        device_id="CAM1", stream_url="rtsp://192.0.2.5/live"
    )
    seen_open: list[bool] = []

    async def record_stop(camera: PairedCameraState) -> None:
        seen_open.append(svc._ws is not None and not svc._ws.closed)

    monkeypatch.setattr(svc, "_stop_camera_pipelines", record_stop)

    class _FakeWS:
        closed = False

        async def close(self) -> None:
            self.closed = True

    svc._ws = _FakeWS()  # type: ignore[assignment]
    await svc.stop()
    assert seen_open == [True]
    assert svc._cameras == {}
    assert svc._retiring_cameras == {}


async def test_camera_stop_propagates_caller_cancellation(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    started = asyncio.Event()

    async def child() -> None:
        started.set()
        await asyncio.sleep(3600)

    cam.analyzer_task = asyncio.create_task(child())
    task = asyncio.create_task(svc._stop_camera_pipelines(cam))
    await asyncio.wait_for(started.wait(), timeout=2)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert cam.analyzer_task is None


async def test_port_reset_barrier_held_through_reply(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()

    send_started = asyncio.Event()
    release_send = asyncio.Event()

    class _GatedWS:
        closed = False

        async def send_str(self, data: str) -> None:
            frame = json.loads(data)
            if frame.get("functionName") == "factoryReset":
                send_started.set()
                await release_send.wait()

        async def close(self) -> None:
            self.closed = True

    svc._ws = _GatedWS()  # type: ignore[assignment]
    task = asyncio.create_task(
        svc._handle_msg(
            {
                "functionName": "factoryReset",
                "messageId": 7,
                "responseExpected": True,
                "payload": {},
            },
            svc._state_epoch,
            svc._adoption_generation,
        )
    )
    await asyncio.wait_for(send_started.wait(), timeout=2)
    assert svc._resetting is True

    req = make_mocked_request(
        "POST", "/api/1.2/login", headers={"Content-Type": "application/json"}
    )
    req.json = lambda: asyncio.sleep(0, result={"username": "ubnt", "password": "ubnt"})  # type: ignore[method-assign]

    async def valid_verify(*args: Any, **kwargs: Any) -> tuple[bool, int]:
        return True, 0

    monkeypatch.setattr(svc._auth_limiter, "verify_password", valid_verify)
    monkeypatch.setattr("keystone.auth.is_controller_peer", lambda *a, **kw: True)
    resp = await svc._http_login(req)
    assert resp.status == 409
    assert svc._sessions == {}

    release_send.set()
    assert await asyncio.wait_for(task, timeout=2) is True
    assert svc._resetting is False
    await svc.stop()


async def test_reset_airport_streams_reports_teardown_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam

    async def failing_stop(camera: PairedCameraState) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    reply = await svc._dispatch_rpc("ResetAIPortStreams", {}, svc._state_epoch)
    assert reply == {"status": "error", "description": "camera teardown failed"}
    assert svc._retiring_cameras.get(id(cam)) is cam
    await svc.stop()


async def test_factory_reset_cleanup_failure_reports_error_but_retires_socket(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc.store.state["adopted"] = True
    svc.store.save()
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam
    sent: list[dict[str, Any]] = []

    class _WS:
        closed = False

        async def send_str(self, data: str) -> None:
            sent.append(json.loads(data))

        async def close(self) -> None:
            self.closed = True

    async def failing_stop(camera: PairedCameraState) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    svc._ws = _WS()  # type: ignore[assignment]
    committed = await svc._handle_msg(
        {
            "functionName": "factoryReset",
            "messageId": 7,
            "responseExpected": True,
            "payload": {},
        },
        svc._state_epoch,
        svc._adoption_generation,
    )
    assert committed is True
    assert svc.store.adopted is False
    assert sent[0]["payload"] == {
        "status": "error",
        "description": "camera teardown failed",
    }
    assert "_resetCommitted" not in sent[0]["payload"]
    await svc.stop()


async def test_repeated_unpair_joins_pending_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam
    calls = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def slow_stop(camera: PairedCameraState) -> None:
        nonlocal calls
        calls += 1
        started.set()
        await release.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    first = asyncio.create_task(
        svc._dispatch_rpc("OnvifStreamControl", {"deviceID": "CAM1", "streaming": False})
    )
    await asyncio.wait_for(started.wait(), timeout=2)
    second = asyncio.create_task(
        svc._dispatch_rpc("OnvifStreamControl", {"deviceID": "CAM1", "streaming": False})
    )
    await asyncio.sleep(0)
    assert not second.done()
    release.set()
    first_reply, second_reply = await asyncio.gather(first, second)
    assert first_reply["status"] == "stopped"
    assert second_reply["status"] == "stopped"
    assert calls == 1
    assert svc._retiring_cameras == {}
    await svc.stop()


def test_replacement_audio_tracker_skips_retired_event_ids(tmp_path: Path):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    old.audio_tracker = svc._new_audio_tracker(old)
    old.audio_tracker.event_id = 5
    svc._retiring_cameras[id(old)] = old
    replacement = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/new")
    tracker = svc._new_audio_tracker(replacement)
    assert tracker.event_id == 5


async def test_unpair_waits_for_all_retirements_for_device(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    old = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/old")
    active = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/active")
    svc._cameras["CAM1"] = active
    started_old = asyncio.Event()
    started_active = asyncio.Event()
    release_old = asyncio.Event()
    release_active = asyncio.Event()
    calls: list[PairedCameraState] = []

    async def slow_stop(camera: PairedCameraState) -> None:
        calls.append(camera)
        if camera is old:
            started_old.set()
            await release_old.wait()
            raise RuntimeError("old teardown failed")
        started_active.set()
        await release_active.wait()

    monkeypatch.setattr(svc, "_stop_camera_pipelines", slow_stop)
    async with svc._cameras_lock:
        svc._retiring_cameras[id(old)] = old
        svc._ensure_retirement_task_locked(old)

    task = asyncio.create_task(svc._retire_camera("CAM1", svc._state_epoch))
    await asyncio.wait_for(started_old.wait(), timeout=2)
    await asyncio.wait_for(started_active.wait(), timeout=2)
    assert not task.done()
    release_active.set()
    await asyncio.sleep(0)
    assert not task.done()
    release_old.set()
    result = await asyncio.wait_for(task, timeout=2)
    assert result is False
    assert len(calls) == 2
    assert svc._retiring_cameras.get(id(old)) is old
    assert "CAM1" not in svc._cameras
    assert await svc.stop() is False


async def test_stop_reports_incomplete_retirement(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM1", stream_url="rtsp://192.0.2.5/live")
    svc._cameras["CAM1"] = cam

    async def failing_stop(camera: PairedCameraState) -> None:
        raise RuntimeError("boom")

    monkeypatch.setattr(svc, "_stop_camera_pipelines", failing_stop)
    assert await svc.stop() is False
    assert svc._retiring_cameras.get(id(cam)) is cam


async def test_stop_invalidates_epoch_before_camera_name_join(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    svc._camera_names_task = asyncio.create_task(asyncio.sleep(3600))
    observed: dict[str, object] = {}

    async def fake_join(task: asyncio.Task[None]) -> None:
        observed["stopping"] = svc._stopping
        observed["epoch"] = svc._state_epoch
        task.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await task

    monkeypatch.setattr(aiport, "join_cancelled_task", fake_join)
    assert await svc.stop() is True
    assert observed == {"stopping": True, "epoch": 1}


async def test_stop_reports_success_after_retry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.aiport.enabled = True
    cfg.resolve_defaults()
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    calls = 0

    async def flaky_cleanup(epoch: int | None = None) -> bool:
        nonlocal calls
        calls += 1
        return calls > 1

    monkeypatch.setattr(svc, "_clear_camera_pipelines", flaky_cleanup)
    assert await svc.stop() is True
    assert calls == 2

"""Tests for shared ONNX Runtime / OpenVINO acceleration and AI Port VA-API fallback."""

from __future__ import annotations

import asyncio
import json
import logging
import sys
import threading
import time
import types
from io import BytesIO
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from aiohttp.test_utils import TestClient, TestServer
from PIL import Image

import keystone.aiport as aiport_mod
import keystone.hw_probe as hw_probe
import keystone.ort_runtime as ort_runtime
from keystone.aiport import (
    AiPortService,
    PairedCameraState,
    build_analyzer_ffmpeg_args,
)
from keystone.aiport_detector import SmartDetectTracker, SnapshotRingBuffer, YoloxDetector
from keystone.app import KeystoneRuntime
from keystone.config import (
    AccelerationConfig,
    Config,
    EmbeddingsConfig,
    EnhanceConfig,
    FacesConfig,
    LprConfig,
    SttConfig,
    load_config,
)
from keystone.coreai_clip import COREAI_PROVIDER
from keystone.embedder import CLIP_DIM, ClipOnnxEmbedder, clip_model_files
from keystone.enhancer import GFPGAN_SIZE, FaceEnhancer
from keystone.face import DETECTOR_MODELS, RECOGNIZER_MODELS, FaceRecognizer
from keystone.lpr import PLATE_DETECTORS, PLATE_OCR_MODELS, LicensePlateRecognizer
from keystone.ort_runtime import (
    COREML_EP,
    CPU_EP,
    CUDA_EP,
    MIGRAPHX_EP,
    OPENVINO_EP,
    build_openvino_provider_options,
    coreml_available,
    create_onnx_session,
    extract_openvino_device,
    openvino_available,
    probe_vaapi_device,
    probe_videotoolbox,
)
from keystone.stt import WhisperOnnxTranscriber, whisper_model_files
from keystone.web_ui import create_status_app


class _FakeOrtEnv:
    """Fake onnxruntime module recording SessionOptions, providers, and provider_options."""

    def __init__(
        self,
        *,
        available_providers: list[str] | None = None,
        fail_provider: str | None = None,
        silent_cpu_fallback: bool = False,
        session_factory: Any = None,
    ) -> None:
        self.available_providers = list(
            available_providers if available_providers is not None else [OPENVINO_EP, CPU_EP]
        )
        self.fail_provider = fail_provider
        self.silent_cpu_fallback = silent_cpu_fallback
        self.session_factory = session_factory
        self.calls: list[dict[str, Any]] = []
        env = self

        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None
                self.config_entries: dict[str, str] = {}

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.config_entries[key] = value

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                env.calls.append(
                    {
                        "path": path,
                        "opts": sess_options,
                        "providers": list(providers or []),
                        "provider_options": provider_options,
                    }
                )
                if providers and env.fail_provider in providers:
                    raise RuntimeError(f"{env.fail_provider} compile failed")
                self.path = path
                self._requested_providers = list(providers or [CPU_EP])
                self._delegate = env.session_factory(path) if env.session_factory else None

            def get_providers(self) -> list[str]:
                if env.silent_cpu_fallback:
                    return [CPU_EP]
                return list(self._requested_providers)

            def get_inputs(self) -> list[Any]:
                if self._delegate is not None:
                    return self._delegate.get_inputs()
                return [types.SimpleNamespace(name="input", shape=[1, 3, 224, 224])]

            def disable_fallback(self) -> None:
                env.calls[-1]["fallbackDisabled"] = True

            def get_outputs(self) -> list[Any]:
                if self._delegate is not None:
                    return self._delegate.get_outputs()
                return [types.SimpleNamespace(name="output", shape=[1, 10])]

            def run(self, outputs: Any, feeds: dict[str, Any]) -> Any:
                if self._delegate is not None:
                    return self._delegate.run(outputs, feeds)
                return [np.zeros((1, 10), dtype=np.float32)]

        self.module = types.SimpleNamespace(
            __version__="test",
            GraphOptimizationLevel=GraphOptimizationLevel,
            SessionOptions=SessionOptions,
            InferenceSession=InferenceSession,
            get_available_providers=lambda: list(env.available_providers),
        )


def _install_fake_ort(monkeypatch: pytest.MonkeyPatch, **kwargs: Any) -> _FakeOrtEnv:
    env = _FakeOrtEnv(**kwargs)
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    return env


@pytest.fixture(autouse=True)
def _isolate_openvino_probe(monkeypatch):
    monkeypatch.setitem(sys.modules, "openvino", None)
    ort_runtime.probe_openvino_devices.cache_clear()
    yield
    ort_runtime.probe_openvino_devices.cache_clear()


def _make_jpeg(size: tuple[int, int] = (64, 48), color: tuple[int, int, int] = (40, 120, 200)) -> bytes:
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="JPEG")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# AccelerationConfig defaults, YAML, env vars, validation
# ---------------------------------------------------------------------------


def test_acceleration_config_defaults_and_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    cfg = Config(state_dir=tmp_path).resolve_defaults()
    assert cfg.acceleration.enabled is True
    assert cfg.acceleration.provider == "auto"
    assert cfg.acceleration.openvino_device == "AUTO:GPU,CPU"
    assert cfg.acceleration.openvino_cache_dir == str(tmp_path.resolve() / "ov_cache")
    assert cfg.acceleration.openvino_precision == "FP16"
    assert cfg.acceleration.openvino_gpu_large_allocations is True
    assert cfg.acceleration.ffmpeg_hwaccel == "auto"
    assert ort_runtime.normalize_ffmpeg_hwaccel("") == "auto"
    assert cfg.acceleration.ffmpeg_device == "/dev/dri/renderD128"

    yml = tmp_path / "cfg.yaml"
    yml.write_text(
        f"state_dir: {tmp_path}\n"
        "device:\n  advertise_ip: 127.0.0.1\n"
        "acceleration:\n"
        '  enabled: "false"\n'
        "  provider: openvino\n"
        "  openvino_device: NPU\n"
        "  openvino_precision: FP32\n"
        "  openvino_gpu_large_allocations: false\n"
        "  ffmpeg_hwaccel: auto\n"
        "  ffmpeg_device: /dev/dri/renderD129\n",
        encoding="utf-8",
    )
    loaded = load_config(yml)
    assert loaded.acceleration.enabled is False
    assert loaded.acceleration.provider == "openvino"
    assert loaded.acceleration.openvino_device == "NPU"
    assert loaded.acceleration.openvino_precision == "FP32"
    assert loaded.acceleration.openvino_gpu_large_allocations is False
    assert loaded.acceleration.ffmpeg_hwaccel == "auto"
    assert loaded.acceleration.ffmpeg_device == "/dev/dri/renderD129"

    monkeypatch.setenv("KEYSTONE_ACCEL_ENABLED", "true")
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "cpu")
    monkeypatch.setenv("KEYSTONE_ACCEL_OPENVINO_DEVICE", "AUTO:NPU,GPU,CPU")
    monkeypatch.setenv("KEYSTONE_ACCEL_OPENVINO_CACHE_DIR", str(tmp_path / "custom_ov"))
    monkeypatch.setenv("KEYSTONE_ACCEL_PRECISION", "ACCURACY")
    monkeypatch.setenv("KEYSTONE_ACCEL_OPENVINO_GPU_LARGE_ALLOCATIONS", "true")
    monkeypatch.setenv("KEYSTONE_ACCEL_FFMPEG_HWACCEL", "vaapi")
    monkeypatch.setenv("KEYSTONE_ACCEL_FFMPEG_DEVICE", "/dev/dri/renderD130")
    overridden = load_config(yml)
    assert overridden.acceleration.enabled is True
    assert overridden.acceleration.provider == "cpu"
    assert overridden.acceleration.openvino_device == "AUTO:NPU,GPU,CPU"
    assert overridden.acceleration.openvino_cache_dir == str(tmp_path / "custom_ov")
    assert overridden.acceleration.openvino_precision == "ACCURACY"
    assert overridden.acceleration.openvino_gpu_large_allocations is True
    assert overridden.acceleration.ffmpeg_hwaccel == "vaapi"
    assert overridden.acceleration.ffmpeg_device == "/dev/dri/renderD130"

    monkeypatch.setenv("KEYSTONE_ACCEL_ENABLED", "false")
    assert load_config(yml).acceleration.enabled is False


@pytest.mark.parametrize(
    ("field", "bad_value"),
    [
        ("provider", "tensorrt"),
        ("openvino_precision", "BF16"),
        ("ffmpeg_hwaccel", "nvdec"),
    ],
)
def test_acceleration_config_rejects_invalid_values(tmp_path: Path, field: str, bad_value: str):
    cfg = Config(state_dir=tmp_path)
    setattr(cfg.acceleration, field, bad_value)
    with pytest.raises(ValueError):
        cfg.resolve_defaults()


# ---------------------------------------------------------------------------
# create_onnx_session — OpenVINO selection, options, and safe CPU fallback
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("provider", ["auto", "openvino", "coreml", "cuda", "migraphx"])
def test_disabled_acceleration_forces_cpu(monkeypatch, provider):
    env = _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, COREML_EP, CUDA_EP, MIGRAPHX_EP, CPU_EP]
    )
    monkeypatch.setattr(sys, "platform", "darwin" if provider == "coreml" else "linux")
    session, active = create_onnx_session(
        "model.onnx",
        acceleration=AccelerationConfig(enabled=False, provider=provider),
        allow_coreml=True,
        allow_cuda=True,
        allow_migraphx=True,
    )
    assert active == CPU_EP
    assert session.get_providers() == [CPU_EP]
    assert [call["providers"] for call in env.calls] == [[CPU_EP]]


def test_create_onnx_session_openvino_auto_and_cache_dir(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env = _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CPU_EP])
    cache_dir = tmp_path / "ov_cache"
    accel = AccelerationConfig(
        provider="auto",
        openvino_device="AUTO:GPU,CPU",
        openvino_cache_dir=str(cache_dir),
        openvino_precision="FP16",
    )
    sess, label = create_onnx_session(
        tmp_path / "model.onnx", threads=4, acceleration=accel, label="test:model"
    )
    assert openvino_available() is True
    assert cache_dir.is_dir()
    assert label == "OpenVINOExecutionProvider(AUTO:GPU,CPU)"
    assert extract_openvino_device(label) == "AUTO:GPU,CPU"
    assert len(env.calls) == 1
    call = env.calls[0]
    assert call["providers"] == [OPENVINO_EP, CPU_EP]
    assert call["provider_options"] == [
        {
            "device_type": "AUTO:GPU,CPU",
            "num_of_threads": "4",
            "cache_dir": str(cache_dir),
            "precision": "FP16",
            "load_config": json.dumps({"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}),
        },
        {},
    ]
    assert call["opts"].intra_op_num_threads == 4
    # Idle worker threads sleep instead of spinning between runs.
    assert call["opts"].config_entries == {"session.intra_op.allow_spinning": "0"}
    assert call["opts"].inter_op_num_threads == 1
    assert call["opts"].graph_optimization_level == 99
    assert sess.get_providers() == [OPENVINO_EP, CPU_EP]


def test_openvino_cpu_device_omits_precision(tmp_path: Path):
    opts = build_openvino_provider_options(
        device="CPU", cache_dir=str(tmp_path / "ov"), precision="FP16", threads=3
    )
    assert opts["device_type"] == "CPU"
    assert opts["num_of_threads"] == "3"
    assert "precision" not in opts
    assert "load_config" not in opts

    gpu_opts = build_openvino_provider_options(
        device="GPU", cache_dir="", precision="FP16", threads=2
    )
    assert gpu_opts["precision"] == "FP16"
    assert "cache_dir" not in gpu_opts
    assert json.loads(gpu_opts["load_config"]) == {"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}


@pytest.mark.parametrize(
    ("device", "expect_load_config"),
    [
        ("GPU", True),
        ("GPU.0", True),
        ("GPU_FP16", True),
        ("AUTO:GPU,CPU", True),
        ("AUTO:NPU,GPU.0,CPU", True),
        ("HETERO:GPU,CPU", True),
        ("CPU", False),
        ("NPU", False),
        ("AUTO:NPU,CPU", False),
    ],
)
def test_openvino_gpu_large_allocations_device_filtering_and_opt_out(
    device: str, expect_load_config: bool
):
    opts = build_openvino_provider_options(device=device, threads=2)
    if expect_load_config:
        assert json.loads(opts["load_config"]) == {"GPU": {"GPU_ENABLE_LARGE_ALLOCATIONS": "YES"}}
    else:
        assert "load_config" not in opts

    disabled = build_openvino_provider_options(
        device=device, threads=2, gpu_large_allocations=False
    )
    assert "load_config" not in disabled


@pytest.mark.parametrize(
    "error_msg",
    [
        "[GPU] Property GPU_ENABLE_LARGE_ALLOCATIONS is not in a list of supported properties",
        "Invalid provider_option key: load_config",
    ],
)
def test_create_onnx_session_retries_without_load_config_on_older_openvino(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    error_msg: str,
):
    calls: list[dict[str, Any]] = []

    class _CompatOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None
                self.config_entries: dict[str, str] = {}

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.config_entries[key] = value

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                calls.append({"providers": list(providers or []), "opts": provider_options})
                if provider_options and "load_config" in (provider_options[0] or {}):
                    raise RuntimeError(error_msg)
                self._providers = list(providers or [CPU_EP])

            def get_providers(self) -> list[str]:
                return list(self._providers)

        @staticmethod
        def get_available_providers() -> list[str]:
            return [OPENVINO_EP, CPU_EP]

    monkeypatch.setitem(sys.modules, "onnxruntime", _CompatOrt)
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "model.onnx", threads=2, acceleration=accel, label="face:det"
        )
    assert label == "OpenVINOExecutionProvider(GPU)"
    assert sess.get_providers() == [OPENVINO_EP, CPU_EP]
    assert len(calls) == 2
    assert "load_config" in calls[0]["opts"][0]
    assert "load_config" not in calls[1]["opts"][0]
    assert "retrying OpenVINO without load_config" in caplog.text


def test_create_onnx_session_retries_on_silent_cpu_fallback_from_load_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    calls: list[dict[str, Any]] = []

    class _SilentFallbackOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None
                self.config_entries: dict[str, str] = {}

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.config_entries[key] = value

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                calls.append({"providers": list(providers or []), "opts": provider_options})
                if provider_options and "load_config" in (provider_options[0] or {}):
                    # Mimic ORT silently catching the EP init error and returning a CPU session.
                    self._providers = [CPU_EP]
                else:
                    self._providers = list(providers or [CPU_EP])

            def get_providers(self) -> list[str]:
                return list(self._providers)

        @staticmethod
        def get_available_providers() -> list[str]:
            return [OPENVINO_EP, CPU_EP]

    monkeypatch.setitem(sys.modules, "onnxruntime", _SilentFallbackOrt)
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "model.onnx", threads=2, acceleration=accel, label="face:det"
        )
    assert label == "OpenVINOExecutionProvider(GPU)"
    assert sess.get_providers() == [OPENVINO_EP, CPU_EP]
    assert len(calls) == 2
    assert "load_config" in calls[0]["opts"][0]
    assert "load_config" not in calls[1]["opts"][0]
    assert "retrying OpenVINO without load_config" in caplog.text


def test_create_onnx_session_falls_back_to_cpu_when_retry_also_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    calls: list[list[str]] = []

    class _AlwaysFailOvOrt:
        class GraphOptimizationLevel:
            ORT_ENABLE_ALL = 99

        class SessionOptions:
            def __init__(self) -> None:
                self.intra_op_num_threads = 0
                self.inter_op_num_threads = 0
                self.log_severity_level = 0
                self.graph_optimization_level = None
                self.config_entries: dict[str, str] = {}

            def add_session_config_entry(self, key: str, value: str) -> None:
                self.config_entries[key] = value

        class InferenceSession:
            def __init__(
                self,
                path: str,
                sess_options: Any = None,
                providers: list[str] | None = None,
                provider_options: list[dict[str, Any]] | None = None,
            ) -> None:
                calls.append(list(providers or []))
                if providers and OPENVINO_EP in providers:
                    if provider_options and "load_config" in (provider_options[0] or {}):
                        raise RuntimeError("Unsupported property GPU_ENABLE_LARGE_ALLOCATIONS")
                    raise RuntimeError("GPU compile error")
                self._providers = [CPU_EP]

            def get_providers(self) -> list[str]:
                return list(self._providers)

        @staticmethod
        def get_available_providers() -> list[str]:
            return [OPENVINO_EP, CPU_EP]

    monkeypatch.setitem(sys.modules, "onnxruntime", _AlwaysFailOvOrt)
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "model.onnx", threads=2, acceleration=accel, label="face:det"
        )
    assert label == CPU_EP
    assert sess.get_providers() == [CPU_EP]
    assert calls == [[OPENVINO_EP, CPU_EP], [OPENVINO_EP, CPU_EP], [CPU_EP]]
    assert "falling back to CPUExecutionProvider" in caplog.text


def test_create_onnx_session_cpu_override_and_allow_openvino_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    env = _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CPU_EP])
    accel_cpu = AccelerationConfig(provider="cpu", openvino_device="GPU")
    _, label_cpu = create_onnx_session(tmp_path / "a.onnx", threads=2, acceleration=accel_cpu)
    assert label_cpu == CPU_EP
    assert env.calls[-1]["providers"] == [CPU_EP]
    assert env.calls[-1]["provider_options"] is None

    accel_ov = AccelerationConfig(provider="openvino", openvino_device="GPU")
    _, label_disallowed = create_onnx_session(
        tmp_path / "b.onnx", threads=2, acceleration=accel_ov, allow_openvino=False
    )
    assert label_disallowed == CPU_EP
    assert env.calls[-1]["providers"] == [CPU_EP]


def test_create_onnx_session_openvino_failure_falls_back_to_cpu(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    env = _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, CPU_EP], fail_provider=OPENVINO_EP
    )
    accel = AccelerationConfig(
        provider="openvino",
        openvino_device="GPU",
        openvino_cache_dir=str(tmp_path / "ov"),
    )
    with caplog.at_level(logging.WARNING):
        sess, label = create_onnx_session(
            tmp_path / "broken.onnx", threads=2, acceleration=accel, label="yolox"
        )
    assert label == CPU_EP
    assert sess.get_providers() == [CPU_EP]
    assert len(env.calls) == 2
    assert env.calls[0]["providers"] == [OPENVINO_EP, CPU_EP]
    assert env.calls[1]["providers"] == [CPU_EP]
    assert env.calls[1]["provider_options"] is None
    assert "falling back to CPUExecutionProvider" in caplog.text


def test_create_onnx_session_openvino_missing_warns_when_explicit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    _install_fake_ort(monkeypatch, available_providers=[CPU_EP])
    assert openvino_available() is False
    accel = AccelerationConfig(provider="openvino", openvino_device="GPU")
    with caplog.at_level(logging.WARNING):
        _, label = create_onnx_session(tmp_path / "m.onnx", threads=2, acceleration=accel)
    assert label == CPU_EP
    assert "unavailable" in caplog.text


def test_create_onnx_session_silent_cpu_fallback_label(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, CPU_EP], silent_cpu_fallback=True
    )
    accel = AccelerationConfig(provider="auto", openvino_device="GPU")
    _, label = create_onnx_session(tmp_path / "m.onnx", threads=2, acceleration=accel)
    assert label == CPU_EP


@pytest.mark.parametrize(
    ("spec", "devices", "target", "fell_back"),
    [
        ("AUTO:GPU,CPU", ["CPU"], "CPU", True),
        ("AUTO:NPU,GPU,CPU", ["CPU"], "CPU", True),
        ("AUTO", ["CPU"], "CPU", True),
        ("CPU", ["CPU"], "CPU", False),
        ("GPU", ["CPU"], None, True),
        ("NPU", ["CPU", "GPU"], None, True),
        ("GPU", ["CPU", "GPU.0"], "GPU", False),
        ("GPU.1", ["CPU", "GPU.0"], None, True),
        ("NPU", ["CPU", "NPU"], "NPU", False),
        ("AUTO:GPU,CPU", ["CPU", "GPU"], "AUTO:GPU,CPU", False),
        ("AUTO:NPU,GPU,CPU", ["CPU", "NPU"], "AUTO:NPU,CPU", False),
        ("AUTO:NPU,GPU", ["CPU", "GPU"], "GPU", False),
    ],
)
def test_openvino_device_resolution(monkeypatch, spec, devices, target, fell_back):
    env = _install_fake_ort(monkeypatch)
    probe_result = ort_runtime.OpenVinoProbeResult(tuple((device, device) for device in devices))
    monkeypatch.setattr(ort_runtime, "probe_openvino_status", lambda: probe_result)
    session, provider = create_onnx_session(
        "model.onnx", acceleration=AccelerationConfig(provider="openvino", openvino_device=spec),
    )
    assert session.requested_provider == f"{OPENVINO_EP}({spec})"
    assert session.fell_back == fell_back
    assert bool(session.fallback_reason) == fell_back
    if target is None:
        assert provider == CPU_EP
        assert env.calls[0]["providers"] == [CPU_EP]
    else:
        assert provider == f"{OPENVINO_EP}({target})"
        options = env.calls[0]["provider_options"][0]
        assert options["device_type"] == target
        if target == "CPU":
            assert "load_config" not in options and "precision" not in options


@pytest.mark.parametrize("device", ["AUTO:GPU,CPU", "CPU"])
def test_create_onnx_session_avoids_openvino_after_probe_crash(monkeypatch, device):
    env = _install_fake_ort(monkeypatch)
    monkeypatch.setattr(
        ort_runtime,
        "probe_openvino_status",
        lambda: ort_runtime.OpenVinoProbeResult(
            None, error="OpenVINO device probe crashed (SIGABRT)", crashed=True
        ),
    )
    session, provider = create_onnx_session(
        "model.onnx",
        acceleration=AccelerationConfig(provider="auto", openvino_device=device),
        label=f"test:ov-probe-crash:{device}",
    )
    assert provider == CPU_EP
    assert [call["providers"] for call in env.calls] == [[CPU_EP]]
    assert session.fell_back is True
    assert session.requested_provider == f"{OPENVINO_EP}({device})"
    assert session.fallback_reason and "SIGABRT" in session.fallback_reason


def test_openvino_ort_runtime_cpu_switch_is_reported(monkeypatch):
    env = _install_fake_ort(monkeypatch)
    session, provider = create_onnx_session("model.onnx", label="test:ov-runtime-switch")
    assert provider.startswith(OPENVINO_EP)

    def run_on_cpu(*_args):
        session.wrapped.get_providers = lambda: [CPU_EP]
        return [np.array([42])]

    monkeypatch.setattr(session.wrapped, "run", run_on_cpu)
    assert session.run(None, {})[0].item() == 42
    report = ort_runtime.inference_health()[session.label]
    assert report["provider"] == CPU_EP and report["fellBack"]
    assert report["requestedProvider"] == provider
    assert "switched to CPU during inference" in report["fallbackReason"]
    assert len(env.calls) == 1


def test_clip_embedder_openvino_device_clears_after_runtime_cpu_fallback(monkeypatch, tmp_path):
    from keystone.config import EmbeddingsConfig
    from keystone.embedder import ClipOnnxEmbedder

    env = _install_fake_ort(monkeypatch)
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(tmp_path)),
        acceleration=AccelerationConfig(provider="openvino", openvino_device="GPU"),
    )
    session, provider = create_onnx_session(
        "vision.onnx",
        acceleration=emb.acceleration,
        label="clip:vision-fallback-status",
    )
    assert provider == f"{OPENVINO_EP}(GPU)"
    emb._vision_sess = session
    assert emb.status()["openvinoDevice"] == "GPU"

    def run_on_cpu(*_args):
        session.wrapped.get_providers = lambda: [CPU_EP]
        return [np.ones((1, 768), dtype=np.float32)]

    monkeypatch.setattr(session.wrapped, "run", run_on_cpu)
    session.run(None, {})
    assert emb.status()["provider"] == CPU_EP
    assert emb.status()["openvinoDevice"] is None
    assert len(env.calls) == 1


# ---------------------------------------------------------------------------
# Subsystem wiring: CLIP, YOLOX, Face, LPR, Enhancer, Whisper STT, App status
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("mode", "ep", "expected"),
    [
        ("auto", OPENVINO_EP, "OpenVINOExecutionProvider(AUTO:GPU,CPU)"),
        ("cuda", CUDA_EP, CUDA_EP),
        ("migraphx", MIGRAPHX_EP, MIGRAPHX_EP),
    ],
)
async def test_clip_embedder_provider_status_and_unload(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, ep: str, expected: str
):
    class _FakeTok:
        @classmethod
        def from_file(cls, _path: str) -> _FakeTok:
            return cls()

        def no_padding(self) -> None:
            pass

        def enable_truncation(self, _n: int) -> None:
            pass

        def encode(self, _text: str) -> Any:
            return types.SimpleNamespace(ids=[1, 2, 3])

    vision_batches: list[int] = []

    def _clip_delegate(path: str) -> Any:
        is_text = Path(path).name.startswith("text_model")

        class _Del:
            def get_inputs(self) -> list[Any]:
                return (
                    [types.SimpleNamespace(name="input_ids")]
                    if is_text
                    else [types.SimpleNamespace(name="pixel_values")]
                )

            def run(self, _outputs: Any, feeds: dict[str, Any]) -> list[np.ndarray]:
                if is_text:
                    vec = np.ones((1, CLIP_DIM), dtype=np.float32)
                    return [vec]
                n = feeds["pixel_values"].shape[0]
                vision_batches.append(n)
                return [np.ones((n, CLIP_DIM), dtype=np.float32)]

        return _Del()

    _install_fake_ort(
        monkeypatch,
        available_providers=[ep, CPU_EP],
        session_factory=_clip_delegate,
    )
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_FakeTok))

    model_dir = tmp_path / "clip"
    for rel in clip_model_files("fp32"):
        p = model_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"stub")

    accel = AccelerationConfig(
        provider=mode,
        openvino_device="AUTO:GPU,CPU",
        openvino_cache_dir=str(tmp_path / "ov"),
    )
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(model_dir=str(model_dir), lazy_text_model=True),
        acceleration=accel,
    )
    await emb.prepare()
    st = emb.status()
    assert st["provider"] == expected
    assert st["openvinoDevice"] == ("AUTO:GPU,CPU" if ep == OPENVINO_EP else None)
    assert st["textProvider"] == "unloaded"

    vision_batches.clear()
    assert len(await emb.embed_images_batch([_make_jpeg()] * 3)) == 3
    # MIGraphX compiles a program per input shape, so it embeds one image at a time
    assert vision_batches == ([1, 1, 1] if ep == MIGRAPHX_EP else [3])

    await emb.embed_text("red car")
    # Text inputs vary in length, so the text encoder stays off MIGraphX
    assert emb.status()["textProvider"] == (CPU_EP if ep == MIGRAPHX_EP else expected)
    await emb.close()
    assert emb.status()["provider"] == "unloaded"
    assert emb.status()["openvinoDevice"] is None


async def test_yolox_and_stt_wiring(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    # 1. YOLOX uses OpenVINO when available
    env = _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CPU_EP])
    yolox_dir = tmp_path / "yolox"
    yolox_dir.mkdir()
    (yolox_dir / "yolox_tiny.onnx").write_bytes(b"stub")
    accel = AccelerationConfig(
        provider="auto", openvino_device="GPU", openvino_cache_dir=str(tmp_path / "ov")
    )
    det = YoloxDetector(
        model_dir=yolox_dir,
        variant="yolox_tiny",
        auto_download=False,
        acceleration=accel,
    )
    await det.prepare()
    assert det.active_provider == "OpenVINOExecutionProvider(GPU)"
    assert env.calls[-1]["providers"] == [OPENVINO_EP, CPU_EP]

    env.available_providers = [MIGRAPHX_EP, CPU_EP]
    det = YoloxDetector(
        model_dir=yolox_dir,
        variant="yolox_tiny",
        auto_download=False,
        acceleration=AccelerationConfig(provider="migraphx"),
    )
    await det.prepare()
    assert det.active_provider == MIGRAPHX_EP
    assert env.calls[-1]["providers"] == [MIGRAPHX_EP, CPU_EP]

    # 2. Whisper STT uses OpenVINO on static encoder, CPU-only on dynamic KV-cache decoder
    class _FakeWhisperTok:
        _vocab = {
            "<|endoftext|>": 50257,
            "<|startoftranscript|>": 50258,
            "<|transcribe|>": 50359,
            "<|translate|>": 50358,
            "<|notimestamps|>": 50363,
            "<|0.00|>": 50364,
            "<|nospeech|>": 50362,
            "<|startofprev|>": 50361,
            "<|startoflm|>": 50360,
        }

        @classmethod
        def from_file(cls, _path: str) -> _FakeWhisperTok:
            return cls()

        def token_to_id(self, text: str) -> int | None:
            return self._vocab.get(text)

    def _stt_delegate(path: str) -> Any:
        is_dec = "decoder" in Path(path).name

        class _Del:
            def get_inputs(self) -> list[Any]:
                if is_dec:
                    return [
                        types.SimpleNamespace(name="input_ids", shape=[1, 1]),
                        types.SimpleNamespace(
                            name="past_key_values.0.decoder.key", shape=[1, 6, 0, 64]
                        ),
                    ]
                return [types.SimpleNamespace(name="input_features", shape=[1, 80, 3000])]

            def get_outputs(self) -> list[Any]:
                return [types.SimpleNamespace(name="logits", shape=[1, 1, 51865])]

        return _Del()

    stt_env = _install_fake_ort(
        monkeypatch, available_providers=[OPENVINO_EP, CPU_EP], session_factory=_stt_delegate
    )
    monkeypatch.setitem(sys.modules, "tokenizers", types.SimpleNamespace(Tokenizer=_FakeWhisperTok))
    stt_dir = tmp_path / "whisper"
    enc_rel, dec_rel = whisper_model_files("int8")
    for rel in (enc_rel, dec_rel, "tokenizer.json"):
        p = stt_dir / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(b"{}")
    (stt_dir / "generation_config.json").write_text(
        json.dumps({"lang_to_id": {"<|en|>": 50259}}), encoding="utf-8"
    )
    stt = WhisperOnnxTranscriber(
        SttConfig(enabled=True, model_dir=str(stt_dir), auto_download=False),
        acceleration=accel,
    )
    await stt.prepare()
    assert stt.encoder_provider == "OpenVINOExecutionProvider(GPU)"
    assert stt.decoder_provider == CPU_EP
    assert stt.status()["encoderProvider"] == "OpenVINOExecutionProvider(GPU)"
    assert stt.status()["decoderProvider"] == CPU_EP
    assert stt_env.calls[0]["providers"] == [OPENVINO_EP, CPU_EP]
    assert stt_env.calls[1]["providers"] == [CPU_EP]


@pytest.mark.parametrize(
    ("mode", "ep", "expected"),
    [
        ("auto", OPENVINO_EP, "OpenVINOExecutionProvider(GPU)"),
        ("cuda", CUDA_EP, CUDA_EP),
        ("migraphx", MIGRAPHX_EP, MIGRAPHX_EP),
    ],
)
async def test_face_enhancer_and_lpr_providers(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, mode: str, ep: str, expected: str
):
    accel = AccelerationConfig(
        provider=mode, openvino_device="GPU", openvino_cache_dir=str(tmp_path / "ov")
    )

    def _face_delegate(path: str) -> Any:
        is_det = "det_" in Path(path).name

        class _Del:
            def get_inputs(self) -> list[Any]:
                return [
                    types.SimpleNamespace(
                        name="input",
                        shape=[1, 3, 640, 640] if is_det else [1, 3, 112, 112],
                    )
                ]

            def get_outputs(self) -> list[Any]:
                n = 9 if is_det else 1
                return [types.SimpleNamespace(name=f"out{i}", shape=[1, 512]) for i in range(n)]

        return _Del()

    _install_fake_ort(
        monkeypatch, available_providers=[ep, CPU_EP], session_factory=_face_delegate
    )
    monkeypatch.setattr(
        "keystone.face.ensure_face_model",
        lambda spec, model_dir, *, auto_download: model_dir / spec.filename,
    )
    face_rec = FaceRecognizer(
        FacesConfig(
            enabled=True,
            model_dir=str(tmp_path / "face_models"),
            gallery_dir=str(tmp_path / "gallery"),
            detector=next(iter(DETECTOR_MODELS)),
            recognizer=next(iter(RECOGNIZER_MODELS)),
        ),
        acceleration=accel,
    )
    await face_rec.prepare()
    assert face_rec.status()["detectorProvider"] == expected
    assert face_rec.status()["recognizerProvider"] == expected

    # FaceEnhancer
    def _enh_delegate(_path: str) -> Any:
        class _Del:
            def get_inputs(self) -> list[Any]:
                return [types.SimpleNamespace(name="input", shape=[1, 3, GFPGAN_SIZE, GFPGAN_SIZE])]

            def get_outputs(self) -> list[Any]:
                return [types.SimpleNamespace(name="out", shape=[1, 3, GFPGAN_SIZE, GFPGAN_SIZE])]

        return _Del()

    _install_fake_ort(
        monkeypatch, available_providers=[ep, CPU_EP], session_factory=_enh_delegate
    )
    monkeypatch.setattr(
        "keystone.enhancer.ensure_enhance_model",
        lambda spec, model_dir, *, auto_download: model_dir / spec.filename,
    )
    enh = FaceEnhancer(
        EnhanceConfig(enabled=True, backend="gfpgan", model_dir=str(tmp_path / "gfpgan")),
        acceleration=accel,
    )
    await enh.prepare()
    assert enh.status()["provider"] == expected
    enh.unload()
    assert enh.status()["provider"] == "unloaded"

    # LicensePlateRecognizer
    _install_fake_ort(monkeypatch, available_providers=[ep, CPU_EP])
    det_spec = PLATE_DETECTORS["yolox_tiny"]
    ocr_spec = PLATE_OCR_MODELS["cct_s_v2"]
    monkeypatch.setattr(
        "keystone.lpr.ensure_lpr_model",
        lambda spec, model_dir, *, auto_download, downloader=None: model_dir / spec.filename,
    )
    monkeypatch.setattr(
        "keystone.lpr._sha256_file",
        lambda p: det_spec.sha256 if p.name == det_spec.filename else ocr_spec.sha256,
    )
    lpr = LicensePlateRecognizer(
        LprConfig(enabled=True, model_dir=str(tmp_path / "lpr")),
        acceleration=accel,
    )
    await lpr.prepare()
    assert lpr.status()["detectorProvider"] == expected
    # OCR batches a varying number of plates, so it stays off MIGraphX
    assert lpr.status()["ocrProvider"] == (CPU_EP if ep == MIGRAPHX_EP else expected)


@pytest.mark.parametrize("enabled", [True, False])
async def test_runtime_status_includes_acceleration_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, enabled: bool
):
    monkeypatch.setattr(ort_runtime, "_REGISTRY", {})
    _install_fake_ort(monkeypatch, available_providers=[OPENVINO_EP, CUDA_EP, CPU_EP])
    probe_calls = 0

    def fake_probe():
        nonlocal probe_calls
        probe_calls += 1
        return ort_runtime.OpenVinoProbeResult((("CPU", "Intel CPU"),))

    monkeypatch.setattr(ort_runtime, "probe_openvino_status", fake_probe)
    monkeypatch.setattr("keystone.acceleration.probe_openvino_status", fake_probe)
    monkeypatch.setattr(sys, "platform", "linux")
    node = hw_probe.RenderNode("/dev/dri/renderD129", True, 104, "0x8086", "0x4680")
    monkeypatch.setattr(hw_probe, "probe_render_nodes", lambda: (node,))
    monkeypatch.setattr(hw_probe, "probe_gpu_device_files", lambda: ("/dev/kfd", "/dev/nvidia0"))
    monkeypatch.setattr(hw_probe, "probe_video_decode", lambda *_: ("vaapi", node.path))
    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.acceleration.enabled = enabled
    cfg.acceleration.provider = "auto"
    cfg.acceleration.openvino_device = "AUTO:NPU,GPU,CPU"
    cfg.acceleration.openvino_precision = "FP16"
    cfg.acceleration.ffmpeg_hwaccel = "auto"
    cfg.faces.enabled = True
    cfg.lpr.enabled = True
    cfg.enhance.enabled = True
    cfg.stt.enabled = True
    runtime = KeystoneRuntime(cfg)
    session, _ = create_onnx_session("clip.onnx", acceleration=cfg.acceleration, label="clip:vision")
    runtime.embedder._vision_sess = session
    async with TestClient(TestServer(create_status_app(runtime.get_status, list))) as client:
        response = await client.get("/api/status")
        assert response.status == 200
        status = await response.json()
    acc = status["acceleration"]
    assert acc["enabled"] is enabled
    assert acc["cudaAvailable"] is True
    assert acc["hardware"]["gpuDeviceFiles"] == ["/dev/kfd", "/dev/nvidia0"]
    assert acc["hardware"]["renderNodes"] == [{
        "path": node.path, "accessible": True, "gid": 104,
        "vendor": "Intel", "vendorId": "0x8086", "deviceId": "0x4680",
    }]
    if enabled:
        assert probe_calls > 0
        assert acc["openvinoDevices"] == [{"id": "CPU", "name": "Intel CPU"}]
        assert acc["hardware"]["videoDecode"] == {"ready": True, "backend": "vaapi", "device": node.path}
        assert "intel-opencl-icd" in acc["diagnostics"][0]
        assert acc["activeProviders"]["embeddingsVision"] == f"{OPENVINO_EP}(CPU)"
        fallback = acc["fallbacks"]["clip:vision"]
        assert fallback["requestedProvider"] == f"{OPENVINO_EP}(AUTO:NPU,GPU,CPU)"
        assert "no accelerator matching" in fallback["reason"]
        assert status["inference"]["clip:vision"]["fellBack"] is True
    else:
        assert probe_calls == 0
        assert acc["openvinoDevices"] == []
        assert acc["hardware"]["videoDecode"] == {"ready": False, "backend": "software", "device": None}
        assert acc["diagnostics"] == []
        assert acc["activeProviders"]["embeddingsVision"] == CPU_EP
        assert acc["fallbacks"] == {}
        assert status["inference"]["clip:vision"]["fellBack"] is False
    assert acc["provider"] == "auto"
    assert acc["openvinoAvailable"] is True
    assert acc["openvinoDevice"] == "AUTO:NPU,GPU,CPU"
    assert acc["cacheDir"] == str(tmp_path.resolve() / "ov_cache")
    assert acc["precision"] == "FP16"
    assert acc["gpuLargeAllocations"] is True
    assert acc["coremlAvailable"] is False
    assert acc["coremlComputeUnits"] == "CPUAndNeuralEngine"
    assert acc["coremlModelFormat"] == "MLProgram"
    assert acc["coremlCacheDir"] == str(tmp_path.resolve() / "coreml_cache")
    assert acc["ffmpegHwaccel"] == "auto"
    assert acc["ffmpegDevice"] == "/dev/dri/renderD128"
    assert set(acc["activeProviders"]) >= {
        "embeddingsVision",
        "embeddingsText",
        "faceDetector",
        "faceRecognizer",
        "lprDetector",
        "lprOcr",
        "faceEnhancer",
        "sttEncoder",
        "sttDecoder",
    }


# ---------------------------------------------------------------------------
# Part 2: AI Port FFmpeg VA-API args & per-camera fallback
# ---------------------------------------------------------------------------


def test_probe_vaapi_device(tmp_path: Path):
    node = tmp_path / "renderD128"
    assert probe_vaapi_device(str(node)) is False
    assert probe_vaapi_device("") is False
    node.write_bytes(b"")
    assert probe_vaapi_device(str(node)) is True


def test_build_analyzer_ffmpeg_args_with_and_without_vaapi():
    sw = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        vaapi_device=None,
    )
    assert "-hwaccel" not in sw
    assert "-hwaccel_device" not in sw

    hw = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        vaapi_device="/dev/dri/renderD128",
    )
    i_idx = hw.index("-i")
    assert hw[i_idx - 6 : i_idx] == [
        "-hwaccel",
        "vaapi",
        "-hwaccel_device",
        "/dev/dri/renderD128",
        "-hwaccel_output_format",
        "vaapi",
    ]
    vf = hw[hw.index("-vf") + 1]
    assert "scale_vaapi=w='trunc(min(iw,960)/2)*2':h=-2:format=nv12,hwdownload,format=nv12" in vf
    sw_vf = sw[sw.index("-vf") + 1]
    assert "scale_vaapi" not in sw_vf
    assert "scale=w='trunc(min(iw,960)/2)*2':h=-2" in sw_vf

    vt = build_analyzer_ffmpeg_args(
        ffmpeg_path="/usr/bin/ffmpeg",
        stream_url="rtsp://127.0.0.1/stream",
        detect_fps=1.0,
        analyze_max_width=960,
        hwaccel_backend="videotoolbox",
    )
    vt_i = vt.index("-i")
    assert vt[vt_i - 4 : vt_i] == [
        "-hwaccel",
        "videotoolbox",
        "-hwaccel_output_format",
        "videotoolbox_vld",
    ]
    assert vt[vt.index("-vf") + 1] == (
        "fps=1.0,hwdownload,format=nv12,scale=w='trunc(min(iw,960)/2)*2':h=-2"
    )


class _FakeDetector:
    active_provider = "CPUExecutionProvider"

    async def prepare(self) -> None:
        return None

    async def detect(self, _image_bytes: bytes) -> list[Any]:
        return []


class _FakeStdout:
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = list(chunks)

    async def read(self, _n: int = 65536) -> bytes:
        if self._chunks:
            return self._chunks.pop(0)
        return b""


class _FakeProc:
    def __init__(
        self, chunks: list[bytes], returncode: int = 0, stderr: list[bytes] | None = None
    ) -> None:
        self.stdout = _FakeStdout(chunks)
        self.stderr = _FakeStdout(stderr or [])
        self.returncode: int | None = returncode

    def terminate(self) -> None:
        pass

    def kill(self) -> None:
        pass

    async def wait(self) -> int:
        return self.returncode or 0


@pytest.mark.parametrize(
    "stderr_line",
    [
        b"Failed to initialise VAAPI connection\n",
        b"No such filter: 'scale_vaapi'\n",
    ],
)
async def test_aiport_vaapi_auto_probing_and_zero_frame_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    stderr_line: bytes,
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "auto"
    cfg.acceleration.ffmpeg_device = "/dev/dri/renderD128"
    cfg.resolve_defaults()

    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "vaapi_candidates", lambda _mode, _device: ("/dev/dri/renderD129",))
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, dev: dev == "/dev/dri/renderD129")
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_VAAPI", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(device_id="CAM_VAAPI", snapshots=SnapshotRingBuffer())
    svc._cameras["CAM_VAAPI"] = cam

    captured_cmds: list[tuple[str, ...]] = []
    frame = _make_jpeg()

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(args)
        if len(captured_cmds) == 1:
            return _FakeProc([], returncode=1, stderr=[stderr_line])
        # Second attempt (software fallback) produces 1 valid JPEG frame, then stops the loop
        svc._cameras.pop("CAM_VAAPI", None)
        return _FakeProc([frame], returncode=0)

    monkeypatch.setattr("keystone.aiport.asyncio.create_subprocess_exec", fake_exec)
    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)

    assert len(captured_cmds) == 2
    assert "-hwaccel" in captured_cmds[0]
    assert captured_cmds[0][captured_cmds[0].index("-hwaccel") + 1] == "vaapi"
    assert captured_cmds[0].index("-hwaccel") < captured_cmds[0].index("-i")
    assert captured_cmds[0][captured_cmds[0].index("-hwaccel_device") + 1] == "/dev/dri/renderD129"
    assert "scale_vaapi" in captured_cmds[0][captured_cmds[0].index("-filter_complex") + 1]
    assert "-hwaccel" not in captured_cmds[1]
    assert "scale_vaapi" not in captured_cmds[1][captured_cmds[1].index("-filter_complex") + 1]
    assert cam.hwaccel_disabled is True
    assert cam.hwaccel_backend is None
    assert "disabling VA-API" in caplog.text


async def test_aiport_vaapi_stays_disabled_when_probe_false(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "auto"
    cfg.resolve_defaults()

    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "vaapi_candidates", lambda _mode, device: (device,))
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _dev: False)
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_NO_DRI", stream_url="rtsp://127.0.0.1/s1")
    assert await svc._analyzer_hwaccel(cam) == (None, None)


@pytest.mark.parametrize(
    ("platform", "mode"),
    [("linux", "auto"), ("linux", "vaapi"), ("darwin", "auto"), ("darwin", "videotoolbox")],
)
async def test_aiport_acceleration_disabled_skips_decode_probes(tmp_path, monkeypatch, platform, mode):
    def unexpected_probe(*_args):
        pytest.fail("Probed a hardware decoder while acceleration was disabled")

    cfg = Config(state_dir=tmp_path)
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration = AccelerationConfig(enabled=False, ffmpeg_hwaccel=mode)
    monkeypatch.setattr(aiport_mod.sys, "platform", platform)
    monkeypatch.setattr(aiport_mod, "probe_video_decode", unexpected_probe)
    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_CPU", stream_url="rtsp://127.0.0.1/s1")
    assert await svc._analyzer_hwaccel(cam) == (None, None)


async def test_aiport_vaapi_preserved_after_successful_frames(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "vaapi"
    cfg.resolve_defaults()
    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _device: True)

    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_OK", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(device_id="CAM_OK", snapshots=SnapshotRingBuffer())
    svc._cameras["CAM_OK"] = cam

    captured_cmds: list[tuple[str, ...]] = []
    frame = _make_jpeg()

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(args)
        if len(captured_cmds) == 1:
            return _FakeProc([frame], returncode=0)
        svc._cameras.pop("CAM_OK", None)
        return _FakeProc([frame], returncode=0)

    async def fast_sleep(_delay: float) -> None:
        return None

    monkeypatch.setattr("keystone.aiport.asyncio.create_subprocess_exec", fake_exec)
    monkeypatch.setattr("keystone.aiport.asyncio.sleep", fast_sleep)
    await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)

    assert len(captured_cmds) == 2
    assert "-hwaccel" in captured_cmds[0]
    assert "-hwaccel" in captured_cmds[1]
    assert cam.hwaccel_disabled is False
    assert cam.frames_analyzed == 1


async def test_aiport_vaapi_exception_with_zero_frames_falls_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
):
    cfg = Config(state_dir=tmp_path / "state")
    cfg.device.advertise_ip = "127.0.0.1"
    cfg.aiport.enabled = True
    cfg.acceleration.ffmpeg_hwaccel = "vaapi"
    cfg.resolve_defaults()
    monkeypatch.setattr(aiport_mod.sys, "platform", "linux")
    monkeypatch.setattr(hw_probe, "probe_vaapi_ffmpeg", lambda _ffmpeg, _device: True)

    svc = AiPortService(cfg, expected_fingerprint="0" * 64, detector=_FakeDetector())  # type: ignore[arg-type]
    cam = PairedCameraState(device_id="CAM_EXC", stream_url="rtsp://127.0.0.1/s1")
    cam.tracker = SmartDetectTracker(device_id="CAM_EXC", snapshots=SnapshotRingBuffer())
    svc._cameras["CAM_EXC"] = cam

    captured_cmds: list[tuple[str, ...]] = []
    frame = _make_jpeg()

    async def fake_exec(*args: str, **_kwargs: Any) -> _FakeProc:
        captured_cmds.append(args)
        if len(captured_cmds) == 1:
            raise OSError("vaapi init failed")
        svc._cameras.pop("CAM_EXC", None)
        return _FakeProc([frame], returncode=0)

    monkeypatch.setattr("keystone.aiport.asyncio.create_subprocess_exec", fake_exec)
    with caplog.at_level(logging.WARNING):
        await asyncio.wait_for(svc._analyze_camera_loop(cam), timeout=5)

    assert len(captured_cmds) == 2
    assert "-hwaccel" in captured_cmds[0]
    assert "-hwaccel" not in captured_cmds[1]
    assert cam.hwaccel_disabled is True
    assert "disabling VA-API" in caplog.text


@pytest.mark.parametrize("provider", [OPENVINO_EP, COREML_EP])
def test_clip_embedder_falls_back_to_cpu_when_hardware_outputs_non_finite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, provider: str
) -> None:
    import numpy as np

    class _FakeInput:
        def __init__(self, name: str) -> None:
            self.name = name

    class _FakeSess:
        def __init__(self, name: str, finite: bool) -> None:
            self._name = name
            self._finite = finite

        def get_inputs(self) -> list[_FakeInput]:
            return [_FakeInput(self._name)]

        def run(self, _out: Any, _feed: dict[str, Any]) -> list[np.ndarray]:
            val = 1.0 if self._finite else float("nan")
            return [np.full((1, 768), val, dtype=np.float32)]

    calls: list[tuple[str, bool]] = []

    def fake_create(
        _path: Any,
        *,
        threads: int = 1,
        acceleration: Any = None,
        allow_openvino: bool = True,
        allow_cuda: bool = False,
        allow_migraphx: bool = False,
        label: str = "",
    ) -> tuple[ort_runtime.GuardedSession, str]:
        calls.append((label, allow_openvino))
        in_name = "pixel_values" if "vision" in label else "input_ids"
        active = provider if allow_openvino else CPU_EP
        session = _FakeSess(in_name, finite=not allow_openvino)
        return ort_runtime.guard_session(session, label=label, provider=active), active

    class _FakeTokenizer:
        def no_padding(self) -> None:
            pass

        def enable_truncation(self, _n: int) -> None:
            pass

    model_dir = tmp_path / "clip"
    (model_dir / "onnx").mkdir(parents=True)
    (model_dir / "tokenizer.json").write_text("{}")
    (model_dir / "onnx" / "vision_model_int8.onnx").write_bytes(b"v")
    (model_dir / "onnx" / "text_model_int8.onnx").write_bytes(b"t")

    monkeypatch.setattr("keystone.embedder.create_onnx_session", fake_create)
    monkeypatch.setattr("tokenizers.Tokenizer.from_file", staticmethod(lambda _p: _FakeTokenizer()))

    from keystone.config import EmbeddingsConfig
    from keystone.embedder import ClipOnnxEmbedder

    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(
            model_dir=str(model_dir),
            quantization="int8",
            lazy_text_model=False,
            auto_download=False,
        ),
        acceleration=AccelerationConfig(provider="openvino", openvino_device="GPU"),
    )
    with caplog.at_level(logging.WARNING):
        emb._ensure_and_load_sync()

    assert calls == [
        ("clip:vision", True),
        ("clip:vision", False),
        ("clip:text", True),
        ("clip:text", False),
    ]
    assert emb.active_provider == "CPUExecutionProvider"
    assert emb.text_active_provider == "CPUExecutionProvider"
    assert emb._openvino_device is None
    assert "produced non-finite output" in caplog.text
    assert emb._vision_sess.fell_back and emb._text_sess.fell_back
    assert emb._vision_sess.requested_provider == provider


@pytest.mark.parametrize(
    ("system", "machine", "mode", "allowed", "expected"),
    [
        ("darwin", "arm64", "auto", True, COREML_EP),
        ("darwin", "x86_64", "auto", True, CPU_EP),
        ("darwin", "arm64", "coreml", True, COREML_EP),
        ("darwin", "arm64", "coreml", False, CPU_EP),
        ("darwin", "arm64", "cpu", True, CPU_EP),
        ("linux", "arm64", "coreml", True, CPU_EP),
    ],
)
def test_coreml_provider_selection(monkeypatch, system, machine, mode, allowed, expected):
    env = _FakeOrtEnv(available_providers=[COREML_EP, CPU_EP])
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    monkeypatch.setattr(ort_runtime.sys, "platform", system)
    monkeypatch.setattr(ort_runtime.platform, "machine", lambda: machine)
    session, provider = create_onnx_session(
        "model.onnx", acceleration=AccelerationConfig(provider=mode), allow_coreml=allowed
    )
    assert provider == expected
    assert coreml_available() is (system == "darwin")
    assert session.get_providers()[0] == expected
    assert bool(env.calls[0].get("fallbackDisabled")) is (expected == COREML_EP)


def test_cuda_selection_and_provider_options(monkeypatch):
    env = _install_fake_ort(monkeypatch, available_providers=[CUDA_EP, CPU_EP])
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "cuda")
    monkeypatch.setenv("KEYSTONE_ACCEL_CPU_MODELS", "clip:text")
    acc = load_config().acceleration

    session, provider = create_onnx_session(
        "vision.onnx", acceleration=acc, allow_cuda=True, label="clip:vision"
    )
    assert provider == CUDA_EP
    assert session.get_providers() == [CUDA_EP, CPU_EP]
    call = env.calls[-1]
    assert call["providers"] == [CUDA_EP, CPU_EP]
    assert call["provider_options"] == [
        {
            "arena_extend_strategy": "kSameAsRequested",
            "cudnn_conv_algo_search": "HEURISTIC",
            "cudnn_conv_use_max_workspace": "0",
        },
        {},
    ]
    assert call["fallbackDisabled"] is True

    _, override = create_onnx_session(
        "text.onnx", acceleration=acc, allow_cuda=True, label="clip:text"
    )
    _, default = create_onnx_session("decoder.onnx", acceleration=acc)
    assert override == default == CPU_EP
    for mode in ("auto", "cpu"):
        _, provider = create_onnx_session(
            "vision.onnx", acceleration=AccelerationConfig(provider=mode), allow_cuda=True
        )
        assert provider == CPU_EP
    assert all(call["providers"] == [CPU_EP] for call in env.calls[1:])


def test_migraphx_selection_options_and_cache(monkeypatch, tmp_path):
    env = _install_fake_ort(monkeypatch, available_providers=[MIGRAPHX_EP, CPU_EP])
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "migraphx")
    acc = load_config().acceleration
    assert acc.migraphx_precision == "FP32"
    assert acc.migraphx_cache_dir == str(tmp_path.resolve() / "migraphx_cache")

    session, provider = create_onnx_session(
        "vision.onnx", acceleration=acc, allow_migraphx=True, label="clip:vision"
    )
    assert provider == MIGRAPHX_EP
    assert session.get_providers() == [MIGRAPHX_EP, CPU_EP]
    call = env.calls[-1]
    assert call["providers"] == [MIGRAPHX_EP, CPU_EP]
    fp32_cache = tmp_path.resolve() / "migraphx_cache" / "fp32"
    assert call["provider_options"] == [
        {"migraphx_fp16_enable": "0", "migraphx_model_cache_dir": str(fp32_cache)},
        {},
    ]
    assert call["fallbackDisabled"] is True
    assert fp32_cache.is_dir()

    # Compiled programs don't record their precision, so each one gets its own cache.
    monkeypatch.setenv("KEYSTONE_ACCEL_MIGRAPHX_PRECISION", "fp16")
    monkeypatch.setenv("KEYSTONE_ACCEL_MIGRAPHX_CACHE_DIR", str(tmp_path / "override"))
    acc = load_config().acceleration
    assert acc.migraphx_precision == "FP16"
    create_onnx_session("vision.onnx", acceleration=acc, allow_migraphx=True)
    assert env.calls[-1]["provider_options"][0] == {
        "migraphx_fp16_enable": "1",
        "migraphx_model_cache_dir": str(tmp_path.resolve() / "override" / "fp16"),
    }

    # Opt-in per model, and only when selected explicitly
    _, default = create_onnx_session("decoder.onnx", acceleration=acc)
    assert default == CPU_EP
    for mode in ("auto", "cpu", "cuda"):
        _, provider = create_onnx_session(
            "vision.onnx", acceleration=AccelerationConfig(provider=mode), allow_migraphx=True
        )
        assert provider == CPU_EP


def test_migraphx_runs_on_one_session_never_overlap(monkeypatch):
    running: dict[str, int] = {}
    overlaps: dict[str, int] = {}
    guard = threading.Lock()

    def factory(path):
        running[path] = overlaps[path] = 0

        def run(_outputs, _feeds):
            with guard:
                running[path] += 1
                overlaps[path] += running[path] > 1
            time.sleep(0.005)
            with guard:
                running[path] -= 1
            return [np.zeros((1, 4), dtype=np.float32)]

        return types.SimpleNamespace(run=run)

    _install_fake_ort(monkeypatch, available_providers=[MIGRAPHX_EP, CPU_EP], session_factory=factory)
    acc = AccelerationConfig(provider="migraphx")
    sessions = [
        create_onnx_session(f"{name}.onnx", acceleration=acc, allow_migraphx=True)[0]
        for name in ("a", "b")
    ]
    threads = [
        threading.Thread(target=lambda s=s: [s.run(None, {}) for _ in range(5)])
        for s in sessions
        for _ in range(2)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert overlaps == {"a.onnx": 0, "b.onnx": 0}
    assert all(s.runs == 10 and s.provider == MIGRAPHX_EP for s in sessions)


def test_coreml_cache_and_configuration(monkeypatch, tmp_path):
    env = _FakeOrtEnv(available_providers=[COREML_EP, CPU_EP])
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin")
    monkeypatch.setenv("KEYSTONE_STATE_DIR", str(tmp_path))
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "coreml")
    monkeypatch.setenv("KEYSTONE_ACCEL_COREML_COMPUTE_UNITS", "cpuandgpu")
    monkeypatch.setenv("KEYSTONE_ACCEL_COREML_MODEL_FORMAT", "neuralnetwork")
    cfg = load_config()
    acc = cfg.acceleration
    assert acc.coreml_cache_dir == str(tmp_path.resolve() / "coreml_cache")
    monkeypatch.setenv("KEYSTONE_ACCEL_COREML_CACHE_DIR", str(tmp_path / "override"))
    cfg = load_config()
    acc = cfg.acceleration

    model = tmp_path / "model.onnx"
    model.write_bytes(b"weights")
    for _ in range(2):
        create_onnx_session(model, acceleration=acc, allow_coreml=True)
    first = env.calls[0]["provider_options"][0]
    assert first == env.calls[1]["provider_options"][0]
    assert first["MLComputeUnits"] == "CPUAndGPU"
    assert first["ModelFormat"] == "NeuralNetwork"
    cache = Path(first["ModelCacheDirectory"])
    assert cache.parent == tmp_path.resolve() / "override"
    assert cache.is_dir()
    model.write_bytes(b"new weights")
    create_onnx_session(model, acceleration=acc, allow_coreml=True)
    assert env.calls[-1]["provider_options"][0]["ModelCacheDirectory"] != str(cache)


@pytest.mark.parametrize(
    "setting", ["COREML_COMPUTE_UNITS", "COREML_MODEL_FORMAT", "MIGRAPHX_PRECISION"]
)
def test_invalid_coreml_configuration(monkeypatch, setting):
    monkeypatch.setenv(f"KEYSTONE_ACCEL_{setting}", "bogus")
    with pytest.raises(ValueError, match=setting.lower()):
        load_config()


def test_cpu_model_override_does_not_disable_other_coreml_models(monkeypatch):
    _install_fake_ort(monkeypatch, available_providers=[COREML_EP, CPU_EP])
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin")
    monkeypatch.setenv("KEYSTONE_ACCEL_PROVIDER", "coreml")
    monkeypatch.setenv("KEYSTONE_ACCEL_CPU_MODELS", "face:w600k_r50 , aiport:yolox_tiny")
    acc = load_config().acceleration
    for model, expected in [("face:w600k_r50", CPU_EP), ("face:scrfd_2.5g", COREML_EP)]:
        _, provider = create_onnx_session("model.onnx", acceleration=acc, allow_coreml=True, label=model)
        assert provider == expected


@pytest.mark.parametrize("mode", ["coreai", "cpu", "disabled", "startup_failure", "runtime_failure"])
async def test_clip_coreai_opt_in_and_cpu_fallback(monkeypatch, tmp_path, mode):
    class Cpu:
        def run(self, _outputs, inputs):
            return [np.ones((len(next(iter(inputs.values()))), CLIP_DIM), dtype=np.float32)]

    class CoreAI:
        def __init__(self, model, python):
            if mode in {"cpu", "disabled"}:
                pytest.fail("Launched Core AI despite CPU-only settings")
            assert model == tmp_path / "image_encoder.aimodel"
            assert python == "/opt/coreai/bin/python"
            if mode == "startup_failure":
                raise FileNotFoundError(model)

        def run(self, _outputs, inputs):
            if mode == "runtime_failure":
                raise EOFError("Core AI worker exited")
            return [np.eye(len(inputs["pixel_values"]), CLIP_DIM, dtype=np.float32)]

        def close(self):
            pass

    env = _install_fake_ort(monkeypatch, available_providers=[CPU_EP], session_factory=lambda _: Cpu())
    monkeypatch.setattr("keystone.embedder.CoreAIVisionSession", CoreAI)
    emb = ClipOnnxEmbedder(
        EmbeddingsConfig(
            model_dir=str(tmp_path),
            coreai_vision_model=str(tmp_path / "image_encoder.aimodel"),
            coreai_python="/opt/coreai/bin/python",
        ),
        acceleration=AccelerationConfig(
            enabled=mode != "disabled", provider="cpu" if mode == "cpu" else "auto"
        ),
    )
    emb._vision_sess = emb._load_vision_session()
    emb._ready = True
    initial = COREAI_PROVIDER if mode in {"coreai", "runtime_failure"} else CPU_EP
    assert emb.active_provider == initial
    try:
        vectors = await emb.embed_images_batch([_make_jpeg(), b"invalid JPEG", _make_jpeg()])
        assert vectors[1] is None
        assert len(vectors[0]) == len(vectors[2]) == CLIP_DIM
        assert emb.status()["provider"] == (COREAI_PROVIDER if mode == "coreai" else CPU_EP)
        assert len(env.calls) == (0 if mode == "coreai" else 1)
        if mode == "coreai":
            assert vectors[0][:2] == [1.0, 0.0]
            assert vectors[2][:2] == [0.0, 1.0]
        text_session, provider = emb._load_clip_session(tmp_path / "text.onnx", encoder="text")
        assert provider == CPU_EP
        assert text_session.get_providers() == [CPU_EP]
    finally:
        await emb.close()
    assert emb.active_provider == "unloaded"


@pytest.mark.parametrize(
    ("mode", "ep"), [("coreml", COREML_EP), ("cuda", CUDA_EP), ("migraphx", MIGRAPHX_EP)]
)
@pytest.mark.parametrize("failure", ["missing", "init", "silent", "run", "nan"])
def test_accelerated_provider_fallback(monkeypatch, mode, ep, failure):
    def factory(_path):
        accelerated = ep in env.calls[-1]["providers"]

        def run(_outputs, _feeds):
            if accelerated and failure == "run":
                raise RuntimeError(f"{ep} prediction failed")
            result = float("nan") if accelerated and failure == "nan" else 42.0
            return [np.array([result], dtype=np.float32)]

        return types.SimpleNamespace(run=run)

    env = _FakeOrtEnv(
        available_providers=[CPU_EP] if failure == "missing" else [ep, CPU_EP],
        fail_provider=ep if failure == "init" else None,
        silent_cpu_fallback=failure == "silent",
        session_factory=factory,
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", env.module)
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin" if mode == "coreml" else "linux")
    label = f"test:{mode}"
    session, initial = create_onnx_session(
        "fixture.onnx",
        acceleration=AccelerationConfig(provider=mode),
        allow_coreml=mode == "coreml",
        allow_cuda=mode == "cuda",
        allow_migraphx=mode == "migraphx",
        label=label,
    )
    assert initial == (ep if failure in {"run", "nan"} else CPU_EP)
    for _ in range(2):
        assert session.run(None, {})[0].item() == 42.0
    assert session.provider == CPU_EP
    assert len(env.calls) == (1 if failure in {"missing", "silent"} else 2)
    report = ort_runtime.inference_health()[label]
    assert report["provider"] == CPU_EP
    assert session.fell_back and report["fellBack"]
    assert report["requestedProvider"] == ep
    assert report["fallbackReason"]
    assert report["failures"] == 0


def test_videotoolbox_probe_caches_ffmpeg_capabilities(monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append(args)
        assert kwargs["timeout"] == 5
        return types.SimpleNamespace(stdout="Hardware acceleration methods:\nvideotoolbox\n")

    probe_videotoolbox.cache_clear()
    monkeypatch.setattr(ort_runtime.sys, "platform", "darwin")
    monkeypatch.setattr(hw_probe.subprocess, "run", run)
    try:
        assert probe_videotoolbox("/usr/bin/ffmpeg")
        assert probe_videotoolbox("/usr/bin/ffmpeg")
        assert calls == [["/usr/bin/ffmpeg", "-hide_banner", "-hwaccels"]]
        monkeypatch.setattr(ort_runtime.sys, "platform", "linux")
        assert not probe_videotoolbox("/opt/ffmpeg")
        assert len(calls) == 1
    finally:
        probe_videotoolbox.cache_clear()

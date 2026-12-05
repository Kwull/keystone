"""AI Port Smart Audio detection (all 9 Protect ``alrm*`` types / ``EventSmartAudio``).

Combines two lazily loaded, shared ONNX sessions fed from a single 16 kHz mono PCM stream per
paired camera:

* **Speech (``alrmSpeak``)** — MIT-licensed Silero VAD v6.3 (~2 MB stateful RNN; one shared
  ``InferenceSession``, per-camera :class:`SileroVadStreamState`).
* **Audio alarms (the other 8 Protect ``AUDIO_TYPES``)** — Apache-2.0 Google YAMNet ONNX
  (~16 MB AudioSet 521-class classifier; one shared ``InferenceSession``, per-camera 0.975 s
  sliding :class:`YamnetStreamState` with 0.48 s hop):
  ``alrmBark``, ``alrmBabyCry``, ``alrmSmoke``, ``alrmCmonx``, ``alrmSiren``, ``alrmBurglar``,
  ``alrmCarHorn``, and ``alrmGlassBreak``.

Both feed :class:`AudioEventTracker`, which tracks overlapping alarms per camera and emits
full 9-key ``EventSmartAudio`` ``enter`` / ``moving`` / ``leave`` payloads matching UniFi
Protect 7.3.74 and 7.4.112.
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
import math
import urllib.request
from collections import deque
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    DEFAULT_AUDIO_ALARMS_MIN_DBFS,
    DEFAULT_AUDIO_VAD_MIN_DBFS,
    DEFAULT_AUDIO_VAD_YAMNET_THRESHOLD,
)
from .ort_runtime import guard_session, release_idle_threads

LOG = logging.getLogger(__name__)

# --------------------------------------------------------------------------------------------
# Pinned Silero VAD v6.3 ONNX (MIT). Fetched from an immutable commit and SHA-256 verified on
# download and again on every load. Graph contract (verified with onnxruntime):
#   inputs : input float32 [batch, 576]  (64-sample context + 512-sample window @ 16 kHz)
#            state float32 [2, batch, 128]
#            sr    int64   scalar (16000)
#   outputs: output float32 [batch, 1]   (speech probability)
#            stateN float32 [2, batch, 128]
# --------------------------------------------------------------------------------------------
SILERO_VAD_REPO = "snakers4/silero-vad"
SILERO_VAD_COMMIT = "63d4a2a7bfce8cd9bb39ed8fa0afcb5236d73e01"  # tag v6.3
SILERO_VAD_FILENAME = "silero_vad.onnx"
SILERO_VAD_URL = (
    f"https://raw.githubusercontent.com/{SILERO_VAD_REPO}/{SILERO_VAD_COMMIT}"
    f"/src/silero_vad/data/{SILERO_VAD_FILENAME}"
)
SILERO_VAD_SHA256 = "f6f4407b41e05e277e7f5cfd9b9ae957b1dfe763c6076a934734c0b448e09b31"
SILERO_VAD_SIZE = 2_204_103

# --------------------------------------------------------------------------------------------
# Pinned Google YAMNet ONNX (Apache-2.0; AudioSet ontology CC-BY-4.0). Fetched from an immutable
# Hugging Face commit and SHA-256 verified on download and again on every load.
# Graph contract (verified with onnxruntime):
#   inputs : waveform float32 [N]         (16 kHz mono waveform in [-1, 1]; 15600 = 1 frame)
#   outputs: output_0 float32 [frames, 521]   (AudioSet class probabilities in [0, 1])
#            output_1 float32 [frames, 1024]  (embeddings)
#            output_2 float32 [patches, 64]   (log-mel spectrogram)
# --------------------------------------------------------------------------------------------
YAMNET_REPO = "audiomagic/yamnet-onnx"
YAMNET_COMMIT = "f25b741c2f0bdc6d7e6db24b5fddda23347dbafd"
YAMNET_FILENAME = "yamnet.onnx"
YAMNET_URL = (
    f"https://huggingface.co/{YAMNET_REPO}/resolve/{YAMNET_COMMIT}/{YAMNET_FILENAME}"
)
YAMNET_SHA256 = "d3835ffbbd4a1bb3e777f0ca217b5007907f5171dd5d17c4236b95b2af8f908e"
YAMNET_SIZE = 16_093_355
YAMNET_NUM_CLASSES = 521

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 512  # 32 ms per Silero frame at 16 kHz
CONTEXT_SAMPLES = 64
FRAME_MS = WINDOW_SAMPLES * 1000 // SAMPLE_RATE  # 32
STATE_SHAPE = (2, 1, 128)

YAMNET_WINDOW_SAMPLES = 15_600  # 0.975 s at 16 kHz (exactly 1 YAMNet score frame)
YAMNET_HOP_SAMPLES = 7_680  # 0.48 s at 16 kHz
YAMNET_WINDOW_MS = 975
YAMNET_HOP_MS = 480

# AudioSet class indices (verified against yamnet_class_map.csv, 521 classes)
AUDIOSET_SPEECH = 0  # Speech
AUDIOSET_CHILD_SPEECH = 1  # Child speech, kid speaking
AUDIOSET_CONVERSATION = 2  # Conversation
AUDIOSET_NARRATION = 3  # Narration, monologue
AUDIOSET_SHOUT = 6  # Shout
AUDIOSET_YELL = 9  # Yell
AUDIOSET_CHILDREN_SHOUTING = 10  # Children shouting
AUDIOSET_WHISPERING = 12  # Whispering
AUDIOSET_LAUGHTER = 13  # Laughter
AUDIOSET_BABY_CRY = 20  # Baby cry, infant cry
AUDIOSET_SINGING = 24  # Singing
AUDIOSET_BREATHING = 36  # Breathing
AUDIOSET_WHEEZE = 37  # Wheeze
AUDIOSET_PANT = 40  # Pant
AUDIOSET_SNORT = 41  # Snort
AUDIOSET_COUGH = 42  # Cough
AUDIOSET_THROAT_CLEARING = 43  # Throat clearing
AUDIOSET_SNEEZE = 44  # Sneeze
AUDIOSET_CHATTER = 63  # Chatter
AUDIOSET_HUBBUB = 65  # Hubbub, speech noise, speech babble
AUDIOSET_ANIMAL = 67  # Animal
AUDIOSET_DOMESTIC_ANIMALS = 68  # Domestic animals, pets
AUDIOSET_DOG = 69  # Dog
AUDIOSET_BARK = 70  # Bark
AUDIOSET_WILD_ANIMALS = 103  # Wild animals
AUDIOSET_BIRD = 106  # Bird
AUDIOSET_BIRD_VOCALIZATION = 107  # Bird vocalization, bird call, bird song
AUDIOSET_CHIRP = 108  # Chirp, tweet
AUDIOSET_SQUAWK = 109  # Squawk
AUDIOSET_PIGEON = 110  # Pigeon, dove
AUDIOSET_COO = 111  # Coo
AUDIOSET_CROW = 112  # Crow
AUDIOSET_CAW = 113  # Caw
AUDIOSET_OWL = 114  # Owl
AUDIOSET_HOOT = 115  # Hoot
AUDIOSET_MUSIC = 132  # Music
AUDIOSET_WIND = 277  # Wind
AUDIOSET_RUSTLING_LEAVES = 278  # Rustling leaves
AUDIOSET_WIND_NOISE = 279  # Wind noise (microphone)
AUDIOSET_VEHICLE_HORN = 302  # Vehicle horn, car horn, honking
AUDIOSET_CAR_ALARM = 304  # Car alarm
AUDIOSET_AIR_HORN = 312  # Air horn, truck horn
AUDIOSET_POLICE_SIREN = 317  # Police car (siren)
AUDIOSET_AMBULANCE_SIREN = 318  # Ambulance (siren)
AUDIOSET_FIRE_ENGINE_SIREN = 319  # Fire engine, fire truck (siren)
AUDIOSET_DOOR = 348  # Door
AUDIOSET_KNOCK = 353  # Knock
AUDIOSET_DISHES = 358  # Dishes, pots, and pans
AUDIOSET_CUTLERY = 359  # Cutlery, silverware
AUDIOSET_MICROWAVE = 362  # Microwave oven
AUDIOSET_BLENDER = 363  # Blender
AUDIOSET_WATER_TAP = 364  # Water tap, faucet
AUDIOSET_SINK = 365  # Sink (filling or washing)
AUDIOSET_VACUUM = 371  # Vacuum cleaner
AUDIOSET_ALARM = 382  # Alarm
AUDIOSET_SIREN = 390  # Siren
AUDIOSET_CIVIL_SIREN = 391  # Civil defense siren
AUDIOSET_SMOKE_ALARM = 393  # Smoke detector, smoke alarm
AUDIOSET_FIRE_ALARM = 394  # Fire alarm
AUDIOSET_GLASS = 435  # Glass
AUDIOSET_CHINK_CLINK = 436  # Chink, clink
AUDIOSET_SHATTER = 437  # Shatter
AUDIOSET_THUMP = 454  # Thump, thud
AUDIOSET_SMASH_CRASH = 463  # Smash, crash
AUDIOSET_BREAKING = 464  # Breaking
AUDIOSET_BEEP = 475  # Beep, bleep

_AUDIOSET_CLASS_LABELS: dict[int, str] = {
    AUDIOSET_SPEECH: "Speech",
    AUDIOSET_CHILD_SPEECH: "ChildSpeech",
    AUDIOSET_CONVERSATION: "Conversation",
    AUDIOSET_NARRATION: "Narration",
    AUDIOSET_SHOUT: "Shout",
    AUDIOSET_YELL: "Yell",
    AUDIOSET_CHILDREN_SHOUTING: "ChildrenShouting",
    AUDIOSET_WHISPERING: "Whispering",
    AUDIOSET_LAUGHTER: "Laughter",
    AUDIOSET_BABY_CRY: "BabyCry",
    AUDIOSET_SINGING: "Singing",
    AUDIOSET_BREATHING: "Breathing",
    AUDIOSET_WHEEZE: "Wheeze",
    AUDIOSET_PANT: "Pant",
    AUDIOSET_SNORT: "Snort",
    AUDIOSET_COUGH: "Cough",
    AUDIOSET_THROAT_CLEARING: "ThroatClear",
    AUDIOSET_SNEEZE: "Sneeze",
    AUDIOSET_CHATTER: "Chatter",
    AUDIOSET_HUBBUB: "Hubbub",
    AUDIOSET_ANIMAL: "Animal",
    AUDIOSET_DOMESTIC_ANIMALS: "DomesticAnimal",
    AUDIOSET_DOG: "Dog",
    AUDIOSET_BARK: "Bark",
    AUDIOSET_WILD_ANIMALS: "WildAnimals",
    AUDIOSET_BIRD: "Bird",
    AUDIOSET_BIRD_VOCALIZATION: "BirdCall",
    AUDIOSET_CHIRP: "Chirp",
    AUDIOSET_SQUAWK: "Squawk",
    AUDIOSET_PIGEON: "Pigeon",
    AUDIOSET_COO: "Coo",
    AUDIOSET_CROW: "Crow",
    AUDIOSET_CAW: "Caw",
    AUDIOSET_OWL: "Owl",
    AUDIOSET_HOOT: "Hoot",
    AUDIOSET_MUSIC: "Music",
    AUDIOSET_WIND: "Wind",
    AUDIOSET_RUSTLING_LEAVES: "RustlingLeaves",
    AUDIOSET_WIND_NOISE: "WindNoise",
    AUDIOSET_VEHICLE_HORN: "CarHorn",
    AUDIOSET_CAR_ALARM: "CarAlarm",
    AUDIOSET_AIR_HORN: "AirHorn",
    AUDIOSET_POLICE_SIREN: "PoliceSiren",
    AUDIOSET_AMBULANCE_SIREN: "AmbulanceSiren",
    AUDIOSET_FIRE_ENGINE_SIREN: "FireSiren",
    AUDIOSET_DOOR: "Door",
    AUDIOSET_KNOCK: "Knock",
    AUDIOSET_DISHES: "Dishes",
    AUDIOSET_CUTLERY: "Cutlery",
    AUDIOSET_MICROWAVE: "Microwave",
    AUDIOSET_BLENDER: "Blender",
    AUDIOSET_WATER_TAP: "WaterTap",
    AUDIOSET_SINK: "Sink",
    AUDIOSET_VACUUM: "Vacuum",
    AUDIOSET_ALARM: "Alarm",
    AUDIOSET_SIREN: "Siren",
    AUDIOSET_CIVIL_SIREN: "CivilSiren",
    AUDIOSET_SMOKE_ALARM: "SmokeAlarm",
    AUDIOSET_FIRE_ALARM: "FireAlarm",
    AUDIOSET_GLASS: "Glass",
    AUDIOSET_CHINK_CLINK: "Clink",
    AUDIOSET_SHATTER: "Shatter",
    AUDIOSET_THUMP: "Thump",
    AUDIOSET_SMASH_CRASH: "Smash",
    AUDIOSET_BREAKING: "Breaking",
    AUDIOSET_BEEP: "Beep",
}

_SPEECH_CLASS_INDICES = np.array(
    [
        AUDIOSET_SPEECH,
        AUDIOSET_CHILD_SPEECH,
        AUDIOSET_CONVERSATION,
        AUDIOSET_NARRATION,
        AUDIOSET_SHOUT,
        AUDIOSET_YELL,
        AUDIOSET_CHILDREN_SHOUTING,
        AUDIOSET_WHISPERING,
        AUDIOSET_CHATTER,
        AUDIOSET_HUBBUB,
    ],
    dtype=np.intp,
)
# Animal/bird/wildlife (67..131), respiratory non-speech (36, 37, 40..44), and wind (277..279)
# classes that commonly trigger Silero VAD on outdoor cameras.
_SPEECH_CONFOUNDER_INDICES = np.array(
    [
        AUDIOSET_BREATHING,
        AUDIOSET_WHEEZE,
        AUDIOSET_PANT,
        AUDIOSET_SNORT,
        AUDIOSET_COUGH,
        AUDIOSET_THROAT_CLEARING,
        AUDIOSET_SNEEZE,
        *range(AUDIOSET_ANIMAL, 132),
        AUDIOSET_WIND,
        AUDIOSET_RUSTLING_LEAVES,
        AUDIOSET_WIND_NOISE,
    ],
    dtype=np.intp,
)

# Protect 7.3.74 / 7.4.112 AUDIO_TYPES. onAudioAlarm only closes an audio event when *every*
# one of these keys is present and set to "leave" or "none", so each EventSmartAudio carries all 9.
ALL_PROTECT_AUDIO_TYPES: tuple[str, ...] = (
    "alrmSmoke",
    "alrmCmonx",
    "alrmSiren",
    "alrmBabyCry",
    "alrmSpeak",
    "alrmBark",
    "alrmBurglar",
    "alrmCarHorn",
    "alrmGlassBreak",
)
SPEAK_TYPE = "alrmSpeak"
YAMNET_AUDIO_TYPES: tuple[str, ...] = tuple(
    t for t in ALL_PROTECT_AUDIO_TYPES if t != SPEAK_TYPE
)
YAMNET_AUDIO_TYPES_SET: frozenset[str] = frozenset(YAMNET_AUDIO_TYPES)

# Protect ChangeAudioEventsSettings 0/1 flag keys -> Protect AUDIO_TYPES
AUDIO_SETTINGS_KEY_MAP: dict[str, str] = {
    "enableAlrmSpeak": "alrmSpeak",
    "enableAlrmBark": "alrmBark",
    "enableAlrmBabyCry": "alrmBabyCry",
    "enableAlrmSmoke": "alrmSmoke",
    "enableAlrmCmonx": "alrmCmonx",
    "enableAlrmBurglar": "alrmBurglar",
    "enableAlrmCarHorn": "alrmCarHorn",
    "enableAlrmGlassBreak": "alrmGlassBreak",
    "enableAlrmSiren": "alrmSiren",
}

AUDIO_EDGES = ("enter", "moving", "leave")
AUDIO_STATES = ("enter", "moving", "leave", "none")

MIN_DBFS = -90.0
USER_AGENT = "keystone-aiport-audio/1.0"
DEFAULT_AUDIO_ALARMS_THRESHOLD = 0.35
SILERO_SILENCE_SKIP_FRAMES = 32  # ~1.024 s of below-floor audio before resetting RNN state
_ZERO_ALARM_SCORES: dict[str, float] = {k: 0.0 for k in YAMNET_AUDIO_TYPES}


# --------------------------------------------------------------------------------------------
# Wire schema & settings helpers
# --------------------------------------------------------------------------------------------


def _flag_enabled(value: Any) -> bool:
    """Protect sends 0/1 ints, but tolerate bools, numeric strings and None."""
    if isinstance(value, str):
        value = value.strip().lower()
        if value in {"true", "yes", "on"}:
            return True
        try:
            return bool(int(float(value or 0)))
        except ValueError:
            return False
    try:
        return bool(int(value or 0))
    except (TypeError, ValueError):
        return False


def parse_audio_events_settings(payload: Mapping[str, Any]) -> set[str]:
    """Extract the enabled Protect ``alrm*`` types from ``ChangeAudioEventsSettings``."""
    return {
        audio_type
        for setting_key, audio_type in AUDIO_SETTINGS_KEY_MAP.items()
        if _flag_enabled(payload.get(setting_key))
    }


def rms_to_dbfs(rms: float) -> float:
    """RMS of float samples in [-1, 1] -> dBFS clamped to [-90, 0]."""
    if not math.isfinite(rms) or rms <= 0.0:
        return MIN_DBFS
    return float(min(0.0, max(MIN_DBFS, 20.0 * math.log10(rms))))


def dbfs_to_rms(db: float) -> float:
    """Convert dBFS in [-90, 0] to linear RMS amplitude (<= MIN_DBFS returns 0.0)."""
    val = float(db)
    if not math.isfinite(val) or val <= MIN_DBFS:
        return 0.0
    return float(10.0 ** (min(0.0, val) / 20.0))


def dbfs_to_level(db: float) -> int:
    """Map dBFS [-90, 0] linearly onto Protect's 0..100 ``levels`` scale."""
    db = min(0.0, max(MIN_DBFS, float(db)))
    return int(round((db - MIN_DBFS) / -MIN_DBFS * 100.0))


def build_smart_audio_payload(
    *,
    device_id: str,
    edge: str | None = None,
    event_id: int,
    clock_wall: int,
    clock_stream: int,
    clock_monotonic: int,
    level_db: float,
    levels: int | None = None,
    audio_type: str = SPEAK_TYPE,
    states: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Build a Protect 7.3.74 / 7.4.112 ``EventSmartAudio`` payload with all 9 ``alrm*`` keys."""
    if states is not None:
        resolved: dict[str, str] = {key: "none" for key in ALL_PROTECT_AUDIO_TYPES}
        for key, val in states.items():
            if key not in ALL_PROTECT_AUDIO_TYPES:
                raise ValueError(f"unknown Protect audio type {key!r}")
            if val not in AUDIO_STATES:
                raise ValueError(f"state for {key} must be one of {AUDIO_STATES} (got {val!r})")
            resolved[key] = val
    else:
        if edge not in AUDIO_EDGES:
            raise ValueError(f"edge must be one of {AUDIO_EDGES} (got {edge!r})")
        if audio_type not in ALL_PROTECT_AUDIO_TYPES:
            raise ValueError(f"unknown Protect audio type {audio_type!r}")
        resolved = {key: (edge if key == audio_type else "none") for key in ALL_PROTECT_AUDIO_TYPES}

    db = min(0.0, max(MIN_DBFS, float(level_db)))
    payload: dict[str, Any] = {
        "deviceID": str(device_id).strip().upper(),
        "clockMonotonic": int(clock_monotonic),
        "clockStream": int(clock_stream),
        "clockStreamRate": 1000,
        "clockWall": int(clock_wall),
        "eventId": int(event_id),
        "leveldB": round(db, 2),
        "levels": int(dbfs_to_level(db) if levels is None else max(0, min(100, int(levels)))),
        "loudNoise": "none",
        "soundLoss": "none",
    }
    for key in ALL_PROTECT_AUDIO_TYPES:
        payload[key] = resolved[key]
    return payload


# --------------------------------------------------------------------------------------------
# AudioSet 521-class -> 8 Protect non-speech alarm score mapping
# --------------------------------------------------------------------------------------------


def format_yamnet_diagnostics(scores: np.ndarray, *, peak: float, top_k: int = 3) -> str:
    """Format peak amplitude and top YAMNet AudioSet classes for alarm enter diagnostics."""
    arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(arr) == 0 or top_k <= 0:
        return f"peak={max(0.0, float(peak)):.2f}"
    k = min(int(top_k), len(arr))
    top_idx = np.argpartition(arr, -k)[-k:]
    top_idx = top_idx[np.argsort(arr[top_idx])[::-1]]
    parts = [
        f"{_AUDIOSET_CLASS_LABELS.get(int(i), f'c{int(i)}')}:{float(arr[i]):.2f}"
        for i in top_idx
        if float(arr[i]) >= 0.05
    ]
    base = f"peak={max(0.0, float(peak)):.2f}"
    return f"{base} top={','.join(parts)}" if parts else base


def _suppress_if_dominated(
    score: float,
    confounder: float,
    *,
    min_confounder: float,
    max_suppressed: float,
    evidence: float | None = None,
) -> float:
    """Zero a moderate alarm score when a competing domestic/vocal class dominates it."""
    check = score if evidence is None else evidence
    if confounder >= min_confounder and confounder > check and check < max_suppressed:
        return 0.0
    return score


def _validate_yamnet_scores(scores: np.ndarray) -> np.ndarray:
    arr = np.asarray(scores, dtype=np.float32).reshape(-1)
    if len(arr) < YAMNET_NUM_CLASSES:
        raise ValueError(f"Expected {YAMNET_NUM_CLASSES} YAMNet class scores, got {len(arr)}")
    return arr


def score_yamnet_speech(scores: np.ndarray) -> float:
    """Map a 521-element YAMNet AudioSet probability vector into a human speech score.

    Used to verify Silero VAD ``alrmSpeak`` candidates so bird calls, animal vocalizations,
    wind, and non-speech respiratory sounds do not false-trigger speech events.
    """
    arr = _validate_yamnet_scores(scores)
    speech_raw = float(arr[_SPEECH_CLASS_INDICES].max())
    confounder = float(arr[_SPEECH_CONFOUNDER_INDICES].max())
    return _suppress_if_dominated(
        speech_raw,
        confounder,
        min_confounder=0.30,
        max_suppressed=0.45,
    )


def score_yamnet_alarms(
    scores: np.ndarray,
    *,
    rms: float = 0.0,
    peak: float = 0.0,
) -> dict[str, float]:
    """Map a 521-element YAMNet AudioSet probability vector into the 8 Protect alarm scores.

    Waveform ``rms`` and ``peak`` (float in ``[0, 1]``) together with competing domestic/vocal
    AudioSet classes gate ``alrmGlassBreak`` and other indoor-prone alarms so routine kitchen
    dishes/silverware, coughs, speech, and appliances do not false-trigger.
    """
    arr = _validate_yamnet_scores(scores)

    s_speech = float(arr[AUDIOSET_SPEECH])
    s_laughter = float(arr[AUDIOSET_LAUGHTER])
    s_baby = float(arr[AUDIOSET_BABY_CRY])
    s_singing = float(arr[AUDIOSET_SINGING])
    s_cough = float(arr[AUDIOSET_COUGH])
    s_throat = float(arr[AUDIOSET_THROAT_CLEARING])
    s_sneeze = float(arr[AUDIOSET_SNEEZE])
    s_dog = float(arr[AUDIOSET_DOG])
    s_bark = float(arr[AUDIOSET_BARK])
    s_music = float(arr[AUDIOSET_MUSIC])
    s_horn = float(arr[AUDIOSET_VEHICLE_HORN])
    s_car_alarm = float(arr[AUDIOSET_CAR_ALARM])
    s_air_horn = float(arr[AUDIOSET_AIR_HORN])
    s_siren_raw = max(
        float(arr[AUDIOSET_POLICE_SIREN]),
        float(arr[AUDIOSET_AMBULANCE_SIREN]),
        float(arr[AUDIOSET_FIRE_ENGINE_SIREN]),
        float(arr[AUDIOSET_SIREN]),
        float(arr[AUDIOSET_CIVIL_SIREN]),
    )
    s_door = float(arr[AUDIOSET_DOOR])
    s_knock = float(arr[AUDIOSET_KNOCK])
    s_dishes = float(arr[AUDIOSET_DISHES])
    s_cutlery = float(arr[AUDIOSET_CUTLERY])
    s_microwave = float(arr[AUDIOSET_MICROWAVE])
    s_blender = float(arr[AUDIOSET_BLENDER])
    s_water_tap = float(arr[AUDIOSET_WATER_TAP])
    s_sink = float(arr[AUDIOSET_SINK])
    s_vacuum = float(arr[AUDIOSET_VACUUM])
    s_alarm = float(arr[AUDIOSET_ALARM])
    s_smoke_det = float(arr[AUDIOSET_SMOKE_ALARM])
    s_fire_alarm = float(arr[AUDIOSET_FIRE_ALARM])
    s_glass = float(arr[AUDIOSET_GLASS])
    s_chink_clink = float(arr[AUDIOSET_CHINK_CLINK])
    s_shatter = float(arr[AUDIOSET_SHATTER])
    s_thump = float(arr[AUDIOSET_THUMP])
    s_smash = float(arr[AUDIOSET_SMASH_CRASH])
    s_breaking = float(arr[AUDIOSET_BREAKING])
    s_beep = float(arr[AUDIOSET_BEEP])

    # alrmBark: Bark (70) with light Dog (69) corroboration; suppress when human coughs,
    # speech, laughter, or household knocks/thuds dominate a moderate bark score.
    bark_raw = min(1.0, s_bark + 0.15 * s_dog) if s_bark >= 0.25 else s_bark
    bark_confounder = max(
        s_speech, s_laughter, s_cough, s_throat, s_sneeze, s_dishes, s_door, s_knock, s_thump
    )
    bark = _suppress_if_dominated(
        bark_raw, bark_confounder, min_confounder=0.35, max_suppressed=0.60, evidence=s_bark
    )

    # alrmBabyCry: Baby cry (20), suppressed when adult speech/laughter/music dominates.
    cry_confounder = max(s_speech, s_laughter, s_singing, s_music)
    baby_cry = _suppress_if_dominated(
        s_baby, cry_confounder, min_confounder=0.45, max_suppressed=0.65
    )

    # alrmSmoke: Smoke detector / Fire alarm (393, 394), suppressed when microwave/speech/music dominates.
    smoke_raw = max(s_smoke_det, s_fire_alarm)
    smoke_confounder = max(s_microwave, s_speech, s_music)
    smoke = _suppress_if_dominated(
        smoke_raw, smoke_confounder, min_confounder=0.40, max_suppressed=0.65
    )

    # alrmSiren: all 5 siren classes, suppressed when appliances/music/voice dominate.
    siren_confounder = max(s_speech, s_singing, s_music, s_blender, s_vacuum, s_water_tap)
    siren = _suppress_if_dominated(
        s_siren_raw, siren_confounder, min_confounder=0.40, max_suppressed=0.65
    )

    # alrmCmonx: conservative high-confidence smoke/alarm/beep (393, 394, 475). Prefer alrmSmoke
    # when raw smoke/fire is stronger on the same window unless beep itself is very high-confidence,
    # and ignore generic Alarm when domestic appliances/speech/music dominate.
    alarm_confounder = max(smoke_confounder, s_blender, s_vacuum)
    effective_alarm = _suppress_if_dominated(
        s_alarm, alarm_confounder, min_confounder=0.40, max_suppressed=0.65
    )
    alarm_context = max(smoke, effective_alarm)
    if alarm_context >= 0.20:
        cmonx_raw = min(1.0, 0.70 * s_beep + 0.35 * alarm_context)
    else:
        cmonx_raw = 0.75 * s_beep
    if smoke_raw > s_beep and smoke_raw >= 0.30 and s_beep < 0.65:
        cmonx = 0.0
    else:
        cmonx = _suppress_if_dominated(
            cmonx_raw, s_microwave, min_confounder=0.40, max_suppressed=0.70, evidence=s_beep
        )

    # alrmBurglar: Car alarm (304) and generic Alarm (382) when not dominated by raw smoke/fire/siren
    # or domestic appliances/speech. Arbitrate against raw smoke/siren so suppressing a
    # music/appliance-dominated smoke or siren cannot expose a weaker alarm or car-alarm score.
    dominant_alarm = max(smoke_raw, s_siren_raw)
    if dominant_alarm >= 0.30 and dominant_alarm >= effective_alarm:
        burglar = s_car_alarm if s_car_alarm > dominant_alarm else 0.0
    else:
        burglar = max(s_car_alarm, effective_alarm)

    # alrmCarHorn: Vehicle horn / Air horn (302, 312).
    car_horn = max(s_horn, s_air_horn)

    # alrmGlassBreak: Glass (435) alone covers everyday cups/dishes/clinks in AudioSet, so require
    # explicit breaking evidence (Shatter 437, or Glass + Breaking 464 / Smash, crash 463),
    # real acoustic impact energy, and suppression when kitchenware/water/speech classes dominate.
    rms_val = max(0.0, float(rms))
    peak_val = max(0.0, float(peak))
    s_break_support = max(s_breaking, s_smash)
    s_break_evidence = max(s_shatter, s_break_support)
    kitchen_confounder = max(s_dishes, s_cutlery, s_chink_clink, s_water_tap, s_sink)
    has_shatter_energy = rms_val >= 0.03 and peak_val >= 0.18
    has_strong_impact = rms_val >= 0.05 and peak_val >= 0.35
    glass_raw = 0.0
    if has_shatter_energy and s_shatter >= 0.35:
        glass_raw = max(
            glass_raw,
            min(1.0, max(s_shatter, 0.70 * s_shatter + 0.25 * s_break_support + 0.15 * s_glass)),
        )
    if has_strong_impact and s_shatter >= 0.20 and s_break_support >= 0.25:
        glass_raw = max(
            glass_raw,
            min(1.0, 0.50 * s_shatter + 0.35 * s_break_support + 0.25 * s_glass),
        )
    if has_strong_impact and s_glass >= 0.50 and s_break_support >= 0.45:
        glass_raw = max(
            glass_raw,
            min(1.0, 0.45 * s_break_support + 0.35 * s_glass + 0.30 * s_shatter),
        )
    if kitchen_confounder >= 0.25 and kitchen_confounder >= s_break_evidence:
        glass_break = 0.0
    elif s_speech >= 0.50 and s_speech > s_break_evidence and s_shatter < 0.55:
        glass_break = 0.0
    elif kitchen_confounder >= 0.25:
        glass_break = max(0.0, glass_raw - 0.50 * kitchen_confounder)
    else:
        glass_break = glass_raw

    return {
        "alrmBark": bark,
        "alrmBabyCry": baby_cry,
        "alrmSmoke": smoke,
        "alrmCmonx": cmonx,
        "alrmSiren": siren,
        "alrmBurglar": burglar,
        "alrmCarHorn": car_horn,
        "alrmGlassBreak": glass_break,
    }


# --------------------------------------------------------------------------------------------
# Multi-alarm & speech event state machines
# --------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class AlarmRule:
    """Activation, debounce, hangover, duration and cooldown parameters for one Protect alarm."""

    threshold: float
    neg_threshold: float
    min_windows: int = 1
    min_duration_ms: int = 0
    candidate_gap_ms: int = 0
    hangover_ms: int = 3500
    max_event_ms: int = 90_000
    cooldown_ms: int = 5000
    backdate_ms: int = 0
    min_rms: float = 0.0


def default_alarm_rules(
    *,
    speak_threshold: float = 0.55,
    speak_min_speech_ms: int = 600,
    speak_hangover_ms: int = 2000,
    speak_max_event_seconds: float = 90.0,
    speak_cooldown_ms: int = 1000,
    speak_candidate_gap_ms: int = 250,
    speak_min_dbfs: float = DEFAULT_AUDIO_VAD_MIN_DBFS,
    alarm_threshold: float = DEFAULT_AUDIO_ALARMS_THRESHOLD,
    alarm_hop_ms: int = YAMNET_HOP_MS,
    alarm_hangover_ms: int = 3500,
    alarm_cooldown_ms: int = 5000,
    alarm_max_event_seconds: float = 90.0,
    alarm_min_dbfs: float = DEFAULT_AUDIO_ALARMS_MIN_DBFS,
) -> dict[str, AlarmRule]:
    """Build per-alarm rules for all 9 Protect ``AUDIO_TYPES``."""
    base = float(alarm_threshold)
    hop = max(1, int(alarm_hop_ms))
    hang = max(0, int(alarm_hangover_ms))
    cool = max(0, int(alarm_cooldown_ms))
    max_ms = max(1, int(float(alarm_max_event_seconds) * 1000))
    alarm_min_rms = dbfs_to_rms(alarm_min_dbfs)

    def _yamnet_rule(
        delta: float,
        *,
        min_windows: int,
        hangover_ms: int | None = None,
        cooldown_ms: int | None = None,
        max_event_ms: int | None = None,
    ) -> AlarmRule:
        thr = min(0.95, max(0.05, base + delta))
        neg = max(0.05, thr - 0.12)
        return AlarmRule(
            threshold=thr,
            neg_threshold=neg,
            min_windows=max(1, int(min_windows)),
            hangover_ms=hang if hangover_ms is None else max(0, hangover_ms),
            max_event_ms=max_ms if max_event_ms is None else max(1, max_event_ms),
            cooldown_ms=cool if cooldown_ms is None else max(0, cooldown_ms),
            backdate_ms=max(1, int(min_windows)) * hop,
            min_rms=alarm_min_rms,
        )

    # An isolated <=450 ms pulse overlaps at most ceil((W + 450) / hop) consecutive W-ms
    # YAMNet windows; requiring one more guarantees the first and last qualifying windows
    # are separated by > 450 ms regardless of alarm_hop_ms (4 at 480 ms hop, 16 at 100 ms).
    sustained = math.ceil((YAMNET_WINDOW_MS + 450) / hop) + 1
    car_horn_windows = math.ceil(YAMNET_HOP_MS / hop) + 1

    speak_thr = float(speak_threshold)
    speak_min = max(0, int(speak_min_speech_ms))
    return {
        "alrmSpeak": AlarmRule(
            threshold=speak_thr,
            neg_threshold=max(0.01, speak_thr - 0.15),
            min_windows=1,
            min_duration_ms=speak_min,
            candidate_gap_ms=max(0, int(speak_candidate_gap_ms)),
            hangover_ms=max(0, int(speak_hangover_ms)),
            max_event_ms=max(1, int(float(speak_max_event_seconds) * 1000)),
            cooldown_ms=max(0, int(speak_cooldown_ms)),
            backdate_ms=speak_min,
            min_rms=dbfs_to_rms(speak_min_dbfs),
        ),
        "alrmBark": _yamnet_rule(0.15, min_windows=sustained),
        "alrmBabyCry": _yamnet_rule(0.15, min_windows=sustained),
        "alrmSmoke": _yamnet_rule(0.15, min_windows=sustained, hangover_ms=max(hang, 4000)),
        "alrmCmonx": _yamnet_rule(
            0.30, min_windows=sustained, hangover_ms=max(hang, 4000), cooldown_ms=max(cool, 8000)
        ),
        "alrmSiren": _yamnet_rule(0.15, min_windows=sustained),
        "alrmBurglar": _yamnet_rule(0.15, min_windows=sustained),
        "alrmCarHorn": _yamnet_rule(0.20, min_windows=car_horn_windows),
        "alrmGlassBreak": _yamnet_rule(0.20, min_windows=1, hangover_ms=min(hang, 2500)),
    }


@dataclass
class _AlarmChannelState:
    active: bool = False
    events_started: int = 0
    candidate_ms: int = 0
    candidate_active_ms: int = 0
    candidate_gap: int = 0
    candidate_history: deque[tuple[int, bool, float]] = field(default_factory=deque)
    candidate_windows: int = 0
    candidate_peak_rms: float = 0.0
    candidate_ready: bool = False
    start_mono: int = 0
    last_hit_mono: int = 0
    cooldown_until: int = -1
    peak_rms: float = 0.0

    def reset_candidate(self) -> None:
        self.candidate_ms = 0
        self.candidate_active_ms = 0
        self.candidate_gap = 0
        self.candidate_history.clear()
        self.candidate_windows = 0
        self.candidate_peak_rms = 0.0
        self.candidate_ready = False


class AudioEventTracker:
    """Multi-alarm per-camera state machine emitting Protect 9-key ``EventSmartAudio`` payloads.

    Tracks all 9 Protect ``AUDIO_TYPES`` independently (per-alarm threshold, hysteresis, debounce,
    hangover, max duration, and cooldown) while coordinating overlapping alarms into one coherent
    Protect audio event session so ``onAudioAlarm`` only closes an event once every active alarm
    has left (all 9 keys in ``{"leave", "none"}``).
    """

    def __init__(
        self,
        device_id: str,
        *,
        rules: Mapping[str, AlarmRule] | None = None,
        heartbeat_interval_ms: int = 15_000,
        **rule_kwargs: Any,
    ) -> None:
        self.device_id = str(device_id).strip().upper()
        base_rules = default_alarm_rules(**rule_kwargs)
        if rules is not None:
            for k, v in rules.items():
                if k not in ALL_PROTECT_AUDIO_TYPES:
                    raise ValueError(f"unknown Protect audio type {k!r}")
                base_rules[k] = v
        self.rules: dict[str, AlarmRule] = base_rules
        self.heartbeat_interval_ms = max(1, int(heartbeat_interval_ms))

        self._states: dict[str, _AlarmChannelState] = {
            k: _AlarmChannelState() for k in ALL_PROTECT_AUDIO_TYPES
        }
        self.event_id = 0
        self.events_started = 0
        self._last_emit_mono = 0
        self._last_payload_wall = 0
        self._last_payload_stream = 0
        self._last_payload_mono = 0
        self._has_emitted_in_session = False
        self._last_rms = 0.0

    @property
    def active(self) -> bool:
        return any(st.active for st in self._states.values())

    @property
    def active_alarms(self) -> frozenset[str]:
        return frozenset(k for k, st in self._states.items() if st.active)

    @property
    def events_by_type(self) -> dict[str, int]:
        return {k: st.events_started for k, st in self._states.items() if st.events_started > 0}

    @property
    def speech_candidate_ready(self) -> bool:
        st = self._states[SPEAK_TYPE]
        return not st.active and st.candidate_ready

    def _emit_payload(
        self,
        state_map: dict[str, str],
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
        rms: float,
        *,
        backdate_ms: int = 0,
        clamp_monotonic: bool = True,
    ) -> dict[str, Any]:
        emit_wall = max(0, int(wall_ms) - backdate_ms)
        emit_stream = max(0, int(stream_ms) - backdate_ms)
        emit_mono = max(0, int(mono_ms) - backdate_ms)
        if clamp_monotonic and self._has_emitted_in_session:
            emit_wall = max(self._last_payload_wall, emit_wall)
            emit_stream = max(self._last_payload_stream, emit_stream)
            emit_mono = max(self._last_payload_mono, emit_mono)
        self._last_emit_mono = int(mono_ms)
        self._last_payload_wall = emit_wall
        self._last_payload_stream = emit_stream
        self._last_payload_mono = emit_mono
        self._has_emitted_in_session = any(v in {"enter", "moving"} for v in state_map.values())
        return build_smart_audio_payload(
            device_id=self.device_id,
            event_id=self.event_id,
            clock_wall=emit_wall,
            clock_stream=emit_stream,
            clock_monotonic=emit_mono,
            level_db=rms_to_dbfs(rms),
            states=state_map,
        )

    def _eval_channel(
        self,
        alarm_type: str,
        st: _AlarmChannelState,
        rule: AlarmRule,
        score: float,
        rms: float,
        *,
        mono_ms: int,
        step_ms: int,
    ) -> str:
        effective_score = 0.0 if (rule.min_rms > 0.0 and rms < rule.min_rms) else score
        if not st.active:
            if mono_ms < st.cooldown_until:
                st.reset_candidate()
                return "none"
            if rule.min_duration_ms > 0:
                if effective_score >= rule.threshold:
                    st.candidate_history.append((step_ms, True, rms))
                    st.candidate_ms += step_ms + st.candidate_gap
                    st.candidate_active_ms += step_ms
                    st.candidate_gap = 0
                    popped = False
                    while st.candidate_history:
                        # Evict the oldest hit together with any quiet frames immediately
                        # following it so trimming never leaves leading quiet frames or drops
                        # candidate_ms below min_duration_ms.
                        drop_count = 1
                        drop_ms = st.candidate_history[0][0]
                        while (
                            drop_count < len(st.candidate_history)
                            and not st.candidate_history[drop_count][1]
                        ):
                            drop_ms += st.candidate_history[drop_count][0]
                            drop_count += 1
                        if st.candidate_ms - drop_ms < rule.min_duration_ms:
                            break
                        for _ in range(drop_count):
                            old_ms, old_hit, _ = st.candidate_history.popleft()
                            st.candidate_ms -= old_ms
                            if old_hit:
                                st.candidate_active_ms -= old_ms
                                popped = True
                    if popped:
                        st.candidate_peak_rms = max(
                            (frame_rms for _, is_hit, frame_rms in st.candidate_history if is_hit),
                            default=rms,
                        )
                    else:
                        st.candidate_peak_rms = max(st.candidate_peak_rms, rms)
                elif st.candidate_ms > 0:
                    st.candidate_gap += step_ms
                    st.candidate_history.append((step_ms, False, 0.0))
                    if st.candidate_gap > rule.candidate_gap_ms:
                        st.reset_candidate()
                if (
                    st.candidate_ms >= rule.min_duration_ms
                    and st.candidate_active_ms * 2 >= st.candidate_ms
                ):
                    return "enter"
                return "none"

            if effective_score >= rule.threshold:
                st.candidate_windows += 1
                st.candidate_peak_rms = max(st.candidate_peak_rms, rms)
            else:
                st.reset_candidate()
            if st.candidate_windows >= rule.min_windows:
                return "enter"
            return "none"

        if effective_score >= rule.neg_threshold:
            st.last_hit_mono = mono_ms
            st.peak_rms = max(st.peak_rms, rms)

        if mono_ms - st.last_hit_mono >= rule.hangover_ms:
            return "leave"
        if mono_ms - st.start_mono >= rule.max_event_ms:
            LOG.info(
                "Audio event %s (id=%d) on %s hit max_event_seconds; closing",
                alarm_type,
                self.event_id,
                self.device_id,
            )
            return "leave"
        return "moving"

    def _commit_entering(
        self,
        entering: list[str],
        *,
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
    ) -> dict[str, Any]:
        was_active = self.active
        if not was_active:
            self.event_id += 1
            self.events_started += 1
        peak_rms = 0.0
        back_ms = 0
        state_map = {k: ("moving" if st.active else "none") for k, st in self._states.items()}
        for k in entering:
            st = self._states[k]
            rule = self.rules[k]
            st.active = True
            st.events_started += 1
            st.start_mono = mono_ms
            st.last_hit_mono = mono_ms
            st.peak_rms = st.candidate_peak_rms
            peak_rms = max(peak_rms, st.candidate_peak_rms)
            back_ms = max(back_ms, rule.backdate_ms)
            st.reset_candidate()
            state_map[k] = "enter"
        return self._emit_payload(
            state_map,
            wall_ms,
            stream_ms,
            mono_ms,
            peak_rms,
            backdate_ms=0 if was_active else back_ms,
        )

    def _apply_updates(
        self,
        channel_scores: Mapping[str, float],
        rms: float,
        *,
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
        step_ms: int,
        defer_enter: bool = False,
    ) -> list[dict[str, Any]]:
        self._last_rms = float(rms)
        events: list[dict[str, Any]] = []

        leaving: list[str] = []
        entering: list[str] = []
        for alarm_type, score in channel_scores.items():
            rule = self.rules.get(alarm_type)
            st = self._states.get(alarm_type)
            if rule is None or st is None:
                continue
            outcome = self._eval_channel(
                alarm_type, st, rule, float(score), float(rms), mono_ms=mono_ms, step_ms=step_ms
            )
            if outcome == "leave":
                leaving.append(alarm_type)
            elif outcome == "enter":
                if defer_enter:
                    st.candidate_ready = True
                else:
                    entering.append(alarm_type)

        # Close departing alarms first so a 1->0->1 handoff emits a clean closing leave before
        # starting the next eventId.
        if leaving:
            state_map = {k: "none" for k in ALL_PROTECT_AUDIO_TYPES}
            for k in leaving:
                st = self._states[k]
                st.active = False
                st.cooldown_until = mono_ms + self.rules[k].cooldown_ms
                st.peak_rms = 0.0
                st.reset_candidate()
                state_map[k] = "leave"
            for k, st in self._states.items():
                if st.active:
                    state_map[k] = "moving"
            events.append(
                self._emit_payload(state_map, wall_ms, stream_ms, mono_ms, self._last_rms)
            )

        if entering:
            events.append(
                self._commit_entering(
                    entering, wall_ms=wall_ms, stream_ms=stream_ms, mono_ms=mono_ms
                )
            )

        if not events and self.active and (mono_ms - self._last_emit_mono >= self.heartbeat_interval_ms):
            state_map = {k: ("moving" if st.active else "none") for k, st in self._states.items()}
            peak_rms = max(
                (st.peak_rms for st in self._states.values() if st.active), default=self._last_rms
            )
            for st in self._states.values():
                if st.active:
                    st.peak_rms = 0.0
            events.append(self._emit_payload(state_map, wall_ms, stream_ms, mono_ms, peak_rms))

        return events

    def update_speech(
        self,
        prob: float,
        rms: float,
        *,
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
        frame_ms: int = FRAME_MS,
        defer_enter: bool = False,
    ) -> list[dict[str, Any]]:
        """Feed one Silero VAD frame (32 ms) for ``alrmSpeak``."""
        return self._apply_updates(
            {SPEAK_TYPE: prob},
            rms,
            wall_ms=wall_ms,
            stream_ms=stream_ms,
            mono_ms=mono_ms,
            step_ms=frame_ms,
            defer_enter=defer_enter,
        )

    def confirm_speech_enter(
        self,
        *,
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
    ) -> dict[str, Any] | None:
        """Commit a deferred ``alrmSpeak`` candidate after external verification passes."""
        st = self._states[SPEAK_TYPE]
        if st.active or not st.candidate_ready:
            return None
        return self._commit_entering(
            [SPEAK_TYPE], wall_ms=wall_ms, stream_ms=stream_ms, mono_ms=mono_ms
        )

    def reject_speech_enter(self) -> None:
        """Discard a deferred ``alrmSpeak`` candidate after external verification rejects it."""
        st = self._states[SPEAK_TYPE]
        if not st.active:
            st.reset_candidate()

    def update(
        self,
        prob: float,
        rms: float,
        *,
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
        frame_ms: int = FRAME_MS,
    ) -> list[dict[str, Any]]:
        """Alias for :meth:`update_speech` (backwards-compatible with ``SpeechEventTracker``)."""
        return self.update_speech(
            prob, rms, wall_ms=wall_ms, stream_ms=stream_ms, mono_ms=mono_ms, frame_ms=frame_ms
        )

    def update_alarms(
        self,
        scores: Mapping[str, float],
        rms: float,
        *,
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
        hop_ms: int = YAMNET_HOP_MS,
    ) -> list[dict[str, Any]]:
        """Feed one YAMNet hop window's mapped scores for any subset of the 8 alarm types."""
        if not scores:
            return []
        return self._apply_updates(
            scores,
            rms,
            wall_ms=wall_ms,
            stream_ms=stream_ms,
            mono_ms=mono_ms,
            step_ms=hop_ms,
        )

    def flush_leave(
        self,
        wall_ms: int,
        stream_ms: int,
        mono_ms: int,
        *,
        alarm_types: Iterable[str] | None = None,
    ) -> dict[str, Any] | None:
        """Emit ``leave`` for active alarms (all, or only ``alarm_types`` when selectively disabled)."""
        targets = (
            set(ALL_PROTECT_AUDIO_TYPES)
            if alarm_types is None
            else {t for t in alarm_types if t in self._states}
        )
        closing = [k for k in ALL_PROTECT_AUDIO_TYPES if k in targets and self._states[k].active]
        for k in targets:
            self._states[k].reset_candidate()
        if not closing:
            return None

        state_map = {k: "none" for k in ALL_PROTECT_AUDIO_TYPES}
        for k in closing:
            st = self._states[k]
            st.active = False
            st.cooldown_until = mono_ms + self.rules[k].cooldown_ms
            st.peak_rms = 0.0
            st.reset_candidate()
            state_map[k] = "leave"
        for k, st in self._states.items():
            if st.active:
                state_map[k] = "moving"
        return self._emit_payload(
            state_map,
            wall_ms,
            stream_ms,
            mono_ms,
            self._last_rms,
            clamp_monotonic=False,
        )


class SpeechEventTracker(AudioEventTracker):
    """Single-alarm speech convenience wrapper around :class:`AudioEventTracker`."""

    def __init__(
        self,
        device_id: str,
        *,
        threshold: float = 0.55,
        min_speech_ms: int = 600,
        hangover_ms: int = 2000,
        max_event_seconds: float = 90.0,
        heartbeat_interval_ms: int = 15_000,
        cooldown_ms: int = 1000,
        candidate_gap_ms: int = 250,
        min_dbfs: float = DEFAULT_AUDIO_VAD_MIN_DBFS,
    ) -> None:
        super().__init__(
            device_id,
            heartbeat_interval_ms=heartbeat_interval_ms,
            speak_threshold=threshold,
            speak_min_speech_ms=min_speech_ms,
            speak_hangover_ms=hangover_ms,
            speak_max_event_seconds=max_event_seconds,
            speak_cooldown_ms=cooldown_ms,
            speak_candidate_gap_ms=candidate_gap_ms,
            speak_min_dbfs=min_dbfs,
        )
        speak_rule = self.rules[SPEAK_TYPE]
        self.threshold = speak_rule.threshold
        self.neg_threshold = speak_rule.neg_threshold
        self.min_speech_ms = speak_rule.min_duration_ms
        self.hangover_ms = speak_rule.hangover_ms
        self.max_event_ms = speak_rule.max_event_ms
        self.cooldown_ms = speak_rule.cooldown_ms
        self.candidate_gap_ms = speak_rule.candidate_gap_ms


# --------------------------------------------------------------------------------------------
# Shared PCM & verified model download helpers
# --------------------------------------------------------------------------------------------


def pcm_s16le_to_float32(data: bytes) -> np.ndarray:
    """Little-endian signed 16-bit PCM -> float32 in [-1.0, 1.0)."""
    usable = len(data) - (len(data) % 2)
    return np.frombuffer(data[:usable], dtype="<i2").astype(np.float32) / 32768.0


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download(url: str, dest: Path) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=300) as resp, dest.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)


def _ensure_verified_model(
    model_dir: Path,
    *,
    label: str,
    config_flag: str,
    auto_download: bool,
    url: str,
    sha256: str,
    filename: str,
) -> Path:
    """Return a SHA-256-verified local ONNX model, downloading it atomically if allowed."""
    target = model_dir / filename
    if target.is_file():
        digest = _sha256_file(target)
        if digest == sha256:
            return target
        LOG.warning("%s model %s has unexpected SHA-256 %s; re-fetching", label, target, digest)
        target.unlink()
    if not auto_download:
        raise FileNotFoundError(f"Missing {label} model {target} ({config_flag} is false)")
    model_dir.mkdir(parents=True, exist_ok=True)
    part = target.with_name(target.name + ".part")
    LOG.info("Downloading %s %s -> %s", label, url, target)
    try:
        _download(url, part)
        digest = _sha256_file(part)
        if digest != sha256:
            raise RuntimeError(f"SHA-256 mismatch for {filename}: got {digest}, expected {sha256}")
        part.replace(target)
    finally:
        part.unlink(missing_ok=True)
    return target


# --------------------------------------------------------------------------------------------
# Silero VAD ONNX runtime
# --------------------------------------------------------------------------------------------


@dataclass
class SileroVadStreamState:
    """Per-camera Silero RNN state, rolling context and leftover (<512) samples."""

    state: np.ndarray = field(default_factory=lambda: np.zeros(STATE_SHAPE, dtype=np.float32))
    context: np.ndarray = field(
        default_factory=lambda: np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
    )
    pending: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    quiet_frames: int = SILERO_SILENCE_SKIP_FRAMES  # starts dormant (state is all zeros)

    def reset(self) -> None:
        self.state = np.zeros(STATE_SHAPE, dtype=np.float32)
        self.context = np.zeros((1, CONTEXT_SAMPLES), dtype=np.float32)
        self.pending = np.zeros(0, dtype=np.float32)
        self.quiet_frames = SILERO_SILENCE_SKIP_FRAMES


def ensure_silero_vad_model(
    model_dir: Path,
    *,
    auto_download: bool,
    url: str = SILERO_VAD_URL,
    sha256: str = SILERO_VAD_SHA256,
    filename: str = SILERO_VAD_FILENAME,
) -> Path:
    """Return a SHA-256-verified local Silero VAD model, downloading it atomically if allowed."""
    return _ensure_verified_model(
        model_dir,
        label="Silero VAD",
        config_flag="aiport.audio_vad_auto_download",
        auto_download=auto_download,
        url=url,
        sha256=sha256,
        filename=filename,
    )


class SileroVadDetector:
    """Lazily loaded, shared Silero VAD session; per-camera state lives in the caller."""

    def __init__(
        self,
        *,
        model_dir: Path,
        auto_download: bool = True,
        threads: int = 1,
        min_dbfs: float = MIN_DBFS,
        url: str = SILERO_VAD_URL,
        sha256: str = SILERO_VAD_SHA256,
        session_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.auto_download = bool(auto_download)
        self.threads = max(1, int(threads))
        self.min_dbfs = float(min_dbfs)
        self._min_rms = dbfs_to_rms(self.min_dbfs)
        self.url = url
        self.sha256 = sha256
        self._session_factory = session_factory
        self._session: Any = None
        self._prepare_lock = asyncio.Lock()
        self._sr = np.array(SAMPLE_RATE, dtype=np.int64)
        self.last_error: str | None = None
        self.frames_inferred = 0

    @property
    def ready(self) -> bool:
        return self._session is not None

    def _create_session(self, path: Path) -> Any:
        if self._session_factory is not None:
            return self._session_factory(path)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        release_idle_threads(opts)
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        return guard_session(session, label="aiport:vad", provider="CPUExecutionProvider")

    def _load_sync(self) -> None:
        path = ensure_silero_vad_model(
            self.model_dir, auto_download=self.auto_download, url=self.url, sha256=self.sha256
        )
        # Re-verify immediately before load so a file swapped after the check is never trusted.
        digest = _sha256_file(path)
        if digest != self.sha256:
            raise RuntimeError(f"SHA-256 mismatch for {path}: got {digest}, expected {self.sha256}")
        session = self._create_session(path)
        names = {i.name for i in session.get_inputs()}
        if not {"input", "state", "sr"} <= names:
            raise RuntimeError(f"Unexpected Silero VAD inputs {sorted(names)}")
        self._session = session

    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self._session is not None:
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self.last_error = None
                LOG.info("Silero VAD ready (%s, %d thread)", SILERO_VAD_COMMIT[:12], self.threads)
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise

    def infer_frames_sync(
        self,
        stream: SileroVadStreamState,
        frames: np.ndarray,
        frame_rms: np.ndarray | None = None,
    ) -> np.ndarray:
        """Run consecutive [N, 512] frames through Silero, carrying ``stream`` state."""
        if self._session is None:
            raise RuntimeError("Silero VAD is not prepared")
        frames = np.asarray(frames, dtype=np.float32).reshape(-1, WINDOW_SAMPLES)
        probs = np.zeros(len(frames), dtype=np.float32)
        min_rms = self._min_rms
        if min_rms > 0.0 and frame_rms is None:
            frame_rms = np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1))
        for i, frame in enumerate(frames):
            is_quiet = min_rms > 0.0 and float(frame_rms[i]) < min_rms  # type: ignore[index]
            if is_quiet and stream.quiet_frames >= SILERO_SILENCE_SKIP_FRAMES:
                stream.context = frame[-CONTEXT_SAMPLES:].reshape(1, CONTEXT_SAMPLES).copy()
                continue
            x = np.concatenate([stream.context, frame[None, :]], axis=1)
            out, state = self._session.run(
                None, {"input": x, "state": stream.state, "sr": self._sr}
            )
            stream.state = np.asarray(state, dtype=np.float32)
            stream.context = x[:, -CONTEXT_SAMPLES:]
            probs[i] = float(np.asarray(out).reshape(-1)[0])
            self.frames_inferred += 1
            if is_quiet:
                stream.quiet_frames += 1
                if stream.quiet_frames >= SILERO_SILENCE_SKIP_FRAMES:
                    stream.state.fill(0.0)
            else:
                stream.quiet_frames = 0
        return probs

    async def process(
        self, stream: SileroVadStreamState, samples: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Append float32 samples; return (probabilities, RMS) for every complete 32 ms frame."""
        if self._session is None:
            raise RuntimeError("Silero VAD is not prepared")
        buf = np.concatenate([stream.pending, np.asarray(samples, dtype=np.float32).reshape(-1)])
        n = len(buf) // WINDOW_SAMPLES
        stream.pending = buf[n * WINDOW_SAMPLES :].copy()
        if n == 0:
            empty = np.zeros(0, dtype=np.float32)
            return empty, empty
        frames = buf[: n * WINDOW_SAMPLES].reshape(n, WINDOW_SAMPLES)
        rms = np.sqrt(np.mean(np.square(frames, dtype=np.float32), axis=1)).astype(np.float32)
        if (
            self._min_rms > 0.0
            and stream.quiet_frames >= SILERO_SILENCE_SKIP_FRAMES
            and float(rms.max()) < self._min_rms
        ):
            stream.context = frames[-1:, -CONTEXT_SAMPLES:].copy()
            return np.zeros(n, dtype=np.float32), rms
        probs = await asyncio.to_thread(self.infer_frames_sync, stream, frames, rms)
        return probs, rms

    def status(self) -> dict[str, Any]:
        return {
            "model": f"{SILERO_VAD_REPO}@{SILERO_VAD_COMMIT[:12]}",
            "ready": self.ready,
            "framesInferred": self.frames_inferred,
            "lastError": self.last_error,
        }


# --------------------------------------------------------------------------------------------
# YAMNet ONNX runtime (Apache-2.0, 521 AudioSet classes -> 8 Protect alarms)
# --------------------------------------------------------------------------------------------


@dataclass
class TrailingAudioBuffer:
    """Rolling trailing 16 kHz mono PCM buffer for exact-alignment YAMNet speech verification."""

    window_samples: int = YAMNET_WINDOW_SAMPLES
    max_samples: int = YAMNET_WINDOW_SAMPLES + WINDOW_SAMPLES
    buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))

    def append(self, samples: np.ndarray) -> None:
        incoming = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(incoming) == 0:
            return
        self.buf = np.concatenate([self.buf, incoming]) if len(self.buf) else incoming.copy()

    def window_ending_before(self, trailing_samples: int) -> np.ndarray:
        """Return ``window_samples`` ending ``trailing_samples`` before the buffer end."""
        end = max(0, len(self.buf) - max(0, int(trailing_samples)))
        start = max(0, end - self.window_samples)
        win = self.buf[start:end]
        if len(win) < self.window_samples:
            return np.pad(win, (self.window_samples - len(win), 0))
        return win.copy()

    def trim(self) -> None:
        if len(self.buf) > self.max_samples:
            self.buf = self.buf[-self.max_samples :].copy()

    def reset(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)


@dataclass
class YamnetStreamState:
    """Per-camera sliding 0.975 s (15,600-sample) ring buffer with configurable hop."""

    window_samples: int = YAMNET_WINDOW_SAMPLES
    hop_samples: int = YAMNET_HOP_SAMPLES
    buf: np.ndarray = field(default_factory=lambda: np.zeros(0, dtype=np.float32))
    last_diagnostics: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.window_samples = max(1, int(self.window_samples))
        self.hop_samples = max(1, min(self.window_samples, int(self.hop_samples)))

    def push(self, samples: np.ndarray) -> list[tuple[np.ndarray, int]]:
        """Append float32 samples and yield ``(window, trailing_ms)`` for each completed hop.

        ``trailing_ms`` is how many milliseconds after the end of that window were already present
        in the appended chunk, so callers can back-compute exact window end timestamps.
        """
        incoming = np.asarray(samples, dtype=np.float32).reshape(-1)
        if len(incoming) == 0:
            return []
        buf = np.concatenate([self.buf, incoming]) if len(self.buf) else incoming
        windows: list[tuple[np.ndarray, int]] = []
        while len(buf) >= self.window_samples:
            win = buf[: self.window_samples].copy()
            trailing_samples = len(buf) - self.window_samples
            trailing_ms = int(round(trailing_samples * 1000.0 / SAMPLE_RATE))
            windows.append((win, trailing_ms))
            buf = buf[self.hop_samples :]
        self.buf = buf.copy()
        return windows

    def reset(self) -> None:
        self.buf = np.zeros(0, dtype=np.float32)
        self.last_diagnostics = []


def ensure_yamnet_model(
    model_dir: Path,
    *,
    auto_download: bool,
    url: str = YAMNET_URL,
    sha256: str = YAMNET_SHA256,
    filename: str = YAMNET_FILENAME,
) -> Path:
    """Return a SHA-256-verified local YAMNet ONNX model, downloading it atomically if allowed."""
    return _ensure_verified_model(
        model_dir,
        label="YAMNet",
        config_flag="aiport.audio_alarms_auto_download",
        auto_download=auto_download,
        url=url,
        sha256=sha256,
        filename=filename,
    )


class YamnetAudioClassifier:
    """Lazily loaded, shared YAMNet ONNX classifier for the 8 non-speech Protect audio alarms."""

    def __init__(
        self,
        *,
        model_dir: Path,
        auto_download: bool = True,
        threads: int = 1,
        min_dbfs: float = DEFAULT_AUDIO_ALARMS_MIN_DBFS,
        url: str = YAMNET_URL,
        sha256: str = YAMNET_SHA256,
        session_factory: Callable[[Path], Any] | None = None,
    ) -> None:
        self.model_dir = Path(model_dir)
        self.auto_download = bool(auto_download)
        self.threads = max(1, int(threads))
        self.min_dbfs = float(min_dbfs)
        self._min_rms = dbfs_to_rms(self.min_dbfs)
        self.url = url
        self.sha256 = sha256
        self._session_factory = session_factory
        self._session: Any = None
        self._input_name: str = "waveform"
        self._input_rank: int = 1
        self._output_name: str | None = None
        self._prepare_lock = asyncio.Lock()
        self.last_error: str | None = None
        self.windows_inferred = 0
        self.speech_verified = 0
        self.speech_rejected = 0

    @property
    def ready(self) -> bool:
        return self._session is not None

    def _create_session(self, path: Path) -> Any:
        if self._session_factory is not None:
            return self._session_factory(path)
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = self.threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        release_idle_threads(opts)
        session = ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])
        return guard_session(session, label="aiport:yamnet", provider="CPUExecutionProvider")

    def _inspect_io(self, session: Any) -> tuple[str, int, str | None]:
        inputs = list(session.get_inputs())
        if not inputs:
            raise RuntimeError("YAMNet ONNX model has no inputs")
        chosen_in = next((i for i in inputs if "wav" in i.name.lower()), inputs[0])
        shape = getattr(chosen_in, "shape", None)
        rank = 2 if isinstance(shape, (list, tuple)) and len(shape) == 2 else 1

        out_name: str | None = None
        get_outputs = getattr(session, "get_outputs", None)
        if callable(get_outputs):
            outputs = list(get_outputs())
            if not outputs:
                raise RuntimeError("YAMNet ONNX model has no outputs")
            chosen_out = None
            for o in outputs:
                o_shape = getattr(o, "shape", None)
                if isinstance(o_shape, (list, tuple)) and o_shape and o_shape[-1] == YAMNET_NUM_CLASSES:
                    chosen_out = o
                    break
            if chosen_out is None:
                chosen_out = next(
                    (o for o in outputs if "score" in o.name.lower()), outputs[0]
                )
            o_shape = getattr(chosen_out, "shape", None)
            if (
                isinstance(o_shape, (list, tuple))
                and o_shape
                and isinstance(o_shape[-1], int)
                and o_shape[-1] != YAMNET_NUM_CLASSES
            ):
                raise RuntimeError(
                    f"Unexpected YAMNet output shape {o_shape} (expected last dim {YAMNET_NUM_CLASSES})"
                )
            out_name = chosen_out.name
        return chosen_in.name, rank, out_name

    def _load_sync(self) -> None:
        path = ensure_yamnet_model(
            self.model_dir, auto_download=self.auto_download, url=self.url, sha256=self.sha256
        )
        # Re-verify immediately before load so a file swapped after the check is never trusted.
        digest = _sha256_file(path)
        if digest != self.sha256:
            raise RuntimeError(f"SHA-256 mismatch for {path}: got {digest}, expected {self.sha256}")
        session = self._create_session(path)
        self._input_name, self._input_rank, self._output_name = self._inspect_io(session)
        self._session = session

    async def prepare(self) -> None:
        async with self._prepare_lock:
            if self._session is not None:
                return
            try:
                await asyncio.to_thread(self._load_sync)
                self.last_error = None
                LOG.info(
                    "YAMNet audio classifier ready (%s, %d thread, input=%s[%dD])",
                    YAMNET_COMMIT[:12],
                    self.threads,
                    self._input_name,
                    self._input_rank,
                )
            except Exception as exc:
                self.last_error = f"{type(exc).__name__}: {exc}"
                raise

    def infer_window_sync(self, waveform: np.ndarray) -> np.ndarray:
        """Run a 16 kHz mono float32 waveform window through YAMNet -> [521] class probabilities."""
        if self._session is None:
            raise RuntimeError("YAMNet audio classifier is not prepared")
        wav = np.clip(np.asarray(waveform, dtype=np.float32).reshape(-1), -1.0, 1.0)
        feed_wav = wav[None, :] if self._input_rank == 2 else wav
        output_names = [self._output_name] if self._output_name is not None else None
        outs = self._session.run(output_names, {self._input_name: feed_wav})
        raw = np.asarray(outs[0], dtype=np.float32)
        if raw.ndim == 3 and raw.shape[0] == 1:
            raw = raw[0]
        if raw.ndim == 2:
            scores = raw[0] if raw.shape[0] == 1 else raw.max(axis=0)
        elif raw.ndim == 1:
            scores = raw
        else:
            raise RuntimeError(f"Unexpected YAMNet scores shape {raw.shape}")
        if scores.shape[0] != YAMNET_NUM_CLASSES:
            raise RuntimeError(
                f"Unexpected YAMNet class count {scores.shape[0]} (expected {YAMNET_NUM_CLASSES})"
            )
        self.windows_inferred += 1
        return scores

    def _infer_batch_sync(
        self,
        windows: list[tuple[np.ndarray, int]],
        rms_list: list[float],
    ) -> tuple[list[tuple[dict[str, float], float, int]], list[str]]:
        min_rms = self._min_rms
        results: list[tuple[dict[str, float], float, int]] = []
        diagnostics: list[str] = []
        for (win, trailing_ms), rms in zip(windows, rms_list, strict=True):
            if min_rms > 0.0 and rms < min_rms:
                results.append((dict(_ZERO_ALARM_SCORES), rms, trailing_ms))
                diagnostics.append("")
                continue
            peak = float(np.max(np.abs(win))) if len(win) else 0.0
            raw_scores = self.infer_window_sync(win)
            alarm_scores = score_yamnet_alarms(raw_scores, rms=rms, peak=peak)
            results.append((alarm_scores, rms, trailing_ms))
            diagnostics.append(format_yamnet_diagnostics(raw_scores, peak=peak))
        return results, diagnostics

    async def process(
        self, stream: YamnetStreamState, samples: np.ndarray
    ) -> list[tuple[dict[str, float], float, int]]:
        """Append float32 samples; return ``[(alarm_scores, rms, trailing_ms), ...]`` per hop."""
        if self._session is None:
            raise RuntimeError("YAMNet audio classifier is not prepared")
        windows = stream.push(samples)
        if not windows:
            stream.last_diagnostics = []
            return []
        rms_list = [
            float(np.sqrt(np.mean(np.square(win, dtype=np.float32)))) for win, _ in windows
        ]
        if self._min_rms > 0.0 and all(r < self._min_rms for r in rms_list):
            results, diagnostics = self._infer_batch_sync(windows, rms_list)
        else:
            results, diagnostics = await asyncio.to_thread(self._infer_batch_sync, windows, rms_list)
        stream.last_diagnostics = diagnostics
        return results

    def _verify_speech_sync(
        self, waveform: np.ndarray, *, threshold: float
    ) -> tuple[bool, float, str]:
        wav = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if len(wav) < YAMNET_WINDOW_SAMPLES:
            wav = np.pad(wav, (YAMNET_WINDOW_SAMPLES - len(wav), 0))
        elif len(wav) > YAMNET_WINDOW_SAMPLES:
            wav = wav[-YAMNET_WINDOW_SAMPLES:]
        peak = float(np.max(np.abs(wav)))
        raw_scores = self.infer_window_sync(wav)
        speech_score = score_yamnet_speech(raw_scores)
        diag = format_yamnet_diagnostics(raw_scores, peak=peak)
        accepted = speech_score >= float(threshold)
        if accepted:
            self.speech_verified += 1
        else:
            self.speech_rejected += 1
        return accepted, speech_score, diag

    async def verify_speech(
        self,
        waveform: np.ndarray,
        *,
        threshold: float = DEFAULT_AUDIO_VAD_YAMNET_THRESHOLD,
    ) -> tuple[bool, float, str]:
        """Verify a Silero VAD speech candidate against YAMNet's AudioSet classes."""
        if self._session is None:
            raise RuntimeError("YAMNet audio classifier is not prepared")
        return await asyncio.to_thread(
            self._verify_speech_sync, waveform, threshold=threshold
        )

    def status(self) -> dict[str, Any]:
        return {
            "model": f"{YAMNET_REPO}@{YAMNET_COMMIT[:12]}",
            "ready": self.ready,
            "windowsInferred": self.windows_inferred,
            "speechVerified": self.speech_verified,
            "speechRejected": self.speech_rejected,
            "lastError": self.last_error,
        }

# Running Keystone on low-end hardware

Settings for a 2-4 core box with 2-8 GB RAM and no discrete GPU (N100 or Celeron mini PC,
Raspberry Pi 4/5). Numbers were measured on a 4-core 2.1 GHz x86 VM with ffmpeg 6.1 and
ONNX Runtime 1.32. An N100 is in the same class; a Pi 4 is several times slower.

## Suggested `config.yaml`

```yaml
embeddings:
  quantization: int8                    # ~1.2 GB less RAM than fp32. Choose before first adoption.
  text_model_idle_unload_seconds: 300   # frees the search text encoder when idle
  threads: 3                            # leave a core for the cameras

aiport:
  detector_variant: yolox_s             # yolox_tiny on a Pi
  detector_threads: 1                   # with 3 or more cameras
  analyze_max_width: 640
  snapshot_max_width: 1280              # 0 drops the second JPEG per frame entirely
  package_enabled: false                # unless you use package detection

vision:
  provider: disabled                    # or point it at another machine; do not run the VLM here
```

`int8` embeddings differ slightly from `fp32`, so switching later mixes two embedding spaces in
Protect's search index. Pick one before the first adoption.

## What each setting buys

| Setting | Effect | Cost |
|---|---|---|
| `aiport.detector_variant` | `yolox_m` (default) takes ~310 ms and 600 ms CPU per frame at 2 threads, `yolox_s` ~105 ms, `yolox_tiny` ~35 ms. RAM: 280 / 146 / 85 MB. With 4 cameras in motion `yolox_m` runs past its 1 s frame budget. | Lower accuracy on small or distant objects. `confidence_threshold` may need lowering for `yolox_tiny`. |
| `aiport.detector_threads: 1` | 25-37% more total throughput when several cameras detect at once. | Slower for a single camera. |
| `aiport.snapshot_max_width` | 1920 makes ffmpeg encode a second full-size JPEG for every sampled frame (2-3% of a core per camera plus RAM). | Lower-resolution thumbnails and face or plate crops. |
| `aiport.detect_fps: 0.5` | Halves detection load. Worth it on a Pi. | Coarser tracking. |
| `embeddings.quantization: int8` | CLIP drops from ~1.6 GB to ~0.4 GB resident. | Slight ranking loss on x86. |
| `faces.detector: scrfd_500m`, `faces.recognizer: w600k_mbf`, `faces.frame_max_side: 1920`, `faces.max_frames: 3` | With faces on, every frame is otherwise decoded at up to 2560 px with up to 42 detector passes per event. | Misses small or distant faces. |
| `stt.model: whisper-tiny` | Less RAM and CPU for transcripts. | Lower transcript quality. |
| `enhance.backend: pillow` | No 340 MB GFPGAN model. | No face restoration. |

Environment equivalents use the `KEYSTONE_` prefix, for example
`KEYSTONE_AIPORT_DETECTOR_VARIANT`, `KEYSTONE_AIPORT_DETECTOR_THREADS` and
`KEYSTONE_EMBEDDINGS_QUANTIZATION`.

## Camera side

- Main stream in H.264 at 1080p or lower. The analyzer decodes the full main stream at its
  full frame rate to sample one frame a second: about 13-15% of a core per 1080p25 camera,
  whether or not anything moves. This is the largest fixed cost per camera (see below).
- Set the camera's I-frame (keyframe) interval to 1 second and turn on
  `aiport.analyze_keyframes_only: true` (`KEYSTONE_AIPORT_ANALYZE_KEYFRAMES_ONLY=true`).
  The analyzer then decodes only keyframes: measured 10.1% -> 1.1% of a core for a
  1080p25 camera, same frames out. With a longer interval it samples less often than
  `detect_fps`.
- Each camera is read over three RTSP sessions (relay, analyzer, audio). Check your camera's
  session limit.

## Intel boxes

On an N100 use the `-intel` image (`docker-compose.intel.yml`) with `/dev/dri` mapped. The
standard image has no Intel VA-API driver, so `ffmpeg_hwaccel: auto` falls back to software
decode without saying much. The dashboard's Acceleration popover shows which decoder each
camera uses.

## Other

- Do not leave a dashboard tab open all day. It polls every 3 seconds and each poll re-reads
  the activity history.
- Run the vision model for captions on another machine, use a hosted API, or disable it.

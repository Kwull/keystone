# Keystone for Home Assistant OS

## Requirements

- Home Assistant OS on 64-bit x86 (`amd64`) or ARM (`aarch64`), and UniFi Protect 7.3 or later.
- Put the Home Assistant OS host and Protect console on the same LAN for automatic discovery. Use a stable IPv4 address for both, such as a DHCP reservation. A VM needs a bridged LAN adapter for discovery.
- For the full feature set, start with 4 CPU cores, 8 GB of RAM and 16 GB of free space on the Home Assistant OS data disk. Actual usage depends on camera activity and your other apps. The image, downloaded models, search database and backups all use that disk. On a smaller host, disable features you do not use. Keystone uses `int8` search models to reduce memory use. The included models run on the CPU unless Keystone finds a [supported Intel GPU](#hardware-acceleration).
- The host needs internet access to download the container image and fetch models as features initialize or are used. Speech-to-Text, face recognition, Enhance Face, plate recognition and AI Port detections add model downloads on top of the search models. Keystone includes PostgreSQL with pgvector.

## Install and adopt

1. In Home Assistant, go to **Settings → Apps → Install app → ⋮ → Repositories** and add `https://github.com/Kwull/keystone`.
2. Select **Keystone → Install**. Open **Configuration**, enter the Protect console's IPv4 address, and review the [feature switches](#feature-switches) before starting. Keep the vision URL blank with the default Ollama provider to skip event descriptions. Save your changes.
3. Start Keystone from **Info** and watch the **Log** tab for startup and model downloads. In **UniFi Protect → UniFi Devices**, find the **AI Key** at your Home Assistant OS host's IP and select **Adopt**. Initial credentials are `ubnt` / `ubnt` if prompted. Protect rotates them during adoption.
4. In Protect, enable **Settings → Intelligence → Basic Understanding** *(Protect 7.3: Basic Object Recognition)* and Smart Detections on the camera you want to search. On Protect 7.4+, **Basic Understanding** bundles Object Indexing, AI Summary, and Speech to Text in one card and can appear **On (All)** right after adoption while AI Summary and Speech to Text are still off underneath — toggle **Basic Understanding** **Off**, then back **On**, and click **Apply Changes** (or switch to **Selected Only** to pick features per camera). Trigger a new smart detection, then search for it with **Find Anything**. The first query may take longer while the text model loads. Older events are outside this initial test because historical indexing is off by default.

To check Keystone's status, select **Open Web UI** on the app's **Info** tab, or turn on **Show in sidebar** there. The dashboard opens inside Home Assistant through Ingress, so it uses your Home Assistant login and also works remotely. It is not published on a LAN port, so `http://<host-ip>:8088` does not open it.

If you use Home Assistant Container, run Keystone separately using [Docker Compose](https://github.com/Kwull/keystone#docker-compose).

## Configuration

| Option | What to enter |
| --- | --- |
| `controller_ip` | Required. Enter Protect's IPv4 address, for example `192.0.2.10`. |
| `vision_provider` | Defaults to `ollama`. Other choices are `openai-compatible`, `openai`, `anthropic`, and `disabled`. |
| `vision_base_url` | Required for Ollama or a compatible server when using descriptions. For Ollama, use its server URL, for example `http://192.0.2.20:11434`. For an OpenAI-compatible server, use its API base, for example `http://192.0.2.20:1234/v1`. Hosted OpenAI and Anthropic use their public endpoints when this is blank. |
| `vision_model` | A vision-capable model served by the endpoint. Ollama defaults to `qwen3.5:9b`. Enter the exact model ID for other providers when enabling descriptions. |
| `vision_api_key` | Required for OpenAI and Anthropic. For an authenticated local endpoint, choose `openai-compatible` and enter its bearer token. |

Run or host the vision model separately and ensure its endpoint is reachable from Home Assistant OS. After saving a vision configuration and restarting Keystone, enable **AI Summary** in **Protect → Settings → Intelligence** (on Protect 7.4+, toggle **Basic Understanding** **Off → On** and click **Apply Changes**, or turn on the **AI Summary** icon under **Selected Only**). Open an event and click the **NeXT AI Summary** icon in the player toolbar to view saved descriptions. Search remains local regardless of which vision provider you choose. Event descriptions send selected frames to the configured vision endpoint.

### Feature switches

All five switches start on. Change them on Keystone's **Configuration** tab, select **Save**, and restart the app to apply your changes. The switches make the features available to Protect. Turning on **AI Port** starts a second discoverable device. Adopt it separately in Protect and choose which cameras to pair with it.

| Switch | Protect setup |
| --- | --- |
| **Speech-to-Text** (`speech_to_text`) | Enable **Settings → Intelligence → Basic Understanding** *(7.4+: toggle Off → On and Apply Changes, or enable the **Speech to Text** icon under **Selected Only**; 7.3: Speech-to-Text)* and turn on **Speech** audio detection for cameras with microphones. |
| **License Plate Recognition** (`license_plate_recognition`) | On G4/G5 cameras, enable **Legacy Camera Enhancement → License Plate Recognition**. For cameras paired to the AI Port, enable **License Plate** smart detection. |
| **Enhance Face** (`enhance_face`) | Select **Enhance** on a face crop in Protect. |
| **Face Recognition** (`face_recognition`) | On G4/G5 cameras, enable **Legacy Camera Enhancement → Face Recognition**. For cameras paired to the AI Port, enable **Face** smart detection. |
| **AI Port** (`ai_port`) | Adopt **AI Port** in **UniFi Devices** at the Home Assistant OS host's IP, pair your ONVIF cameras, then choose their smart detections in Protect. |

### Hardware acceleration

The app can use the Home Assistant OS host's GPU without any configuration. On `amd64`, it builds from Keystone's Intel image. With an Intel GPU such as an N100, Keystone runs supported models with OpenVINO and decodes AI Port video with VA-API. With an AMD GPU, Keystone decodes AI Port video with VA-API and runs the models on the CPU. On `aarch64`, and on hosts without a GPU, everything runs on the CPU.

To check what Keystone uses, open the dashboard and select the badge at the top right, for example **CPU** or **OpenVINO · GPU**. It lists the detected hardware, the provider for each model and the video decode backend. After an update that turns on the GPU, the first start can take longer while OpenVINO compiles the models. Keystone keeps the compiled models in the app's data for later starts.

**Face Recognition model terms.** Keystone downloads pretrained InsightFace weights at runtime. The weights are licensed for non-commercial research only. If your use falls outside those terms, turn off **Face Recognition** before starting the app or obtain the appropriate rights. [InsightFace model license](https://github.com/deepinsight/insightface#license)

## Host ports and troubleshooting

The app shares the Home Assistant OS host's network so Protect can discover it by LAN broadcast and connect back at the same IP. Home Assistant Core and other apps share these host ports. Free any conflicting port or run Keystone on a dedicated LAN IP using a [separate deployment](https://github.com/Kwull/keystone#kubernetes--dedicated-ip-deployments).

| Direction | Port | Purpose |
| --- | --- | --- |
| Protect ↔ Home Assistant OS | `10001/UDP` | LAN discovery |
| Protect → Home Assistant OS | `8080/TCP` | AI Key adoption and management over HTTPS |
| Protect → Home Assistant OS | `5432/TCP` | Find Anything's PostgreSQL connection over TLS, restricted to `controller_ip` |
| Protect → Home Assistant OS | `443/TCP` | AI Port adoption and management over HTTPS, when **AI Port** is on |
| Home Assistant OS → Protect | `7442–7444/TCP` | Protect control, search and media connections |
| Home Assistant OS → Protect | `7550–7551/TCP` | AI Port video ingest, when **AI Port** is on |
| Home Assistant OS → Protect | `7447/TCP` | Restreaming UniFi cameras paired to the AI Port |
| Home Assistant Ingress → Keystone | A free TCP port in `62000–65500` that Supervisor assigns, on `172.30.32.1` | Keystone status dashboard, reachable only through Home Assistant |

Home Assistant's usual web port is `8123/TCP`. If a reverse proxy or another service uses `443/TCP`, turn off **AI Port** in Keystone's configuration and restart the app. The status dashboard listens on Supervisor's internal `172.30.32.1` address, on the port Supervisor assigned, and only answers Home Assistant's Ingress proxy. If Keystone can't read that port from Supervisor, it logs `Dashboard off` and keeps running without the dashboard.

- **The app fails to start:** Open its **Log** tab and check the configuration error or the specific port that failed to bind. A PostgreSQL app listening on `5432/TCP` or a reverse proxy on `8080/TCP` can prevent startup.
- **Protect cannot discover Keystone:** Confirm both hosts share a broadcast domain and UDP `10001` is available. For a routed setup, use Protect's IP adoption with the Home Assistant OS host's IP and allow the connections above. Preserve the Protect console's real source IP for PostgreSQL access.
- **Protect adopts Keystone but Find Anything returns no results:** Check the app log for model download or search connection errors. Confirm the console can reach `5432/TCP`, Basic Understanding (Basic Object Recognition) is enabled, and the camera has generated a new smart detection since adoption.

## Update, back up and verify persistence

Use Home Assistant's app update controls for Keystone. Home Assistant preserves the app's `/data` directory, which includes its configuration, adoption credentials and TLS certificates, bundled search database and downloaded models. Include Keystone in a Home Assistant backup before updating or uninstalling. Home Assistant briefly stops the app while backing it up so the database can be copied consistently.

To check persistence, record an event found by a known query. Restart the app, then repeat the query and confirm the same AI Key is still adopted and the event still appears. Repeat after a Home Assistant app update when a newer version is available.

Report problems in [Keystone's issue tracker](https://github.com/seeARMS/keystone/issues). Keystone is licensed under [Apache 2.0](https://github.com/Kwull/keystone/blob/main/LICENSE).

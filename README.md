# macOS Voiceprint Wake Trigger

**100% Offline macOS Wake-Word Daemon with On-Device Speaker Biometric Lock (ONNX + Swift).**

Trigger any macOS Apple Shortcut or desktop workflow completely hands-free—while guaranteeing that **only your enrolled voice** can unlock it. Powered by dual-engine offline wake-word detection (`sherpa-onnx` KWS + `openWakeWord`), **NVIDIA NeMo `TitaNet-Small`** 192-D speaker verification, and native Swift `AXUIElement` / macOS Menu Bar integration—at **$0 API cost** with **zero audio leaving your Mac**.

![License: MIT](https://img.shields.io/badge/License-MIT-10B981?style=flat-square)
![macOS 13+](https://img.shields.io/badge/macOS-13%2B%20Swift-111827?style=flat-square)
![Python 3.11-3.12](https://img.shields.io/badge/Python-3.11--3.12-3B82F6?style=flat-square)
![ONNX Local](https://img.shields.io/badge/Biometrics-TitaNet--Small%20ONNX-059669?style=flat-square)
![Zero Cloud Egress](https://img.shields.io/badge/Privacy-100%25%20Offline-8B5CF6?style=flat-square)

![macOS Voiceprint Wake Trigger Overview](docs/assets/og-preview.png)

---

## Why This Exists

Always-on voice assistants force an unnecessary trade-off: stream your room microphone to third-party cloud APIs, or live with false triggers whenever someone else speaks or a YouTube video mentions your wake word. **macOS Voiceprint Wake Trigger** solves both completely on-device:

| Metric | Cloud Voice Assistants | macOS Voiceprint Wake Trigger | Impact |
| :--- | :--- | :--- | :--- |
| **Recurring API Cost** | Metered / cloud subscription | **USD 0.00** (100% local ONNX) | **-100% OPEX** |
| **Speaker Access Control** | Triggers on others / videos | **192-D TitaNet Voiceprint Gate** | **Owner-Only Unlock** |
| **Audio Data Privacy** | Cloud microphone egress | **0 bytes leave your Mac** | **GDPR / On-Device Safe** |
| **macOS Native Integration** | External webhooks / wrappers | **Native Swift Menu Bar + `AXUIElement`** | **First-Class macOS Daemon** |

---

## System Architecture

```mermaid
flowchart LR
    A["CoreAudio Mic<br/>16kHz 80ms Chunks"] --> B["Raw Ring Buffer<br/>Clean Unboosted PCM"]
    A --> C["DynamicAGC<br/>Anti-Clip Gain"]
    C --> D["Dual Wake Engines<br/>sherpa-onnx + openWakeWord"]
    D -->|"Wake Hit"| E["Silence Trim + Peak Norm<br/>2.5s Raw Window"]
    B --> E
    E --> F["TitaNet-Small ONNX<br/>192-D Embedding"]
    F --> G["Blended Cosine Gate<br/>0.6 Centroid + 0.4 Max"]
    G -->|"Below Threshold"| H["Reject Speaker"]
    G -->|"Verified Owner"| I["macOS Trigger<br/>Shortcut / Swift AX"]
```

### Key Architectural Decisions
- **Split Audio Paths (Raw vs. AGC):** Feeds `DynamicAGC`-boosted audio to the dual wake-word engines for effortless desk-distance recall, while preserving clean unboosted PCM in a 3-second circular ring buffer for high-accuracy `TitaNet-Small` speaker embeddings.
- **Blended Biometric Verification:** Scores probes with `0.6 * centroid_sim + 0.4 * max_sample_sim` against 5 locally enrolled clips and auto-calibrates your threshold during enrollment.
- **Security Hardened by Default:** Enforces `chmod 600` on `data/voiceprint.npz`, `allow_pickle=False` on NumPy deserialization, TarSlip-safe model archive extraction, `shell=False` subprocess execution, and strict allowlists for system sounds and flags.
- **Native macOS Menu Bar + LaunchAgent:** Compiles a lightweight Swift Menu Bar `.app` (`VoiceTrigger.app`) that handles macOS Microphone & Accessibility permissions cleanly and supervises the Python daemon on login.

Read full Architectural Decision Records in [docs/architecture.md](docs/architecture.md) and privacy/security notes in [docs/benchmarks.md](docs/benchmarks.md).

---

## 1-Command Quickstart

Verify the DSP pipeline (`DynamicAGC`, silence trimming) and **Owner vs. Impostor** 192-D cosine biometric lock immediately—zero microphone or ONNX download required:

```bash
git clone https://github.com/kautsarkarim-cell/macos-voiceprint-wake-trigger.git
cd macos-voiceprint-wake-trigger
bash quickstart.sh --demo
```

For full macOS installation (ONNX models + native Swift Menu Bar app):

```bash
bash quickstart.sh --full
```

---

## Usage on macOS

### 1. Enroll Your Owner Voiceprint (5 Short Local Clips)

```bash
.venv/bin/python -m src.enroll
```

All embeddings are stored exclusively on-device in `data/voiceprint.npz` (`chmod 600`, ignored by `.gitignore`). Test your voice vs. another speaker or YouTube playback:

```bash
.venv/bin/python -m src.enroll --test
```

### 2. Configure Your Trigger Action

Edit `config.json` (scaffolded from `examples/config.example.json`):
- **`shortcut` mode (default):** Runs any macOS Apple Shortcut (`shortcuts run "<shortcut_name>"`).
- **`app` mode:** Uses the compiled Swift `bin/ax_trigger` (`AXUIElement`) to activate `target_app_name`, optionally select a sidebar item (`target_chat`), and press `target_button_match`.
- **`unmute` mode:** Activates `target_app_name` and sends `Option+M`.

### 3. Run the Daemon or Install macOS Menu Bar Auto-Start

```bash
# Run in foreground terminal (supports --dry-run, --list-devices, --no-voiceprint)
.venv/bin/python -m src.listen

# Or install the native macOS Menu Bar app + LaunchAgent auto-start
bash scripts/install_autostart.sh

# Remove Menu Bar app & LaunchAgent anytime
bash scripts/uninstall_autostart.sh
```

---

## Repository Structure

```text
macos-voiceprint-wake-trigger/
├── README.md
├── LICENSE
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
├── quickstart.sh
├── keywords.example.txt
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── dsp.py
│   ├── voiceprint.py
│   ├── download_models.py
│   ├── enroll.py
│   ├── trigger.py
│   └── listen.py
├── macos/
│   ├── ax_trigger.swift
│   └── VoiceTriggerMenuBar.swift
├── scripts/
│   ├── build_app.sh
│   ├── install_autostart.sh
│   └── uninstall_autostart.sh
├── examples/
│   └── config.example.json
├── docs/
│   ├── architecture.md
│   ├── benchmarks.md
│   └── assets/
│       └── og-preview.png
├── tests/
│   └── test_voice_trigger.py
└── .github/
    └── workflows/
        └── ci.yml
```

---

## Running Tests

```bash
python -m unittest discover -s tests -v
```

---

## Author

Architected by **Kautsar** — AI & Automation Systems Architect focusing on local Edge AI (Apple Silicon / ONNX / MLX), production workflow orchestration, and pragmatic full-stack systems.

Licensed under the [MIT License](LICENSE).

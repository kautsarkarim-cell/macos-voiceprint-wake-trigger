# Operational Profile & Privacy Benchmarks

Observed profile running 24/7 on **Apple Silicon macOS (M-series)** with `sherpa-onnx` Zipformer KWS + `openWakeWord` + `NVIDIA NeMo TitaNet-Small` ONNX.

## Cloud Voice Assistants vs. macOS Voiceprint Wake Trigger

| Dimension | Cloud Wake / Voice APIs | macOS Voiceprint Wake Trigger (Local ONNX) | Impact |
| :--- | :--- | :--- | :--- |
| **Recurring API Cost** | Metered per-minute / subscription | **USD 0.00** (100% offline ONNX) | **-100% OPEX** |
| **Microphone Audio Egress** | Streamed to cloud servers | **Zero bytes leave the Mac** | **Strict On-Device Privacy / GDPR** |
| **Unauthorized Voice / Media Rejection** | Often triggers on TV / YouTube / others | **Blocked by 192-D TitaNet Voiceprint Gate** | **Owner-Only Execution** |
| **Verification Latency** | Network RTT + cloud inference | **~80–160 ms local CPU** | **Instant hands-free trigger** |
| **Biometric Storage Security** | Cloud voice profile database | **Local `data/voiceprint.npz` (`chmod 600`, `allow_pickle=False`)** | **Zero third-party biometric exposure** |

## Security & Hardening Guarantees

- **TarSlip Protection:** Model archive extraction (`src/download_models.py`) enforces HTTPS-only URLs, rejects symlinks/hardlinks, validates member containment inside `models/`, and applies Python's `tarfile` `data` filter.
- **Deserialization Safety:** Voiceprint `.npz` loading enforces `allow_pickle=False`, preventing arbitrary code execution via crafted NumPy object arrays.
- **Subprocess Safety:** All macOS integrations (`shortcuts`, `open`, `afplay`, `bin/ax_trigger`) execute with `shell=False`, strict system sound allowlists, and leading-dash flag injection guards.

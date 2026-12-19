# Architecture & Design Decisions

This document captures the signal-processing, biometric verification, and native macOS integration decisions behind **macOS Voiceprint Wake Trigger**.

## System Pipeline

```mermaid
flowchart LR
    A["macOS CoreAudio Mic<br/>16kHz PCM 80ms Chunks"] --> B["Raw Circular Ring Buffer<br/>Clean Unboosted Audio"]
    A --> C["DynamicAGC<br/>Linear Anti-Clip Gain"]
    C --> D["Dual Wake-Word Engines<br/>sherpa-onnx KWS + openWakeWord"]
    D -->|"Wake Hit"| E["Silence Trimmer + Peak Norm<br/>Last 2.5s Raw Window"]
    B --> E
    E --> F["NVIDIA NeMo TitaNet-Small<br/>192-D ONNX Embedding"]
    F --> G["Blended Cosine Gate<br/>0.6 Centroid + 0.4 Max Sample"]
    G -->|"Below Threshold"| H["Reject Speaker<br/>Reset Buffers"]
    G -->|"Verified Owner"| I["Native macOS Trigger<br/>Shortcuts / Swift AXUIElement"]
```

## Architectural Decision Records (ADRs)

### ADR-001: Dual-Engine Wake-Word Detection (sherpa-onnx KWS + openWakeWord)
- **Context:** Single wake-word models frequently miss non-native accents or short single-word triggers ("Jarvis") while over-triggering on distant chatter.
- **Decision:** Run two lightweight offline ONNX engines in parallel on 80ms chunks: `sherpa-onnx` Zipformer KWS (customizable phonetic `keywords.example.txt`) plus `openWakeWord` (`hey_jarvis_v0.1.onnx`).
- **Trade-offs:**
  - *Pros:* Higher recall across natural speaking volumes and accents; 100% local CPU inference.
  - *Cons:* Slightly higher idle RAM (~180–250 MB) compared to a single KWS engine.

### ADR-002: Split Audio Paths (AGC-Boosted Wake Stream vs. Raw Biometric Ring Buffer)
- **Context:** Applying aggressive automatic gain control helps wake-word detection from normal desk distance, but dynamic gain pumping alters spectral dynamics and degrades speaker embedding accuracy.
- **Decision:** Keep unboosted raw int16 PCM in a 3.0-second circular `ring_buffer` exclusively for biometric verification, while feeding `DynamicAGC` (linear ceiling at `0.85` peak) into the wake-word detectors.
- **Trade-offs:** Eliminates AGC distortion during TitaNet embedding extraction without sacrificing desk-distance wake sensitivity.

### ADR-003: Blended Biometric Scoring + Auto-Calibrated Threshold
- **Context:** Comparing a live probe solely against a single centroid can reject slightly rushed or relaxed owner speech; comparing solely against max sample similarity increases impostor risk.
- **Decision:** Enroll 5 varied owner clips (`src/enroll.py`), L2-normalize all 192-D `TitaNet-Small` embeddings, persist with `chmod 600` (`data/voiceprint.npz`, loaded with `allow_pickle=False`), and score probes via `0.6 * centroid_sim + 0.4 * max_sample_sim` against a self-calibrated threshold (`clamp(min_self_sim - 0.14, 0.45, 0.65)`).

### ADR-004: Native Swift Accessibility & Menu Bar Bundle Without Hardcoded Paths
- **Context:** Background macOS LaunchAgents inherit restricted CoreAudio/Accessibility permissions if launched directly via raw Python scripts.
- **Decision:** Package a lightweight native Cocoa Menu Bar app (`macos/VoiceTriggerMenuBar.swift`) that requests macOS Microphone & Accessibility permissions properly and supervises `python -m src.listen`, plus a compiled Swift `AXUIElement` helper (`macos/ax_trigger.swift`). Build-time `plutil` injects `VoiceTriggerProjectDir` into `Info.plist` so zero user paths ever exist in source control.

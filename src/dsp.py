"""Pure-NumPy audio DSP and biometric similarity primitives.

Kept free of OS audio drivers and ONNX runtime imports so all core DSP and
voiceprint math can be unit-tested and demonstrated on any platform.
"""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from src.config import SAMPLE_RATE


def int16_to_float32(audio: np.ndarray) -> np.ndarray:
    """Convert int16 PCM samples to finite normalized float32 in [-1.0, 1.0]."""
    arr = np.asarray(audio)
    if arr.dtype == np.int16:
        return arr.astype(np.float32) / 32768.0
    return np.nan_to_num(arr.astype(np.float32), nan=0.0, posinf=1.0, neginf=-1.0)


def audio_rms(audio: np.ndarray) -> float:
    """Compute root-mean-square energy of an audio clip."""
    f32 = int16_to_float32(audio).reshape(-1)
    if f32.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(f32 * f32) + 1e-12))


def trim_silence(
    audio_f32: np.ndarray,
    sample_rate: int = SAMPLE_RATE,
    frame_ms: int = 20,
    min_energy_ratio: float = 0.08,
    pad_ms: int = 120,
) -> np.ndarray:
    """Trim leading and trailing silence so speaker embeddings focus on voiced speech."""
    if sample_rate <= 0 or frame_ms <= 0 or pad_ms < 0:
        raise ValueError("sample_rate and frame_ms must be > 0, pad_ms must be >= 0")

    arr = int16_to_float32(audio_f32).reshape(-1)
    if arr.size == 0:
        return arr

    frame_len = max(1, int(sample_rate * frame_ms / 1000))
    n_frames = len(arr) // frame_len
    if n_frames < 3:
        return arr

    frames = arr[: n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.max(rms))
    if peak_rms < 1e-4:
        return arr

    threshold = max(peak_rms * min_energy_ratio, 0.005)
    active = np.where(rms >= threshold)[0]
    if active.size == 0:
        return arr

    pad_frames = max(1, pad_ms // frame_ms)
    start_frame = max(0, int(active[0]) - pad_frames)
    end_frame = min(n_frames, int(active[-1]) + 1 + pad_frames)

    trimmed = arr[start_frame * frame_len : end_frame * frame_len]
    min_samples = int(sample_rate * 0.45)
    if trimmed.size < min_samples:
        return arr
    return trimmed


def l2_normalize(vec: np.ndarray) -> np.ndarray:
    """L2-normalize a vector to unit hypersphere length for cosine dot products."""
    arr = np.asarray(vec, dtype=np.float32)
    if not np.all(np.isfinite(arr)):
        return np.zeros_like(arr, dtype=np.float32)
    norm = float(np.linalg.norm(arr))
    if not math.isfinite(norm) or norm <= 1e-12:
        return np.zeros_like(arr, dtype=np.float32)
    return (arr / norm).astype(np.float32)


def score_voiceprint_embedding(
    probe_embedding: np.ndarray,
    centroid: np.ndarray,
    samples: np.ndarray,
    threshold: float = 0.45,
) -> tuple[bool, float, dict[str, Any]]:
    """Compute blended cosine similarity against owner centroid (60%) + closest sample (40%)."""
    if isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold):
        raise ValueError(f"threshold must be finite (got {threshold!r})")
    if not (0.10 <= float(threshold) <= 1.0):
        raise ValueError(f"threshold must be in [0.10, 1.0] (got {threshold})")

    probe_raw = np.asarray(probe_embedding, dtype=np.float32).reshape(-1)
    cent_raw = np.asarray(centroid, dtype=np.float32).reshape(-1)
    if not (np.all(np.isfinite(probe_raw)) and np.all(np.isfinite(cent_raw))):
        raise ValueError("probe_embedding and centroid must contain only finite values")

    emb = l2_normalize(probe_raw)
    norm_centroid = l2_normalize(cent_raw)
    if float(np.linalg.norm(emb)) <= 1e-6 or float(np.linalg.norm(norm_centroid)) <= 1e-6:
        raise ValueError("probe_embedding and centroid must be non-zero vectors")

    sample_mat = np.asarray(samples, dtype=np.float32)
    if sample_mat.ndim == 1:
        sample_mat = sample_mat.reshape(1, -1)
    if sample_mat.ndim != 2 or sample_mat.shape[0] == 0 or sample_mat.shape[1] != emb.shape[0]:
        raise ValueError("samples matrix shape mismatch with probe_embedding")
    if not np.all(np.isfinite(sample_mat)):
        raise ValueError("samples matrix must contain only finite values")

    norm_samples = np.stack([l2_normalize(row) for row in sample_mat], axis=0)

    centroid_sim = float(np.dot(emb, norm_centroid))
    sample_sims = np.dot(norm_samples, emb)
    max_sample_sim = float(np.max(sample_sims))
    blended_score = 0.6 * centroid_sim + 0.4 * max_sample_sim
    is_match = blended_score >= float(threshold)

    return (
        is_match,
        blended_score,
        {
            "centroid_sim": centroid_sim,
            "max_sample_sim": max_sample_sim,
            "blended_score": blended_score,
            "threshold": float(threshold),
        },
    )


def calibrate_threshold(embeddings: list[np.ndarray]) -> tuple[float, float, float]:
    """Auto-calibrate owner verification threshold from enrollment self-consistency."""
    if not embeddings:
        raise ValueError("embeddings list cannot be empty")
    mat = np.stack([l2_normalize(e) for e in embeddings], axis=0)
    centroid = l2_normalize(np.mean(mat, axis=0))
    sims = [float(np.dot(row, centroid)) for row in mat]
    min_sim = min(sims)
    avg_sim = sum(sims) / len(sims)
    recommended = round(max(0.45, min(0.65, min_sim - 0.14)), 2)
    return min_sim, avg_sim, recommended


class DynamicAGC:
    """Smooth linear Automatic Gain Control: boosts quiet speech without clipping shouts."""

    def __init__(self, max_gain: float = 4.0, target_rms: float = 0.09) -> None:
        if isinstance(max_gain, bool) or not isinstance(max_gain, (int, float)) or not math.isfinite(max_gain) or not (0.5 <= max_gain <= 10.0):
            raise ValueError(f"max_gain must be between 0.5 and 10.0 (got {max_gain})")
        if isinstance(target_rms, bool) or not isinstance(target_rms, (int, float)) or not math.isfinite(target_rms) or not (0.01 <= target_rms <= 0.5):
            raise ValueError(f"target_rms must be between 0.01 and 0.5 (got {target_rms})")
        self.max_gain = float(max_gain)
        self.target_rms = float(target_rms)
        self.current_gain = min(2.0, self.max_gain)

    def process(self, chunk_int16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        f32 = int16_to_float32(chunk_int16).reshape(-1)
        rms = float(np.sqrt(np.mean(f32 * f32) + 1e-12))
        peak = float(np.max(np.abs(f32))) if f32.size else 0.0

        # Adapt gain only on active speech to avoid amplifying idle room noise
        if rms > 0.004:
            desired = min(self.max_gain, max(0.7, self.target_rms / rms))
            alpha = 0.35 if desired < self.current_gain else 0.12
            self.current_gain = (1.0 - alpha) * self.current_gain + alpha * desired

        # Linear ceiling guarantees loud shouts never clip into square waves
        effective_gain = self.current_gain
        if peak > 1e-5 and peak * effective_gain > 0.85:
            effective_gain = 0.85 / peak

        boosted_f32 = np.clip(f32 * effective_gain, -0.98, 0.98).astype(np.float32)
        boosted_i16 = np.clip(boosted_f32 * 32767.0, -32768, 32767).astype(np.int16)
        return boosted_f32, boosted_i16

"""Unit, DSP, biometric security, and smoke tests for macOS Voiceprint Wake Trigger."""
from __future__ import annotations

import argparse
import io
import json
import os
import stat
import tarfile
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import config as cfg_mod
from src import download_models as dl_mod
from src import dsp as dsp_mod
from src import enroll as enroll_mod
from src import listen as listen_mod
from src import trigger as trg_mod
from src import voiceprint as vp_mod


class TestVoiceprintWakeTrigger(unittest.TestCase):
    def test_config_validation_blocks_invalid_and_non_finite_values(self) -> None:
        cfg = cfg_mod.VoiceTriggerConfig()
        cfg.validate()

        for field, bad_val in (
            ("wake_threshold", float("nan")),
            ("wake_threshold", 1.5),
            ("voice_threshold", float("inf")),
            ("voice_threshold", 0.01),
            ("mic_gain", 0.1),
            ("cooldown_seconds", -1.0),
            ("trigger_mode", "shell_exec"),
        ):
            bad = cfg_mod.VoiceTriggerConfig(**{field: bad_val})
            with self.assertRaises(ValueError, msg=f"Should reject {field}={bad_val!r}"):
                bad.validate()

        bad_window = cfg_mod.VoiceTriggerConfig(buffer_seconds=2.0, verify_window_seconds=2.5)
        with self.assertRaises(ValueError):
            bad_window.validate()

    def test_example_config_is_valid_and_env_overrides_json(self) -> None:
        loaded = cfg_mod.load_config(cfg_mod.EXAMPLE_CONFIG_PATH)
        loaded.validate()
        self.assertTrue(loaded.require_voiceprint)
        self.assertEqual(loaded.trigger_mode, "shortcut")

        prev = os.environ.get("VOICE_TRIGGER_MODE")
        try:
            os.environ["VOICE_TRIGGER_MODE"] = "app"
            overridden = cfg_mod.load_config(cfg_mod.EXAMPLE_CONFIG_PATH)
            self.assertEqual(overridden.trigger_mode, "app")
        finally:
            if prev is None:
                os.environ.pop("VOICE_TRIGGER_MODE", None)
            else:
                os.environ["VOICE_TRIGGER_MODE"] = prev

    def test_cli_override_validation_blocks_bypass_and_flags(self) -> None:
        base_ns = dict(
            wake_threshold=None,
            voice_threshold=None,
            gain=None,
            cooldown=None,
            mode=None,
            shortcut_name=None,
            app_name=None,
            app_path=None,
            button=None,
            target_chat=None,
        )
        for bad_patch in (
            {"voice_threshold": 0.0},
            {"wake_threshold": float("nan")},
            {"cooldown": -5.0},
            {"gain": 99.0},
            {"shortcut_name": "--evil"},
            {"app_path": "/Applications/../../etc/passwd"},
        ):
            ns = argparse.Namespace(**{**base_ns, **bad_patch})
            with self.assertRaises(ValueError):
                listen_mod.apply_and_validate_cli_overrides(cfg_mod.VoiceTriggerConfig(), ns)

        for bad_dur in (0.0, -1.0, float("nan"), 999.0):
            with self.assertRaises(ValueError):
                enroll_mod.validate_duration(bad_dur)

    def test_dotenv_parsing_does_not_mutate_os_environ(self) -> None:
        key = "VOICE_TRIGGER_TEST_ENV_ONLY"
        prev = os.environ.pop(key, None)
        try:
            with tempfile.TemporaryDirectory() as tmp:
                env_file = Path(tmp) / ".env"
                env_file.write_text(f"# test\nexport {key}='app'\n", encoding="utf-8")
                parsed = cfg_mod.load_dotenv_defaults(env_file)
                self.assertEqual(parsed[key], "app")
                self.assertNotIn(key, os.environ)
        finally:
            if prev is not None:
                os.environ[key] = prev

    def test_dynamic_agc_boosts_quiet_and_prevents_clipping_on_shouts(self) -> None:
        agc = dsp_mod.DynamicAGC(max_gain=4.0)
        t = np.arange(cfg_mod.SAMPLE_RATE, dtype=np.float32) / float(cfg_mod.SAMPLE_RATE)
        quiet = (0.015 * np.sin(2.0 * np.pi * 220.0 * t) * 32767).astype(np.int16)
        loud = (0.95 * np.sin(2.0 * np.pi * 220.0 * t) * 32767).astype(np.int16)

        q_out, _ = agc.process(quiet)
        l_out, _ = agc.process(loud)

        self.assertGreater(float(np.max(np.abs(q_out))), 0.025)
        self.assertLessEqual(float(np.max(np.abs(l_out))), 0.86)

        with self.assertRaises(ValueError):
            dsp_mod.DynamicAGC(max_gain=True)  # type: ignore[arg-type]

    def test_trim_silence_removes_leading_and_trailing_dead_air(self) -> None:
        sr = cfg_mod.SAMPLE_RATE
        speech = 0.25 * np.sin(2.0 * np.pi * 240.0 * np.arange(int(sr * 0.8), dtype=np.float32) / sr)
        padded = np.concatenate([np.zeros(int(sr * 0.7), dtype=np.float32), speech, np.zeros(int(sr * 0.7), dtype=np.float32)])
        trimmed = dsp_mod.trim_silence(padded, sample_rate=sr)
        self.assertLess(len(trimmed), len(padded) * 0.75)
        self.assertGreaterEqual(len(trimmed), int(sr * 0.45))

    def test_biometric_scoring_and_atomic_0600_storage(self) -> None:
        rng = np.random.default_rng(7)
        owner_vec = dsp_mod.l2_normalize(rng.normal(size=192).astype(np.float32))
        enrolled = [
            dsp_mod.l2_normalize(owner_vec + 0.25 * dsp_mod.l2_normalize(rng.normal(size=192).astype(np.float32)))
            for _ in range(5)
        ]
        min_sim, avg_sim, threshold = dsp_mod.calibrate_threshold(enrolled)
        self.assertGreater(avg_sim, 0.85)
        self.assertGreaterEqual(threshold, 0.45)
        self.assertLessEqual(min_sim, 1.0001)

        with tempfile.TemporaryDirectory() as tmp:
            # Test non-.npz extension too (must not append extra .npz or lose 0600 mode)
            profile_path = Path(tmp) / "data" / "owner_profile.bin"
            vp_mod.save_voiceprint_npz(enrolled, profile_path)
            self.assertTrue(profile_path.is_file())
            mode = stat.S_IMODE(profile_path.stat().st_mode)
            self.assertEqual(mode, 0o600, "Saved biometric profile must be chmod 600")

            centroid, samples = vp_mod.load_voiceprint_npz(profile_path)
            owner_probe = dsp_mod.l2_normalize(
                owner_vec + 0.30 * dsp_mod.l2_normalize(rng.normal(size=192).astype(np.float32))
            )
            impostor_probe = dsp_mod.l2_normalize(rng.normal(size=192).astype(np.float32))

            ok_owner, score_owner, _ = dsp_mod.score_voiceprint_embedding(owner_probe, centroid, samples, threshold)
            ok_impostor, score_impostor, _ = dsp_mod.score_voiceprint_embedding(impostor_probe, centroid, samples, threshold)

            self.assertTrue(ok_owner)
            self.assertFalse(ok_impostor)
            self.assertGreater(score_owner, score_impostor + 0.4)

            # Reject zero-threshold bypass and zero/NaN probe vectors
            with self.assertRaises(ValueError):
                dsp_mod.score_voiceprint_embedding(owner_probe, centroid, samples, threshold=0.0)
            with self.assertRaises(ValueError):
                dsp_mod.score_voiceprint_embedding(np.zeros(192, dtype=np.float32), centroid, samples, threshold=0.45)
            nan_probe = owner_probe.copy()
            nan_probe[0] = float("nan")
            with self.assertRaises(ValueError):
                dsp_mod.score_voiceprint_embedding(nan_probe, centroid, samples, threshold=0.45)

    def test_load_voiceprint_rejects_pickled_object_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            evil_npz = Path(tmp) / "evil.npz"
            obj_arr = np.array([{"payload": "untrusted"}], dtype=object)
            np.savez(evil_npz, centroid=obj_arr, samples=obj_arr)
            with self.assertRaises(ValueError):
                vp_mod.load_voiceprint_npz(evil_npz)

    def test_safe_extract_tar_blocks_tarslip_absolute_and_symlinks(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for label, member_name in (("traversal", "../../escaped.txt"), ("absolute", "/tmp/escaped_abs.txt")):
                tar_path = tmp_dir / f"{label}.tar.bz2"
                with tarfile.open(tar_path, "w:bz2") as tf:
                    info = tarfile.TarInfo(name=member_name)
                    payload = b"pwned"
                    info.size = len(payload)
                    tf.addfile(info, io.BytesIO(payload))
                with self.assertRaises(ValueError, msg=f"Should block {label}"):
                    dl_mod.safe_extract_tar(tar_path, tmp_dir / f"out_{label}")

            sym_tar = tmp_dir / "symlink.tar.bz2"
            with tarfile.open(sym_tar, "w:bz2") as tf:
                sinfo = tarfile.TarInfo(name="evil_link")
                sinfo.type = tarfile.SYMTYPE
                sinfo.linkname = "/etc/passwd"
                tf.addfile(sinfo)
            with self.assertRaises(ValueError):
                dl_mod.safe_extract_tar(sym_tar, tmp_dir / "out_sym")

    def test_trigger_security_guards_sound_and_flags(self) -> None:
        self.assertEqual(trg_mod.validate_sound_name("Ping"), "Ping")
        for bad_sound in ("../../etc/passwd", "Ping;rm -rf /", "CustomEvil"):
            with self.assertRaises(ValueError):
                trg_mod.validate_sound_name(bad_sound)
        with self.assertRaises(ValueError):
            trg_mod.trigger_action(mode="shortcut", shortcut_name="--malicious-flag")
        with self.assertRaises(ValueError):
            trg_mod.trigger_action(mode="invalid_mode")

    def test_demo_end_to_end_smoke_test(self) -> None:
        result = vp_mod.run_demo()
        self.assertTrue(result["owner_ok"])
        self.assertFalse(result["impostor_ok"])
        self.assertGreater(result["owner_score"], result["threshold"])
        self.assertLess(result["impostor_score"], result["threshold"])


if __name__ == "__main__":
    unittest.main()

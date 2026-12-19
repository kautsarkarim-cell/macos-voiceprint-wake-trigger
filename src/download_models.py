"""Safe offline ONNX model downloader with HTTPS redirect & TarSlip hardening."""
from __future__ import annotations

import shutil
import sys
import tarfile
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from src.config import KWS_MODEL_DIR_NAME, KWS_MODEL_URL, MODEL_FILES, MODELS_DIR

REQUIRED_KWS_FILES: tuple[str, ...] = (
    "tokens.txt",
    "encoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    "decoder-epoch-12-avg-2-chunk-16-left-64.onnx",
    "joiner-epoch-12-avg-2-chunk-16-left-64.onnx",
)


def _validate_https_url(url: str) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or not parsed.netloc:
        raise ValueError(f"Only HTTPS download URLs are permitted (got {url!r})")


def safe_extract_tar(archive_path: Path, dest_dir: Path) -> None:
    """Safely extract a tar.bz2 archive while blocking TarSlip, absolute paths, symlinks, and special files."""
    dest_resolved = dest_dir.resolve()
    dest_resolved.mkdir(parents=True, exist_ok=True)

    with tarfile.open(archive_path, "r:bz2") as tf:
        for member in tf.getmembers():
            if Path(member.name).is_absolute():
                raise ValueError(f"Refusing absolute path inside model archive: {member.name}")
            if member.issym() or member.islnk():
                raise ValueError(f"Refusing symlink/hardlink inside model archive: {member.name}")
            if not (member.isfile() or member.isdir()):
                raise ValueError(f"Refusing non-regular entry inside model archive: {member.name}")
            target_path = (dest_resolved / member.name).resolve()
            if not target_path.is_relative_to(dest_resolved):
                raise ValueError(f"Path traversal detected in tar archive member: {member.name}")

        if hasattr(tarfile, "data_filter"):
            tf.extractall(dest_resolved, filter="data")
        else:
            tf.extractall(dest_resolved)


def download_file(url: str, dest: Path) -> None:
    import requests  # type: ignore
    from tqdm import tqdm  # type: ignore

    _validate_https_url(url)
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.is_file() and dest.stat().st_size > 10_000:
        print(f"[ok] Cached: {dest.name} ({dest.stat().st_size / 1_048_576:.1f} MB)")
        return

    print(f"[download] Fetching {dest.name} ...")
    tmp = dest.with_suffix(dest.suffix + ".part")
    try:
        with requests.get(url, stream=True, timeout=120) as resp:
            resp.raise_for_status()
            for hop in resp.history:
                _validate_https_url(hop.url)
            _validate_https_url(resp.url)
            total = int(resp.headers.get("content-length", 0))
            with open(tmp, "wb") as fh, tqdm(
                total=total,
                unit="B",
                unit_scale=True,
                unit_divisor=1024,
                desc=dest.name,
                disable=not sys.stdout.isatty(),
            ) as bar:
                for chunk in resp.iter_content(chunk_size=65536):
                    if chunk:
                        fh.write(chunk)
                        bar.update(len(chunk))
        tmp.replace(dest)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    print(f"[ok] Saved: {dest.name} ({dest.stat().st_size / 1_048_576:.1f} MB)")


def ensure_kws_model() -> Path:
    kws_dir = MODELS_DIR / KWS_MODEL_DIR_NAME
    if all((kws_dir / name).is_file() for name in REQUIRED_KWS_FILES):
        print(f"[ok] Cached: {KWS_MODEL_DIR_NAME}/")
        return kws_dir

    archive = MODELS_DIR / f"{KWS_MODEL_DIR_NAME}.tar.bz2"
    download_file(KWS_MODEL_URL, archive)
    print(f"[extract] Extracting {archive.name} safely into staging dir ...")

    staging_root = Path(tempfile.mkdtemp(prefix=".kws_stage_", dir=str(MODELS_DIR)))
    try:
        safe_extract_tar(archive, staging_root)
        staged_dir = staging_root / KWS_MODEL_DIR_NAME
        if not all((staged_dir / name).is_file() for name in REQUIRED_KWS_FILES):
            raise RuntimeError(f"Incomplete KWS model archive after extraction: {archive.name}")
        if kws_dir.exists():
            shutil.rmtree(kws_dir)
        staged_dir.replace(kws_dir)
    finally:
        shutil.rmtree(staging_root, ignore_errors=True)
        archive.unlink(missing_ok=True)

    print(f"[ok] Ready: {kws_dir.name}/")
    return kws_dir


def ensure_models() -> dict[str, Path]:
    paths: dict[str, Path] = {}
    for key, info in MODEL_FILES.items():
        dest = MODELS_DIR / info["filename"]
        download_file(info["url"], dest)
        paths[key] = dest
    paths["kws_dir"] = ensure_kws_model()
    return paths


if __name__ == "__main__":
    ensure_models()
    print("\nAll offline ONNX models are ready.")

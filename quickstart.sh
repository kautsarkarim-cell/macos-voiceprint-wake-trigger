#!/usr/bin/env bash
set -euo pipefail

# macOS Voiceprint Wake Trigger — 1-Command Quickstart
# Usage:
#   bash quickstart.sh --demo   # Zero-download DSP + owner-vs-impostor biometric smoke test
#   bash quickstart.sh --full   # Full offline ONNX stack + macOS Swift Menu Bar build
#   bash quickstart.sh --help   # Show usage

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"

MODE="${1:---demo}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

case "$MODE" in
  -h|--help)
    echo "Usage: bash quickstart.sh [--demo | --full | --help]"
    echo "  --demo  Run zero-download DSP + owner-vs-impostor biometric smoke test (default)"
    echo "  --full  Install full ONNX wake-word + TitaNet stack and build macOS Swift helpers"
    exit 0
    ;;
  --demo|--full)
    ;;
  *)
    echo "Error: Unknown option '$MODE'. Use --demo, --full, or --help." >&2
    exit 2
    ;;
esac

if [[ ! -f ".env" ]]; then
  cp .env.example .env
  echo "[setup] Created .env from .env.example"
fi

if [[ ! -f "config.json" ]]; then
  cp examples/config.example.json config.json
  echo "[setup] Created config.json from examples/config.example.json"
fi

if [[ ! -d ".venv" ]]; then
  echo "[setup] Creating virtual environment in .venv..."
  "$PYTHON_BIN" -m venv .venv
fi

# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip --quiet

if [[ "$MODE" == "--full" ]]; then
  echo "[setup] Installing full offline ONNX stack (requirements.txt)..."
  pip install -r requirements.txt
  python -m src.download_models
  if [[ "$(uname -s)" == "Darwin" ]]; then
    bash scripts/build_app.sh
  fi
  python -m src.voiceprint --demo
  echo ""
  echo "[done] Setup complete. Enroll your voiceprint (5 local samples):"
  echo "       .venv/bin/python -m src.enroll"
  echo "       Then start the daemon: .venv/bin/python -m src.listen"
else
  echo "[setup] Installing lightweight demo dependency (numpy>=1.26,<2.3)..."
  pip install "numpy>=1.26,<2.3" --quiet
  python -m src.voiceprint --demo
  echo ""
  echo "[done] Demo verified. For full macOS wake-word & voiceprint installation, run: bash quickstart.sh --full"
fi

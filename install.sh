#!/usr/bin/env bash
# Set up (or repair) call-recorder: a Python venv in .venv/ with faster-whisper and the MCP
# library (plus the CUDA 12 runtime wheels on machines with an NVIDIA GPU), and a `call`
# command link. On macOS it also builds the audio capture helper. Safe to run again.
#
#   ./install.sh              install, and link `call` into $CALL_RECORDER_BIN_DIR (default ~/.local/bin)
#   ./install.sh --no-link    install only; run ./call from this folder
#   ./install.sh --cpu        never install the CUDA wheels
set -euo pipefail
TOOL_DIR="$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")"
cd "$TOOL_DIR"
LINK=1 CUDA=auto CMD=""
for a in "$@"; do
  case "$a" in
    --no-link) LINK=0 ;;
    --cpu) CUDA=no ;;
    -h|--help) sed -n '2,8p' "$0" | sed 's/^# \{0,1\}//'; exit 0 ;;
    *) echo "install.sh: unknown option $a" >&2; exit 1 ;;
  esac
done
MAC=0; [[ $OSTYPE == darwin* ]] && MAC=1
NEEDED="ffmpeg ffprobe pactl python3 flock setsid"
if ((MAC)); then
  NEEDED="ffmpeg ffprobe python3"
  [[ $(sw_vers -productVersion | cut -d. -f1) -ge 15 ]] || { echo "macOS 15 or newer is needed" >&2; exit 1; }
  for c in $NEEDED; do command -v "$c" >/dev/null || { echo "missing: $c (with Homebrew: brew install ffmpeg python)" >&2; exit 1; }; done
fi
for c in $NEEDED; do command -v "$c" >/dev/null || { echo "missing: $c" >&2; exit 1; }; done
python3 -c 'import sys; sys.exit(sys.version_info < (3, 11))' || { echo "python3 3.11 or newer is needed" >&2; exit 1; }
if ((MAC)); then
  # The compiler comes with Xcode or its Command Line Tools. If the selected one can't run (an
  # Xcode whose license was never accepted), use the Command Line Tools.
  CLT=/Library/Developer/CommandLineTools
  if ! swiftc --version >/dev/null 2>&1 && [[ -x $CLT/usr/bin/swiftc ]]; then export DEVELOPER_DIR=$CLT; fi
  swiftc --version >/dev/null 2>&1 || { echo "no working Swift compiler; install one with: xcode-select --install" >&2; exit 1; }
  echo "Building the audio capture helper..."
  mkdir -p .build
  swiftc -O -swift-version 5 -target "$(uname -m)-apple-macos15.0" macos/main.swift macos/Track.swift \
    -Xlinker -sectcreate -Xlinker __TEXT -Xlinker __info_plist -Xlinker macos/Info.plist -o .build/call-capture.new
  mv -f .build/call-capture.new .build/call-capture
fi
# (Re)create the venv if it is missing or broken (e.g. made without pip).
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  python3 -m venv --clear .venv || { echo "python3 -m venv failed (on Debian/Ubuntu: sudo apt install python3-venv)" >&2; exit 1; }
fi
.venv/bin/python -m pip install -q --upgrade pip
.venv/bin/python -m pip install -q -r requirements.txt
if [[ $CUDA == auto ]] && command -v nvidia-smi >/dev/null && nvidia-smi -L >/dev/null 2>&1; then
  # ctranslate2 is built against CUDA 12 (libcublas.so.12, cuDNN 9); the system CUDA may differ.
  # About 2 GB. Skip with --cpu.
  echo "NVIDIA GPU found: installing NVIDIA's CUDA 12 runtime wheels under NVIDIA's license terms"
  echo "(about 2 GB; ./install.sh --cpu skips them)..."
  .venv/bin/python -m pip install -q -r requirements-cuda.txt
fi
chmod +x call record-call transcribe-call call-view
if ((LINK)); then
  BIN="${CALL_RECORDER_BIN_DIR:-$HOME/.local/bin}"
  mkdir -p "$BIN"
  if [[ -e $BIN/call && ! ( -L $BIN/call && $(readlink -f "$BIN/call") == "$TOOL_DIR/call" ) ]]; then
    echo "Not linking: $BIN/call already exists and is something else. Run $TOOL_DIR/call directly," >&2
    echo "or set CALL_RECORDER_BIN_DIR to another folder on your PATH." >&2
    CMD="$TOOL_DIR/call"
  else
    ln -sfn "$TOOL_DIR/call" "$BIN/call"
    echo "Linked: $BIN/call"
    case ":$PATH:" in *":$BIN:"*) CMD=call ;; *) echo "Note: $BIN is not on your PATH; add it, or run $TOOL_DIR/call"; CMD="$TOOL_DIR/call" ;; esac
  fi
fi
echo "Installed. Run '${CMD:-$TOOL_DIR/call}' for help. MCP server: see README.md."
echo "Whisper models download from Hugging Face on first use (large-v3 is about 3 GB)."

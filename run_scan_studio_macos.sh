#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# macOS launcher for Scan Studio for coolscan

set -euo pipefail
cd "$(dirname "$0")"

PYTHON_BIN=""
if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
elif [[ -x ".venv/bin/python3" ]]; then
    PYTHON_BIN=".venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "[오류] python3를 찾을 수 없습니다. Homebrew 등으로 Python 3.9 이상을 설치해 주세요."
    exit 1
fi

# Ensure Homebrew / MacPorts libusb is discoverable by PyUSB on Apple Silicon & Intel Macs
LIBUSB_DIRS="/opt/homebrew/lib:/usr/local/lib:/opt/local/lib"
BREW_LIBUSB_LIB=""
if command -v brew >/dev/null 2>&1; then
    BREW_LIBUSB_PREFIX="$(brew --prefix libusb 2>/dev/null || true)"
    if [[ -n "$BREW_LIBUSB_PREFIX" && -d "${BREW_LIBUSB_PREFIX}/lib" ]]; then
        BREW_LIBUSB_LIB="${BREW_LIBUSB_PREFIX}/lib"
        LIBUSB_DIRS="${BREW_LIBUSB_LIB}:${LIBUSB_DIRS}"
    fi
fi

if [[ -n "${DYLD_FALLBACK_LIBRARY_PATH:-}" ]]; then
    export DYLD_FALLBACK_LIBRARY_PATH="${LIBUSB_DIRS}:${DYLD_FALLBACK_LIBRARY_PATH}"
else
    export DYLD_FALLBACK_LIBRARY_PATH="${LIBUSB_DIRS}"
fi

FOUND_LIBUSB=0
for candidate in \
    "${BREW_LIBUSB_LIB:+${BREW_LIBUSB_LIB}/libusb-1.0.dylib}" \
    "/opt/homebrew/lib/libusb-1.0.dylib" \
    "/usr/local/lib/libusb-1.0.dylib" \
    "/opt/local/lib/libusb-1.0.dylib"
do
    if [[ -n "$candidate" && -f "$candidate" ]]; then
        FOUND_LIBUSB=1
        break
    fi
done

if [[ "$FOUND_LIBUSB" -eq 0 ]]; then
    echo "[안내] libusb-1.0.dylib를 기본 경로에서 찾지 못했습니다."
    echo "       실제 USB 스캐너(LS-50 / LS-5000) 연결을 위해 'brew install libusb'를 먼저 실행해 주세요."
fi

exec "$PYTHON_BIN" main.py "$@"

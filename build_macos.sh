#!/usr/bin/env bash
# SPDX-License-Identifier: GPL-3.0-or-later
# macOS .app bundle builder for Scan Studio for coolscan

set -euo pipefail
cd "$(dirname "$0")"

# Keep PyInstaller's binary cache inside the local build directory unless overridden.
export PYINSTALLER_CONFIG_DIR="${PYINSTALLER_CONFIG_DIR:-$(pwd)/build/pyinstaller_cache}"

PYTHON_BIN=""
if [[ -x ".venv/bin/python" ]]; then
    PYTHON_BIN=".venv/bin/python"
elif [[ -x ".venv/bin/python3" ]]; then
    PYTHON_BIN=".venv/bin/python3"
elif command -v python3 >/dev/null 2>&1; then
    PYTHON_BIN="$(command -v python3)"
else
    echo "[오류] python3를 찾을 수 없습니다."
    exit 1
fi

if ! "$PYTHON_BIN" -c "import PyInstaller" >/dev/null 2>&1; then
    echo "[오류] PyInstaller가 설치되어 있지 않습니다. '${PYTHON_BIN} -m pip install pyinstaller'를 먼저 실행해 주세요."
    exit 1
fi

APP_VERSION="$("$PYTHON_BIN" -c "import coolscan; print(coolscan.__version__)")"
if [[ -z "$APP_VERSION" ]]; then
    echo "[오류] coolscan.__version__ 을 읽지 못했습니다."
    exit 1
fi

LIBUSB_CANDIDATES=()
if [[ -n "${LIBUSB_DYLIB:-}" ]]; then
    LIBUSB_CANDIDATES+=("${LIBUSB_DYLIB}")
fi
if command -v brew >/dev/null 2>&1; then
    BREW_LIBUSB_PREFIX="$(brew --prefix libusb 2>/dev/null || true)"
    if [[ -n "$BREW_LIBUSB_PREFIX" ]]; then
        LIBUSB_CANDIDATES+=("${BREW_LIBUSB_PREFIX}/lib/libusb-1.0.dylib")
    fi
fi
LIBUSB_CANDIDATES+=(
    "/opt/homebrew/lib/libusb-1.0.dylib"
    "/usr/local/lib/libusb-1.0.dylib"
    "/opt/local/lib/libusb-1.0.dylib"
)

FOUND_LIBUSB=""
for candidate in "${LIBUSB_CANDIDATES[@]}"; do
    if [[ -f "$candidate" ]]; then
        FOUND_LIBUSB="$candidate"
        echo "[빌드] libusb 번들 포함: ${candidate}"
        break
    fi
done

if [[ -n "$FOUND_LIBUSB" ]]; then
    export LIBUSB_DYLIB="$FOUND_LIBUSB"
else
    echo "[경고] libusb-1.0.dylib를 찾지 못했습니다. USB 스캐너용 독립 앱 빌드를 위해 'brew install libusb'를 권장합니다."
fi

SPEC_FILE="ScanStudioForCoolscan.spec"
if [[ -f "$SPEC_FILE" ]]; then
    echo "[빌드] 스펙 파일 사용: ${SPEC_FILE} (v${APP_VERSION})"
    "$PYTHON_BIN" -m PyInstaller --noconfirm --clean "$SPEC_FILE"
else
    LIBUSB_ARGS=()
    if [[ -n "$FOUND_LIBUSB" ]]; then
        LIBUSB_ARGS+=(--add-binary "${FOUND_LIBUSB}:.")
    fi

    DATA_ARGS=(
        --add-data "LICENSE:."
        --add-data "NOTICE:."
        --add-data "THIRD_PARTY_LICENSES.md:."
    )
    if [[ -f "USER_MANUAL.html" ]]; then
        DATA_ARGS+=(--add-data "USER_MANUAL.html:.")
    fi

    "$PYTHON_BIN" -m PyInstaller --noconfirm --clean --windowed --onedir --noupx \
        --name "ScanStudioForCoolscan" \
        --osx-bundle-identifier "io.github.presstheshutter.scanstudioforcoolscan" \
        "${DATA_ARGS[@]}" \
        "${LIBUSB_ARGS[@]}" \
        --hidden-import coolscan.libusb_transport \
        --hidden-import coolscan.usb_transport \
        --hidden-import coolscan.scsi_transport \
        --hidden-import usb \
        --hidden-import usb.core \
        --hidden-import usb.util \
        --hidden-import usb.backend.libusb1 \
        --exclude-module matplotlib \
        --exclude-module scipy \
        --exclude-module pandas \
        --exclude-module sklearn \
        --exclude-module IPython \
        --exclude-module jupyter \
        --exclude-module tkinter \
        --exclude-module _tkinter \
        --exclude-module sympy \
        --exclude-module trimesh \
        --exclude-module onnxruntime \
        --exclude-module fitz \
        --exclude-module pymupdf \
        --exclude-module build123d \
        --exclude-module OCP \
        --exclude-module openpyxl \
        --exclude-module networkx \
        --exclude-module pytest \
        --exclude-module PySide6 \
        --exclude-module PySide2 \
        --exclude-module PyQt6 \
        main.py

    INFO_PLIST="dist/ScanStudioForCoolscan.app/Contents/Info.plist"
    if [[ -f "$INFO_PLIST" && -x "/usr/libexec/PlistBuddy" ]]; then
        /usr/libexec/PlistBuddy -c "Set :CFBundleDisplayName 'Scan Studio for coolscan'" "$INFO_PLIST" 2>/dev/null \
            || /usr/libexec/PlistBuddy -c "Add :CFBundleDisplayName string 'Scan Studio for coolscan'" "$INFO_PLIST"
        /usr/libexec/PlistBuddy -c "Set :CFBundleShortVersionString '${APP_VERSION}'" "$INFO_PLIST" 2>/dev/null \
            || /usr/libexec/PlistBuddy -c "Add :CFBundleShortVersionString string '${APP_VERSION}'" "$INFO_PLIST"
        /usr/libexec/PlistBuddy -c "Set :CFBundleVersion '${APP_VERSION}'" "$INFO_PLIST" 2>/dev/null \
            || /usr/libexec/PlistBuddy -c "Add :CFBundleVersion string '${APP_VERSION}'" "$INFO_PLIST"
        /usr/libexec/PlistBuddy -c "Set :NSHumanReadableCopyright 'Copyright (C) 2026 presstheshutter (GPL-3.0-or-later)'" "$INFO_PLIST" 2>/dev/null \
            || /usr/libexec/PlistBuddy -c "Add :NSHumanReadableCopyright string 'Copyright (C) 2026 presstheshutter (GPL-3.0-or-later)'" "$INFO_PLIST"
        /usr/libexec/PlistBuddy -c "Set :NSPrincipalClass 'NSApplication'" "$INFO_PLIST" 2>/dev/null \
            || /usr/libexec/PlistBuddy -c "Add :NSPrincipalClass string 'NSApplication'" "$INFO_PLIST"
        /usr/libexec/PlistBuddy -c "Set :NSSupportsAutomaticGraphicsSwitching true" "$INFO_PLIST" 2>/dev/null \
            || /usr/libexec/PlistBuddy -c "Add :NSSupportsAutomaticGraphicsSwitching bool true" "$INFO_PLIST"
        /usr/libexec/PlistBuddy -c "Set :LSApplicationCategoryType 'public.app-category.photography'" "$INFO_PLIST" 2>/dev/null \
            || /usr/libexec/PlistBuddy -c "Add :LSApplicationCategoryType string 'public.app-category.photography'" "$INFO_PLIST"
        if command -v codesign >/dev/null 2>&1; then
            codesign --force --deep --sign - "dist/ScanStudioForCoolscan.app"
        fi
    fi
fi

if [[ ! -d "dist/ScanStudioForCoolscan.app" ]]; then
    echo "[오류] dist/ScanStudioForCoolscan.app 번들이 생성되지 않았습니다."
    exit 1
fi

echo ""
echo "빌드 완료 (v${APP_VERSION}): dist/ScanStudioForCoolscan.app"

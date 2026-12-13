# SPDX-License-Identifier: GPL-3.0-or-later
"""Entry point for Scan Studio for coolscan with startup diagnostics & CPU compatibility guards."""
from __future__ import annotations

import ctypes
from datetime import datetime
import faulthandler
import os
from pathlib import Path
import platform
import sys
import tempfile
import traceback
from typing import Optional, TextIO


def _detect_cpu_avx() -> tuple[Optional[bool], Optional[bool]]:
    """Detect AVX (39) and AVX2 (40) support via Win32 IsProcessorFeaturePresent."""
    if sys.platform != "win32":
        return None, None
    try:
        k32 = ctypes.windll.kernel32
        has_avx = bool(k32.IsProcessorFeaturePresent(39))
        has_avx2 = bool(k32.IsProcessorFeaturePresent(40))
        return has_avx, has_avx2
    except Exception:
        return None, None


def _apply_cpu_compat_env(has_avx2: Optional[bool]) -> dict[str, str]:
    """Disable AVX2/FMA3/AVX512 dispatch before importing NumPy/OpenCV on older CPUs."""
    applied: dict[str, str] = {}
    if has_avx2 is False:
        compat_vars = {
            "NPY_DISABLE_CPU_FEATURES": "AVX2,FMA3,AVX512F,AVX512CD,AVX512_SKX",
            "OPENCV_CPU_DISABLE": "AVX2,FMA3,AVX512_SKX",
            "OPENBLAS_CORETYPE": "SANDYBRIDGE",
        }
        for key, val in compat_vars.items():
            os.environ.setdefault(key, val)
            applied[key] = os.environ[key]
    return applied


def _app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent


def _open_diag_log() -> tuple[Path, Optional[TextIO]]:
    candidates: list[Path] = []
    if sys.platform == "darwin" and getattr(sys, "frozen", False):
        candidates.append(Path.home() / "Library" / "Logs" / "ScanStudioForCoolscan" / "startup_diag.log")
    candidates.extend([
        _app_base_dir() / "logs" / "startup_diag.log",
        Path(tempfile.gettempdir()) / "ScanStudioForCoolscan_logs" / "startup_diag.log",
    ])
    for path in candidates:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            fp = open(path, "w", encoding="utf-8", buffering=1)
            return path, fp
        except OSError:
            continue
    return candidates[-1], None


def _log_line(fp: Optional[TextIO], msg: str) -> None:
    if fp is None:
        return
    try:
        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        fp.write(f"[{ts}] {msg}\n")
        fp.flush()
    except Exception:
        pass


def _show_native_error(title: str, message: str) -> None:
    if sys.platform == "win32":
        try:
            ctypes.windll.user32.MessageBoxW(0, message, title, 0x10)
            return
        except Exception:
            pass
    elif sys.platform == "darwin":
        try:
            import subprocess

            safe_msg = message.replace('\\', '\\\\').replace('"', '\\"')
            safe_title = title.replace('\\', '\\\\').replace('"', '\\"')
            subprocess.run(
                [
                    "osascript",
                    "-e",
                    f'display alert "{safe_title}" message "{safe_msg}" as critical',
                ],
                check=False,
                timeout=15,
            )
        except Exception:
            pass
    sys.stderr.write(f"{title}: {message}\n")


def main() -> int:
    log_path, log_fp = _open_diag_log()
    if log_fp is not None:
        try:
            faulthandler.enable(file=log_fp, all_threads=True)
        except Exception:
            pass

    has_avx, has_avx2 = _detect_cpu_avx()
    compat_env = _apply_cpu_compat_env(has_avx2)

    _log_line(log_fp, "=== Scan Studio for coolscan startup_diag ===")
    _log_line(log_fp, f"frozen={getattr(sys, 'frozen', False)} executable={sys.executable}")
    _log_line(log_fp, f"python={sys.version.splitlines()[0]}")
    _log_line(
        log_fp,
        f"os={platform.platform()} machine={platform.machine()} cpus={os.cpu_count()}",
    )
    _log_line(log_fp, f"cpu_features: PF_AVX={has_avx} PF_AVX2={has_avx2}")
    _log_line(log_fp, f"compat_env={compat_env}")

    def _excepthook(exc_type, exc_val, exc_tb) -> None:
        tb_text = "".join(traceback.format_exception(exc_type, exc_val, exc_tb))
        _log_line(log_fp, f"[UNHANDLED EXCEPTION]\n{tb_text}")
        _show_native_error(
            "Scan Studio for coolscan — 실행 오류",
            "예기치 않은 오류가 발생했습니다.\n\n"
            f"오류: {exc_val}\n\n"
            f"진단 로그 파일:\n{log_path}\n\n"
            "위 로그 파일을 전달해 주시면 정확한 원인 확인이 가능합니다.",
        )

    sys.excepthook = _excepthook

    try:
        _log_line(log_fp, "[STEP 1] import numpy")
        import numpy as np

        _log_line(log_fp, f"[STEP 1 OK] numpy={getattr(np, '__version__', '?')}")

        _log_line(log_fp, "[STEP 2] import cv2")
        import cv2

        _log_line(log_fp, f"[STEP 2 OK] cv2={getattr(cv2, '__version__', '?')}")

        _log_line(log_fp, "[STEP 3] import PIL.Image")
        import PIL
        from PIL import Image  # noqa: F401

        _log_line(log_fp, f"[STEP 3 OK] Pillow={getattr(PIL, '__version__', '?')}")

        _log_line(log_fp, "[STEP 4] import PyQt5")
        from PyQt5 import QtCore
        from PyQt5.QtCore import Qt
        from PyQt5.QtWidgets import QApplication

        _log_line(
            log_fp,
            f"[STEP 4 OK] PyQt5={QtCore.PYQT_VERSION_STR} Qt={QtCore.QT_VERSION_STR}",
        )

        _log_line(log_fp, "[STEP 5] import coolscan & CoolscanMainWindow")
        import coolscan
        from coolscan.gui.main_window import CoolscanMainWindow

        _log_line(log_fp, f"[STEP 5 OK] coolscan={coolscan.__version__}")

        _log_line(log_fp, "[STEP 6] QApplication init")
        os.environ.setdefault("QT_AUTO_SCREEN_SCALE_FACTOR", "1")
        QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
        QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)

        app = QApplication(sys.argv)
        app.setApplicationName("Scan Studio for coolscan")
        app.setStyle("Fusion")
        _log_line(log_fp, "[STEP 6 OK] QApplication ready")

        _log_line(log_fp, "[STEP 7] CoolscanMainWindow init & show")
        win = CoolscanMainWindow()
        win.show()
        _log_line(log_fp, "[OK] Main window shown cleanly")

        return app.exec_()
    except SystemExit:
        raise
    except BaseException as exc:
        tb_text = traceback.format_exc()
        _log_line(log_fp, f"[STARTUP FAILED]\n{tb_text}")
        _show_native_error(
            "Scan Studio for coolscan — 시작 실패",
            "프로그램을 시작하는 중 오류가 발생했습니다.\n\n"
            f"오류: {exc}\n\n"
            f"진단 로그 파일:\n{log_path}\n\n"
            "위 로그 파일을 전달해 주시면 정확한 원인을 해결해 드릴 수 있습니다.",
        )
        return 1
    finally:
        if log_fp is not None:
            try:
                log_fp.flush()
                log_fp.close()
            except Exception:
                pass


if __name__ == "__main__":
    raise SystemExit(main())

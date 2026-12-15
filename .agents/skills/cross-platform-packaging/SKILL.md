---
name: cross-platform-packaging
description: >-
  Use this skill when modifying PyInstaller build scripts, GitHub Actions release
  workflows, Python dependencies, frozen-app resource/library loading, or startup
  compatibility guards across Windows (EXE / Portable ZIP) and macOS (.app).
---

# Cross-Platform Packaging (Windows / macOS 빌드·패키징 동기화)

`Scan Studio for coolscan`의 Windows(`--onefile` EXE / `--onedir` Portable ZIP)와 macOS(`--onedir` `.app`) 배포 빌드가 서로 어긋나지 않도록 동기화·검증하는 절차입니다.

## 1. 3곳 빌드 정의 교차 동기화

새 모듈, 데이터 파일, 외부 바이너리, 제외 패키지를 변경할 때 아래 3곳을 함께 대조·수정한다.

1. `build_exe.bat` (Windows 로컬 빌드)
2. `build_macos.sh` (macOS 로컬·CI `.app` 빌드)
3. `.github/workflows/release.yml` (`build-windows` 및 `build-macos` 잡)

확인 항목:
- `--add-data`: `LICENSE`, `NOTICE`, `THIRD_PARTY_LICENSES.md` (포터블/macOS 번들은 `USER_MANUAL.html` 포함 여부 확인)
- `--hidden-import`:
  - 공통: `coolscan.usb_transport`, `coolscan.scsi_transport`
  - macOS/비-Windows: `coolscan.libusb_transport`, `usb`, `usb.core`, `usb.util`, `usb.backend.libusb1`
- `--exclude-module`: `matplotlib`, `scipy`, `pandas`, `sklearn`, `IPython`, `jupyter`, `tkinter`, `_tkinter`, `sympy`, `trimesh`, `onnxruntime`, `fitz`, `pymupdf`, `build123d`, `OCP`, `openpyxl`, `networkx`, `pytest`, `PySide6`, `PySide2`, `PyQt6`
- `requirements.txt`: `opencv-python-headless` 유지, `pyusb; sys_platform != "win32"` 조건부 의존성 유지

## 2. Windows 패키징 필수 점검

- **VC++ 런타임 DLL 동봉**: `msvcp140.dll`, `msvcp140_1.dll`, `vcruntime140.dll`, `vcruntime140_1.dll` 번들 포함 로직 유지
- **PE 버전 메타데이터**: `build_version_info.py --output build/version_info.txt` 출력과 `release.yml`의 `ProductVersion`/`ProductName` 검증 일치
- **구형 CPU 및 무음 종료 가드 (`main.py`)**:
  - `IsProcessorFeaturePresent(40)` 기반 AVX2 미지원 CPU 감지 및 `NPY_DISABLE_CPU_FEATURES`, `OPENCV_CPU_DISABLE`, `OPENBLAS_CORETYPE=SANDYBRIDGE` 설정이 `numpy`/`cv2` 임포트 **이전**에 실행되는지 확인
  - `logs/startup_diag.log` 쓰기 실패 시 `%TEMP%\ScanStudioForCoolscan_logs\startup_diag.log` 폴백 및 `MessageBoxW` 오류 알림 유지
- **줄바꿈 규칙**: `.gitattributes`의 `*.bat text eol=crlf` 규칙에 따라 배치 스크립트 CRLF 유지

## 3. macOS 패키징 필수 점검

- **`libusb-1.0.dylib` 번들링 및 탐색**:
  - `build_macos.sh`에서 `LIBUSB_DYLIB` / `brew --prefix libusb` / `/opt/homebrew/lib` / `/usr/local/lib` / `/opt/local/lib` 탐색 후 `--add-binary` 포함 유지
  - `coolscan/libusb_transport.py`에서 frozen 번들(`sys._MEIPASS`, `Contents/Frameworks`) 및 시스템 경로 탐색 유지
- **로그 및 알림 (`main.py`)**: frozen macOS 실행 시 `~/Library/Logs/ScanStudioForCoolscan/startup_diag.log` 경로 및 `osascript` 알림 유지
- **줄바꿈 및 실행 권한**: `.sh` 스크립트(`build_macos.sh`, `run_scan_studio_macos.sh`)는 LF 줄바꿈과 실행 권한(`+x`) 유지

## 4. 사전 검증 명령

```powershell
python build_version_info.py --output build/version_info.txt
git diff --check
python -m unittest tests/test_panorama.py -v
```

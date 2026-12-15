[한국어](README.md) | **English**

# Scan Studio for coolscan

An independent open-source (`GPL-3.0-or-later`) Python (`PyQt5`) film scanning and development workflow application built to directly control hardware-verified **Nikon Coolscan V ED (`LS-50` · USB)**, **Coolscan 4000 ED (`LS-4000` · FireWire)**, **Super Coolscan 5000 ED (`LS-5000` · USB)**, and **Super Coolscan 9000 ED (`LS-9000` · FireWire)** scanners with **SA-21** and **LS-9000 film holders (`FH-869G` · `FH-869S` · `FH-869GR` · `FH-835S` · `FH-835M`)**.

Without requiring legacy Nikon Scan drivers, it sends standard SCSI CDB and vendor control commands directly over Windows native `usbscan.sys` / `scsiscan.sys` and macOS `PyUSB` + `libusb-1.0` Raw SCSI over USB, referencing the SANE `coolscan3` protocol.

---

## Key Features

- **Continuous Strip / Holder Preview (97 DPI / LS-9000 83 DPI High-Speed Scan) & Auto Frame Alignment:**
  - Automatically detects film insertion in the SA-21 (via TUR polling) and scans the entire 6-frame strip continuously (`scan_kind=0x02`), with model-specific 97 DPI padding decoders (`LS-50` / `LS-5000`), SA-21 self-eject detection during `0xE0/0xB4` teardown, and an optional **`Slot Preview`** (`use_continuous=False`, 7-MUD `0x8F` aligned) workaround.
  - **LS-9000 ED Single-Pass Full-Holder Overview (`83×83 DPI`, ~25 s):** Sweeps the entire usable `FH-869*` window (`53.5 × 202.0 mm`) in a single continuous pass using native `VPD 0xC1 (0x0053)` thumbnail mode (`scan_kind=0x02`, with non-vignetting 3-pass `666×333` fallback). Dynamically calibrates live per-channel 83 DPI hardware gain (`1.0×` / `5.82×`) against the preceding `666×333` AE probe over the exact same physical ROI with zero extra scan time.
  - Trims trailing empty space on the right end of the strip (`y_mm=0` and `px/mm` preserved) and analyzes inter-frame dark boundaries to center frame boxes symmetrically (**Auto Align**, supporting 35mm 6-frame `38.0 mm`, XPan 3-frame `66.5 mm`, medium-format `6×4.5..6×9`, and `P27` 7-frame strips for both negative and slide Dmax borders).
  - Includes strip canvas zoom indicator, frame add/delete, per-model single-pass maximum length guard (`37.84 mm` / `83.67 mm` on LS-9000), and optional leading-edge extension (`hw_y=0` merge) for short-leader strips such as TX-1.
- **Single-Pass & Seamless Panorama High-Resolution Scan (Up to 4000 DPI · 14-bit / 16-bit):**
  - Native hardware resolutions (`400 / 500 / 666 / 800 / 1000 / 1333 / 2000 / 4000 DPI`) and maximum single-pass area (`5959 × 3946 px` / `37.84 × 25.06 mm` for 35mm, **`56.9 × 83.7 mm` for LS-9000 medium format**). Supports **`LS-5000` / `LS-9000` native 16-bit** output and `LS-50` / `LS-4000` 14-bit output.
  - **LS-9000 Holder & Format Presets:** Auto-detects mounted holders via VPD `0x10..0x1F` with one-click layouts for medium format 120/220 (`6×4.5` 4-cut, `6×6` 3-cut, `6×7`/`6×8`/`6×9` 2-cut, **Hasselblad `P27` 56×24 7-cut**), `FH-835S` (35mm dual-row 12-cut), and `FH-835M` (35mm 5-slide).
  - **Seamless Panorama Mode (`XPan 65mm` · LS-9000 Medium-Format `612` 2-tile / `617` 3-tile):** Automatically splits wide frames beyond the single-pass limit into overlapping tiles (on LS-9000, caps `Tile 1 <= 74 mm` and `Tile 2..N <= 63 mm` to prevent Zone 1/2 optical vignetting, with fast square `333 DPI` preview), registers them via 2D cross-correlation, blends seams (`coolscan/panorama.py`), and detects/handles frozen scanlines (`detect_frozen_scanlines`) for seamless 16-bit RGB+IR stitching.
  - Multi-line chunked `READ(0x28)` transfers with immediate cancellation and `0x05/2C/00` recovery via Windows USB `IOCTL_CANCEL_IO`, FireWire `FILE_FLAG_OVERLAPPED` + `CancelIoEx`, and macOS `libusb` cooperative cancellation.
- **SA-21 Slot Boundary Safety & Auto Y-Offset Calibration:**
  - Unified `SET BOUNDARY (0x2A/0x88)` 6-slot layout (`6000 MUD` units) and `0x8F` frame feed table across `LS-50`, `LS-4000`, and `LS-5000`, including automatic `0x02/04/02` init/eject recovery.
  - **Auto Y-Offset Calibration (enabled by default):** Measures and compensates strip insertion offset (mm) right after strip preview using low-res cross-correlation probes (`400 DPI` on `LS-5000`, `200 DPI` on `LS-50`/`LS-4000`) and per-model overview line pitch.
  - Supports per-model manual `Y-offset (mm)` fine-tuning and unsaved 400 DPI 1-pass quick frame framing previews.
- **Hardware Autofocus (AF), Auto Exposure (AE) & Multisampling:**
  - Frame-center optical autofocus (`0xE0/0xA0` + `0xC1`, with Zone 0 clamping on LS-9000) and center-30% RGB auto exposure (`scan_kind=0x40`, plus `666×333` linear probe AE on LS-9000).
  - `1x / 2x / 4x / 8x / 16x` multisampling with memory-efficient `uint32` accumulation on **Coolscan 4000 ED (`LS-4000`)**, **Super Coolscan 5000 ED (`LS-5000`)**, and **Super Coolscan 9000 ED (`LS-9000`)**.
- **Noritsu-Style Per-Frame CMY·D & Strip Color/Exposure Lock:**
  - Bidirectional sync between Tab 2's 3×3 Noritsu CMY·D keypad (with `1–9` / `Shift+1–9` / `2` shortcuts) and Tab 1's compact per-frame CMY·D/rotation bar, with real-time thumbnail overlays and double-click to jump to Tab 2.
  - **Strip Color & Exposure Lock (`Tab 1 / Tab 2` synced):** Lock film base, density, white balance (`locked_calibration`), and hardware RGB AE across quick previews, scans, IR density paths (`density_f32`), and batch exports — or unlock for per-frame auto calibration.
- **IR v3 Infrared Dust & Scratch Restoration:**
  - Simultaneously captures the infrared channel (Window ID 9) on color films, using multi-angle directional ridge detection, dual-path hysteresis, C-41 crosstalk compensation, `64×64` sub-tile Telea inpainting, and locally correlated grain synthesis (automatically bypassed for silver B&W film).
  - Includes sensitivity-independent IR analysis caching and optional diagnostic `Raw RGB+IR 16-bit` dump (`raw_ir_dump`).
- **Real-Time Film Development (Tab 2) & Background Batch Export:**
  - Color Negative (C-41), B&W Negative, and Slide (Positive) pipelines with exposure, contrast, shadow/highlight clip, temperature, tint, saturation, sharpness, rotate/flip, live histogram, and automatic unexposed border trimming (`>4%`, up to `12%`) in tone statistics ROI for consistent strip tone curves.
  - Asynchronous `1400px` preview worker (`Result / Raw Negative / IR Dust Mask`, 100% view, original comparison, pixel coordinate readout) and decoupled FIFO `ExportWorker` for `16-bit TIFF` / `JPEG (1–100%)` with automatic sequential filename numbering based on successful scans.
- **Built-In Simulation Mode:**
  - Virtual scanner mode for testing strip previews, Y-offset calibration, multisampling, development, and batch export without physical scanner hardware.

---

## Verified Hardware & Adapters

- **Verified Scanners:**
  - **Coolscan V ED** (`LS-50`, USB — Windows / macOS)
  - **Coolscan 4000 ED** (`LS-4000`, FireWire / IEEE 1394 — Windows)
  - **Super Coolscan 5000 ED** (`LS-5000`, USB — macOS / Windows)
  - **Super Coolscan 9000 ED** (`LS-9000`, FireWire / IEEE 1394 — Windows, shares `scsiscan.sys`)
- **Interfaces:**
  - **Windows:** FireWire / IEEE 1394 (`scsiscan.sys` SBP-2 Raw SCSI — compatible with existing SilverFast 9 `scsiscan.sys` driver setup without replacement; avoid simultaneous execution) and USB (`usbscan.sys` bulk/packet Raw SCSI)
  - **macOS:** USB (`PyUSB` + `libusb-1.0` Raw SCSI over USB)
- **Film Adapters & Holders:**
  - **35mm Adapter:** **SA-21** (35mm automatic strip feeder, 2–6 frames / XPan 2–3 frames)
  - **LS-9000 Holders (`SL-1` Motorized Tray):** **FH-869G** / **FH-869S** / **FH-869GR** (120/220 medium-format strips — 6×4.5 to 6×9, P27 7-cut, 612/617 panoramas), **FH-835S** (35mm 12-cut strip), **FH-835M** (35mm 5-slide mount)

---

## Downloads (No Python Installation Required)

- **Download:** [GitHub Releases (Latest)](https://github.com/presstheshutter/scan-studio-for-coolscan/releases/latest)
  - **Windows Portable ZIP (Recommended):** `ScanStudioForCoolscan_v1.1.3_win64_portable.zip` (extract and run — faster startup, fewer antivirus false positives, includes `USER_MANUAL.html`)
  - **Windows Single Executable:** `ScanStudioForCoolscan_v1.1.3.exe` (standalone `--onefile`)
  - **macOS Apple Silicon (M1–M4):** `ScanStudioForCoolscan_v1.1.3_macos_arm64.zip` (extract and run `ScanStudioForCoolscan.app`, bundles `libusb-1.0.dylib`; Intel Macs should run from source via `./run_scan_studio_macos.sh`)
- **Integrity Check:** Verify hashes with the accompanying `.sha256` files.
- **Windows SmartScreen / Antivirus & macOS Gatekeeper Notes:**
  - **Windows:** Unsigned open-source binaries may trigger Windows SmartScreen (**More info → Run anyway**) or false positives in some antivirus tools (e.g., AhnLab V3, Windows Defender). If blocked, use the **Portable ZIP (`_win64_portable.zip`)**, add the extracted folder to your antivirus exclusion list, and check **Unblock** in file Properties if present.
  - **macOS:** Because the `.app` is not Apple-notarized, Gatekeeper may warn on first launch. Move it to `/Applications` and run:
    ```bash
    xattr -cr /Applications/ScanStudioForCoolscan.app
    ```
- **Startup Diagnostics:** If the app fails to start, check `logs/startup_diag.log` next to the executable (or `%TEMP%\ScanStudioForCoolscan_logs\startup_diag.log`).

---

## Running & Building from Source

### Windows

```bash
pip install -r requirements.txt
python main.py
```

- Quick launch: `run_scan_studio.bat`
- Build Windows `.exe`: `build_exe.bat`

### macOS (USB Scanners: `LS-5000` / `LS-50`)

```bash
brew install libusb
pip install -r requirements.txt
./run_scan_studio_macos.sh
```

- Build standalone `.app` bundle: `./build_macos.sh` → `dist/ScanStudioForCoolscan.app`

> **Note:** Currently, the application UI and [USER_MANUAL.html](USER_MANUAL.html) are primarily in Korean, while hardware/protocol labels and error diagnostics include English identifiers.

---

## Support & Maintenance Policy

- **Free First, Voluntary Tip Only If It Works for You:**
  - Every release on [GitHub Releases](https://github.com/presstheshutter/scan-studio-for-coolscan/releases/latest) is **100% free** under `GPL-3.0-or-later`.
  - Please test it on your own scanner and OS first. If it saves your workflow or brings your Coolscan back to life, voluntary tips ("Buy me a roll of film") are warmly appreciated on [Ko-fi (`ko-fi.com/presstheshutter`)](https://ko-fi.com/presstheshutter).
- **AS-IS & Spare-Time Maintenance:**
  - This is a solo hobby open-source project maintained in spare time alongside a day job. It is provided **AS-IS** without warranty, feature ETAs, or guaranteed 1:1 technical support (SLA).
  - Please report reproducible bugs via [GitHub Issues](https://github.com/presstheshutter/scan-studio-for-coolscan/issues) (rather than email or DM) with your scanner model, OS, and `logs/startup_diag.log` or `logs/scan_debug.log`.

---

## License & Copyright

- Copyright (C) 2026 **presstheshutter**
- Licensed under the **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)**.
- See [LICENSE](LICENSE), [NOTICE](NOTICE), and [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) for full license texts and third-party attributions.

---

## Independent Project & Trademark Disclaimer

This software is an independent open-source project and is not affiliated with, endorsed by, sponsored by, or supported by any scanner manufacturer. Product and model designations (`Coolscan V ED`, `LS-50`, `Coolscan 4000 ED`, `LS-4000`, `Super Coolscan 5000 ED`, `LS-5000`, `Super Coolscan 9000 ED`, `LS-9000`, `SA-21`, `FH-869G`, `FH-869S`, `FH-835S`, `FH-835M`, etc.) are trademarks or product identifiers of their respective owners and are used solely to identify hardware compatibility.

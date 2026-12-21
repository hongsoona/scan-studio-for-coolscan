[한국어](README.md) | **English**

# Scan Studio for coolscan

An independent open-source (`GPL-3.0-or-later`) Python (`PyQt5`) film scanning and development workflow application built to directly control hardware-verified **Nikon Coolscan V ED (`LS-50` · USB)**, **Coolscan 4000 ED (`LS-4000` · FireWire)**, **Super Coolscan 5000 ED (`LS-5000` · USB)**, and **Super Coolscan 9000 ED (`LS-9000` · FireWire)** scanners with **SA-21**, **MA-21**, and **LS-9000 film holders (`FH-869G` · `FH-869S` · `FH-869GR` · `FH-835S` · `FH-835M`)**.

Without requiring legacy Nikon Scan software or TWAIN layers, it sends standard SCSI CDB and vendor control commands directly over Windows standard kernel drivers (`usbscan.sys` / `scsiscan.sys`) and macOS `PyUSB` + `libusb-1.0` Raw SCSI over USB, referencing the SANE `coolscan3` protocol.

---

## Key Features

- **Continuous Strip / Holder Preview (97 DPI / LS-9000 83 DPI High-Speed Scan) & Auto Frame Alignment:**
  - Automatically detects film insertion in the SA-21 (via TUR polling) and scans the entire 6-frame strip continuously (`scan_kind=0x02`), with model-specific 97 DPI padding decoders (`LS-50` / `LS-5000`), SA-21 self-eject detection during `0xE0/0xB4` teardown, and an optional **`Slot Preview`** (`use_continuous=False`, 7-MUD `0x8F` aligned) workaround.
  - **LS-9000 ED Single-Pass Full-Holder Overview (`83×83 DPI`, ~25 s):** Sweeps the entire usable `FH-869*` window (`53.5 × 202.0 mm`) or `FH-835M` 5-slide span (`37.5 × 255.0 mm`, centered CCD X origin) in a single continuous pass using native `VPD 0xC1 (0x0053)` thumbnail mode (`scan_kind=0x02`, with non-vignetting 3-pass `666×333` fallback). Automatically refreshes VPD adapter state, UI badge, and framing bounds on holder swaps (`FH-835M ↔ FH-869*`) so overview and frame preview borders match accurately, and dynamically calibrates live per-channel 83 DPI hardware gain (`1.0×` / `5.82×`) against the preceding `666×333` probe over the exact same physical ROI with zero extra scan time.
  - Tightly trims trailing empty space on the right end of the strip (continuous 97 DPI `+4` lines and `1.5 mm` padding / `< 3.0 mm` safety guard while preserving `y_mm=0` and `px/mm`) and analyzes inter-frame dark boundaries to center frame boxes symmetrically (**Auto Align**, supporting 35mm 6-frame `38.0 mm`, XPan 3-frame `66.5 mm`, medium-format `6×4.5..6×9`, and `P27` 7-frame strips for both negative and slide Dmax borders).
  - **MA-21 Slide Mount Adapter Auto Mode:** Automatically switches to single-slide mode when `MA-21` is detected (`37.84 × 25.06 mm` overview with a centered `36.0 × 24.0 mm` initial frame), bypasses `0x88`/`0x8F` strip transport tables, hides eject controls for manual unloading, and disables strip-only options (Auto Y-Cal, Leading-Edge Extension, Panorama, Slot Preview, Strip Color/Exposure Lock) while preserving saved user preferences.
  - Includes strip canvas zoom indicator, frame add/delete, per-model single-pass maximum length guard (`37.84 mm` / `83.67 mm` on LS-9000), and optional leading-edge extension (`hw_y=0` merge) for short-leader strips such as TX-1.
- **Single-Pass & Seamless Panorama High-Resolution Scan (Up to 4000 DPI · 14-bit / 16-bit):**
  - Native hardware resolutions (`400 / 500 / 666 / 800 / 1000 / 1333 / 2000 / 4000 DPI`) and maximum single-pass area (`5959 × 3946 px` / `37.84 × 25.06 mm` for 35mm, **`56.9 × 83.7 mm` for LS-9000 medium format**). Supports **`LS-5000` / `LS-9000` native 16-bit** output and `LS-50` / `LS-4000` 14-bit output.
  - **LS-5000 ED 4000 DPI 2-Line Simultaneous CCD Fast Scan (`Fast (2-Line CCD)` / `Normal (1-Line)`):** Accelerates `LS-5000` 4000 DPI scans via simultaneous 2-line CCD readout (`coolscan/ls5000_twoline.py`, `w[44]=0x40`, `0x09/0x80` → `DTC=0x87` cooperation record parsing, deinterleaving, and 100% preserved exposures), while strictly keeping `1-Line` (`0x02`) on `LS-50`, `LS-4000`, and lower DPIs.
  - **LS-9000 ED Native 3-Line Simultaneous CCD Scan (`CCD Mode: Standard (3-Line)` / `Super Fine (1-Line)`):** Accelerates `LS-9000` optical-divisor scans (`4000 / 2000 / 1333 / 1000 / 666 DPI`, excluding IT8 targets) using physical 3-line simultaneous CCD readout (`coolscan/ls9000_threeline.py`, `w[44]=0x40`, 36-MUD band height alignment, full optical-width `pitch` box-averaging, up to 6-stage `0x09/80/XX` cooperation handshake, 100% preserved exposures) plus closed-loop IQM 3-CCD gain flattening (`±1.5%` clamp, preserving vertical gradients), achieving up to ~2.4× faster 2000 DPI RGB+IR scans and sharper `666×666 DPI` 3-line single-cut previews.
  - **LS-9000 Holder & Format Presets:** Auto-detects mounted holders via VPD `0x10..0x1F` with one-click layouts for medium format 120/220 (`6×4.5` 4-cut, `6×6` 3-cut, `6×7`/`6×8`/`6×9` 2-cut, **Hasselblad `P27` 56×24 7-cut**), `FH-835S` (35mm dual-row 12-cut), and `FH-835M` (35mm 5-slide).
  - **Seamless Panorama Mode (`XPan 65mm` · LS-9000 Medium-Format `612` 2-tile / `617` 3-tile):** Guarantees single-pass `6×9 (83.5 mm <= 83.67 mm)` on LS-9000 and splits wider frames into equal-overlap tiles (`plan_ls9000_panorama_tiles_mm`: `Tile 1 <= 74 mm` and `Tile 2..N <= 63 mm` to avoid Zone 1/2 optical vignetting, exact `2T` for `612` and `3T` for `617`, preserving selected medium-format cut length/pitch during Auto Align), then registers via 2D cross-correlation, blends seams (`coolscan/panorama.py`), and detects frozen scanlines (`detect_frozen_scanlines`) for seamless 16-bit RGB+IR stitching.
  - Multi-line chunked `READ(0x28)` transfers with immediate cancellation and `0x05/2C/00` recovery via Windows USB `IOCTL_CANCEL_IO`, FireWire `FILE_FLAG_OVERLAPPED` + `CancelIoEx`, and macOS `libusb` cooperative cancellation.
- **SA-21 Slot Boundary Safety & Auto Y-Offset Calibration:**
  - Unified `SET BOUNDARY (0x2A/0x88)` 6-slot layout (`6000 MUD` units) and `0x8F` frame feed table across `LS-50`, `LS-4000`, and `LS-5000`, including automatic `0x02/04/02` init/eject recovery, plus `LS-5000 + SA-21` Slot-6 boundary capping (`LS5000_MAX_BASE_MUD = 854`) and end-roller drift correction (`-0.52 mm`).
  - **Auto Y-Offset Calibration (enabled by default):** Measures and compensates strip insertion offset (mm) right after strip preview using low-res cross-correlation probes (`400 DPI` on `LS-5000`, `200 DPI` on `LS-50`/`LS-4000`) and per-model overview line pitch.
  - Supports per-model manual `Y-offset (mm)` fine-tuning and unsaved 400 DPI 1-pass quick frame framing previews.
- **Hardware Autofocus (AF), Auto Exposure (AE), Multisampling & Dual Exposure (2-Pass HDR):**
  - Frame-center optical autofocus (`0xE0/0xA0` + `0xC1`, with Zone 0 clamping on LS-9000 and **3-mode AF: `Off` / `Once per Holder` / `Every Cut` + `Refocus` button** to reuse focus across cuts in the same holder) and center-30% RGB auto exposure (`scan_kind=0x40`, plus `666×333` linear probe AE on LS-9000).
  - `1x / 2x / 4x / 8x / 16x` multisampling with memory-efficient `uint32` accumulation on **Coolscan 4000 ED (`LS-4000`)**, **Super Coolscan 5000 ED (`LS-5000`)**, and **Super Coolscan 9000 ED (`LS-9000`)**.
  - **Dual Exposure (2-Pass HDR):** Model- and adapter-independent 2-pass HDR pipeline (`coolscan/hdr_exposure.py`) that captures a base exposure pass (Pass 1, with IR) followed by a `+1.5 EV` or `+2.0 EV` boosted pass (Pass 2, sharing Pass 1's IR channel, with hardware-verified `4,000,000` linear ceiling on LS-9000), performs sub-pixel alignment and **per-channel cosine-taper** linear 16-bit merge (preserving Green/Blue Pass-2 SNR even where C-41 orange-mask Red saturates early), automatically restores the base hardware exposure after Pass 2, and mutually locks multisampling to `1x` across the UI, worker, and scanner backend while enabled. Slide mode uses hardware-calibrated neutral fixed reference exposures (`SLIDE_FIXED_EXPOSURES` / `LS9000_SLIDE_FIXED_EXPOSURES`) consistently across overviews, IT8 calibration, and slide scans.
- **Built-In Pure-Python IT8.7/1 Calibration & 3D cLUT ICC Color Management:**
  - Zero external binaries (`coolscan/it8_calibration.py`, `coolscan/gui/it8_dialog.py`) — complete in-app calibration and dual-mode **`17×17×17` `A2B0` (`mft2`) 3D cLUT + Matrix+Shaper ICC v2.4** profile generation/application (Cholesky-regularized 3D Gaussian RBF residuals in perceptual space) for **SilverFast Standard & Advanced IT8.7/1** targets.
  - **ISO 12641 Precision Geometry:** Automatic 90° CW rotation for portrait targets (`height > width`, e.g. `FH-835M`), auto/manual 4-corner alignment (`A01·A22·L22·L01`) with overhanging 24-step gray wedge (`GS0..GS23`) and live gap adjustment, automatic target barcode/code detection, official SilverFast reference lookup/download (`https://www.silverfast.com/it8calibration/en.html`), and local `.txt`/`.it8` reference loading.
  - Reports **ΔE2000** accuracy metrics on profile creation and applies 6-simplex **tetrahedral 3D interpolation** (`mft2`/`mft1` `XYZ`/`Lab` PCS and pure Matrix+Shaper compatibility), Bradford `wtpt → D50` chromatic adaptation for external profiles, **Adobe-style Black Point Compensation (BPC)**, and **luminance-preserving soft gamut clipping** to `sRGB`, `AdobeRGB`, or `Display P3` with ICC profile embedding in `16-bit TIFF` and `JPEG` exports.
- **Noritsu-Style Per-Frame CMY·D & Strip Color/Exposure Lock:**
  - Bidirectional sync between Tab 2's 3×3 Noritsu CMY·D keypad (with `1–9` / `Shift+1–9` / `2` shortcuts) and Tab 1's compact per-frame CMY·D/rotation bar, with real-time thumbnail overlays and double-click to jump to Tab 2.
  - **Strip Color & Exposure Lock (`Tab 1 / Tab 2` synced), Roll-Level Lock Persistence & Slide/Exposure Controls:** Lock film base, density, white balance (`locked_calibration`), and hardware RGB AE across quick previews, scans, IR density paths (`density_f32`), and batch exports (automatically disabling `Per-Frame Auto AE` while locked and restoring the user's prior state on unlock). Enable the session-only **`Keep Current Lock Settings`** option to preserve the locked calibration, hardware exposures, and Spectral base RGB across film eject and subsequent strips in the same roll (auto-resets on app exit, disabled on `MA-21`, with automatic ratio compensation when frame exposures differ by `>= 3%`). When unlocked, each cut calibrates independently with optional default-off `Per-Frame Auto AE`, dynamic slide/positive UI labels with beginner tooltips, and optional default-off `Slide Auto Levels` (automatically disabled when an IT8 ICC profile is active).
- **IR v3 Infrared Dust & Scratch Restoration:**
  - Simultaneously captures the infrared channel (Window ID 9) on color films, using multi-angle directional ridge detection, dual-path hysteresis, C-41 crosstalk compensation, `64×64` sub-tile Telea inpainting, and locally correlated grain synthesis (automatically bypassed for silver B&W film).
  - Includes sensitivity-independent IR analysis caching and optional diagnostic `Raw RGB+IR 16-bit` dump (`raw_ir_dump`).
- **Real-Time Film Development (Tab 2) & Background Batch Export:**
  - Color Negative (C-41), B&W Negative, and Slide (Positive) pipelines with exposure, contrast, shadow/highlight clip, temperature, tint, saturation (unified `1.00` default across film types, preserving C-41's internal `0.92` damping), sharpness, rotate/flip, live histogram, Tab 2 `Reset Sliders` (sliders only) vs. film-type-preserving `Reset Adjustments`, active ICC metadata readout, and automatic unexposed border trimming (`>4%`, up to `12%`) in tone statistics ROI for consistent strip tone curves.
  - **Spectral LED Negative Development Engine (`coolscan/spectral.py`) & Commercial Lab Look Presets (`coolscan/lab_look.py`, C-41 Color Negative):** Selectable alongside `Classic`, using analog-gain-invariant optical density (`ΔD`) and narrowband RGB LED × C-41 dye `3×3` matrix unmixing with 3 stock presets (`Generic C-41`, `Portrait Neutral`, `Cool Daylight`), `unmix_strength` / `preflash` / `print_gamma_rgb` controls, condition-number `κ₂` & cut-ROI highlight clipping (`> 0.1%`) diagnostics, per-cut Tab 2 eyedropper sampling (10%-trimmed circular mean), and strip-locked overview eyedropper sampling (auto-hides/restores cut boxes while picking). Commercial minilab looks (**`Noritsu` / `Frontier` / `Kodak`**, `0–100%` strength, default `75%`, pure-black `0.0 → 0.0` pinned) apply to both `Classic` and `Spectral` C-41 outputs while strictly bypassing B&W, Slide, and Linear Raw TIFF.
  - Asynchronous `1400px` preview worker (`Result / Raw Negative / IR Dust Mask`, 100% view, original comparison, pixel coordinate readout) and decoupled FIFO `ExportWorker` for `16-bit TIFF` / `JPEG (1–100%)` with automatic sequential filename numbering based on successful scans.
  - **`16-bit Linear Raw TIFF` Export for External Film Processors (Negative Lab Pro / Darktable Negadoctor / ColorPerfect, etc.):** Supports `linear_tif` (`<stem>_linear.tif` only, skipping internal development) and `linear_both` (`<stem>_linear.tif` + developed confirmation `<stem>.jpg`). Preserves Gamma 1.0 uncompressed 16-bit RGB TIFF with DPI metadata and zero inversion, gamma/tone, WB, sharpening, or ICC embedding on `_linear.tif` (confirmation `.jpg` in `linear_both` retains existing ICC embedding). Applies rotation/horizontal flip consistently with preview, and when IR dust removal is enabled on color negative or slide film, repairs dust/scratches in linear 16-bit space while keeping all non-dust pixels **100% bit-identical** to the raw scan (automatically bypassed for B&W film).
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
  - **35mm Adapters:** **SA-21** (35mm automatic strip feeder, 2–6 frames / XPan 2–3 frames), **MA-21** (35mm single-slide mount adapter — automatic single-slide mode & manual eject)
  - **LS-9000 Holders (`SL-1` Motorized Tray):** **FH-869G** / **FH-869S** / **FH-869GR** (120/220 medium-format strips — 6×4.5 to 6×9, P27 7-cut, 612/617 panoramas), **FH-835S** (35mm 12-cut strip), **FH-835M** (35mm 5-slide mount)
- **Driver Requirements (Windows vs. macOS):**
  - **macOS (`LS-50` · `LS-5000` USB):** Truly driverless — `libusb-1.0.dylib` is bundled inside the `.app`, so plug in the USB cable and scan immediately.
  - **Windows (`LS-50` · `LS-4000` · `LS-5000` · `LS-9000`):** Legacy Nikon Scan 4 software/TWAIN is not required, but the scanner **must appear without a yellow warning mark under Device Manager → `Imaging devices` bound to Windows' built-in `usbscan.sys` (USB) or `scsiscan.sys` (FireWire)** so `\\.\usbscan*` / `\\.\Scanner*` device paths are created.
    - If your PC already has a working Nikon Scan / SilverFast 9 / signed `usbscan.sys` or `scsiscan.sys` INF setup, you can **share it directly without replacing drivers** (avoid running two scan apps simultaneously).
    - On a fresh Windows PC showing a **yellow exclamation mark**, install the **SilverFast 9 free demo** or **VueScan trial** once to register signed kernel driver bindings (or manually install a 64-bit `usbscan.sys`/`scsiscan.sys` INF), then run Scan Studio for coolscan. *(Note: if Zadig or a newer VueScan build binds a USB scanner to `WinUSB` instead of `usbscan.sys`, `\\.\usbscan*` is not created and it will not be detected in the current version.)*

---

## Downloads (No Python Installation Required)

- **Download:** [GitHub Releases (Latest)](https://github.com/presstheshutter/scan-studio-for-coolscan/releases/latest)
  - **Windows Portable ZIP (Recommended):** `ScanStudioForCoolscan_v1.2.0_win64_portable.zip` (extract and run — faster startup, fewer antivirus false positives, includes `USER_MANUAL.html`)
  - **Windows Single Executable:** `ScanStudioForCoolscan_v1.2.0.exe` (standalone `--onefile`)
  - **macOS Apple Silicon (M1–M4):** `ScanStudioForCoolscan_v1.2.0_macos_arm64.zip` (extract and run `ScanStudioForCoolscan.app`, bundles `libusb-1.0.dylib`; Intel Macs should run from source via `./run_scan_studio_macos.sh`)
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

This software is an independent open-source project and is not affiliated with, endorsed by, sponsored by, or supported by any scanner manufacturer. Product and model designations (`Coolscan V ED`, `LS-50`, `Coolscan 4000 ED`, `LS-4000`, `Super Coolscan 5000 ED`, `LS-5000`, `Super Coolscan 9000 ED`, `LS-9000`, `SA-21`, `MA-21`, `FH-869G`, `FH-869S`, `FH-835S`, `FH-835M`, etc.) are trademarks or product identifiers of their respective owners and are used solely to identify hardware compatibility.

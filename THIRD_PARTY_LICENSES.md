# Third-Party Licenses and Acknowledgements

**Scan Studio for coolscan** is licensed under the GNU General Public License v3.0 or later (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

This project uses or references the following third-party software libraries, build tools, and protocol documentation. Each component remains subject to its own respective license terms.

---

## Runtime Dependencies

### PyQt5
- **License**: GNU General Public License v3.0 (GPL-3.0)
- **Copyright / Author**: Riverbank Computing Limited
- **Website**: https://www.riverbankcomputing.com/software/pyqt/
- **Notes**: Python bindings for the Qt 5 application framework.

### Qt 5
- **License**: GNU Lesser General Public License v3.0 (LGPL-3.0) / GNU General Public License v3.0 (GPL-3.0)
- **Copyright / Author**: The Qt Company Ltd.
- **Website**: https://www.qt.io/
- **Notes**: Cross-platform GUI framework underlying PyQt5.

### NumPy
- **License**: BSD-3-Clause License
- **Copyright / Author**: NumPy Developers
- **Website**: https://numpy.org/
- **Notes**: Fundamental package for numerical array computing in Python.

### OpenCV (`opencv-python-headless`)
- **License**: Apache License 2.0
- **Copyright / Author**: OpenCV team
- **Website**: https://opencv.org/
- **Notes**: Computer vision and image processing library (headless build without HighGUI/Media Foundation dependencies). Note that prebuilt `opencv-python-headless` wheels include bundled third-party components subject to their respective open-source licenses.

### Pillow
- **License**: MIT-CMU License (Historical Permission Notice and Disclaimer)
- **Copyright / Author**: Jeffrey A. Clark and contributors
- **Website**: https://python-pillow.org/
- **Notes**: Python Imaging Library fork for image loading, manipulation, and saving.

### PyUSB
- **License**: BSD-3-Clause License
- **Copyright / Author**: Wander Lairson Costa and PyUSB contributors
- **Website**: https://github.com/pyusb/pyusb
- **Notes**: Python USB access library used on non-Windows platforms (including macOS) for Raw SCSI over USB communication (`coolscan/libusb_transport.py`).

### libusb (`libusb-1.0`)
- **License**: GNU Lesser General Public License v2.1 or later (LGPL-2.1-or-later)
- **Copyright / Author**: libusb developers
- **Website**: https://libusb.info/
- **Notes**: Cross-platform C USB library used as the macOS backend for PyUSB and optionally bundled (`libusb-1.0.dylib`) in standalone macOS `.app` builds.

---

## Build Tools

### PyInstaller
- **License**: GNU General Public License v2.0 (GPL-2.0) with Bootloader Exception
- **Website**: https://pyinstaller.org/
- **Notes**: Used as a build tool to package the Python application into standalone executables. Under the PyInstaller Bootloader Exception, the bootloader license does not impose GPL-2.0 restrictions on the packaged application itself.

---

## Protocol Reference Acknowledgement

### SANE Backends (Scanner Access Now Easy)
- **License**: GNU General Public License v2.0 or later (GPL-2.0-or-later) with SANE exception
- **Website**: http://www.sane-project.org/
- **Notes**: Acknowledged for open-source SCSI scanner command interoperability knowledge and protocol reference documentation. No proprietary manufacturer drivers, firmware, or binaries are included in this project.

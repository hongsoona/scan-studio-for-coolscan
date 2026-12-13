# SPDX-License-Identifier: GPL-3.0-or-later
"""Shared transport abstraction and discovery for Coolscan USB & FireWire/SCSI scanners."""
from __future__ import annotations

from dataclasses import dataclass
import sys
from typing import Optional

from .sense_codes import SenseInfo


class TransportError(RuntimeError):
    """Low-level USB or FireWire/SCSI transport failure."""

    def __init__(
        self,
        message: str,
        *,
        winerror: Optional[int] = None,
        disconnected: bool = False,
        aborted: bool = False,
    ) -> None:
        super().__init__(message)
        self.winerror = winerror
        self.is_disconnected = disconnected
        self.is_aborted = bool(aborted) or (winerror == 995)


@dataclass
class DeviceSummary:
    """Normalized summary for a discovered USB or FireWire Coolscan scanner."""

    device_path: str
    bus_type: str = "usb"  # "usb", "firewire", "sim"
    model_name: str = ""
    product_code: str = ""
    vendor_id: int = 0
    product_id: int = 0
    bcd_device: int = 0
    max_packet_size: int = 512
    revision: str = ""

    def display_label(self) -> str:
        if self.bus_type == "firewire":
            bus_tag = "FireWire"
        elif self.bus_type == "sim":
            bus_tag = "SIM"
        else:
            bus_tag = "USB"
        name = self.model_name or self.product_code or "Coolscan Scanner"
        return f"[{bus_tag}] {name} ({self.device_path})"


class ScannerTransport:
    """Common interface for Coolscan SCSI-over-USB and SCSI-over-FireWire transports."""

    DIR_NONE = 0
    DIR_IN = 1
    DIR_OUT = 2

    def __init__(self) -> None:
        self.summary: Optional[DeviceSummary] = None

    @property
    def is_open(self) -> bool:
        return False

    def open(self) -> DeviceSummary:
        raise NotImplementedError

    def close(self) -> None:
        raise NotImplementedError

    def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
        raise NotImplementedError

    def recover(self) -> None:
        raise NotImplementedError

    def cancel_io(self) -> None:
        """Cancel pending transport I/O without interleaving another SCSI command."""
        return

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        raise NotImplementedError

    def __enter__(self) -> "ScannerTransport":
        self.open()
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


def discover_all_scanners() -> list[DeviceSummary]:
    """Discover all connected Coolscan scanners across platform-appropriate USB & FireWire transports."""
    if sys.platform == "win32":
        from .scsi_transport import ScsiScanTransport
        from .usb_transport import UsbScanTransport

        transport_classes = (UsbScanTransport, ScsiScanTransport)
    else:
        from .libusb_transport import LibUsbScanTransport

        transport_classes = (LibUsbScanTransport,)

    found: list[DeviceSummary] = []
    for cls in transport_classes:
        try:
            found.extend(cls.discover())
        except Exception:
            pass
    return found


def create_transport(
    summary: Optional[DeviceSummary] = None,
    device_path: Optional[str] = None,
) -> ScannerTransport:
    """Instantiate the appropriate transport for a summary, device path, or auto-discovered scanner."""
    from .libusb_transport import LibUsbScanTransport
    from .scsi_transport import ScsiScanTransport
    from .usb_transport import UsbScanTransport

    if summary is not None:
        if summary.bus_type == "firewire":
            if sys.platform != "win32":
                raise TransportError(
                    "FireWire(IEEE 1394) 스캐너는 현재 Windows 환경에서만 지원됩니다.",
                    disconnected=True,
                )
            return ScsiScanTransport(device_path=summary.device_path)
        if sys.platform != "win32" or summary.device_path.lower().startswith("libusb://"):
            return LibUsbScanTransport(device_path=summary.device_path)
        return UsbScanTransport(device_path=summary.device_path)

    if device_path is not None:
        lower = device_path.lower()
        if lower.startswith("libusb://"):
            return LibUsbScanTransport(device_path=device_path)
        if "scanner" in lower or "sbp2" in lower:
            if sys.platform != "win32":
                raise TransportError(
                    "FireWire(IEEE 1394) 스캐너는 현재 Windows 환경에서만 지원됩니다.",
                    disconnected=True,
                )
            return ScsiScanTransport(device_path=device_path)
        if sys.platform != "win32":
            return LibUsbScanTransport(device_path=device_path)
        return UsbScanTransport(device_path=device_path)

    devices = discover_all_scanners()
    if not devices:
        raise TransportError(
            "연결된 Coolscan 스캐너(V ED / 5000 ED USB / 4000 ED · 9000 ED FireWire)를 찾지 못했습니다. 전원 및 케이블 연결을 확인해 주세요.",
            disconnected=True,
        )
    return create_transport(summary=devices[0])

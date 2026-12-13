# SPDX-License-Identifier: GPL-3.0-or-later
"""Cross-platform libusb/PyUSB phase-query SCSI transport for Coolscan USB scanners (macOS/Linux).

Supports:
- Nikon Coolscan V ED (LS-50, VID 0x04B0, PID 0x4001)
- Nikon Super Coolscan 5000 ED (LS-5000, VID 0x04B0, PID 0x4002)

Wire protocol over USB Bulk-OUT / Bulk-IN:
1. Bulk-OUT: raw SCSI CDB (6 or 10 bytes)
2. Bulk-OUT: 1-byte phase query (0xD0)
3. Bulk-IN:  1-byte phase response:
     - 0x03 -> Data-IN phase (Bulk-IN payload)
     - 0x02 -> Data-OUT phase (Bulk-OUT payload)
     - 0x01 -> No data phase (or early Check Condition skipping data phase)
     - 0x00 -> Not ready yet -> re-query
4. Status / Sense phase:
     - Bulk-OUT 0x06, then Bulk-IN up to 18 bytes -> decode_sense()
"""
from __future__ import annotations

import errno
import os
import sys
import threading
import time
from typing import Any, Optional

from .sense_codes import SenseInfo, decode_sense
from .transport import ScannerTransport
from .usb_transport import (
    PID_TO_CODE,
    SCANNER_USB_VID,
    SUPPORTED_PIDS,
    UsbDeviceSummary,
    UsbTransportError,
)

_LIBUSB_CANDIDATE_PATHS = (
    "/opt/homebrew/lib/libusb-1.0.dylib",
    "/usr/local/lib/libusb-1.0.dylib",
    "/opt/local/lib/libusb-1.0.dylib",
    "/usr/lib/libusb-1.0.dylib",
)

_DISCONNECT_ERRNOS = {
    errno.ENODEV,
    errno.ENOENT,
    errno.ENXIO,
}

_TIMEOUT_ERRNOS = {
    errno.ETIMEDOUT,
}


class LibUsbTransportError(UsbTransportError):
    """Low-level libusb / PyUSB transport failure."""


def _import_pyusb():
    try:
        import usb.core
        import usb.util
        import usb.backend.libusb1 as libusb1_backend
    except ImportError as exc:
        raise LibUsbTransportError(
            "PyUSB(pyusb)가 설치되어 있지 않습니다. 터미널에서 `pip install pyusb` 및 "
            "`brew install libusb`를 실행한 뒤 다시 시도해 주세요."
        ) from exc
    return usb.core, usb.util, libusb1_backend


def _frozen_libusb_candidate_paths() -> list[str]:
    """Return bundled libusb-1.0.dylib candidate paths when running from a frozen .app bundle."""
    if not getattr(sys, "frozen", False):
        return []
    candidates: list[str] = []
    meipass = getattr(sys, "_MEIPASS", None)
    if meipass:
        candidates.append(os.path.join(meipass, "libusb-1.0.dylib"))
        candidates.append(os.path.join(meipass, "lib", "libusb-1.0.dylib"))
    executable = getattr(sys, "executable", None)
    if executable:
        exe_dir = os.path.dirname(os.path.abspath(executable))
        candidates.append(os.path.join(exe_dir, "libusb-1.0.dylib"))
        candidates.append(os.path.normpath(os.path.join(exe_dir, "..", "Frameworks", "libusb-1.0.dylib")))
    deduped: list[str] = []
    for path in candidates:
        if path not in deduped:
            deduped.append(path)
    return deduped


def _get_libusb_backend(libusb1_backend):
    for candidate in _frozen_libusb_candidate_paths():
        if os.path.exists(candidate):
            backend = libusb1_backend.get_backend(find_library=lambda _name, p=candidate: p)
            if backend is not None:
                return backend
    backend = libusb1_backend.get_backend()
    if backend is not None:
        return backend
    for candidate in _LIBUSB_CANDIDATE_PATHS:
        if os.path.exists(candidate):
            backend = libusb1_backend.get_backend(find_library=lambda _name, p=candidate: p)
            if backend is not None:
                return backend
    raise LibUsbTransportError(
        "libusb-1.0 라이브러리를 찾지 못했습니다. macOS 터미널에서 `brew install libusb`로 설치해 주세요."
    )


def _is_disconnect_error(exc: Exception) -> bool:
    err_no = getattr(exc, "errno", None)
    backend_err = getattr(exc, "backend_error_code", None)
    # LIBUSB_ERROR_NO_DEVICE = -4, LIBUSB_ERROR_NOT_FOUND = -5
    if backend_err in (-4, -5):
        return True
    if err_no in _DISCONNECT_ERRNOS:
        return True
    msg = str(exc).lower()
    return "no such device" in msg or "entity not found" in msg or "device disconnected" in msg


def _is_timeout_error(exc: Exception) -> bool:
    err_no = getattr(exc, "errno", None)
    backend_err = getattr(exc, "backend_error_code", None)
    # LIBUSB_ERROR_TIMEOUT = -7
    if backend_err == -7 or err_no in _TIMEOUT_ERRNOS:
        return True
    return "timed out" in str(exc).lower() or "timeout" in str(exc).lower()


def _format_libusb_path(dev: Any) -> str:
    bus = getattr(dev, "bus", 0) or 0
    addr = getattr(dev, "address", 0) or 0
    return f"libusb://{int(bus):03d}:{int(addr):03d}"


def _find_bulk_endpoints(usb_util: Any, dev: Any) -> tuple[Any, Any, Any]:
    """Return (interface, ep_in, ep_out) for the active USB configuration."""
    cfg = dev.get_active_configuration()
    for intf in cfg:
        ep_in = None
        ep_out = None
        for ep in intf:
            if usb_util.endpoint_type(ep.bmAttributes) != usb_util.ENDPOINT_TYPE_BULK:
                continue
            if usb_util.endpoint_direction(ep.bEndpointAddress) == usb_util.ENDPOINT_IN:
                if ep_in is None:
                    ep_in = ep
            else:
                if ep_out is None:
                    ep_out = ep
        if ep_in is not None and ep_out is not None:
            return intf, ep_in, ep_out
    raise LibUsbTransportError("USB 장치에서 Bulk-IN / Bulk-OUT 엔드포인트를 찾지 못했습니다.")


class LibUsbScanTransport(ScannerTransport):
    """Cross-platform libusb/PyUSB client for Coolscan V ED (LS-50) and 5000 ED (LS-5000) scanners."""

    def __init__(self, device_path: Optional[str] = None, read_timeout_s: int = 30, write_timeout_s: int = 15):
        super().__init__()
        self._device_path = device_path
        self._read_timeout_s = read_timeout_s
        self._write_timeout_s = write_timeout_s
        self._io_lock = threading.RLock()
        self._cancel_event = threading.Event()
        self._dev: Any = None
        self._intf_num: Optional[int] = None
        self._ep_in: Any = None
        self._ep_out: Any = None
        self.needs_recovery: bool = False

    @property
    def is_open(self) -> bool:
        return self._dev is not None and self._ep_in is not None and self._ep_out is not None

    @classmethod
    def discover(cls) -> list[UsbDeviceSummary]:
        usb_core, usb_util, libusb1_backend = _import_pyusb()
        backend = _get_libusb_backend(libusb1_backend)
        found: list[UsbDeviceSummary] = []

        for pid, model_name in SUPPORTED_PIDS.items():
            devices = usb_core.find(
                find_all=True,
                idVendor=SCANNER_USB_VID,
                idProduct=pid,
                backend=backend,
            )
            if not devices:
                continue
            for dev in devices:
                max_pkt = 512
                try:
                    _intf, ep_in, _ep_out = _find_bulk_endpoints(usb_util, dev)
                    max_pkt = int(getattr(ep_in, "wMaxPacketSize", 512) or 512)
                except Exception:
                    max_pkt = 512
                found.append(
                    UsbDeviceSummary(
                        device_path=_format_libusb_path(dev),
                        bus_type="usb",
                        model_name=model_name,
                        product_code=PID_TO_CODE.get(pid, "LS-50"),
                        vendor_id=int(getattr(dev, "idVendor", SCANNER_USB_VID)),
                        product_id=int(getattr(dev, "idProduct", pid)),
                        bcd_device=int(getattr(dev, "bcdDevice", 0) or 0),
                        max_packet_size=max_pkt,
                    )
                )
        return found

    def open(self) -> UsbDeviceSummary:
        with self._io_lock:
            if self.is_open and self.summary is not None:
                assert isinstance(self.summary, UsbDeviceSummary)
                return self.summary

            usb_core, usb_util, libusb1_backend = _import_pyusb()
            backend = _get_libusb_backend(libusb1_backend)

            matched_dev = None
            matched_summary: Optional[UsbDeviceSummary] = None
            target_path = self._device_path.lower() if self._device_path else None

            for pid, model_name in SUPPORTED_PIDS.items():
                devices = usb_core.find(
                    find_all=True,
                    idVendor=SCANNER_USB_VID,
                    idProduct=pid,
                    backend=backend,
                )
                if not devices:
                    continue
                for dev in devices:
                    path = _format_libusb_path(dev)
                    if target_path is not None and path.lower() != target_path:
                        continue
                    matched_dev = dev
                    matched_summary = UsbDeviceSummary(
                        device_path=path,
                        bus_type="usb",
                        model_name=model_name,
                        product_code=PID_TO_CODE.get(pid, "LS-50"),
                        vendor_id=int(getattr(dev, "idVendor", SCANNER_USB_VID)),
                        product_id=int(getattr(dev, "idProduct", pid)),
                        bcd_device=int(getattr(dev, "bcdDevice", 0) or 0),
                        max_packet_size=512,
                    )
                    break
                if matched_dev is not None:
                    break

            if matched_dev is None or matched_summary is None:
                if self._device_path:
                    raise LibUsbTransportError(
                        f"{self._device_path} 포트에서 Coolscan USB 스캐너를 열 수 없습니다.",
                        disconnected=True,
                    )
                raise LibUsbTransportError(
                    "연결된 Coolscan USB 스캐너(V ED / 5000 ED)를 찾지 못했습니다. 전원 및 USB 케이블 연결을 확인해 주세요.",
                    disconnected=True,
                )

            try:
                try:
                    if matched_dev.is_kernel_driver_active(0):
                        matched_dev.detach_kernel_driver(0)
                except (NotImplementedError, usb_core.USBError):
                    pass

                try:
                    matched_dev.set_configuration()
                except usb_core.USBError:
                    # On macOS, set_configuration() can fail if already configured by the OS
                    pass

                intf, ep_in, ep_out = _find_bulk_endpoints(usb_util, matched_dev)
                usb_util.claim_interface(matched_dev, intf.bInterfaceNumber)
            except LibUsbTransportError:
                raise
            except Exception as exc:
                raise LibUsbTransportError(
                    f"{matched_summary.device_path} 열기 실패 ({exc}). "
                    "다른 스캐너 소프트웨어(VueScan 등)가 장치를 점유 중이면 먼저 종료해 주세요.",
                    disconnected=_is_disconnect_error(exc),
                ) from exc

            matched_summary.max_packet_size = int(getattr(ep_in, "wMaxPacketSize", 512) or 512)
            self._dev = matched_dev
            self._intf_num = intf.bInterfaceNumber
            self._ep_in = ep_in
            self._ep_out = ep_out
            self.summary = matched_summary
            self._cancel_event.clear()
            self.needs_recovery = False
            return matched_summary

    def close(self) -> None:
        with self._io_lock:
            if self._dev is not None:
                try:
                    import usb.util

                    if self._intf_num is not None:
                        try:
                            usb.util.release_interface(self._dev, self._intf_num)
                        except Exception:
                            pass
                    try:
                        usb.util.dispose_resources(self._dev)
                    except Exception:
                        pass
                except Exception:
                    pass
            self._dev = None
            self._intf_num = None
            self._ep_in = None
            self._ep_out = None
            self.summary = None

    def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
        del event_s
        with self._io_lock:
            self._read_timeout_s = max(1, int(read_s))
            self._write_timeout_s = max(1, int(write_s))

    def reset_pipes(self) -> None:
        with self._io_lock:
            if self._dev is None:
                return
            for ep in (self._ep_in, self._ep_out):
                if ep is None:
                    continue
                try:
                    self._dev.clear_halt(ep.bEndpointAddress)
                except Exception:
                    pass

    def recover(self) -> None:
        """Drain any stale Bulk-IN bytes and clear USB endpoint halts cleanly."""
        with self._io_lock:
            self._cancel_event.clear()
            if not self.is_open:
                self.needs_recovery = False
                return
            for _ in range(32):
                try:
                    chunk = self._bulk_read_once(65536, timeout_ms=250)
                    if not chunk:
                        break
                except Exception:
                    break
            try:
                self.reset_pipes()
            except Exception:
                pass
            self.needs_recovery = False

    def cancel_io(self) -> None:
        """Signal cooperative cancellation for active libusb transfers."""
        self._cancel_event.set()

    def _check_cancelled(self) -> None:
        if self._cancel_event.is_set():
            self._cancel_event.clear()
            raise LibUsbTransportError("USB I/O가 사용자 요청으로 중단되었습니다.", aborted=True)

    def _bulk_write(self, payload: bytes, timeout_ms: Optional[int] = None) -> None:
        self._check_cancelled()
        if not self.is_open:
            raise LibUsbTransportError("USB 장치가 열려 있지 않습니다.", disconnected=True)
        t_ms = int(self._write_timeout_s * 1000) if timeout_ms is None else int(timeout_ms)
        try:
            written = self._ep_out.write(payload, timeout=t_ms)
        except Exception as exc:
            disconnected = _is_disconnect_error(exc)
            self.needs_recovery = not disconnected
            try:
                self.reset_pipes()
            except Exception:
                pass
            if disconnected:
                self.close()
            raise LibUsbTransportError(
                f"USB Bulk-OUT 전송 실패 (요청 {len(payload)}B: {exc})",
                disconnected=disconnected,
            ) from exc
        if written != len(payload):
            try:
                self.reset_pipes()
            except Exception:
                pass
            raise LibUsbTransportError(
                f"USB Bulk-OUT 전송 길이 불일치 (요청 {len(payload)}B, 전송 {written}B)"
            )

    def _bulk_read_once(self, max_len: int, timeout_ms: Optional[int] = None) -> bytes:
        self._check_cancelled()
        if not self.is_open:
            raise LibUsbTransportError("USB 장치가 열려 있지 않습니다.", disconnected=True)
        t_ms = int(self._read_timeout_s * 1000) if timeout_ms is None else int(timeout_ms)
        try:
            raw = self._ep_in.read(max_len, timeout=t_ms)
            return bytes(raw)
        except Exception as exc:
            if self._cancel_event.is_set():
                self._cancel_event.clear()
                self.needs_recovery = True
                raise LibUsbTransportError("USB I/O가 사용자 요청으로 중단되었습니다.", aborted=True) from exc
            disconnected = _is_disconnect_error(exc)
            self.needs_recovery = not disconnected
            try:
                self.reset_pipes()
            except Exception:
                pass
            if disconnected:
                self.close()
            raise LibUsbTransportError(
                f"USB Bulk-IN 수신 실패 (요청 {max_len}B: {exc})",
                disconnected=disconnected,
            ) from exc

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        """Execute a SCSI CDB over the libusb phase-query transport."""
        with self._io_lock:
            self._cancel_event.clear()
            if not self.is_open or self.summary is None:
                self.open()
            assert self.summary is not None

            is_usb2_sense = self.summary.product_id in SUPPORTED_PIDS

            # 1. Send raw SCSI CDB (6 or 10 bytes)
            self._bulk_write(cdb)

            # 2. Send 0xD0 phase query and read 1-byte phase indicator (0x00 = busy -> re-query)
            phase = 0
            deadline = time.monotonic() + max(5.0, float(self._read_timeout_s))
            attempt = 0
            while True:
                self._check_cancelled()
                self._bulk_write(b"\xd0")
                phase_pkt = self._bulk_read_once(1)
                if len(phase_pkt) != 1:
                    raise LibUsbTransportError(f"0xD0 페이즈 응답 길이 이상: {phase_pkt!r}")
                phase = phase_pkt[0]
                if phase != 0x00:
                    break
                if time.monotonic() >= deadline:
                    try:
                        self.reset_pipes()
                    except Exception:
                        pass
                    raise LibUsbTransportError(f"0xD0 페이즈 대기 시간 초과 (CDB={cdb.hex(' ')})")
                if attempt < 20:
                    time.sleep(0.0001)
                elif attempt < 80:
                    time.sleep(0.0005)
                else:
                    time.sleep(0.002)
                attempt += 1

            # 3. Handle Data Phase depending on scanner's reported bus phase
            data_in = bytearray()
            if phase == 0x03:
                if direction != self.DIR_IN:
                    raise LibUsbTransportError(
                        f"페이즈 불일치: 스캐너는 DATA-IN(0x03)을 요구했으나 호스트 방향은 {direction}"
                    )
                max_pkt = int(self.summary.max_packet_size or 512)
                remaining = alloc_len
                step = chunk_size
                first_iter = True
                while remaining > 0:
                    self._check_cancelled()
                    req = min(remaining, step)
                    # Align Bulk-IN read size up to wMaxPacketSize to prevent LIBUSB_ERROR_OVERFLOW (Errno 84)
                    req_aligned = ((req + max_pkt - 1) // max_pkt) * max_pkt if max_pkt > 0 else req
                    got = self._bulk_read_once(req_aligned)
                    data_in.extend(got)
                    if len(got) == 0:
                        break
                    if first_iter and len(got) < req_aligned:
                        if max_pkt > 0 and len(got) % max_pkt != 0:
                            break
                        step = len(got)
                    elif len(got) < req_aligned:
                        break
                    remaining -= len(got)
                    first_iter = False
            elif phase == 0x02:
                if direction != self.DIR_OUT:
                    raise LibUsbTransportError(
                        f"페이즈 불일치: 스캐너는 DATA-OUT(0x02)을 요구했으나 호스트 방향은 {direction}"
                    )
                if data_out:
                    self._bulk_write(data_out)
            elif phase == 0x01:
                # Either DIR_NONE command completed, or command hit Check Condition before data transfer
                pass
            else:
                raise LibUsbTransportError(
                    f"알 수 없는 스캐너 페이즈 바이트: 0x{phase:02X} (CDB={cdb.hex(' ')})"
                )

            # 4. Status / Sense phase
            if is_usb2_sense:
                self._bulk_write(b"\x06")
            sense_raw = self._bulk_read_once(18)
            sense = decode_sense(sense_raw)
            out_bytes = bytes(data_in[:alloc_len]) if (alloc_len > 0 and len(data_in) > alloc_len) else bytes(data_in)
            return out_bytes, sense

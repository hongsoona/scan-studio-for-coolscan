# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Windows usbscan.sys phase-query SCSI transport for Coolscan V ED (LS-50) & 5000 ED (LS-5000) USB scanners.

Wire protocol over usbscan.sys:
1. Bulk-OUT: raw SCSI CDB (6 or 10 bytes)
2. Bulk-OUT: 1-byte phase query (0xD0)
3. Bulk-IN:  1-byte phase response:
     - 0x03 -> Data-IN phase (Bulk-IN payload)
     - 0x02 -> Data-OUT phase (Bulk-OUT payload)
     - 0x01 -> No data phase (or early Check Condition skipping data phase)
     - 0x40 -> Register read fallback
4. Status / Sense phase:
     - On LS-50 (0x4001) / LS-5000 (0x4002): Bulk-OUT 0x06, then Bulk-IN status/sense packet
"""
from __future__ import annotations

import ctypes
from dataclasses import dataclass
import sys
import threading
import time
from typing import Optional

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None  # type: ignore[assignment]

from .sense_codes import SenseInfo, decode_sense
from .transport import DeviceSummary, ScannerTransport, TransportError

SCANNER_USB_VID = 0x04B0  # USB Vendor ID for compatible Coolscan USB hardware
SUPPORTED_PIDS = {
    0x4001: "Coolscan V ED (LS-50)",
    0x4002: "Super Coolscan 5000 ED (LS-5000)",
}
PID_TO_CODE = {
    0x4001: "LS-50",
    0x4002: "LS-5000",
}

FILE_DEVICE_USB_SCAN = 0x8000
IOCTL_INDEX = 0x0800
METHOD_BUFFERED = 0
FILE_ANY_ACCESS = 0
MAX_NUM_PIPES = 8

_FATAL_WIN_ERRORS = {5, 6, 21, 22, 31, 121, 1167}


def _ctl_code(device_type: int, function: int, method: int = 0, access: int = 0) -> int:
    return (device_type << 16) | (access << 14) | (function << 2) | method


IOCTL_GET_VERSION = _ctl_code(FILE_DEVICE_USB_SCAN, IOCTL_INDEX + 0)
IOCTL_CANCEL_IO = _ctl_code(FILE_DEVICE_USB_SCAN, IOCTL_INDEX + 1)
IOCTL_READ_REGISTERS = _ctl_code(FILE_DEVICE_USB_SCAN, IOCTL_INDEX + 3)
IOCTL_GET_DEVICE_DESCRIPTOR = _ctl_code(FILE_DEVICE_USB_SCAN, IOCTL_INDEX + 6)
IOCTL_RESET_PIPE = _ctl_code(FILE_DEVICE_USB_SCAN, IOCTL_INDEX + 7)
IOCTL_GET_PIPE_CONFIGURATION = _ctl_code(FILE_DEVICE_USB_SCAN, IOCTL_INDEX + 10)
IOCTL_SET_TIMEOUT = _ctl_code(FILE_DEVICE_USB_SCAN, IOCTL_INDEX + 11)

PIPE_RESET_ALL = 0
PIPE_RESET_READ = 1
PIPE_RESET_WRITE = 2
PIPE_CANCEL_ALL = 3

ERROR_FILE_NOT_FOUND = 2
ERROR_INVALID_HANDLE = 6
ERROR_OPERATION_ABORTED = 995
ERROR_DEVICE_NOT_CONNECTED = 1167
_DISCONNECT_WIN_ERRORS = {
    ERROR_FILE_NOT_FOUND,
    ERROR_INVALID_HANDLE,
    ERROR_DEVICE_NOT_CONNECTED,
}


if sys.platform == "win32":
    class _DEVICE_DESCRIPTOR(ctypes.Structure):
        _fields_ = [
            ("usVendorId", wintypes.USHORT),
            ("usProductId", wintypes.USHORT),
            ("usBcdDevice", wintypes.USHORT),
            ("usLanguageId", wintypes.USHORT),
        ]

    class _USBSCAN_PIPE_INFORMATION(ctypes.Structure):
        _fields_ = [
            ("MaximumPacketSize", wintypes.USHORT),
            ("EndpointAddress", ctypes.c_ubyte),
            ("Interval", ctypes.c_ubyte),
            ("PipeType", ctypes.c_int),
        ]

    class _USBSCAN_PIPE_CONFIGURATION(ctypes.Structure):
        _fields_ = [
            ("NumberOfPipes", wintypes.ULONG),
            ("PipeInfo", _USBSCAN_PIPE_INFORMATION * MAX_NUM_PIPES),
        ]

    class _USBSCAN_TIMEOUT(ctypes.Structure):
        _fields_ = [
            ("TimeoutRead", wintypes.ULONG),
            ("TimeoutWrite", wintypes.ULONG),
            ("TimeoutEvent", wintypes.ULONG),
        ]


class UsbTransportError(TransportError):
    """Low-level USB / usbscan.sys transport failure."""


@dataclass
class UsbDeviceSummary(DeviceSummary):
    """Backward-compatible DeviceSummary for USB Coolscan devices."""

    bus_type: str = "usb"

    def __post_init__(self) -> None:
        if not self.product_code:
            self.product_code = PID_TO_CODE.get(self.product_id, "LS-50")


class UsbScanTransport(ScannerTransport):
    """Direct Win32 usbscan.sys client for Coolscan V ED (LS-50) & 5000 ED (LS-5000) USB scanners."""

    def __init__(self, device_path: Optional[str] = None, read_timeout_s: int = 30, write_timeout_s: int = 15):
        super().__init__()
        if sys.platform != "win32":
            raise UsbTransportError("UsbScanTransport(usbscan.sys)는 Windows 전용입니다. macOS/Linux에서는 LibUsbScanTransport를 사용해 주세요.")
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateFileW.restype = wintypes.HANDLE
        self._handle: Optional[int] = None
        self._device_path = device_path
        self._read_timeout_s = read_timeout_s
        self._write_timeout_s = write_timeout_s
        self._io_lock = threading.RLock()

    @property
    def is_open(self) -> bool:
        return self._handle is not None

    @classmethod
    def discover(cls) -> list[UsbDeviceSummary]:
        if sys.platform != "win32":
            return []
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        invalid = wintypes.HANDLE(-1).value
        found: list[UsbDeviceSummary] = []

        for idx in range(16):
            path = rf"\\.\usbscan{idx}"
            h = k32.CreateFileW(
                path,
                0x80000000 | 0x40000000,
                0x00000001 | 0x00000002,
                None,
                3,  # OPEN_EXISTING
                4,  # FILE_ATTRIBUTE_SYSTEM
                None,
            )
            if h == invalid:
                continue
            try:
                ret = wintypes.DWORD(0)
                desc = _DEVICE_DESCRIPTOR()
                if not k32.DeviceIoControl(
                    h, IOCTL_GET_DEVICE_DESCRIPTOR, None, 0,
                    ctypes.byref(desc), ctypes.sizeof(desc), ctypes.byref(ret), None
                ):
                    continue
                if desc.usVendorId != SCANNER_USB_VID or desc.usProductId not in SUPPORTED_PIDS:
                    continue

                pipes = _USBSCAN_PIPE_CONFIGURATION()
                max_pkt = 512
                if k32.DeviceIoControl(
                    h, IOCTL_GET_PIPE_CONFIGURATION, None, 0,
                    ctypes.byref(pipes), ctypes.sizeof(pipes), ctypes.byref(ret), None
                ) and pipes.NumberOfPipes > 0:
                    max_pkt = pipes.PipeInfo[0].MaximumPacketSize

                found.append(
                    UsbDeviceSummary(
                        device_path=path,
                        bus_type="usb",
                        model_name=SUPPORTED_PIDS[desc.usProductId],
                        product_code=PID_TO_CODE.get(desc.usProductId, "LS-50"),
                        vendor_id=desc.usVendorId,
                        product_id=desc.usProductId,
                        bcd_device=desc.usBcdDevice,
                        max_packet_size=max_pkt,
                    )
                )
            finally:
                k32.CloseHandle(h)
        return found

    def open(self) -> UsbDeviceSummary:
        with self._io_lock:
            if self._handle is not None and self.summary is not None:
                assert isinstance(self.summary, UsbDeviceSummary)
                return self.summary

            if self._device_path is None:
                devices = self.discover()
                if not devices:
                    raise UsbTransportError(
                        "연결된 Coolscan V ED (LS-50) USB 스캐너를 찾지 못했습니다. 전원 및 USB 케이블 연결을 확인해 주세요.",
                        disconnected=True,
                    )
                target = devices[0]
            else:
                devices = [d for d in self.discover() if d.device_path.lower() == self._device_path.lower()]
                if not devices:
                    raise UsbTransportError(
                        f"{self._device_path} 포트에서 Coolscan V ED USB 스캐너를 열 수 없습니다.",
                        disconnected=True,
                    )
                target = devices[0]

            invalid = wintypes.HANDLE(-1).value
            # Use exclusive access while communicating so other scanner services / STI don't interleave packets
            h = self._k32.CreateFileW(
                target.device_path,
                0x80000000 | 0x40000000,
                0,  # Exclusive lock while session is open
                None,
                3,  # OPEN_EXISTING
                4,  # FILE_ATTRIBUTE_SYSTEM
                None,
            )
            if h == invalid:
                # Fallback to shared mode if STI service holds a shared handle
                h = self._k32.CreateFileW(
                    target.device_path,
                    0x80000000 | 0x40000000,
                    0x00000001 | 0x00000002,
                    None,
                    3,
                    4,
                    None,
                )
            if h == invalid:
                err = ctypes.get_last_error()
                raise UsbTransportError(
                    f"{target.device_path} 열기 실패 (WinError {err}: {ctypes.FormatError(err).strip()}). "
                    "다른 스캐너 소프트웨어가 장치를 점유 중이면 먼저 종료해 주세요.",
                    winerror=err,
                    disconnected=err in _DISCONNECT_WIN_ERRORS,
                )

            self._handle = h
            self.summary = target
            self.set_timeouts(self._read_timeout_s, self._write_timeout_s)
            return target

    def close(self) -> None:
        with self._io_lock:
            if self._handle is not None:
                self._k32.CloseHandle(self._handle)
                self._handle = None
            self.summary = None

    def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
        with self._io_lock:
            self._read_timeout_s = read_s
            self._write_timeout_s = write_s
            if self._handle is None:
                return
            t = _USBSCAN_TIMEOUT(TimeoutRead=read_s, TimeoutWrite=write_s, TimeoutEvent=event_s)
            ret = wintypes.DWORD(0)
            self._k32.DeviceIoControl(
                self._handle, IOCTL_SET_TIMEOUT,
                ctypes.byref(t), ctypes.sizeof(t),
                None, 0, ctypes.byref(ret), None,
            )

    def reset_pipes(self) -> None:
        with self._io_lock:
            if self._handle is None:
                return
            ret = wintypes.DWORD(0)
            for pipe_type in (PIPE_RESET_READ, PIPE_RESET_WRITE):
                val = wintypes.ULONG(pipe_type)
                self._k32.DeviceIoControl(
                    self._handle, IOCTL_RESET_PIPE,
                    ctypes.byref(val), ctypes.sizeof(val),
                    None, 0, ctypes.byref(ret), None,
                )

    def recover(self) -> None:
        """Drain any stale Bulk-IN bytes and reset USB pipes cleanly."""
        with self._io_lock:
            if self._handle is None:
                return
            prev_r, prev_w = self._read_timeout_s, self._write_timeout_s
            self.set_timeouts(read_s=1, write_s=2)
            for _ in range(8):
                try:
                    chunk = self._bulk_read_once(65536)
                    if not chunk:
                        break
                except Exception:
                    break
            try:
                self.reset_pipes()
            except Exception:
                pass
            if self._handle is not None:
                self.set_timeouts(read_s=prev_r, write_s=prev_w)

    def _invalidate_handle_after_disconnect(self, error_code: int) -> None:
        if error_code in _FATAL_WIN_ERRORS:
            self.close()

    def cancel_io(self) -> None:
        """Cancel pending USB transfers without acquiring _io_lock or interleaving SCSI commands."""
        handle = self._handle
        if handle is None:
            return
        pipe_type = wintypes.ULONG(PIPE_CANCEL_ALL)
        ret = wintypes.DWORD(0)
        ok = self._k32.DeviceIoControl(
            wintypes.HANDLE(handle),
            IOCTL_CANCEL_IO,
            ctypes.byref(pipe_type),
            ctypes.sizeof(pipe_type),
            None,
            0,
            ctypes.byref(ret),
            None,
        )
        if not ok:
            err = ctypes.get_last_error()
            raise UsbTransportError(
                f"USB I/O 취소 실패 (WinError {err}: {ctypes.FormatError(err).strip()})",
                winerror=err,
                disconnected=err in (ERROR_INVALID_HANDLE, ERROR_DEVICE_NOT_CONNECTED),
            )

    def _bulk_write(self, payload: bytes) -> None:
        if self._handle is None:
            raise UsbTransportError("USB handle is not open")
        buf = ctypes.create_string_buffer(payload, len(payload))
        written = wintypes.DWORD(0)
        ok = self._k32.WriteFile(self._handle, buf, len(payload), ctypes.byref(written), None)
        if not ok or written.value != len(payload):
            err = ctypes.get_last_error()
            try:
                self.reset_pipes()
            except Exception:
                pass
            self._invalidate_handle_after_disconnect(err)
            raise UsbTransportError(
                f"USB Bulk-OUT 전송 실패 (요청 {len(payload)}B, 전송 {written.value}B, WinError {err}: {ctypes.FormatError(err).strip()})",
                winerror=err,
                disconnected=err in (ERROR_INVALID_HANDLE, ERROR_DEVICE_NOT_CONNECTED),
            )

    def _bulk_read_once(self, max_len: int) -> bytes:
        if self._handle is None:
            raise UsbTransportError("USB handle is not open")
        buf = ctypes.create_string_buffer(max_len)
        read_bytes = wintypes.DWORD(0)
        ok = self._k32.ReadFile(self._handle, buf, max_len, ctypes.byref(read_bytes), None)
        if not ok:
            err = ctypes.get_last_error()
            try:
                self.reset_pipes()
            except Exception:
                pass
            self._invalidate_handle_after_disconnect(err)
            raise UsbTransportError(
                f"USB Bulk-IN 수신 실패 (요청 {max_len}B, WinError {err}: {ctypes.FormatError(err).strip()})",
                winerror=err,
                disconnected=err in (ERROR_INVALID_HANDLE, ERROR_DEVICE_NOT_CONNECTED),
            )
        return buf.raw[: read_bytes.value]

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        """Execute a SCSI CDB over the USB phase-query transport."""
        with self._io_lock:
            if self._handle is None or self.summary is None:
                self.open()
            assert self.summary is not None

            is_usb2_sense = self.summary.product_id in SUPPORTED_PIDS

            # 1. Send raw SCSI CDB (6 or 10 bytes)
            self._bulk_write(cdb)

            # 2. Send 0xD0 phase query and read 1-byte phase indicator (0x00 = not ready yet -> re-query)
            phase = 0
            deadline = time.monotonic() + max(5.0, float(self._read_timeout_s))
            attempt = 0
            while True:
                self._bulk_write(b"\xd0")
                phase_pkt = self._bulk_read_once(1)
                if len(phase_pkt) != 1:
                    raise UsbTransportError(f"0xD0 페이즈 응답 길이 이상: {phase_pkt!r}")
                phase = phase_pkt[0]
                if phase != 0x00:
                    break
                if time.monotonic() >= deadline:
                    try:
                        self.reset_pipes()
                    except Exception:
                        pass
                    raise UsbTransportError(f"0xD0 페이즈 대기 시간 초과 (CDB={cdb.hex(' ')})")
                time.sleep(0.001 if attempt < 50 else 0.005)
                attempt += 1

            # 3. Handle Data Phase depending on scanner's reported bus phase
            data_in = bytearray()
            if phase == 0x03:
                if direction != self.DIR_IN:
                    raise UsbTransportError(f"페이즈 불일치: 스캐너는 DATA-IN(0x03)을 요구했으나 호스트 방향은 {direction}")
                remaining = alloc_len
                step = chunk_size
                first_iter = True
                while remaining > 0:
                    req = min(remaining, step)
                    got = self._bulk_read_once(req)
                    data_in.extend(got)
                    if len(got) == 0:
                        break
                    # If first packet is shorter than requested, adopt its length or finish if short packet
                    if first_iter and len(got) < req:
                        if len(got) % self.summary.max_packet_size != 0:
                            break
                        step = len(got)
                    elif len(got) < req:
                        break
                    remaining -= len(got)
                    first_iter = False
            elif phase == 0x02:
                if direction != self.DIR_OUT:
                    raise UsbTransportError(f"페이즈 불일치: 스캐너는 DATA-OUT(0x02)을 요구했으나 호스트 방향은 {direction}")
                if data_out:
                    self._bulk_write(data_out)
            elif phase == 0x01:
                # Either DIR_NONE command completed, or command hit Check Condition before data transfer
                pass
            elif phase == 0x40:
                # Register read fallback path
                reg_buf = ctypes.create_string_buffer(4)
                ret = wintypes.DWORD(0)
                self._k32.DeviceIoControl(
                    self._handle, IOCTL_READ_REGISTERS,
                    None, 0, reg_buf, 4, ctypes.byref(ret), None,
                )
                return bytes(data_in), decode_sense(reg_buf.raw[: ret.value])
            else:
                raise UsbTransportError(f"알 수 없는 스캐너 페이즈 바이트: 0x{phase:02X} (CDB={cdb.hex(' ')})")

            # 4. Status / Sense phase
            if is_usb2_sense:
                self._bulk_write(b"\x06")
            sense_raw = self._bulk_read_once(18)
            sense = decode_sense(sense_raw)
            return bytes(data_in), sense

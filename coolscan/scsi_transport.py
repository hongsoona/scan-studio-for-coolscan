# SPDX-License-Identifier: GPL-3.0-or-later
"""Native Windows scsiscan.sys transport for Coolscan 4000 ED (LS-4000) & 9000 ED (LS-9000) FireWire/SBP-2 scanners."""
from __future__ import annotations

import ctypes
import sys
import threading
from typing import Optional

if sys.platform == "win32":
    from ctypes import wintypes
else:
    wintypes = None  # type: ignore[assignment]

from .sense_codes import SenseInfo, decode_sense
from .transport import DeviceSummary, ScannerTransport, TransportError

FILE_DEVICE_SCANNER = 0x19
METHOD_BUFFERED = 0
METHOD_OUT_DIRECT = 2
FILE_ANY_ACCESS = 0

IOCTL_SCSISCAN_CMD = (FILE_DEVICE_SCANNER << 16) | (FILE_ANY_ACCESS << 14) | (0x004 << 2) | METHOD_OUT_DIRECT
IOCTL_SCSISCAN_SET_TIMEOUT = (FILE_DEVICE_SCANNER << 16) | (FILE_ANY_ACCESS << 14) | (0x007 << 2) | METHOD_BUFFERED

SRB_FLAGS_NO_DATA_TRANSFER = 0x00000000
SRB_FLAGS_DATA_IN = 0x00000040
SRB_FLAGS_DATA_OUT = 0x00000080

SRB_STATUS_SUCCESS = 0x01
SRB_STATUS_ERROR = 0x04
SRB_STATUS_DATA_OVERRUN = 0x12
SRB_STATUS_AUTOSENSE_VALID = 0x80

_FATAL_WIN_ERRORS = {5, 6, 21, 22, 31, 121, 1167}

ERROR_FILE_NOT_FOUND = 2
ERROR_INVALID_HANDLE = 6
ERROR_OPERATION_ABORTED = 995
ERROR_IO_PENDING = 997
ERROR_DEVICE_NOT_CONNECTED = 1167
ERROR_NOT_FOUND = 1168
FILE_FLAG_OVERLAPPED = 0x40000000
_DISCONNECT_WIN_ERRORS = {
    ERROR_FILE_NOT_FOUND,
    ERROR_INVALID_HANDLE,
    ERROR_DEVICE_NOT_CONNECTED,
}


SUPPORTED_SCSI_MODELS = (
    ("LS-4000", "LS-4000", "Coolscan 4000 ED (LS-4000)"),
    ("LS-9000", "LS-9000", "Super Coolscan 9000 ED (LS-9000)"),
)

if sys.platform == "win32":
    class _OVERLAPPED(ctypes.Structure):
        _fields_ = [
            ("Internal", ctypes.c_size_t),
            ("InternalHigh", ctypes.c_size_t),
            ("Offset", wintypes.DWORD),
            ("OffsetHigh", wintypes.DWORD),
            ("hEvent", wintypes.HANDLE),
        ]

    class _SCSISCAN_CMD(ctypes.Structure):
        _fields_ = [
            ("Reserved1", wintypes.ULONG),
            ("Size", wintypes.ULONG),
            ("SrbFlags", wintypes.ULONG),
            ("CdbLength", ctypes.c_ubyte),
            ("SenseLength", ctypes.c_ubyte),
            ("Reserved2", ctypes.c_ubyte),
            ("Reserved3", ctypes.c_ubyte),
            ("TransferLength", wintypes.ULONG),
            ("Cdb", ctypes.c_ubyte * 16),
            ("pSrbStatus", ctypes.POINTER(ctypes.c_ubyte)),
            ("pSenseBuffer", ctypes.POINTER(ctypes.c_ubyte)),
        ]


class ScsiTransportError(TransportError):
    """Low-level FireWire / scsiscan.sys transport failure."""


def _is_supported_scsi_product(product: str) -> bool:
    upper = (product or "").upper()
    return any(prefix in upper for prefix, _, _ in SUPPORTED_SCSI_MODELS)


def _map_scsi_model(product: str) -> tuple[str, str]:
    upper = (product or "").upper()
    for prefix, code, label in SUPPORTED_SCSI_MODELS:
        if prefix in upper:
            return code, label
    code = product.split()[0] if product else "LS-4000"
    return code, (product.strip() or "Coolscan 4000 ED")


def _device_io_control_overlapped(
    k32,
    handle: int,
    ioctl_code: int,
    in_buf,
    in_size: int,
    out_buf,
    out_size: int,
) -> tuple[bool, int, int]:
    """Execute DeviceIoControl on a FILE_FLAG_OVERLAPPED handle so CancelIoEx can abort it."""
    event = k32.CreateEventW(None, True, False, None)
    if not event:
        err = ctypes.get_last_error()
        return False, int(err), 0

    ov = _OVERLAPPED()
    ov.hEvent = wintypes.HANDLE(event)
    ret = wintypes.DWORD(0)
    try:
        ok = k32.DeviceIoControl(
            wintypes.HANDLE(handle),
            ioctl_code,
            in_buf,
            in_size,
            out_buf,
            out_size,
            ctypes.byref(ret),
            ctypes.byref(ov),
        )
        if ok:
            return True, 0, int(ret.value)

        err = ctypes.get_last_error()
        if err != ERROR_IO_PENDING:
            return False, int(err), int(ret.value)

        ok_wait = k32.GetOverlappedResult(
            wintypes.HANDLE(handle),
            ctypes.byref(ov),
            ctypes.byref(ret),
            True,
        )
        if ok_wait:
            return True, 0, int(ret.value)
        err_wait = ctypes.get_last_error()
        return False, int(err_wait), int(ret.value)
    finally:
        k32.CloseHandle(wintypes.HANDLE(event))


def _exec_raw_ioctl(
    k32,
    handle: int,
    cdb: bytes,
    direction: int,
    data_out: bytes = b"",
    alloc_len: int = 0,
    overlapped: bool = False,
) -> tuple[bool, int, int, bytes, bytes]:
    """Execute one IOCTL_SCSISCAN_CMD call and return (ok, win_err, srb_status, sense_raw, data_in)."""
    if len(cdb) > 16:
        raise ScsiTransportError(f"CDB 길이 초과 ({len(cdb)}B > 16B)")

    cmd = _SCSISCAN_CMD()
    cmd.Size = ctypes.sizeof(_SCSISCAN_CMD)
    cmd.CdbLength = len(cdb)
    cmd.SenseLength = 18
    for i, b in enumerate(cdb):
        cmd.Cdb[i] = b

    srb_st = ctypes.c_ubyte(0)
    sense_arr = (ctypes.c_ubyte * 18)()
    cmd.pSrbStatus = ctypes.pointer(srb_st)
    cmd.pSenseBuffer = sense_arr

    out_buf = None
    out_len = 0
    if direction == ScannerTransport.DIR_IN:
        cmd.SrbFlags = SRB_FLAGS_DATA_IN
        cmd.TransferLength = max(0, int(alloc_len))
        if cmd.TransferLength > 0:
            out_buf = ctypes.create_string_buffer(cmd.TransferLength)
            out_len = cmd.TransferLength
    elif direction == ScannerTransport.DIR_OUT:
        cmd.SrbFlags = SRB_FLAGS_DATA_OUT
        cmd.TransferLength = len(data_out)
        if data_out:
            out_buf = ctypes.create_string_buffer(data_out, len(data_out))
            out_len = len(data_out)
    else:
        cmd.SrbFlags = SRB_FLAGS_NO_DATA_TRANSFER
        cmd.TransferLength = 0

    if overlapped:
        ok, err, n_ret = _device_io_control_overlapped(
            k32,
            handle,
            IOCTL_SCSISCAN_CMD,
            ctypes.byref(cmd),
            ctypes.sizeof(cmd),
            out_buf,
            out_len,
        )
    else:
        ret = wintypes.DWORD(0)
        ok_raw = k32.DeviceIoControl(
            handle,
            IOCTL_SCSISCAN_CMD,
            ctypes.byref(cmd),
            ctypes.sizeof(cmd),
            out_buf,
            out_len,
            ctypes.byref(ret),
            None,
        )
        ok = bool(ok_raw)
        err = 0 if ok else int(ctypes.get_last_error())
        n_ret = int(ret.value)

    data_in = out_buf.raw[:n_ret] if (direction == ScannerTransport.DIR_IN and out_buf is not None) else b""
    return bool(ok), int(err), int(srb_st.value), bytes(sense_arr), data_in


class ScsiScanTransport(ScannerTransport):
    """Direct Win32 scsiscan.sys client for Coolscan 4000 ED (LS-4000) & 9000 ED (LS-9000) FireWire/SBP-2 scanners."""

    def __init__(self, device_path: Optional[str] = None, read_timeout_s: int = 30, write_timeout_s: int = 15):
        super().__init__()
        if sys.platform != "win32":
            raise ScsiTransportError("ScsiScanTransport(scsiscan.sys FireWire)는 Windows 전용입니다.")
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.CreateFileW.restype = wintypes.HANDLE
        self._k32.CreateEventW.restype = wintypes.HANDLE
        self._handle: Optional[int] = None
        self._device_path = device_path
        self._read_timeout_s = read_timeout_s
        self._write_timeout_s = write_timeout_s
        self._io_lock = threading.RLock()
        self._needs_recovery: bool = False

    @property
    def is_open(self) -> bool:
        return self._handle is not None

    @property
    def needs_recovery(self) -> bool:
        return self._needs_recovery

    @classmethod
    def discover(cls) -> list[DeviceSummary]:
        if sys.platform != "win32":
            return []
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateFileW.restype = wintypes.HANDLE
        invalid = wintypes.HANDLE(-1).value
        found: list[DeviceSummary] = []

        for idx in range(16):
            path = rf"\\.\Scanner{idx}"
            h = k32.CreateFileW(
                path,
                0x80000000 | 0x40000000,
                0x00000001 | 0x00000002,
                None,
                3,  # OPEN_EXISTING
                0,
                None,
            )
            if h == invalid:
                continue
            try:
                ok, _err, srb_st, _sense_raw, data = _exec_raw_ioctl(
                    k32,
                    h,
                    bytes([0x12, 0x00, 0x00, 0x00, 96, 0x00]),
                    cls.DIR_IN,
                    alloc_len=96,
                )
                if not ok or (srb_st & 0x3F) not in (SRB_STATUS_SUCCESS, SRB_STATUS_DATA_OVERRUN):
                    continue
                if len(data) < 36:
                    continue
                product = data[16:32].decode("ascii", errors="replace").strip()
                revision = data[32:36].decode("ascii", errors="replace").strip()
                if not _is_supported_scsi_product(product):
                    continue
                code, model_label = _map_scsi_model(product)
                found.append(
                    DeviceSummary(
                        device_path=path,
                        bus_type="firewire",
                        model_name=model_label,
                        product_code=code,
                        revision=revision,
                    )
                )
            finally:
                k32.CloseHandle(h)
        return found

    def open(self) -> DeviceSummary:
        with self._io_lock:
            if self._handle is not None and self.summary is not None:
                return self.summary

            if self._device_path is None:
                devices = self.discover()
                if not devices:
                    raise ScsiTransportError(
                        "연결된 Coolscan FireWire(SBP-2) 스캐너(4000 ED / 9000 ED)를 찾지 못했습니다. 전원 및 IEEE 1394 케이블을 확인해 주세요.",
                        disconnected=True,
                    )
                target = devices[0]
            else:
                devices = [d for d in self.discover() if d.device_path.lower() == self._device_path.lower()]
                if not devices:
                    raise ScsiTransportError(
                        f"{self._device_path} 포트에서 Coolscan FireWire(SBP-2) 스캐너(4000 ED / 9000 ED)를 열 수 없습니다.",
                        disconnected=True,
                    )
                target = devices[0]

            invalid = wintypes.HANDLE(-1).value
            h = self._k32.CreateFileW(
                target.device_path,
                0x80000000 | 0x40000000,
                0,  # Exclusive lock while session is open
                None,
                3,  # OPEN_EXISTING
                FILE_FLAG_OVERLAPPED,
                None,
            )
            if h == invalid:
                # Fallback to shared mode if STI / WIA service holds a shared handle
                h = self._k32.CreateFileW(
                    target.device_path,
                    0x80000000 | 0x40000000,
                    0x00000001 | 0x00000002,
                    None,
                    3,
                    FILE_FLAG_OVERLAPPED,
                    None,
                )
            if h == invalid:
                err = ctypes.get_last_error()
                raise ScsiTransportError(
                    f"{target.device_path} 열기 실패 (WinError {err}: {ctypes.FormatError(err).strip()}). "
                    "다른 스캐너 소프트웨어가 장치를 점유 중이면 먼저 종료해 주세요.",
                    winerror=err,
                    disconnected=err in _DISCONNECT_WIN_ERRORS,
                )

            self._handle = h
            self.summary = target
            self._needs_recovery = False
            self.set_timeouts(self._read_timeout_s, self._write_timeout_s)
            return target

    def close(self) -> None:
        with self._io_lock:
            if self._handle is not None:
                self._k32.CloseHandle(self._handle)
                self._handle = None
            self.summary = None

    def cancel_io(self) -> None:
        """Cancel pending FireWire SCSI I/O without acquiring _io_lock."""
        handle = self._handle
        if handle is None:
            return
        ok = self._k32.CancelIoEx(wintypes.HANDLE(handle), None)
        if not ok:
            err = ctypes.get_last_error()
            if err == ERROR_NOT_FOUND:
                return
            raise ScsiTransportError(
                f"FireWire I/O 취소 실패 (WinError {err}: {ctypes.FormatError(err).strip()})",
                winerror=err,
                disconnected=err in (ERROR_INVALID_HANDLE, ERROR_DEVICE_NOT_CONNECTED),
            )

    def set_timeouts(self, read_s: int, write_s: int, event_s: int = 5) -> None:
        del event_s
        with self._io_lock:
            self._read_timeout_s = read_s
            self._write_timeout_s = write_s
            if self._handle is None:
                return
            timeout_val = wintypes.ULONG(max(5, int(read_s), int(write_s)))
            _device_io_control_overlapped(
                self._k32,
                self._handle,
                IOCTL_SCSISCAN_SET_TIMEOUT,
                ctypes.byref(timeout_val),
                ctypes.sizeof(timeout_val),
                None,
                0,
            )

    def recover(self) -> None:
        with self._io_lock:
            was_open = self._handle is not None
            target_path = self.summary.device_path if self.summary is not None else self._device_path
            if was_open:
                try:
                    self.cancel_io()
                except Exception:
                    pass
                self.close()
                if self._device_path is None and target_path is not None:
                    self._device_path = target_path
                self.open()
                self.set_timeouts(self._read_timeout_s, self._write_timeout_s)
            self._needs_recovery = False

    def execute_cdb(
        self,
        cdb: bytes,
        direction: int = ScannerTransport.DIR_NONE,
        data_out: bytes = b"",
        alloc_len: int = 0,
        chunk_size: int = 65536,
    ) -> tuple[bytes, SenseInfo]:
        """Execute a SCSI CDB over Windows scsiscan.sys (IOCTL_SCSISCAN_CMD)."""
        del chunk_size
        with self._io_lock:
            if self._handle is None or self.summary is None:
                self.open()
            assert self._handle is not None

            ok, err, srb_status, sense_raw, data_in = _exec_raw_ioctl(
                self._k32,
                self._handle,
                cdb=cdb,
                direction=direction,
                data_out=data_out,
                alloc_len=alloc_len,
                overlapped=True,
            )

            if not ok and err == ERROR_OPERATION_ABORTED:
                self._needs_recovery = True
                raise ScsiTransportError(
                    f"FireWire SCSI I/O 중단됨 (CDB={cdb.hex(' ')}, WinError {err}: {ctypes.FormatError(err).strip()})",
                    winerror=ERROR_OPERATION_ABORTED,
                    disconnected=False,
                    aborted=True,
                )

            base_status = srb_status & 0x3F
            has_sense = bool(srb_status & SRB_STATUS_AUTOSENSE_VALID)

            if has_sense:
                return data_in, decode_sense(sense_raw)

            if not ok:
                if err in _FATAL_WIN_ERRORS:
                    self.close()
                raise ScsiTransportError(
                    f"FireWire SCSI IOCTL 실패 (CDB={cdb.hex(' ')}, WinError {err}: {ctypes.FormatError(err).strip()})",
                    winerror=err,
                    disconnected=err in (ERROR_INVALID_HANDLE, ERROR_DEVICE_NOT_CONNECTED),
                )

            if base_status == SRB_STATUS_SUCCESS or (base_status == SRB_STATUS_DATA_OVERRUN and direction == self.DIR_IN):
                return data_in, SenseInfo(b"", 0, 0, 0, 0)

            if base_status == SRB_STATUS_ERROR and cdb[0] != 0x03:
                rs_ok, rs_err, rs_st, _rs_sen, rs_data = _exec_raw_ioctl(
                    self._k32,
                    self._handle,
                    cdb=bytes([0x03, 0x00, 0x00, 0x00, 18, 0x00]),
                    direction=self.DIR_IN,
                    alloc_len=18,
                    overlapped=True,
                )
                if not rs_ok and rs_err == ERROR_OPERATION_ABORTED:
                    self._needs_recovery = True
                    raise ScsiTransportError(
                        f"FireWire SCSI I/O 중단됨 (CDB=03 00 00 00 12 00, WinError {rs_err})",
                        winerror=ERROR_OPERATION_ABORTED,
                        disconnected=False,
                        aborted=True,
                    )
                if rs_ok and (rs_st & 0x3F) in (SRB_STATUS_SUCCESS, SRB_STATUS_DATA_OVERRUN) and rs_data:
                    return data_in, decode_sense(rs_data)

            raise ScsiTransportError(f"SCSI SRB 오류: srb_status=0x{srb_status:02X}, CDB={cdb.hex(' ')}")

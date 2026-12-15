# SPDX-License-Identifier: GPL-3.0-or-later
"""Scan Studio for coolscan (V ED / 5000 ED / 4000 ED / 9000 ED) cross-platform transport and scanning engine."""

__version__ = "1.1.3"

from .panorama import (
    PanoramaTilePlan,
    SeamStitchStats,
    detect_frozen_scanlines,
    estimate_panorama_tile_count,
    plan_panorama_tiles_mm,
    stitch_panorama_tiles,
)
from .processing import (
    RenderParams,
    append_scan_debug_log,
    compute_raw_ir_stats,
    develop_film_frame,
    develop_film_frame_pair,
    prepare_ir_analysis,
    remove_dust_ir,
    remove_dust_ir_density,
    restore_from_ir_analysis,
    save_image,
    save_raw_ir_dump,
)
from .scanner import (
    AdapterInfo,
    CoolscanScanner,
    DiagnosticSnapshot,
    ScanResult,
    ScannerIdentity,
    ScannerProfile,
    prepend_leading_edge_to_overview,
)
from .libusb_transport import LibUsbScanTransport, LibUsbTransportError
from .scsi_transport import ScsiScanTransport, ScsiTransportError
from .sense_codes import SenseInfo, decode_sense
from .simulator import SimulatedCoolscanScanner
from .transport import (
    DeviceSummary,
    ScannerTransport,
    TransportError,
    create_transport,
    discover_all_scanners,
)
from .usb_transport import UsbDeviceSummary, UsbScanTransport, UsbTransportError

__all__ = [
    "__version__",
    "SenseInfo",
    "decode_sense",
    "DeviceSummary",
    "ScannerTransport",
    "TransportError",
    "discover_all_scanners",
    "create_transport",
    "UsbDeviceSummary",
    "UsbScanTransport",
    "UsbTransportError",
    "LibUsbScanTransport",
    "LibUsbTransportError",
    "ScsiScanTransport",
    "ScsiTransportError",
    "ScannerProfile",
    "CoolscanScanner",
    "SimulatedCoolscanScanner",
    "AdapterInfo",
    "ScannerIdentity",
    "DiagnosticSnapshot",
    "ScanResult",
    "prepend_leading_edge_to_overview",
    "PanoramaTilePlan",
    "SeamStitchStats",
    "detect_frozen_scanlines",
    "estimate_panorama_tile_count",
    "plan_panorama_tiles_mm",
    "stitch_panorama_tiles",
    "RenderParams",
    "append_scan_debug_log",
    "compute_raw_ir_stats",
    "develop_film_frame",
    "develop_film_frame_pair",
    "prepare_ir_analysis",
    "remove_dust_ir",
    "remove_dust_ir_density",
    "restore_from_ir_analysis",
    "save_image",
    "save_raw_ir_dump",
]

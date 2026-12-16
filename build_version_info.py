# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate PyInstaller Windows PE VSVersionInfo file from coolscan.__version__."""
from __future__ import annotations

import argparse
from pathlib import Path
import re


def _read_default_version() -> str:
    init_py = Path(__file__).resolve().parent / "coolscan" / "__init__.py"
    text = init_py.read_text(encoding="utf-8")
    m = re.search(r'^__version__\s*=\s*["\']([^"\']+)["\']', text, re.MULTILINE)
    if not m:
        raise RuntimeError(f"__version__ not found in {init_py}")
    return m.group(1)


def _parse_version_tuple(version_str: str) -> tuple[int, int, int, int]:
    core = version_str.split("-", 1)[0].split("+", 1)[0]
    parts = [int(p) for p in core.split(".") if p.isdigit()]
    while len(parts) < 4:
        parts.append(0)
    return tuple(parts[:4])  # type: ignore[return-value]


def build_version_info_text(version_str: str) -> str:
    v_tuple = _parse_version_tuple(version_str)
    v_dot = ".".join(str(x) for x in v_tuple)
    exe_name = f"ScanStudioForCoolscan_v{version_str}.exe"
    return f"""# UTF-8
VSVersionInfo(
  ffi=FixedFileInfo(
    filevers={v_tuple},
    prodvers={v_tuple},
    mask=0x3f,
    flags=0x0,
    OS=0x40004,
    fileType=0x1,
    subtype=0x0,
    date=(0, 0)
  ),
  kids=[
    StringFileInfo(
      [
        StringTable(
          '040904B0',
          [
            StringStruct('CompanyName', 'presstheshutter'),
            StringStruct('FileDescription', 'Scan Studio for coolscan (V ED / 4000 ED / 5000 ED / 9000 ED)'),
            StringStruct('FileVersion', '{v_dot}'),
            StringStruct('InternalName', 'ScanStudioForCoolscan'),
            StringStruct('LegalCopyright', 'Copyright (C) 2026 presstheshutter (GPL-3.0-or-later)'),
            StringStruct('OriginalFilename', '{exe_name}'),
            StringStruct('ProductName', 'Scan Studio for coolscan'),
            StringStruct('ProductVersion', '{v_dot}')
          ]
        )
      ]
    ),
    VarFileInfo([VarStruct('Translation', [1033, 1200])])
  ]
)
"""


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate PyInstaller VSVersionInfo file.")
    parser.add_argument("--version", default=None, help="Override semantic version string")
    parser.add_argument("--output", default="build/version_info.txt", help="Output path")
    args = parser.parse_args()

    version_str = args.version or _read_default_version()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(build_version_info_text(version_str), encoding="utf-8")
    print(f"Generated {out_path} for version {version_str}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

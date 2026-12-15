---
name: coolscan-regression-audit
description: >-
  Use this skill after implementing features or bug fixes in Scan Studio for coolscan
  to verify 4-model (LS-50, LS-4000, LS-5000, LS-9000) and Windows/macOS compatibility,
  ensure untouched model calibration constants were not modified, check historical GUI/QSettings
  traps, and add/run mock-hardware and headless-GUI unit tests.
---

# Coolscan Regression Audit (4기종 × 2OS 회귀 검증)

`LS-50`, `LS-4000`, `LS-5000`, `LS-9000` 4기종과 Windows/macOS 양 플랫폼 경로에서 회귀가 발생하지 않았는지 점검하고 모의 하드웨어·GUI 단위 테스트로 검증하는 절차입니다.

## 1. 4기종 × 2OS 영향 매트릭스 점검

변경한 코드가 아래 기종별·플랫폼별 분기(`ScannerProfile`, `profile.model_key`, `sys.platform`)를 존중하는지 확인한다.

| 기종 | OS / 전송 백엔드 | 비트 심도 / MS | 핵심 프로토콜·기구 차이 |
| :--- | :--- | :--- | :--- |
| `LS-50` (V ED) | Win `usbscan.sys` / macOS `libusb` | 14-bit / 불가 | USB 512B 패딩, SA-21 `0x88`/`0x8F` 프레임 테이블(`LS50_MAX_BASE_MUD`), `0xE0/0xB4` 연속 프리뷰 |
| `LS-4000` (4000 ED) | Win FireWire `scsiscan.sys` | 14-bit / 지원 | `0x88 + 0x8F` 단일 좌표계, `FILE_FLAG_OVERLAPPED` + `CancelIoEx` 취소, 64라인 청크 |
| `LS-5000` (5000 ED) | macOS `libusb` / Win `usbscan.sys` | 16-bit / 지원 | `LS5000_OVERVIEW_LINE_PITCH_MUD`, 400 DPI 자동 Y보정 프로브, 높은 IR 노이즈 바닥 |
| `LS-9000` (9000 ED) | Win FireWire `scsiscan.sys` | 16-bit / 지원 | 전동 홀더 Y 직접 주소 지정, VPD `0x10..0x1F`/`0xC1` 홀더 감지, 13B `0xE1`, `83×83 DPI` 단일 패스(`scan_kind=0x02`) + 동적 게인, Zone 0 AF(`<= 12776 MUD`), Zone 1/2 타일(`<= 63 mm`) |

## 2. 타 기종 독립 상수 비접촉 검증

`git diff coolscan/scanner.py`를 확인하여 **작업 대상이 아닌 기종의 독립 보정 상수**가 변경되지 않았는지 반드시 점검한다.

- `LS50_Y_OFFSET_MM`, `LS50_Y_SCALE`, `LS50_OVERVIEW_LINE_PITCH_MUD`, `LS50_MAX_BASE_MUD`
- `LS4000_Y_OFFSET_MM`
- `LS5000_Y_OFFSET_MM`, `LS5000_Y_SCALE`, `LS5000_OVERVIEW_LINE_PITCH_MUD`
- `LS9000_Y_OFFSET_MM`, `LS9000_OVERVIEW83_GAIN`
- 모델별 `probe_dpi` 및 단일 패스 최대 길이 제한

## 3. 과거 회귀 함정 체크리스트

- [ ] **Windows Tab 1 최소 창 폭**: `coolscan/gui/main_window.py`에 위젯/체크박스를 추가한 경우 Windows 환경에서 최소 가로폭 `<= 1340px` 기준을 깨지 않는가?
- [ ] **PyQt5 시그널 인자 오연결**: `QPushButton.clicked(bool)` 등 시그널을 선택적 인자가 있는 메서드에 직접 연결해 `bool` 값이 `count_override` 등에 잘못 바인딩되지 않는가?
- [ ] **`QSettings` 스키마·기본값 보호**: 기본값이나 저장 키를 변경할 때 1회 마이그레이션 버전 키(예: `strip/y_offset_schema_version`, `app/auto_y_cal_default_v2`)를 사용해 기존 사용자 및 타 기종 설정을 보존하는가?
- [ ] **이미지 처리(`coolscan/processing.py`) 안전성**:
  - `LS-50`과 `LS-5000`의 IR 노이즈 바닥 차이가 `>22%` 안전장치·배경 오탐을 유발하지 않는가?
  - 톤 통계 ROI 마진 변경 시 일반 프레임(`<= 4%` 테두리) 기존 동작과 은염 흑백 필름 IR 우회 경로가 유지되는가?
- [ ] **시뮬레이터 동기화**: 스캐너 프로토콜/상태 머신을 바꿨다면 `coolscan/simulator.py`의 모의 동작도 일관되는가?

## 4. 모의 하드웨어 · Headless GUI 테스트 작성 및 실행

1. `tests/test_panorama.py`의 `_MockCoolscanTransport` 및 `QT_QPA_PLATFORM=offscreen` 패턴을 재사용해 신규 동작/회귀 방지 테스트를 추가한다.
   - 협업 머지 충돌을 줄이기 위해 기존 테스트 메서드를 불필요하게 수정하지 말고 파일 하단부에 신규 테스트 메서드를 추가한다.
2. 전체 단위·GUI 회귀 테스트를 실행한다:
   ```powershell
   python -m unittest tests/test_panorama.py -v
   ```
3. 실행 결과에서 전체 통과 건수(스킵/완화 없이 모두 통과했는지)와 검증된 기종·OS 범위를 보고한다.

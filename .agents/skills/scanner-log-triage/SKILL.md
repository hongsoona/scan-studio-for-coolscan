---
name: scanner-log-triage
description: >-
  Use this skill when diagnosing Coolscan hardware failures, user bug reports,
  logs/startup_diag.log or logs/scan_debug.log entries, and SCSI Sense/CDB/VPD/telemetry
  errors to isolate root causes and draft mock-hardware reproduction tests.
---

# Scanner Log Triage (실기 진단 로그 · SCSI Sense 트러블슈팅)

사용자 버그 제보, `logs/startup_diag.log`, `logs/scan_debug.log`를 분석해 하드웨어·드라이버·OS·프로토콜 원인을 분리하고 재현 테스트 초안까지 도출하는 절차입니다.

## 1. 로그 유형 판별 및 핵심 정보 추출

1. **실행 실패 / 무음 종료 (`logs/startup_diag.log`)**
   - `frozen`, `python`, `os`, `machine`으로 실행 환경 확인
   - `cpu_features: PF_AVX=... PF_AVX2=...` 및 `compat_env` 확인
   - 실패한 마지막 `[STEP 1~7]` 단계와 `[UNHANDLED EXCEPTION]` / `[STARTUP FAILED]` / `faulthandler` 스택 트레이스 추출
2. **스캔 · 프리뷰 · 급지 · 통신 오류 (`logs/scan_debug.log`)**
   - 연결된 스캐너 모델(`LS-50` / `LS-4000` / `LS-5000` / `LS-9000`), 전송 백엔드(`usbscan` / `scsiscan` / `libusb`), 장착 어댑터·홀더(`SA-21`, `FH-869*`, `FH-835*`) 확인
   - 실패 직전의 CDB 오퍼레이션 코드, `SenseInfo(SK/ASC/ASCQ)`, VPD/0xE1 텔레메트리, Y 오프셋·해상도·슬롯 정보 추출

## 2. 도메인 레퍼런스 대조

세부 Sense 코드표, 기종별 정상 시퀀스, 기지 증상 진단 트리는 아래 레퍼런스를 열어 대조한다:

- [SCSI Sense 코드 및 모델별 시퀀스 레퍼런스](./references/scsi-and-sequences.md)

## 3. 원인 계층 분리

추출한 증상을 다음 3개 계층 중 하나로 분리한다.

1. **하드웨어 · 필름 · 물리 계층**: 필름 끝단 말림, 롤러 미끄러짐, SA-21 광학 센서 오감지, 어댑터 접점 불량, 케이블/전원 차단
2. **OS · 드라이버 · 패키징 계층**: `usbscan.sys` / `scsiscan.sys`(SilverFast 드라이버 공용 포함) / `libusb-1.0.dylib` 탐색 실패, 구형 CPU AVX2 크래시, VC++ 런타임 누락, 백신/SmartScreen 차단
3. **애플리케이션 프로토콜 · 상태 머신 계층**: CDB 파라미터/좌표 클램핑 오류, 특정 Sense 코드에 대한 재시도/복구 누락, `83 DPI` 게인 보정·프레임 정렬·UI 상태 불일치

## 4. 후속 액션 및 모의 재현 테스트 초안

1. 사용자 확인 또는 우회 안내가 필요한 항목을 정리한다 (예: `슬롯 프리뷰` 체크박스로 `0xE0/0xB4` 우회, Windows 포터블 ZIP 사용, 로그 첨부 요청).
2. 앱 프로토콜/상태 머신 버그로 판단되면 `tests/test_panorama.py`의 `_MockCoolscanTransport`에 문제의 Sense 응답 또는 CDB 시퀀스를 주입하는 단위 테스트 초안을 설계해 `coolscan-regression-audit` 절차로 검증한다.

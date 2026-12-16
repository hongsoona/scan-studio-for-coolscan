---
summary: Coolscan V ED (LS-50), Coolscan 4000 ED (LS-4000), Super Coolscan 5000 ED (LS-5000), Super Coolscan 9000 ED (LS-9000) 4기종 및 Windows/macOS 크로스플랫폼 필수 호환·분기 개발 지침
---

# Scan Studio for Coolscan 프로젝트 개발 지침

1. **필수 4기종 및 크로스플랫폼 호환성 (`LS-50` · `LS-4000` · `LS-5000` · `LS-9000` / Windows · macOS)**
   - 별도 언급이 없는 한 모든 신규 기능 개발 및 버그 수정은 아래 4기종 및 지원 OS 경로에서 모두 정상 호환되도록 구현한다.
     - **Nikon Coolscan V ED (`LS-50`)**: USB (`usbscan.sys` on Windows / `libusb` on macOS, 14-bit)
     - **Nikon Coolscan 4000 ED (`LS-4000`)**: FireWire / IEEE 1394 (`scsiscan.sys` on Windows, 14-bit, 멀티샘플링 지원)
     - **Nikon Super Coolscan 5000 ED (`LS-5000`)**: USB (`libusb` on macOS / `usbscan.sys` on Windows, 16-bit, 멀티샘플링 지원)
     - **Nikon Super Coolscan 9000 ED (`LS-9000`)**: FireWire / IEEE 1394 (`scsiscan.sys` on Windows, 16-bit, 멀티샘플링·VPD 홀더 감지·83 DPI 단일 패스 오버뷰 및 동적 게인 보정·중형 612/617 파노라마 지원)

2. **모델별·플랫폼별·어댑터별 통신 및 동작 분기 기본 원칙**
   - 동일한 사용자 기능이라도 SCSI/벤더 CDB 파라미터, USB 512바이트 패딩, 연속 프리뷰(97 DPI / LS-9000 83 DPI) 데이터 포맷 및 라인 피치, Y 스케일·오프셋, `0x88`/`0x8F` 프레임 이송 테이블(LS-9000은 전동 홀더 직접 Y 주소 지정), AF 범위(LS-9000 Zone 0 클램핑), 파노라마 타일 상한(LS-9000 Zone 1/2 `<= 63 mm`), 자동 Y보정 프로브 해상도(`probe_dpi`), 출력 비트 심도(14-bit/16-bit), 멀티샘플링 지원 여부, OS 전송 백엔드 등이 모델과 플랫폼마다 다를 수 있다.
   - 어댑터별 동작 분기를 명확히 유지한다: `SA-21`(35mm 스트립), `MA-21`(`is_single_slide_adapter` 단일 슬라이드 마운트 — `0x88`/`0x8F` 이송 테이블 생략, 수동 배출, 자동 Y보정·선단 보강·파노라마·스트립 컬러/노출 잠금 비활성), `LS-9000` `SL-1` 고정 홀더(`FH-869*`, `FH-835*` — 끝단 빈 여백 트림 우회, 홀더 교체 시 VPD·배지 자동 갱신 및 `strip_height_mm` 엄격 클램핑) 간 분기가 서로 충돌하지 않도록 구현한다.
   - 따라서 코드 내에서 `ScannerProfile` / `profile.model_key`, 어댑터 상태(`is_single_slide_adapter` / 홀더 모델) 및 `sys.platform` 기준으로 분기를 설계·구현하는 것을 기본 원칙으로 한다.
   - 한 모델의 실측 보정값을 수정할 때 타 모델의 독립 상수(`LS50_Y_SCALE`, `LS50_Y_OFFSET_MM`, `LS50_OVERVIEW_LINE_PITCH_MUD`, `LS4000_Y_OFFSET_MM`, `LS5000_Y_SCALE`, `LS5000_Y_OFFSET_MM`, `LS5000_OVERVIEW_LINE_PITCH_MUD`, `LS5000_MAX_BASE_MUD`, `LS5000_SLOT6_Y_CORR_MM`, `SLIDE_FIXED_EXPOSURES`, `LS9000_Y_OFFSET_MM`, `LS9000_OVERVIEW83_GAIN`, `LS9000_MAX_DUAL_EXPOSURE`, `LS9000_SLIDE_FIXED_EXPOSURES`, `LS9000_FH835M_X_ORIGIN_MUD`, `probe_dpi` 등)를 절대 건드리지 않는다.

3. **4기종 회귀 검증 원칙**
   - 한 기종 실기에서 수정·검증한 변경사항이라도 나머지 기종(`LS-50` ↔ `LS-4000` ↔ `LS-5000` ↔ `LS-9000`) 및 Windows/macOS·어댑터 분기 경로의 회귀 여부를 `tests/test_panorama.py`, `tests/test_ma21_hdr_it8.py` 등 모의 하드웨어 프로토콜·GUI 단위 테스트로 반드시 확인한다.

4. **브랜치 기반 개선 작업 및 이력 보존 롤백 원칙**
   - 개선 작업은 특별한 요청이 없는 한 별도 브랜치(Branch)를 생성해 진행하고, 동작 및 회귀 테스트 확인을 마친 뒤 머지한다.
   - 이전 상태로 되돌리기를 할 때는 이력을 삭제하는 방식 대신 `git revert`를 사용해 롤백 이력까지 함께 남도록 한다.

5. **주요 기능 불변 규칙 (듀얼 노출 · 슬라이드/IT8 · 노출 잠금)**
   - **듀얼 노출 (Dual Exposure)** 공식 용어를 유지하며(상표명 미사용), 듀얼 노출 ON 시 멀티샘플링은 UI·워커·백엔드 모두 `1x`로 상호 배타 고정하고 Pass-2 종료 후 기준 노출을 반드시 복원한다.
   - `스트립 컬러,노출 잠금` ON 시 `프레임 자동 AE 사용`은 자동 비활성화(해제 시 직전 사용자 상태 복원)하며, `슬라이드 자동 레벨`은 잠금 ON일 때도 통스트립 기준으로 정상 동작하고 IT8 ICC 프로파일 적용 시에만 비활성화한다.
   - `RenderParams.saturation` 기본값은 `1.0`으로 유지한다(C-41 네거티브 전용 내부 채도 계수 `0.92`는 `coolscan/processing.py` 내부에서만 분리 적용한다).

6. **라이선스 · 의존성 · 디버그 로그 규칙**
   - 모든 소스 파일의 `GPL-3.0-or-later` 라이선스 헤더를 유지한다.
   - 신규 외부 패키지를 추가할 때는 `requirements.txt`를 함께 동기화한다.
   - 실기 스캔 좌표·노출·IR 진단 시 `logs/scan_debug.log`(macOS 번들 실행 시 `~/Library/Logs/ScanStudioForCoolscan/scan_debug.log`)를 우선 확인한다.

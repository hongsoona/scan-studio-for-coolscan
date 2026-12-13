---
summary: Coolscan V ED (LS-50), Super Coolscan 5000 ED (LS-5000) 및 Coolscan 4000 ED (LS-4000) 전 기종 필수 호환 및 모델별 분기 개발 지침
---

# Scan Studio for Coolscan 프로젝트 개발 지침

1. **필수 기종 호환성 (`LS-50`, `LS-5000` & `LS-4000`)**
   - 별도 언급이 없는 한 모든 신규 기능 개발 및 버그 수정은 **Nikon Coolscan V ED (`LS-50`, USB / Windows `usbscan.sys` & macOS `libusb`)**, **Nikon Super Coolscan 5000 ED (`LS-5000`, USB / Windows `usbscan.sys` & macOS `libusb`)**, 그리고 **Nikon Coolscan 4000 ED (`LS-4000`, FireWire / Windows `scsiscan.sys`)** 기종 모두에서 정상 호환되도록 구현한다.

2. **모델별 통신·동작 분기 기본 원칙**
   - 동일한 사용자 기능이라도 SCSI/벤더 CDB 파라미터, USB 512바이트 패딩, 연속 프리뷰(97 DPI) 데이터 포맷 및 피치, Y 스케일·오프셋, `0x88`/`0x8F` 프레임 이송 테이블, 14/16-bit 색 깊이 및 멀티샘플링 지원 여부 등 통신 방식과 펌웨어 동작 신호가 모델마다 다를 수 있다.
   - 따라서 코드 내에서 `ScannerProfile` / `profile.model_key` (및 OS별 전송 계층 분기 `sys.platform`) 기준으로 모델별 분기를 설계·구현하는 것을 기본 원칙으로 한다.

3. **전 기종 회귀 검증 원칙**
   - 한쪽 기종 또는 한쪽 OS 실기에서 수정·검증한 변경사항이라도 다른 기종(`LS-50` ↔ `LS-5000` ↔ `LS-4000`) 및 Windows/macOS 경로의 회귀 여부를 `tests/test_panorama.py` 등 모의 하드웨어 프로토콜·GUI 단위 테스트로 반드시 확인한다.

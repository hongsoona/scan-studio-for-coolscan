**한국어** | [English](README_EN.md)

# Scan Studio for coolscan

실기기 검증을 마친 **Coolscan V ED (LS-50 · USB)**, **Coolscan 4000 ED (LS-4000 · FireWire)**, **Super Coolscan 5000 ED (LS-5000 · USB)** 및 **Super Coolscan 9000 ED (LS-9000 · FireWire)** 필름 스캐너와 **SA-21** · **MA-21** / **LS-9000 필름 홀더 (`FH-869G` · `FH-869S` · `FH-869GR` · `FH-835S` · `FH-835M`)**를 직접 제어하기 위해 Python(PyQt5)으로 제작한 독립 오픈소스 스캔·현상 워크플로우 애플리케이션입니다.

구형 Nikon Scan 소프트웨어나 TWAIN 계층 없이 SANE `coolscan3` 프로토콜 참조를 바탕으로 Windows 표준 커널 드라이버(`usbscan.sys` / `scsiscan.sys`) 및 macOS `PyUSB` + `libusb-1.0` Raw SCSI over USB 경로를 통해 표준 SCSI CDB 및 스캐너 제어 커맨드를 직접 전송합니다.

---

## 주요 기능

- **통스트립 연속 프리뷰 (97 DPI / LS-9000 83 DPI 고속 스캔) 및 자동 프레임 정렬:**
  - SA-21에 필름 삽입 시 자동 감지(TUR 폴링) 후 6컷 전체 파노라마를 한 번에 연속 스캔(`scan_kind=0x02`)합니다. (`LS-50` / `LS-5000` 전용 97 DPI 패딩 디코더, `0xE0/0xB4` 종료 시 SA-21 자체 배출 감지·안내 및 `7 MUD` `0x8F` 원점 정렬 기반 선택형 **`슬롯 프리뷰`** 우회 옵션 지원)
  - **LS-9000 ED 홀더 전체 고속 프리뷰 (`83×83 DPI` 단일 패스, ~25초):** `VPD 0xC1 (0x0053)` 네이티브 썸네일 모드(`scan_kind=0x02`)로 `FH-869*` 유효 영역(`53.5 × 202.0 mm`) 및 `FH-835M` 5슬롯 전체(`37.5 × 255.0 mm`, X 원점 자동 중앙 정렬)를 1회 연속 스캔합니다(미지원 환경 시 비네팅 방지 3패스 `666×333` 자동 폴백). 홀더 교체(`FH-835M ↔ FH-869*`) 시 VPD·상단 배지·유효 치수를 자동 동기화해 롱스트립과 실제 프리뷰 외곽을 정확히 일치시키며, 직전 `666×333` 프로브와 동일 ROI를 비교해 83 DPI 오버뷰의 실시간 채널별 게인(`1.0×` / `5.82×` 등)을 추가 스캔 없이 동적 보정합니다.
  - 스트립 오른쪽 끝의 긴 빈 여백을 정밀 정리(연속 97 DPI `+4`라인 및 `1.5 mm` 여백 보존 / `< 3.0 mm` 안전 가드로 `y_mm=0` 및 `px/mm` 불변 유지)하며, 컷 간 어두운 경계선을 분석해 프레임 박스를 피치 중앙에 대칭 정렬하는 **`자동 위치 맞춤`**(35mm 6컷 `38.0 mm`, XPan 3컷 `66.5 mm`, 중형 6×4.5~6×9 및 P27 7컷, 네거티브·슬라이드 포지티브 Dmax 경계 지원)을 제공합니다.
  - **MA-21 단일 슬라이드 마운트 어댑터 자동 모드:** `MA-21` 장착이 감지되면 자동으로 단일 슬라이드 모드로 전환해 `37.84 × 25.06 mm` 프리뷰와 중앙 정렬된 `36.0 × 24.0 mm` 초기 프레임을 생성합니다. `0x88`/`0x8F` 스트립 이송 테이블을 생략하고 수동 배출 방식에 맞춰 배출 UI를 숨기며, 스트립 전용 옵션(자동 Y보정·선단 보강·파노라마·슬롯 프리뷰·스트립 컬러/노출 잠금 등)을 기존 사용자 설정을 보존한 채 자동 비활성화합니다.
  - 스트립 캔버스 확대/축소율 표시, 컷 추가/삭제, 모델별 단일 패스 최대 길이(`37.84 mm` / LS-9000 `83.67 mm`) 가드 및 TX-1 등 선단 여백이 짧은 필름을 위한 선택형 **`선단 보강`** 옵션(`hw_y=0` 선단 추가 스캔 병합)을 제공합니다.
- **단일 패스 · 무이음새 파노라마 고해상도 스캔 (최대 4000 DPI · 14-bit / 16-bit):**
  - `400 / 500 / 666 / 800 / 1000 / 1333 / 2000 / 4000 DPI` 하드웨어 네이티브 해상도와 모델별 최대 원샷 스캔 영역(35mm `5959 × 3946 px` / `37.84 × 25.06 mm`, **LS-9000 중형 `56.9 × 83.7 mm`**)을 단일 패스로 스캔합니다. (**`LS-5000` · `LS-9000` 네이티브 16-bit** 출력, `LS-50` / `LS-4000` 14-bit 출력 지원)
  - **LS-5000 ED 4000 DPI 2-Line 동시 CCD 고속 스캔 (`스캔 속도: 고속 (2-Line CCD)` / `일반 (1-Line)`):** `LS-5000` 4000 DPI 스캔 시 전용 2-Line CCD 동시 판독(`coolscan/ls5000_twoline.py`, `w[44]=0x40`, `0x09/0x80` → `DTC=0x87` 협력 레코드 파싱·디인터리빙·노출 100% 유지)으로 스캔 속도를 크게 단축합니다(`LS-50` · `LS-4000` 및 4000 DPI 미만에서는 기존 `1-Line` 모드 유지).
  - **LS-9000 ED 네이티브 3-라인 동시 CCD 스캔 (`CCD 모드: 표준 (3-라인)` / `Super Fine (1-라인)`):** `LS-9000` 광학 약수 해상도(`4000 / 2000 / 1333 / 1000 / 666 DPI`, IT8 제외)에서 물리 3-라인 CCD 동시 판독(`coolscan/ls9000_threeline.py`, `w[44]=0x40`, 36-MUD 밴드 정렬, 광학 전 폭 `pitch` 박스 평균화, 6회 `0x09/80/XX` 협조 핸드셰이크, 노출 100% 유지)과 폐루프 3-CCD 게인 평탄화(`±1.5%` 한도, 수직 그라데이션 보존)로 스캔 속도를 최대 약 2.4배 높이고 1컷 빠른 프리뷰도 `666×666 DPI` 3-라인으로 제공합니다.
  - **LS-9000 홀더별 포맷 프리셋:** VPD `0x10..0x1F`로 장착 홀더를 자동 판별하며, 중형 120/220(`6×4.5` 4컷, `6×6` 3컷, `6×7`·`6×8`·`6×9` 2컷, **핫셀블라드 `P27` 56×24 7컷**), `FH-835S`(35mm 2줄 12컷), `FH-835M`(35mm 슬라이드 5컷) 원클릭 배치를 지원합니다.
  - **`파노라마 모드` (`XPan 65mm` · LS-9000 중형 `612` 2타일 / `617` 3타일):** 단일 패스 한계(`6×9 83.5 mm <= 83.67 mm` 1타일 보장)를 넘는 와이드 포맷은 자동 균등 오버랩 타일 분할(`plan_ls9000_panorama_tiles_mm`: LS-9000 Zone 1/2 광학 비네팅 방지 `Tile 1 <= 74 mm`, `Tile 2..N <= 63 mm`, `612 = 2T`, `617 = 3T` 균등 오버랩 및 자동 위치 맞춤 포맷/피치 유지) 후 2D 상호상관 정합·이음새 블렌딩(`coolscan/panorama.py`) 및 정지 스캔라인 감지기(`detect_frozen_scanlines`)로 16-bit RGB+IR 무이음새 합성합니다.
  - 멀티라인 청크 `READ(0x28)` 전송 및 **Windows USB `IOCTL_CANCEL_IO` / FireWire `FILE_FLAG_OVERLAPPED` + `CancelIoEx` / macOS `libusb` 협조적 취소** 기반 즉시 작업 중단 및 `0x05/2C/00` 자동 복구를 지원합니다.
- **SA-21 슬롯 경계 안전 제어 및 Y 오프셋 보정:**
  - `SET BOUNDARY (0x2A/0x88)` 6슬롯 구조(`6000 MUD` 단위) 및 `0x8F` 프레임 이송 테이블을 일원화해, `LS-50`·`LS-4000`·`LS-5000` 전 기종에서 단일·파노라마·자동 Y보정 좌표 정합과 `0x02/04/02` 초기화·배출 자동 복구를 제공합니다(`LS-5000 + SA-21` F6 6번 슬롯 경계 상한 `LS5000_MAX_BASE_MUD = 854` 가드 및 말단 롤러 편차 `-0.52 mm` 자동 보정 포함).
  - **기본 활성 자동 Y 오프셋 보정 (`프리뷰 시 자동 Y보정`):** 통스트립 프리뷰 직후 저해상도 프로브(`LS-5000` 400 DPI / `LS-50`·`LS-4000` 200 DPI) 교차상관과 모델별 오버뷰 라인 피치(`LS-5000` 전용 `LS5000_OVERVIEW_LINE_PITCH_MUD`)로 현재 스트립 삽입 오프셋(mm)을 자동 측정·적용합니다.
  - **수동 미세조정 & 빠른 프레임 프리뷰(미저장):** 모델별 `Y보정(mm)` UI 설정(구버전 `LS-4000` 설정 스키마 v2 자동 마이그레이션 포함)과 400 DPI 1패스 미저장 구도 확인 프리뷰(`선택 프레임 빠른 프리뷰`)를 지원합니다.
- **하드웨어 오토포커스(AF) · 자동 노출(AE) · 멀티샘플링 · 듀얼 노출 (Dual Exposure):**
  - 프레임 중심 좌표 기반 광학 오토포커스(`0xE0/0xA0` + `0xC1`, LS-9000 Zone 0 안전 클램핑 포함, **`끄기` / `홀더당 1회` / `컷마다` 3-모드 + `재초점` 버튼**으로 홀더당 1회 AF 후 후속 컷 AF 생략 지원)와 중앙 30% 영역 측광 기반 RGB 채널별 자동 노출(`scan_kind=0x40`, LS-9000 `666×333` 선형 프로브 AE)을 지원합니다.
  - **Coolscan 4000 ED (`LS-4000`)**, **Super Coolscan 5000 ED (`LS-5000`)** 및 **Super Coolscan 9000 ED (`LS-9000`)**에서 `1x / 2x / 4x / 8x / 16x` 반복 스캔 평균화(메모리 절감형 `uint32` 누적)로 암부 노이즈를 저감합니다.
  - **듀얼 노출 (Dual Exposure, 2-Pass HDR):** 기종·어댑터에 무관하게 동작하는 내장 2-패스 HDR 파이프라인(`coolscan/hdr_exposure.py`)을 제공합니다. 기준 노출(Pass 1, IR 채널 포함)에 이어 `+1.5 EV` 또는 `+2.0 EV` 과노출 패스(Pass 2, Pass 1의 IR 채널 공유, LS-9000 실기 선형 상한 `4,000,000` 지원)를 스캔한 뒤 서브픽셀 정합 및 **채널별 코사인 테이퍼** 리니어 16-bit 병합(C-41 오렌지 마스크에서 Pass-2 Red가 먼저 포화되어도 Green/Blue 고SNR 유지)으로 슬라이드·고대비 필름의 암부 디테일을 복원하며, Pass 2 완료 후 기준 노출을 자동 복원하고 듀얼 노출 ON 시 멀티샘플링을 UI·워커·백엔드 전체에서 `1x`로 상호 배타 고정합니다. 슬라이드 모드에서는 기종별 실측 중성 고정 기준 노출(`SLIDE_FIXED_EXPOSURES` / `LS9000_SLIDE_FIXED_EXPOSURES`)을 사용해 오버뷰·IT8 캘리브레이션·실제 슬라이드 스캔 간 노출·화이트밸런스를 일관되게 유지합니다.
- **순수 Python 내장 IT8.7/1 캘리브레이션 & 3D cLUT ICC 색 관리:**
  - 외부 바이너리 의존성 없이(`coolscan/it8_calibration.py`, `coolscan/gui/it8_dialog.py`) **SilverFast 표준 및 Advanced IT8.7/1 타겟**의 캘리브레이션과 **`17×17×17` `A2B0` (`mft2`) 3D cLUT + Matrix+Shaper 겸용 ICC v2.4 프로파일** 생성·적용을 앱 내에서 완결합니다(지각 공간 Cholesky 3D 가우시안 RBF 잔차 피팅).
  - **ISO 12641 정밀 기하 정합:** 세로(`height > width`, 예: `FH-835M`) 타겟 자동 90° 시계방향 회전, `A01·A22·L22·L01` 4코너 자동/수동 정렬과 좌우 1열 돌출 24단계 그레이 웨지(`GS0..GS23`) 및 실시간 간격 미세조정을 지원하며, 타겟 바코드/코드 자동 인식, 공식 SilverFast 레퍼런스 조회·다운로드(`https://www.silverfast.com/it8calibration/en.html`) 및 로컬 `.txt`/`.it8` 레퍼런스 로드를 제공합니다.
  - 생성 시 **ΔE2000** 색차 검증 리포트를 제공하며, 프로파일 적용 시 6-단체 **사면체(Tetrahedral) 3D 보간**(`mft2`/`mft1` `XYZ`/`Lab` PCS 및 기존 Matrix+Shaper 호환), 외부 프로파일용 Bradford `wtpt → D50` 색순응, **Adobe식 Black Point Compensation (BPC)**, **휘도 보존 소프트 색역 클리핑**으로 16-bit 정밀도 `sRGB` / `AdobeRGB` / `Display P3` 변환 및 `16-bit TIFF` / `JPEG` ICC 임베드 저장을 수행합니다.
- **노리츠(Noritsu) 스타일 컷별 CMY·D · 회전 워크플로우 & `스트립 컬러,노출 잠금`:**
  - **컷별 CMY·D 색·농도 및 회전 보정:** Tab 2의 3×3 노리츠 CMY·D 키패드·실시간 상태 배지 및 키보드 단축키(`1~9`: 1스텝, `Shift+1~9`: 5스텝, `2`: CMY·D 초기화)와 Tab 1 스트립 캔버스 하단의 컴팩트 컷별 CMY·D·회전 바를 양방향 연동합니다. Tab 1 스트립 썸네일 위에 컷별 보정 오버레이·`SLD`·회전 배지가 실시간 표시되며, 프리뷰/스캔 완료 컷을 더블클릭하면 즉시 Tab 2로 이동합니다.
  - **Tab 1 / Tab 2 양방향 동기화 `스트립 컬러,노출 잠금` 및 슬라이드/노출 제어:**
    - **ON:** 통스트립 프리뷰에서 추출한 필름 베이스·농도·화이트밸런스 기준(`locked_calibration`)과 하드웨어 RGB 노출(AE)을 빠른 프리뷰, 개별 스캔, IR 먼지 복원 농도 경로(`density_f32`) 및 일괄 자동 저장 전체에 동일하게 고정하며, `프레임 자동 AE 사용`은 자동으로 비활성화됩니다(잠금 해제 시 직전 사용자 상태 복원). 함께 제공되는 세션 전용 **`현재 잠금 설정 유지`** 체크박스를 켜면 필름 배출 후 다음 스트립을 넣어도 이전 스트립의 노출·컬러·Spectral 베이스 잠금이 유지되며(앱 종료 시 자동 해제, `MA-21` 비활성화), 기준 노출과 프레임 노출이 3% 이상 차이날 경우 자동으로 비율 보정합니다.
    - **OFF:** 컷별 자동 현상 및 선택형 `프레임 자동 AE 사용`(기본 OFF)을 적용하며, 슬라이드 모드에서는 동적 포지티브 안내 라벨·초보자 툴팁과 선택형 `슬라이드 자동 레벨`(기본 OFF, IT8 ICC 적용 시 자동 비활성화)을 제공합니다.
- **IR v3 적외선 먼지·스크래치 자동 복원:**
  - 컬러 필름 스캔 시 적외선 채널(Window ID 9)을 동시 수신하며, 다중 각도 방향성 릿지(Directional Ridge) 검출 + 이중 경로 히스테리시스 + C-41 크로스토크 보정 + `64×64` 서브타일 Telea 인페인팅 및 국소 상관 그레인 합성으로 먼지와 미세·장거리 스크래치를 자동 복원합니다(은염 흑백 필름 자동 우회).
  - 민감도 무관 IR 분석 캐시와 `진단용 Raw RGB+IR 16-bit 덤프(raw_ir_dump)` 옵션을 제공합니다.
- **실시간 필름 현상(Tab 2) 및 백그라운드 일괄 저장:**
  - 컬러 네거티브(C-41), 흑백 네거티브(B&W), 슬라이드(Positive) 현상과 노출·대비·암/명부 클립·색온도·틴트·채도(전 필름 기본값 `1.00`, C-41 내부 `0.92` 색감 보정 분리 적용)·선명도·회전/좌우반전·실시간 히스토그램을 지원하며, 프레임 상하단 미노광 여백(`>4%`, 최대 `12%`) 자동 제외로 동일 스트립 내 톤 커브 일관성을 유지합니다. Tab 2에 8개 현상 슬라이더만 초기화하는 **`슬라이더 초기화`**, 선택된 필름 종류를 유지하는 **`보정값 초기화`**, 그리고 적용 중인 IT8 ICC 프로파일 메타 표시를 제공합니다.
  - **Spectral LED 네거티브 현상 엔진 (`coolscan/spectral.py`) & 상용 랩 컬러 룩 (`coolscan/lab_look.py`, 컬러 네거티브 전용):** 기존 `Classic` 엔진 외에 아날로그 게인 불변 광학 밀도(`ΔD`)와 협대역 RGB LED × C-41 염료 3×3 역산 행렬 기반의 **`Spectral (LED 역산)`** 엔진을 선택할 수 있습니다. 3종 스톡 프리셋(`Generic C-41` / `Portrait Neutral` / `Cool Daylight`), `unmix_strength` · `preflash` · `print_gamma_rgb` 제어, 조건수 `κ₂`·컷 ROI 기반 하이라이트 클리핑 경고(`> 0.1%`) 진단을 제공하며, 컷별 모드(Tab 2 컷 스포이드) 및 스트립 잠금 연동 모드(컷 박스 자동 숨김/복원 오버뷰 스포이드, 10%-trimmed circular mean)를 모두 지원합니다. 또한 `Classic`/`Spectral` 양쪽에 순흑(`0.0 → 0.0`) 보존 상용 미니랩 룩(**`Noritsu` · `Frontier` · `Kodak`**, 강도 `0~100%`, 기본 `75%`)을 적용할 수 있습니다(`흑백`·`슬라이드`·`Linear Raw TIFF` 완전 바이패스).
  - 비동기 `1400px` 프리뷰 워커(`결과 / 원본 네거티브 / IR 먼지 마스크`, 100% 등배, 원본 비교, 원본 픽셀 좌표 표시)로 UI 멈춤 없이 보정 결과를 확인할 수 있습니다.
  - 스캔과 분리된 FIFO 백그라운드 저장 워커(`ExportWorker`)로 `16-bit TIFF` / `고화질 JPEG(화질 1~100%)`을 즉시 저장하며, **스캔 완료 시 실제 성공 스캔 장수만큼 파일명 시작 번호(Sequential No)를 자동 증가·저장**합니다(중단/부분 실패 시 성공 컷만 반영, 덮어쓰기 방지 지원).
  - **외부 현상용 `16-bit Linear Raw TIFF` 저장 포맷 (Negative Lab Pro / Darktable Negadoctor / ColorPerfect 등):**
    - 저장 포맷에서 **`16-bit Linear Raw TIFF (NLP/외부 현상용)`**(`linear_tif`: 내부 현상을 생략하고 `<stem>_linear.tif` 단독 저장) 또는 **`16-bit Linear Raw TIFF + 확인용 JPG`**(`linear_both`: `<stem>_linear.tif` + 현상된 확인용 `<stem>.jpg` 동시 저장)를 선택할 수 있습니다.
    - 반전·오렌지 마스크 제거·감마·톤 커브·색온도·선명도·ICC 변환 없이 스캐너 원시 Gamma 1.0 데이터를 무압축 16-bit RGB TIFF + DPI 메타데이터로 보존하며, `IR 먼지 제거(ICE)` ON 시 컬러 네거티브·슬라이드 모두 정상 픽셀은 원본과 **100% bit-identical**하게 유지한 채 먼지/스크래치 영역만 선형 16-bit 공간에서 복원합니다(흑백 필름 자동 우회). 지정한 회전/좌우 반전은 그대로 반영되며, `<stem>_linear.tif`에는 출력 ICC 프로파일을 임베드하지 않습니다(`linear_both`의 확인용 `.jpg`는 기존 ICC 임베드 규칙 유지).
- **시뮬레이션 모드 내장:**
  - 실기기나 필름이 연결되지 않은 환경에서도 스트립 프리뷰, Y 오프셋 보정, 멀티샘플링, 현상 및 일괄 저장 파이프라인을 테스트할 수 있는 가상 스캐너 모드를 제공합니다.

---

## 지원 기기 및 어댑터 (실기 검증 대상)

- **검증된 스캐너 모델:**
  - **Coolscan V ED** (`LS-50`, USB — Windows / macOS)
  - **Coolscan 4000 ED** (`LS-4000`, FireWire / IEEE 1394 — Windows)
  - **Super Coolscan 5000 ED** (`LS-5000`, USB — macOS / Windows)
  - **Super Coolscan 9000 ED** (`LS-9000`, FireWire / IEEE 1394 — Windows, `scsiscan.sys` 드라이버 공용)
- **인터페이스:**
  - **Windows:** FireWire / IEEE 1394 (`scsiscan.sys` SBP-2 Raw SCSI — SilverFast 9 `scsiscan.sys` INF 환경과 드라이버 교체 없이 공용 가능, 동시 실행만 주의) 및 USB (`usbscan.sys` 벌크/패킷 Raw SCSI)
  - **macOS:** USB (`PyUSB` + `libusb-1.0` Raw SCSI over USB)
- **필름 어댑터 및 홀더:**
  - **35mm 어댑터:** **SA-21** (35mm 스트립 자동 급지, 2~6컷 / XPan 2~3컷), **MA-21** (35mm 단일 슬라이드 마운트 어댑터 — 자동 단일 슬라이드 모드 전환 및 수동 배출)
  - **LS-9000 홀더 (`SL-1` 전동 트레이):** **FH-869G** / **FH-869S** / **FH-869GR** (중형 120/220 스트립 — 6×4.5~6×9, P27 7컷, 612/617 파노라마), **FH-835S** (35mm 스트립 12컷), **FH-835M** (35mm 슬라이드 5컷)
- **드라이버 요구사항 (OS별 차이):**
  - **macOS (`LS-50` · `LS-5000` USB):** 별도 드라이버 설치가 전혀 필요 없습니다. `.app` 번들에 `libusb-1.0.dylib`가 내장되어 케이블만 연결하면 즉시 인식됩니다.
  - **Windows (`LS-50` · `LS-4000` · `LS-5000` · `LS-9000`):** 구형 Nikon Scan 4 프로그램이나 TWAIN은 필요 없지만, **장치 관리자 → `이미징 장치`에 스캐너가 노란 느낌표 없이 Windows 기본 커널 드라이버(`usbscan.sys` 또는 `scsiscan.sys`)로 연결**되어 있어야 합니다(`\\.\usbscan*` / `\\.\Scanner*` 경로 필요).
    - 이미 Nikon Scan / SilverFast 9 / 서명된 `usbscan.sys`·`scsiscan.sys` INF가 잡혀 있는 PC라면 **드라이버 교체 없이 그대로 공용**할 수 있습니다(동시 실행만 주의).
    - 처음 연결한 새 Windows PC에서 장치 관리자에 **노란 느낌표**가 뜬다면, **SilverFast 9 무료 데모** 또는 **VueScan 체험판**을 1회 설치해 서명된 커널 드라이버 매핑을 등록하거나 기존 64비트 `usbscan.sys`/`scsiscan.sys` INF를 연결한 뒤 본 프로그램을 실행하세요. *(참고: Zadig이나 일부 최신 VueScan이 USB 스캐너를 `WinUSB` 드라이버로 바인딩한 경우 `\\.\usbscan*` 경로가 생성되지 않아 현재 버전에서는 인식되지 않을 수 있습니다.)*

---

## 실행 파일 다운로드 (Windows / macOS · Python 설치 불필요)

Python이나 개발 환경을 설치하지 않은 경우에도 **GitHub Releases**에서 실행 패키지를 받아 바로 실행할 수 있습니다.

- **다운로드:** [GitHub Releases 최신 버전](https://github.com/presstheshutter/scan-studio-for-coolscan/releases/latest)
  - **Windows 포터블 ZIP (권장):** `ScanStudioForCoolscan_v1.3.0_win64_portable.zip` (압축 해제 후 실행 — 빠른 기동 및 백신 오탐 최소화, `USER_MANUAL.html` 포함)
  - **Windows 단일 실행 파일:** `ScanStudioForCoolscan_v1.3.0.exe` (파일 1개 실행용)
  - **macOS Apple Silicon (M1~M4):** `ScanStudioForCoolscan_v1.3.0_macos_arm64.zip` (압축 해제 후 `ScanStudioForCoolscan.app` 실행 · `libusb-1.0.dylib` 번들 포함, Intel Mac은 소스 실행 권장)
- **파일 버전 확인 (Windows):** 실행 파일 우클릭 → **속성 → 자세히** 탭에서 제품 버전(`1.3.0.0`) 및 저작권 정보를 확인할 수 있습니다.
- **무결성 검증:** 함께 제공되는 `.sha256` 파일로 파일 해시를 대조할 수 있습니다.
- **SmartScreen · 백신(AhnLab V3 등) · macOS Gatekeeper 차단 안내:**
  - **Windows:** 코드 서명 없는 오픈소스 배포본은 Windows SmartScreen 경고(**추가 정보 → 실행**)가 뜨거나, 일부 백신(**AhnLab V3**, Windows Defender 등)에서 오탐으로 실행을 차단할 수 있습니다. 실행이 막히는 경우 **포터블 ZIP(`_win64_portable.zip`)**을 사용하거나 백신 **검사 예외(허용)**에 등록하고 파일 속성 하단의 **차단 해제**를 체크해 주세요.
  - **macOS:** Apple 공증 전 오픈소스 앱이므로 처음 열 때 경고가 표시될 수 있습니다. 앱을 응용 프로그램(`/Applications`) 폴더로 옮긴 뒤 터미널에서 아래 명령으로 격리 속성을 해제하고 실행해 주세요.
    ```bash
    xattr -cr /Applications/ScanStudioForCoolscan.app
    ```
- **시작 오류 진단 로그:** 실행에 문제가 있을 경우 실행 파일과 같은 폴더의 `logs\startup_diag.log`(또는 `%TEMP%\ScanStudioForCoolscan_logs\startup_diag.log`)가 자동 생성됩니다.

---

## 설치, 실행 및 빌드 (소스 실행)

### Windows

```bash
pip install -r requirements.txt
python main.py
```

- **Windows 간편 실행:** `run_scan_studio.bat`
- **단일 실행 파일(`.exe`) 빌드:** `build_exe.bat` (PyInstaller 기반 경량 빌드 → `dist\ScanStudioForCoolscan_v1.3.0.exe`, PE 버전 정보 및 VC++ 런타임 DLL 자동 삽입)

### macOS (USB 스캐너: LS-5000 / LS-50)

```bash
brew install libusb
pip install -r requirements.txt
./run_scan_studio_macos.sh
```

- **macOS 단독 앱 번들(`.app`) 빌드:** `./build_macos.sh` (PyInstaller 기반 빌드 → `dist/ScanStudioForCoolscan.app`, `libusb-1.0.dylib` 및 사용자 매뉴얼 자동 번들링)

### 문서 및 변경 이력

- **인터랙티브 사용자 매뉴얼:** [USER_MANUAL.html](USER_MANUAL.html) (브라우저에서 바로 여는 오프라인 UI·Y보정·IR·Tab 2 가이드)
- **변경 이력:** 버전별 업데이트 내역은 [ChangeLog.txt](ChangeLog.txt)를 참고하세요.

---

## 프로젝트 구조

```text
scan-studio-for-coolscan/
├── .github/
│   ├── FUNDING.yml              # GitHub Sponsor (Ko-fi) 링크 설정
│   ├── ISSUE_TEMPLATE/          # 스캐너 모델·OS·로그 포함 버그 제보 양식
│   └── workflows/
│       └── release.yml          # 태그(v*) 푸시 시 Windows / macOS 자동 빌드·릴리즈 워크플로우
├── main.py                      # 애플리케이션 진입점 (PyQt5)
├── README.md                    # 한국어 프로젝트 안내 문서
├── README_EN.md                 # 영문 프로젝트 안내 문서 (English README)
├── run_scan_studio.bat          # Windows 간편 실행 스크립트
├── run_scan_studio_macos.sh     # macOS 간편 실행 스크립트 (libusb 경로 자동 탐색)
├── build_exe.bat                # Windows PyInstaller 단일 실행 파일 빌드 스크립트
├── build_macos.sh               # macOS PyInstaller .app 번들 빌드 스크립트
├── build_version_info.py        # Windows PE 버전 메타데이터(VSVersionInfo) 생성기
├── requirements.txt             # Python 의존성 패키지 목록 (PyQt5, numpy, opencv-python-headless, Pillow, 비Windows용 pyusb)
├── AGENTS.md                    # LS-50 / LS-4000 / LS-5000 / LS-9000 전 기종 및 Windows/macOS 호환·회귀 검증 개발 지침
├── LICENSE                      # GNU General Public License v3.0 (GPL-3.0-or-later)
├── NOTICE                       # 프로젝트 저작권 및 독립 프로젝트 고지
├── THIRD_PARTY_LICENSES.md      # 서드파티 오픈소스 라이선스 고지
├── USER_MANUAL.html             # 처음 사용자를 위한 오프라인 인터랙티브 HTML 사용자 매뉴얼
├── ChangeLog.txt                # 버전별 변경 이력
├── coolscan/
│   ├── __init__.py              # 공개 API 내보내기
│   ├── scanner.py               # CoolscanScanner 고수준 SCSI/Vendor 제어, Y 보정 및 스캔 엔진
│   ├── ls5000_twoline.py        # LS-5000 4000 DPI 2-Line 동시 CCD 스캔 협력 레코드 파서 및 디인터리버
│   ├── hdr_exposure.py          # 기종·어댑터 독립 2-패스 듀얼 노출(Dual Exposure) HDR 정합 및 16-bit 리니어 병합
│   ├── it8_calibration.py       # 순수 Python IT8.7/1(ISO 12641) 파싱, 17×17×17 3D cLUT + Matrix+Shaper ICC v2 생성/사면체 보간 및 ΔE2000 검증
│   ├── lab_look.py              # 상용 랩 컬러 룩 프리셋(Noritsu / Frontier / Kodak) 17-노트 커브 및 3×3 크로스토크 행렬
│   ├── spectral.py              # Spectral LED C-41 네거티브 역산 엔진, 10%-trimmed 스포이드, ROI 클리핑 및 노출 불일치 보정
│   ├── panorama.py              # 다중 타일 파노라마 플래너, 2D 스티칭 및 정지 스캔라인 감지기
│   ├── transport.py             # 전송 계층 추상화 및 플랫폼별 자동 기기 탐색
│   ├── scsi_transport.py        # Windows scsiscan.sys FireWire/SBP-2 OVERLAPPED SCSI CDB 전송
│   ├── usb_transport.py         # Windows usbscan.sys USB 벌크/패킷 전송 및 512B 패딩 처리
│   ├── libusb_transport.py      # macOS/비Windows PyUSB + libusb-1.0 Raw SCSI over USB 전송
│   ├── sense_codes.py           # SCSI Sense Key / ASC / ASCQ 디코더
│   ├── processing.py            # 필름 현상, Linear Raw TIFF 준비, 스트립 잠금 보정, 16-bit ICC 변환/임베드, IR v3 복원 및 Raw IR 덤프
│   ├── simulator.py             # 실기기 없는 환경용 스캐너 시뮬레이터
│   └── gui/
│       ├── __init__.py          # GUI 패키지 초기화
│       ├── main_window.py       # PyQt5 메인 GUI, 비동기 프리뷰/저장 워커 및 일괄 스캔 큐
│       ├── it8_dialog.py        # IT8.7/1 타겟 4코너·그레이 웨지 정렬, 레퍼런스 다운로드 및 ICC 생성 대화상자
│       ├── strip_canvas.py      # 통스트립 파노라마 캔버스 및 프레임 영역 편집기
│       └── histogram_widget.py  # 실시간 히스토그램 위젯
├── tests/
│   ├── test_panorama.py         # LS-50 / LS-4000 / LS-5000 / LS-9000 모의 하드웨어 프로토콜, 파노라마 및 GUI 회귀 테스트
│   ├── test_ma21_hdr_it8.py     # MA-21 어댑터, 듀얼 노출(Dual Exposure), IT8.7/1 ICC 및 슬라이드/UX 회귀 테스트
│   ├── test_linear_export.py    # 16-bit Linear Raw TIFF(linear_tif / linear_both), IR bit-identity 및 GUI/저장 회귀 테스트
│   ├── test_ls5000_twoline.py   # LS-5000 4000 DPI 2-Line CCD 격리, 협력 레코드, 디인터리빙 및 노출 유지 테스트
│   ├── test_spectral_engine.py  # Spectral LED 게인 불변성, 혼합 행렬 조건수, 프리셋 및 스포이드 아웃라이어 테스트
│   ├── test_roll_lock_persistence.py # 롤 단위 잠금 유지, 노출 비율 보정 및 헤드리스 GUI 회귀 테스트
│   └── test_lab_look_clut_hdr_fixes.py # 랩 룩, 3D cLUT ICC/사면체/BPC/Bradford, 스트립 잠금+IR 순흑, ROI 클리핑 및 채널별 HDR 테스트 (총 93종 테스트)
└── logs/
    └── scan_debug.log           # SET WINDOW / SCAN / 모터 좌표 / IR 진단 텔레메트리 로그
```

---

## 후원 및 유지보수 안내 (Support & Maintenance Policy)

- **무료 테스트 후 자발적 후원:**
  - [GitHub Releases](https://github.com/presstheshutter/scan-studio-for-coolscan/releases/latest)에서 배포되는 모든 빌드와 소스코드는 `GPL-3.0-or-later` 라이선스 하에 **완전 무료**로 제공됩니다.
  - 먼저 본인의 스캐너와 OS 환경에서 정상 동작을 충분히 확인해 보세요. 작업에 큰 도움이 되었다면 [Ko-fi (`ko-fi.com/presstheshutter`)](https://ko-fi.com/presstheshutter)를 통해 필름 한 롤 정도의 자발적 후원으로 응원해 주실 수 있습니다.
- **무보증(AS-IS) · 여가 시간 유지보수 원칙:**
  - 본 프로젝트는 본업이 있는 1인 개발자가 여가 시간에 유지보수하는 취미 오픈소스 프로젝트이며, 법적 보증(Warranty), 기능 추가 일정(ETA) 약속, 1:1 유선/이메일 기술 지원(SLA)은 제공하지 않습니다.
  - 버그 제보는 개인 메시지/이메일 대신 **스캐너 모델**, **OS**, `logs/startup_diag.log` 또는 `logs/scan_debug.log`를 포함하여 [GitHub Issues](https://github.com/presstheshutter/scan-studio-for-coolscan/issues)에 남겨 주세요.

---

## 저작권 및 라이선스 (License & Copyright)

- Copyright (C) 2026 **presstheshutter**
- 본 프로젝트는 **GNU General Public License v3.0 or later (`GPL-3.0-or-later`)** 라이선스 하에 배포됩니다.
- 상세 라이선스 전문과 고지 내용은 [LICENSE](LICENSE), [NOTICE](NOTICE), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)를 참고하세요.

---

## 상표권 및 비공식 프로젝트 고지 (Disclaimer)

본 소프트웨어는 독립적으로 개발된 오픈소스 프로젝트이며, 어떠한 스캐너 제조사와도 제휴, 후원 또는 보증 관계가 없습니다. 본 문서 및 소프트웨어에 언급된 제품명 및 모델명(`Coolscan V ED`, `LS-50`, `Coolscan 4000 ED`, `LS-4000`, `Super Coolscan 5000 ED`, `LS-5000`, `Super Coolscan 9000 ED`, `LS-9000`, `SA-21`, `MA-21`, `FH-869G`, `FH-869S`, `FH-835S`, `FH-835M` 등)은 각 소유자의 상표 또는 제품 식별 명칭이며, 오직 하드웨어 호환성 식별 목적으로만 사용됩니다.

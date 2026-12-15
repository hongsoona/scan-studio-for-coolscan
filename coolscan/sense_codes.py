# SPDX-License-Identifier: GPL-3.0-or-later
"""SCSI & Coolscan vendor-specific Sense Key / ASC / ASCQ decoder."""
from dataclasses import dataclass

SENSE_KEYS = {
    0x00: ("NO SENSE", "정상 (오류 없음)"),
    0x01: ("RECOVERED ERROR", "복구된 경고 (동작 완료)"),
    0x02: ("NOT READY", "준비 안 됨 (초기화 중이거나 필름 없음)"),
    0x03: ("MEDIUM ERROR", "필름/급지 오류 (SA-21 센서·롤러·필름 걸림)"),
    0x04: ("HARDWARE ERROR", "하드웨어/기구부 오류"),
    0x05: ("ILLEGAL REQUEST", "잘못된 명령 또는 현재 상태에서 수행 불가"),
    0x06: ("UNIT ATTENTION", "상태 변경 감지 (전원 켜짐 / 어댑터 탈착 / 필름 삽입)"),
    0x09: ("VENDOR SPECIFIC", "스캐너 벤더 전용 상태 코드"),
    0x0B: ("ABORTED COMMAND", "명령 중단됨"),
}

# Known SCSI + Coolscan (LS-50 / LS-4000 / LS-5000 / LS-9000) ASC/ASCQ table
ASC_TABLE: dict[tuple[int, int], tuple[str, str]] = {
    (0x00, 0x00): ("No additional sense information", "정상 대기 중"),
    (0x04, 0x00): ("Logical unit not ready, cause not reportable", "스캐너 준비 안 됨"),
    (0x04, 0x01): ("Logical unit is in process of becoming ready", "스캐너 초기화 / 워밍업(모터·광원 점검) 진행 중"),
    (0x04, 0x02): ("Initializing command required", "초기화 명령 필요"),
    (0x04, 0x03): ("Manual intervention required", "수동 조치 필요 (필름 걸림 등 확인)"),
    (0x15, 0x00): ("Random positioning error", "모터 위치 제어 오류"),
    (0x15, 0x01): ("Mechanical positioning error", "기구부(스텝 모터/롤러) 위치 이동 오차 발생"),
    (0x20, 0x00): ("Invalid command operation code", "지원하지 않는 명령 코드"),
    (0x24, 0x00): ("Invalid field in CDB", "CDB 파라미터 범위 오류"),
    (0x25, 0x00): ("Logical unit not supported", "지원하지 않는 논리 유닛"),
    (0x26, 0x00): ("Invalid field in parameter list", "스캔 윈도우/설정 파라미터 값 오류"),
    (0x28, 0x00): ("Not ready to ready change, medium may have changed", "필름 또는 어댑터(SA-21) 상태가 방금 변경됨"),
    (0x29, 0x00): ("Power on, reset, or bus device reset occurred", "스캐너 전원 켜짐 또는 리셋 직후 (정상 알림)"),
    (0x2C, 0x00): ("Command sequence error", "명령 시퀀스 오류 (스캔 데이터 준비 전 읽기 등)"),
    (0x2C, 0x02): ("Window combination invalid", "스캔 윈도우 조합 오류 (채널 간 설정 불일치)"),
    (0x3A, 0x00): ("Medium not present", "삽입된 필름이 없음"),
    (0x3B, 0x00): ("Sequential positioning error", "필름 이송(피드) 위치 오류"),
    (0x3B, 0x0D): ("Medium destination element full", "필름 이송 경로 막힘"),
    (0x3B, 0x0E): ("Medium source element empty", "급지할 필름이 감지되지 않음"),
    (0x3F, 0x03): ("Inquiry data has changed", "스캐너 구성/홀더 정보 변경됨 (VPD 갱신 필요)"),
    (0x3F, 0x04): ("Component device attached", "필름 홀더 또는 어댑터가 장착됨"),
    (0x53, 0x00): ("Media load or eject failed", "SA-21 필름 급지(Load) 또는 배출(Eject) 실패 — 롤러 미끄러짐/광학센서 미감지/필름 끝단 말림 가능성 높음"),
    (0x53, 0x01): ("Unload tape failure", "필름 배출(Eject) 실패 — 내부에 필름이 걸려 있는지 확인 필요"),
    (0x53, 0x02): ("Medium removal prevented", "필름 배출 잠금 상태"),
    (0x60, 0x00): ("Lamp failure", "광원(LED) 이상 감지"),
    (0x62, 0x00): ("Scan head positioning error", "스캔 캐리지(광학 헤드) 이동 오류"),
    (0x80, 0x00): ("Vendor error (0x80/0x00)", "벤더 전용 기구/센서 오류 (어댑터 또는 필름 센서 이상)"),
    (0x80, 0x01): ("Vendor status 0x80/0x01 (handshake / feed timeout)", "벤더 상태 0x80/01 (연속 프리뷰 0x28/0x87 핸드셰이크 또는 SA-21 필름 이송 시간 초과)"),
    (0x80, 0x02): ("Vendor film strip sensor error", "SA-21 필름 진입/끝단 광학 센서 감지 불일치"),
    (0x80, 0x03): ("Vendor adapter interlock error", "어댑터(SA-21) 장착 접점 불량 또는 미장착"),
    (0x80, 0x06): ("Cooperative action / REISSUE", "스캔 실행 확인(REISSUE) — 동일 SCAN 명령 재전송 필요"),
}


@dataclass(frozen=True)
class SenseInfo:
    raw: bytes
    status_byte: int
    sense_key: int
    asc: int
    ascq: int

    @property
    def is_ok(self) -> bool:
        return self.sense_key in (0x00, 0x01) and self.asc == 0x00 and self.ascq == 0x00

    @property
    def is_busy_warming_up(self) -> bool:
        return self.sense_key == 0x02 and self.asc == 0x04 and self.ascq == 0x01

    @property
    def is_init_required(self) -> bool:
        return self.sense_key == 0x02 and self.asc == 0x04 and self.ascq == 0x02

    @property
    def is_unit_attention(self) -> bool:
        return self.sense_key == 0x06

    @property
    def is_reissue(self) -> bool:
        return self.sense_key == 0x09 and self.asc == 0x80 and self.ascq == 0x06

    @property
    def key_name(self) -> str:
        return SENSE_KEYS.get(self.sense_key, (f"SK_0x{self.sense_key:02X}", "알 수 없는 상태"))[0]

    @property
    def key_desc_ko(self) -> str:
        return SENSE_KEYS.get(self.sense_key, (f"SK_0x{self.sense_key:02X}", "알 수 없는 상태"))[1]

    @property
    def detail_ko(self) -> str:
        if (self.asc, self.ascq) in ASC_TABLE:
            return ASC_TABLE[(self.asc, self.ascq)][1]
        if (self.asc, 0x00) in ASC_TABLE:
            base = ASC_TABLE[(self.asc, 0x00)][1]
            return f"{base} (세부코드 ASCQ=0x{self.ascq:02X})"
        return f"미등록 세부 코드 (SK=0x{self.sense_key:02X}, ASC=0x{self.asc:02X}, ASCQ=0x{self.ascq:02X})"

    def summary_ko(self) -> str:
        if self.is_ok:
            return "정상 (OK)"
        return f"[{self.key_name} 0x{self.sense_key:02X}/{self.asc:02X}/{self.ascq:02X}] {self.key_desc_ko} — {self.detail_ko}"


def decode_sense(buf: bytes) -> SenseInfo:
    """Decode either the 4-byte USB 0x06 status packet or standard 18-byte SCSI sense."""
    if not buf:
        return SenseInfo(b"", 0, 0, 0, 0)
    if len(buf) >= 14 and (buf[0] & 0x7E) in (0x70, 0x72):
        # Standard 18-byte SCSI fixed sense format
        sk = buf[2] & 0x0F
        asc = buf[12]
        ascq = buf[13]
        return SenseInfo(bytes(buf), buf[0], sk, asc, ascq)
    # 4-byte USB 0x06 status packet: [b0_flags, b1_sk, b2_asc, b3_ascq]
    b0 = buf[0]
    sk = (buf[1] & 0x0F) if len(buf) > 1 else 0
    asc = buf[2] if len(buf) > 2 else 0
    ascq = buf[3] if len(buf) > 3 else 0
    return SenseInfo(bytes(buf), b0, sk, asc, ascq)

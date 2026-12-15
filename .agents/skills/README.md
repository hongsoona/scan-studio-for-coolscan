# Scan Studio for coolscan — 팀 공용 에이전트 스킬 제안서

이 디렉터리(`.agents/skills/`)는 프로젝트 개발·협업·릴리즈 이력을 바탕으로 정리한 **팀 공용 Antigravity 스킬 4종** 초안입니다.  
공동작업자 검토 및 승인 후 `main`에 머지하면, 별도 로컬 설정 없이 저장소를 클론한 모든 팀원의 에이전트가 작업 맥락에 따라 자동으로 해당 스킬을 발견·적용합니다.

> **Rules(`AGENTS.md` / `GEMINI.md` / `.cursorrules`)와 Skills(`.agents/skills/`)의 역할 분리**
> - **Rules**: 항상 적용되는 불변 가드레일 (4기종 호환성 원칙, `main` 직접 커밋 금지, 최소 diff, `git revert` 원칙 등) — 기존 파일은 수정하지 않았습니다.
> - **Skills**: 특정 작업 시점에만 온디맨드(Progressive Disclosure)로 로드되는 실행 절차·체크리스트·도메인 레퍼런스입니다. 평소 대화에서는 컨텍스트를 차지하지 않습니다.

## 제안 스킬 목록

| 스킬명 | 경로 | 활성화 시점 (Trigger) | 주요 내용 |
| :--- | :--- | :--- | :--- |
| `release-cut` | [release-cut/SKILL.md](./release-cut/SKILL.md) | `vX.Y.Z` 신규 릴리즈 준비·버전 업 시 | `release/` 브랜치 분기, 6개+ 버전/문서 파일 동기화, `bug_report.yml` 기종 점검, 빌드·회귀 검증, 태그 릴리즈 절차 |
| `coolscan-regression-audit` | [coolscan-regression-audit/SKILL.md](./coolscan-regression-audit/SKILL.md) | 기능 추가·버그 수정 후 4기종/2OS 회귀 점검 시 | 4기종×2OS 매트릭스, 타 기종 독립 상수 비접촉 `git diff` 검증, 과거 GUI/QSettings 함정 체크, `_MockCoolscanTransport` 테스트 작성·실행 |
| `scanner-log-triage` | [scanner-log-triage/SKILL.md](./scanner-log-triage/SKILL.md) | 실기 오류, 사용자 버그 제보, `startup_diag.log` / `scan_debug.log` 분석 시 | 로그 유형별 핵심 필드 추출, [SCSI/모델 시퀀스 레퍼런스](./scanner-log-triage/references/scsi-and-sequences.md) 대조, 원인 계층 분리 및 모의 재현 테스트 초안 |
| `cross-platform-packaging` | [cross-platform-packaging/SKILL.md](./cross-platform-packaging/SKILL.md) | PyInstaller 빌드 스크립트, 의존성, 실행 진입점 수정 시 | `build_exe.bat` · `build_macos.sh` · `release.yml` 3곳 옵션 동기화, VC++ DLL·AVX2 가드·`libusb-1.0.dylib` 번들·줄바꿈(CRLF/LF) 검증 |

## 검토 및 도입 방법

1. 각 `SKILL.md`의 절차와 체크리스트에 누락되었거나 팀 규칙과 다른 부분이 있으면 코멘트/수정해 주세요.
2. 합의가 완료되면 `feat/team-agent-skills` 브랜치를 `main`에 머지해 팀 공용 스킬로 활성화합니다.

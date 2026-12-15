---
name: release-cut
description: >-
  Use this skill when preparing a new vX.Y.Z release of Scan Studio for coolscan,
  including bumping version numbers, synchronizing ChangeLog/README/manual/CI/issue
  templates, running packaging and regression checks, and cutting a release PR or tag.
---

# Release Cut (버전 릴리즈 및 문서·워크플로우 동기화)

`Scan Studio for coolscan`의 신규 버전(`vX.Y.Z`) 릴리즈를 준비할 때 누락 없이 버전, 한/영 문서, 오프라인 매뉴얼, GitHub Actions, 이슈 템플릿을 일괄 동기화하고 검증하는 절차입니다.

## 1. 브랜치 및 사전 확인

1. `git branch --show-current`로 현재 브랜치를 확인한다. (`main` 직접 커밋 및 승인 없는 `git push` 금지)
2. `git fetch origin main` 후 `release/vX.Y.Z` 브랜치를 생성·전환한다.
3. `git log -1` 및 최근 머지된 PR 목록을 확인해 이번 릴리즈에 포함될 변경사항 범위를 확정한다.

## 2. 버전·문서 일괄 동기화 체크리스트

아래 파일을 모두 점검하고 `X.Y.Z` 및 신규 지원 기종·기능을 일치시킨다.

- [ ] `coolscan/__init__.py`
  - `__version__ = "X.Y.Z"` 갱신
  - 모듈 docstring의 지원 기종 목록 확인 (`V ED / 5000 ED / 4000 ED / 9000 ED`)
- [ ] `ChangeLog.txt`
  - `[Unreleased]`(또는 최상단)에 `## [vX.Y.Z] - YYYY-MM-DD` 섹션 확정
  - 변경 항목별 수정 모듈 경로, 핵심 동작, 최종 회귀 테스트 총 종수를 명시
- [ ] `README.md` & `README_EN.md`
  - 다운로드 파일명 3종 버전 갱신:
    - `ScanStudioForCoolscan_vX.Y.Z_win64_portable.zip`
    - `ScanStudioForCoolscan_vX.Y.Z.exe`
    - `ScanStudioForCoolscan_vX.Y.Z_macos_arm64.zip`
  - Windows 실행 파일 속성 제품 버전 표기(`X.Y.Z.0`) 갱신
  - 신규 기능·지원 기종·알려진 제한사항을 한/영 양쪽 모두에 반영
- [ ] `USER_MANUAL.html`
  - `<title>`, 헤더/브랜드 서브타이틀, 본문, 하단 푸터, 인터랙티브 JS 설명 내 `vX.Y.Z` 일괄 갱신
  - 신규 UI 옵션·단축키·홀더 프리셋·파노라마/프리뷰 안내가 있다면 매뉴얼 본문/위젯에 반영
- [ ] `.github/workflows/release.yml`
  - `publish-release` 잡의 릴리즈 노트 본문(지원 기종 및 어댑터·홀더 목록)이 최신 상태인지 확인
  - 태그명(`vX.Y.Z`)과 `coolscan.__version__`(`X.Y.Z`) 일치 검증 스텝이 정상 동작하는 형태인지 확인
- [ ] `.github/ISSUE_TEMPLATE/bug_report.yml`
  - `scanner_model` 드롭다운에 현재 지원하는 4기종(`LS-50`, `LS-4000`, `LS-5000`, `LS-9000`)이 모두 포함되어 있는지 확인
- [ ] `build_version_info.py`
  - `FileDescription`, `ProductName`, `LegalCopyright` 메타데이터가 최신 상태인지 확인

## 3. 빌드·줄바꿈·회귀 검증

1. 이전 버전 문자열(`v1.1.x` 등)이 문서나 매뉴얼에 남아 있지 않은지 검색으로 확인한다.
2. Windows PE 버전 정보 생성 스크립트 동작을 확인한다:
   ```powershell
   python build_version_info.py --output build/version_info.txt
   ```
3. `cross-platform-packaging` 스킬 기준에 따라 `build_exe.bat`, `build_macos.sh`, `.github/workflows/release.yml` 간 `--hidden-import`, `--exclude-module`, `--add-data` 옵션이 어긋나지 않았는지 확인한다.
4. `.bat` 파일은 CRLF, `.sh` 파일은 LF 줄바꿈을 유지하는지 확인하고 `git diff --check`로 공백/충돌 마커를 점검한다.
5. 전체 회귀 테스트를 실행한다:
   ```powershell
   python -m unittest tests/test_panorama.py -v
   ```

## 4. PR 머지 및 태그 릴리즈

1. `release/vX.Y.Z` 브랜치에 변경사항을 커밋한다.
2. 사용자 승인 후 `origin/main`을 재동기화하고 푸시하여 PR을 머지한다.
3. `main`에 머지된 커밋에 대해 사용자 승인 후 `vX.Y.Z` 태그를 생성·푸시한다.
4. GitHub Actions(`build-windows`, `build-macos`, `publish-release`)가 3종 산출물 및 `.sha256` 파일을 정상 업로드했는지 확인한다.

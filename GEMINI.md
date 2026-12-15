# Git Collaboration & Conflict Prevention Rules

## 1. Branch & Git Safety (Strict)
- **NEVER commit or push directly to `main`.** Always verify the current branch (`git branch --show-current`) before any Git operation. If on `main`, create and switch to a feature branch (e.g., `feat/<task-name>` or `fix/<task-name>`) first.
- **No automatic `git push`:** You may create local commits as checkpoints when requested or after completing a verified subtask, but NEVER run `git push` without explicit user approval.
- **Pre-Push Sync:** Whenever the user asks to push or prepare a PR, ALWAYS run `git fetch origin main` and merge `origin/main` into the current branch first. Resolve any conflicts locally and verify the build before pushing.

## 2. Minimizing Merge Conflicts (Code Modification Scope)
- **Minimal Diff Principle:** Only modify lines and files strictly necessary for the requested feature or bug fix. Do NOT reformat, reorder imports, or refactor untouched code in shared files unless explicitly asked.
- **Avoid Global Refactoring:** Do not rename shared functions, move files across directories, or alter global config files (`package.json`, `.env.example`, shared CSS/theme files) without warning the user first, as another developer is actively working on the repository.
- **Modular Additions:** When adding new features, prefer creating new, self-contained files/components rather than appending large blocks of code to existing monolithic files.

## 3. Conflict Resolution Protocol
- When a merge conflict occurs with `origin/main`:
  1. Do NOT blindly accept "ours" or "theirs". Read both versions carefully to preserve the teammate's logic on `main` alongside our new changes.
  2. If the business logic or UI intent between `origin/main` and the current branch directly contradicts, pause and ask the user which behavior to prioritize before finalizing the merge.
  3. After resolving conflicts, remove all conflict markers (`<<<<<<<`, `=======`, `>>>>>>>`) and run the project's linter/build check to ensure nothing is broken.

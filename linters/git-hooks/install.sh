#!/usr/bin/env bash
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$REPO_ROOT"

if ! command -v pre-commit >/dev/null 2>&1; then
  echo "Aviso: pre-commit nao encontrado no PATH. Instale com: pip install pre-commit" >&2
  exit 1
fi

HOOKS_DIR="$(git rev-parse --git-path hooks)"
mkdir -p "$HOOKS_DIR"

pre-commit install --install-hooks \
  --hook-type pre-commit \
  --hook-type commit-msg \
  --hook-type pre-push

# Em Git worktrees, garante que os hooks fiquem ativos no diretorio resolvido pelo worktree.
COMMON_HOOKS_DIR="$(git rev-parse --git-common-dir)/hooks"
if [ "$HOOKS_DIR" != "$COMMON_HOOKS_DIR" ]; then
  for hook in pre-commit commit-msg pre-push; do
    if [ -f "$COMMON_HOOKS_DIR/$hook" ] && [ ! -e "$HOOKS_DIR/$hook" ]; then
      cp "$COMMON_HOOKS_DIR/$hook" "$HOOKS_DIR/$hook"
      chmod +x "$HOOKS_DIR/$hook"
    fi
  done
fi

echo "Hooks pre-commit, commit-msg e pre-push instalados com sucesso em $HOOKS_DIR."

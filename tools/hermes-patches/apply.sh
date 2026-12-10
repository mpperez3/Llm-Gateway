#!/usr/bin/env bash
# Re-apply the Hermes patches this project depends on, after every `hermes update`.
#
# `hermes update` pulls the upstream source into ~/.hermes/hermes-agent and drops local
# edits, so any patch listed here has to be re-applied. Each patch is a git diff against a
# known base commit; --3way lets git place it even when the surrounding lines moved, and the
# guard makes the script idempotent (running it twice is a no-op).
#
# Usage:  tools/hermes-patches/apply.sh [--check]
#   --check   only report whether each patch is applied (exit 1 when one is missing)
set -euo pipefail

HERMES_SRC="${HERMES_SRC:-$HOME/.hermes/hermes-agent}"
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
CHECK_ONLY=0
[[ "${1:-}" == "--check" ]] && CHECK_ONLY=1

PATCHES=(
  # create-in-project.patch: skills.create_in_project=true makes skill_manage(create) write
  # into <trusted-project>/.hermes/skills instead of ~/.hermes/skills (see the file header).
  "create-in-project.patch"
)

MARKER_create_in_project='flag = _skills_cfg_get("create_in_project")'

applied_marker() {
  case "$1" in
    create-in-project.patch) echo "$MARKER_create_in_project" ;;
    *) echo "" ;;
  esac
}

fail=0
for p in "${PATCHES[@]}"; do
  marker="$(applied_marker "$p")"
  if [[ -n "$marker" ]] && grep -qF "$marker" "$HERMES_SRC/agent/skill_utils.py" 2>/dev/null; then
    echo "[ok]    $p (ya aplicado)"
    continue
  fi
  if [[ $CHECK_ONLY -eq 1 ]]; then
    echo "[falta] $p"
    fail=1
    continue
  fi
  echo "[aplicando] $p"
  if git -C "$HERMES_SRC" apply --3way "$HERE/$p"; then
    echo "[ok]    $p aplicado"
  else
    echo "[ERROR] $p no aplica limpio: revisa el diff a mano y actualiza el parche"
    fail=1
  fi
done

if [[ $fail -eq 0 && $CHECK_ONLY -eq 0 ]]; then
  echo
  echo "Reinicia el gateway/sesión para que el cambio surta efecto (los módulos se importan una vez)."
fi
exit $fail

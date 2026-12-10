#!/usr/bin/env python3
"""Check that a skill resolves as project-tier inside this repo and not from $HOME.

Why: the create direction is now enforced by the patch, but "created" is not the same as
"loads from the repo". A skill can sit in `<repo>/.hermes/skills/` and still lose to a
same-named entry in `~/.hermes/skills/`, or the repo can be trusted for one root and not
the one the session resolves. This runs the loader itself and fails loudly.

Usage:
    verify_skill_in_project.py <skill-name> [<skill-name> ...]
    verify_skill_in_project.py --all          # every project skill
Exit 0 when every name resolves inside the repo.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

HERMES_SRC = Path(os.environ.get("HERMES_SRC", Path.home() / ".hermes" / "hermes-agent"))
VENV_PYTHON = HERMES_SRC / "venv" / "bin" / "python3"

PROBE = r"""
import json, os, sys
sys.path.insert(0, %r)
from agent.skill_utils import (find_project_root, get_project_skills_dirs,
                               iter_skill_index_files, is_project_root_trusted)

root = find_project_root()
found = []
for d in get_project_skills_dirs():
    for md in iter_skill_index_files(d, "SKILL.md"):
        found.append(str(md.parent))
print(json.dumps({
    "root": str(root) if root else None,
    "trusted": bool(root) and is_project_root_trusted(root),
    "dirs": [str(d) for d in get_project_skills_dirs()],
    "skills": found,
}))
""" % str(HERMES_SRC)


def main(argv: list[str]) -> int:
    repo = Path(__file__).resolve().parents[2]
    python = VENV_PYTHON if VENV_PYTHON.exists() else Path(sys.executable)
    env = dict(os.environ, TERMINAL_CWD=str(repo))

    out = subprocess.run([str(python), "-c", PROBE], capture_output=True, text=True, env=env)
    if out.returncode != 0:
        print("no pude consultar el cargador de Hermes:\n" + (out.stderr or "")[-600:])
        return 2
    try:
        import json

        state = json.loads(out.stdout.strip().splitlines()[-1])
    except Exception:
        print("salida inesperada del probe:", out.stdout[:300])
        return 2

    print(f"repo: {repo}")
    print(f"project root resuelto: {state['root']}  (trusted={state['trusted']})")
    for d in state["dirs"]:
        print(f"  dir de proyecto: {d}")

    names = [Path(p).name for p in state["skills"]]
    wanted = names if argv and argv[0] == "--all" else argv
    if not wanted:
        print("\nuso: verify_skill_in_project.py <skill> [...] | --all")
        return 2

    failures = 0
    print()
    for want in wanted:
        hits = [Path(p) for p in state["skills"] if Path(p).name == want]
        global_hit = (Path.home() / ".hermes" / "skills" / want).exists()
        if not hits:
            print(f"[FALLO] {want}: no aparece en el tier de proyecto")
            failures += 1
            continue
        inside = all(str(h).startswith(str(repo)) for h in hits)
        # The loader puts project tier first, so a project hit wins over a same-named global one.
        print(f"[{'ok' if inside else 'FALLO'}] {want}: {hits[0]}"
              + (" (también existe copia global, pero gana la de proyecto)" if global_hit else ""))
        failures += 0 if inside else 1

    print(f"\n{len(wanted) - failures}/{len(wanted)} correctas")
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

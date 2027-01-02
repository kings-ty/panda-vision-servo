"""Maintenance checks (docs/MAINTENANCE.md). Stdlib + vulture; run by tests/test_maintenance.py.

    python tools/maint.py            # print every finding; exit 1 if any
"""
from __future__ import annotations

import ast
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("panda_core", "scripts", "tests", "ros", "src", "reconstruction", "docker", "tools")
WHITELIST = ROOT / "tools" / "vulture_whitelist.py"
MIN_CONFIDENCE = 60


def tracked(pattern: str = "*") -> list[str]:
    out = subprocess.run(["git", "ls-files", pattern], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    return [l for l in out.splitlines() if l]


def py_files() -> list[Path]:
    return [ROOT / f for f in tracked("*.py") if f.split("/")[0] in CODE_DIRS and f != "tools/vulture_whitelist.py"]


def unused_imports() -> list[str]:
    """Per file: an imported name never used in that file (vulture's global scan misses these). `# noqa` exempts a
    line; package __init__.py files (re-exports) are skipped."""
    out = []
    for f in py_files():
        if f.name == "__init__.py":
            continue
        src = f.read_text()
        lines = src.splitlines()
        tree = ast.parse(src)
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        used |= {n.value.id for n in ast.walk(tree) if isinstance(n, ast.Attribute) and isinstance(n.value, ast.Name)}
        strings = " ".join(n.value for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str))
        for node in ast.walk(tree):
            if not isinstance(node, (ast.Import, ast.ImportFrom)) or "noqa" in lines[node.lineno - 1]:
                continue
            if isinstance(node, ast.ImportFrom) and node.module == "__future__":
                continue
            for a in node.names:
                name = (a.asname or a.name).split(".")[0]
                if name != "*" and name not in used and not re.search(rf"\b{re.escape(name)}\b", strings):
                    out.append(f"{f.relative_to(ROOT)}:{node.lineno}: unused import '{name}'")
    return out


def dead_code() -> list[str]:
    """vulture over the code directories with the reviewed whitelist."""
    import vulture  # noqa: F401  (raises if the test extra is not installed)
    paths = [str(p) for p in py_files()] + [str(WHITELIST)]
    r = subprocess.run([sys.executable, "-m", "vulture", *paths, "--min-confidence", str(MIN_CONFIDENCE)],
                       cwd=ROOT, capture_output=True, text=True)
    return [l.replace(str(ROOT) + "/", "") for l in r.stdout.splitlines() if l]


def undocumented_entrypoints() -> list[str]:
    """Every script in scripts/ and docker/ is named in at least one tracked document, config or other script
    (its run command or provenance); otherwise nobody can tell what it is for."""
    texts = {f: (ROOT / f).read_text(errors="ignore") for f in tracked() if f.endswith((".md", ".py", ".sh", ".yaml", ".json"))
             and not f.startswith(("mujoco_menagerie/", "runs/"))}
    runs_cfg = " ".join((ROOT / f).read_text(errors="ignore") for f in tracked("runs/*/config.yaml"))
    out = []
    for f in tracked("scripts/*.py") + tracked("docker/*.py"):
        name, stem = Path(f).name, Path(f).stem
        imported = re.compile(rf"(from|import)\s+{re.escape(stem)}\b")
        if not any(name in t or (g.endswith(".py") and imported.search(t)) for g, t in texts.items() if g != f) \
                and name not in runs_cfg:
            out.append(f"{f}: not referenced by any document or script")
    return out


def untracked_test_data() -> list[str]:
    """A test may read runs/ files only if they are committed (a fresh clone must run every test)."""
    have = set(tracked("runs/*"))
    dirs = {str(Path(p).parent) for p in have} | {"/".join(p.split("/")[:2]) for p in have}
    out = []
    for f in tracked("tests/*.py"):
        for p in sorted(set(re.findall(r"runs/[A-Za-z0-9_.\-/]+", (ROOT / f).read_text()))):
            p = p.rstrip("/.")
            if p not in have and p not in dirs:
                out.append(f"{f}: reads {p}, which is not committed")
    return out


CHECKS = dict(unused_imports=unused_imports, dead_code=dead_code, undocumented_entrypoints=undocumented_entrypoints,
              untracked_test_data=untracked_test_data)


if __name__ == "__main__":
    bad = 0
    for name, fn in CHECKS.items():
        res = fn()
        print(f"== {name}: {len(res)}")
        for r in res:
            print("  " + r)
        bad += len(res)
    sys.exit(1 if bad else 0)

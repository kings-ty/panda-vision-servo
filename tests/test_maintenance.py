"""docs/MAINTENANCE.md, enforced: no unused imports or dead code (vulture with the reviewed whitelist), every
script is documented, and tests read only committed data. A failure names the file and line to fix."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import maint  # noqa: E402


@pytest.mark.parametrize("check", ["unused_imports", "dead_code", "undocumented_entrypoints", "untracked_test_data"])
def test_maintenance(check):
    found = maint.CHECKS[check]()
    assert not found, f"{check} (docs/MAINTENANCE.md):\n" + "\n".join(found)

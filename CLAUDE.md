# Working in this repository

- Follow [docs/MAINTENANCE.md](docs/MAINTENANCE.md): delete unused code rather than keeping it, put no test where a run-time assert already exists, and log every removal there.
- Before any commit that changes code, run `pytest`. It includes `tests/test_maintenance.py`: dead code, unused imports, undocumented scripts, and tests reading uncommitted data. Both the suite and `python tools/maint.py` must be clean.
- Experiments: write the criteria and tests in `docs/` first and commit them before running. Record failures and limits. Numbers come only from committed `runs/`.
- Cleanups go on `chore/*` branches, and experiments on their own branches.

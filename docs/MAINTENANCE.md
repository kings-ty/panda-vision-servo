# Code maintenance policy

**Status:** adopted on 2027-01-02 (branch `chore/maintenance`).

This policy is enforced by `tests/test_maintenance.py`, which runs the checks in `tools/maint.py`. A stage is not done while that test fails. Run the checks alone with `python tools/maint.py`.

## Code
- **C1. Unused code is deleted,** not commented out, not moved to a `legacy/` folder, and not kept "in case". Git history is the archive.
  - "Unused" means no tracked file reaches it: no import, call, getattr by name, launch file or document run command.
- **C2. The dead-code check must be clean.** It runs `vulture` at confidence 60 over `panda_core/`, `scripts/`, `tests/`, `ros/`, `src/`, `reconstruction/`, `docker/` and `tools/`, plus a per-file unused-import check.
  - A genuine false positive goes into `tools/vulture_whitelist.py` with a one-line reason. Examples: a dataclass field, a method dispatched by name, a MuJoCo spec field.
  - Nothing goes into the whitelist without a reason.
- **C3. Every script has a documented purpose.** Each file in `scripts/` and `docker/` is named in a document (usually its run command in a results doc's "Reproduce" section) or imported by a script that is.
  - A script whose committed `runs/` results are still cited is provenance, and it stays.
  - When those results are no longer cited, the script goes too.
- **C4. New code arrives with its user.** A new module or function is added in the same commit as the script, test or node that calls it.
- **C5. Only shared code goes into `panda_core`.**
  - Helpers used by one experiment stay in that experiment's script.
  - Code moves to `panda_core` when a second user appears.
- **C6. Original files are untouched** until the integration stage: `panda.xml`, the original nodes and `demo.launch.py`. This is the CLI rule; `tests/test_a4_grasp.py` checks it.

## Tests
- **T1. A test must protect something a change could break.** That means one of:
  - a module's contract;
  - a regression against a recorded result (for example, replay equals the recorded expert);
  - a safety or privacy rule (no ground-truth leak, the API key never stored).
- **T2. What a test must not duplicate:**
  - an assert the code already makes at run time (seed-set disjointness, equal update counts, equal initial weights);
  - a constant;
  - another test.
- **T3. Tests read only committed data.** A fresh clone must run every test. This is checked.
- **T4. After an experiment, its tests are reviewed once.** The tests a plan names are written before its run. Afterwards they stay only if they meet T1 and T2.
- **T5. The suite has a time budget:** about 3 min on the Mac for the whole suite.
  - A single test above 10 s says why in its docstring.
  - This rule is reviewed by hand, not checked.

## Process
- **P1. Before every commit that changes code,** `pytest` is green. It includes the maintenance checks.
- **P2. Cleanups go on their own `chore/*` branch,** separate from experiment branches, so that results and refactors never share a commit.
- **P3. Every removal is logged below:** what was removed and why, one line per group.
- **P4. Dependencies:** the reason for each one is a comment in `pyproject.toml` (CLI rule 6). `vulture` is in the `test` extra only.

## Log
### 2027-01-02 — first cleanup (`chore/maintenance`)
**Files removed:**
- **`legacy/`** (5 Python files and a README). It was imported by nothing and contained `/home/ty` absolute paths, so it could not run (docs/AUDIT.md).
- **`reconstruction/test_cuda.py`:** a CUDA smoke print, not a test, and collected by nothing.
- **`reconstruction/panda_cube_demo.py`:** a MuJoCo viewer demo referenced only from `legacy/`.
- **`reconstruction/visualize_features.py`:** not referenced by the reconstruction README or any script.

**Code removed:**
- **`reconstruction/enhanced_sfm/`:** 38 functions, methods and classes that no tracked file references. This includes the second round of helpers that only the first round called. Their unused imports were also removed.
  - The pipeline itself cannot be run here (COLMAP and CUDA), so only code with no reference at all was touched.
  - All files still compile.
- **`panda_core/`:**
  - `learning/demo._onsets`, `sim/variants.object_mass`, `eval/split.json_call` (its docstring said "tests", but no test used it), the write-only counter `CachedClient.n_live`, and `sim/scene.GRIPPER_OPEN`;
  - unused imports in `eval/split.py`, `grasp/machine.py` and `learning/dagger.py`.
- **`scripts/`:** `l2_diag_plots.diag_bin`, and unused parameters (`l2_bc._analyse(train_runs)`, `l2_dagger.finish(evals_n)`, `l2_dart.audit(dart_dir)`) and locals.

**Tests removed (T2):**
- `test_l2_obs.py::test_5_seed_sets_disjoint` and `test_l2_dagger.py::test_seed_sets_are_disjoint`. Each script's `check_seeds()` asserts this at run time.
- `test_l2_dart.py::test_1b_collected_label_equals_plan`. It duplicates test 1 and `test_l2_dagger`'s label test.
- `test_l2_dart.py::test_5_fixed_draws_and_initial_weights`. `scripts/l2_dart.py train()` asserts 2,260 steps and the same initial-weight hash at run time, and `test_l2_obs` test 3 covers the widened initial weights.

**Tests added:**
- `tests/test_maintenance.py`, which enforces this policy.

**Kept on purpose:**
- Every script in `scripts/`: each one is the run command of a cited result.
- Every remaining test: each one meets T1.

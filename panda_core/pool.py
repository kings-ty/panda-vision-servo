"""A process pool that does not hang on a stalled worker (moved from scripts/b1_tactile_eval.py).

pool.map waits forever if a worker stops mid-task (seen once, 2026-12-28: one worker sat at 2.5 s
CPU while the others finished; docs/track-b/B1.md, stage 3b). `run_pool` diagnoses a result gap
longer than timeout_s, stops the pool and reruns the missing tasks in a fresh one. Tasks must be
deterministic (seeded), so a rerun gives the same row.
"""
import json
import multiprocessing as mp
import time
from pathlib import Path

POOL_RETRIES = []        # per call: tasks rerun because a worker gave no result (reported in metrics)
POOL_INCIDENTS = []      # what was seen when that happened (also in metrics)
_WLOG = None             # per-worker log file, set in each worker by _init_worker
_FN = None               # the task function, set in each worker by _init_worker


def _init_worker(log_dir, fn):
    """Each worker logs task start/end, and faulthandler writes its Python stack there on a
    crash (SIGSEGV, SIGABRT, ...) or when the parent sends SIGUSR1 after a stall."""
    import faulthandler
    import os
    import signal
    global _WLOG, _FN
    _FN = fn
    if log_dir is None:
        return
    _WLOG = open(Path(log_dir) / f"worker_{os.getpid()}.log", "a", buffering=1)
    faulthandler.enable(_WLOG, all_threads=True)
    faulthandler.register(signal.SIGUSR1, _WLOG, all_threads=True)
    _WLOG.write(f"{time.strftime('%H:%M:%S')} worker up\n")


def _indexed(it):
    i, task = it
    if _WLOG:
        _WLOG.write(f"{time.strftime('%H:%M:%S')} start {i} {repr(task)[:80]}\n")
    t = time.perf_counter()
    import os
    if os.environ.get("B1_POOL_TEST_STALL") == str(i):          # tests only: simulate a stuck task
        os.environ.pop("B1_POOL_TEST_STALL")
        time.sleep(1e6)
    row = _FN(task)
    if _WLOG:
        _WLOG.write(f"{time.strftime('%H:%M:%S')} end {i} {time.perf_counter() - t:.1f}s\n")
    return i, row


def _sh(cmd, timeout=30):
    import subprocess
    try:
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout).stdout
    except Exception as e:                                      # diagnostics must not stop the run
        return f"{cmd[0]} failed: {e}"


def _diagnose(pool, log_dir, n_missing):
    """On a stall: worker pids and exit codes, the task each was on, a Python stack (SIGUSR1)
    and a native stack (macOS `sample`) of each worker still in a task, and the recent display
    on/off events (to tell a screen lock apart from other causes)."""
    import os
    import signal
    inc = dict(time=time.strftime("%Y-%m-%d %H:%M:%S"), missing=n_missing, workers=[])
    for w in list(pool._pool):
        lines = []
        f = Path(log_dir) / f"worker_{w.pid}.log"
        if f.exists():
            lines = [x for x in f.read_text().splitlines() if " start " in x or " end " in x]
        busy = bool(lines) and " start " in lines[-1]
        inc["workers"].append(dict(pid=w.pid, alive=w.is_alive(), exitcode=w.exitcode,
                                   last=lines[-1] if lines else None, busy=busy))
        if w.is_alive() and busy:
            os.kill(w.pid, signal.SIGUSR1)
            (Path(log_dir) / f"sample_{w.pid}.txt").write_text(_sh(["sample", str(w.pid), "3"]))
    disp = [x for x in _sh(["pmset", "-g", "log"], 120).splitlines() if "Display is turned" in x or " Sleep " in x]
    inc["display_events_last"] = disp[-6:]
    time.sleep(1)                                              # let the SIGUSR1 dumps land
    POOL_INCIDENTS.append(inc)
    (Path(log_dir) / "incidents.json").write_text(json.dumps(POOL_INCIDENTS, indent=1))
    print("pool stall:", json.dumps(inc, indent=1), flush=True)


def run_pool(fn, tasks, workers, log_dir=None, timeout_s=900):
    """pool.map waits forever if a worker stops mid-task (seen once, 2026-12-28: one worker sat at
    2.5 s CPU while the others finished). Here a result gap longer than timeout_s is diagnosed
    (_diagnose), the pool is stopped, and the missing tasks run again in a fresh pool. Tasks are
    seeded, so a rerun gives the same row. Worker logs are kept only if something went wrong."""
    import shutil
    log_dir = Path(log_dir) if log_dir else None
    if log_dir:
        log_dir.mkdir(parents=True, exist_ok=True)
    out, todo = {}, list(enumerate(tasks))
    for _ in range(3):
        if not todo:
            break
        pool = mp.get_context("spawn").Pool(workers, initializer=_init_worker,
                                            initargs=(str(log_dir) if log_dir else None, fn))
        it = pool.imap_unordered(_indexed, todo, chunksize=1)
        import os
        os.environ.pop("B1_POOL_TEST_STALL", None)              # workers have it; reruns must not
        try:
            for _ in range(len(todo)):
                i, row = it.next(timeout=timeout_s)
                out[i] = row
        except mp.TimeoutError:
            if log_dir:
                _diagnose(pool, log_dir, len(todo) - sum(1 for i, _ in todo if i in out))
        finally:
            pool.terminate()
            pool.join()
        todo = [(i, t) for i, t in enumerate(tasks) if i not in out]
        if todo:
            POOL_RETRIES.append(len(todo))
            print(f"pool: {len(todo)} task(s) without a result, rerunning", flush=True)
    if log_dir and not POOL_INCIDENTS:
        shutil.rmtree(log_dir)
    if todo:
        raise RuntimeError(f"{len(todo)} task(s) never returned: {[repr(t[1])[:80] for t in todo]}")
    return [out[i] for i in range(len(tasks))]

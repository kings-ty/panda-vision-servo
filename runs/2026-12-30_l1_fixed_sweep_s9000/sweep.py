"""L1 review check: fixed grip force sweep on development seeds 9000-9019 (free)."""
import sys, json
sys.path.insert(0, "scripts")
from panda_core.pool import run_pool
FORCES = [10, 14, 16, 17, 18, 19, 20, 24, 30, 46]
MUS = [0.2, 0.3, 0.7]
SEEDS = range(9000, 9020)

def task(a):
    F, mu, seed = a
    from panda_core.eval import crush
    import l1_astra as s
    if F >= 46:
        return s.episode(seed, mu, "fixed_max")
    crush.GENTLE_FRAC = F / crush.F_CRUSH_CRITERION      # fixed_gentle closes at GENTLE_FRAC * F_crush
    rows = s.episode(seed, mu, "fixed_gentle")
    for r in rows: r["F"] = F
    return rows

if __name__ == "__main__":
    rows = [r for ep in run_pool(task, [(F, mu, sd) for F in FORCES for mu in MUS for sd in SEEDS], 7) for r in ep]
    out = {}
    for F in FORCES:
        for mu in MUS:
            rs = [r for r in rows if r.get("F", 46) == F and r["mu"] == mu]
            e = [r for r in rs if r["can"] == "can_empty"]; f = [r for r in rs if r["can"] == "can_full"]
            out[f"{F}|{mu}"] = dict(empty_sorted=sum(r["outcome_s3"] == "sorted" for r in e), crushed=sum(bool(r["crushed"]) for r in e),
                full_sorted=sum(r["outcome_s3"] == "sorted" for r in f), full_first=sum(r["outcome_s3"] == "sorted" and int(r["attempts"]) == 1 for r in f),
                empty_fmax=round(max(r["f_pad_max_N"] for r in e), 1), score=sum(r["score_s3"] for r in rs))
            print(F, mu, out[f"{F}|{mu}"])
    json.dump(out, open("/private/tmp/claude-501/s/545648251432/scratchpad/sweep.json", "w"), indent=1)

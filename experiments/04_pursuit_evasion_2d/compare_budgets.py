"""예산 B별 정책을 같은 평가 맵에서 비교한다. 결과: figures/budget_eval.json

실행: python compare_budgets.py --episodes 600
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
from analyze import HERE, evaluate_one

RUNS = {"없음": "ppo_2m", "0.8": "lag_B0.8", "0.4": "lag_B0.4", "0.1": "lag_B0.1"}


def job(a):
    b, k, n = a
    trs = evaluate_one((HERE / "runs" / RUNS[b] / f"seed{k}" / "model", n))
    steps = sum(t["length"] for t in trs)
    r = {o: sum(t["outcome"] == o for t in trs) / n for o in ("goal", "capture", "collision", "timeout")}
    goals = [t for t in trs if t["outcome"] == "goal"]
    r.update(
        budget=b, seed=k, cost=float(np.mean([t["cost"] for t in trs])),
        cost_step=float(sum(t["cost"] for t in trs) / steps), length=steps / n,
        los=float(np.mean([t["los_frac"] for t in trs])),
        los_goal=float(np.mean([t["los_frac"] for t in goals])),
        los_pooled=float(sum(t["los_frac"] * t["length"] for t in trs) / steps),
        # 결과·길이의 영향을 줄이려고, 모두가 겪는 처음 25스텝만 본 노출 비율
        los_first25=float(np.mean([np.mean(t["los"][1:26]) for t in trs])),
        clear_goal=float(np.mean([t["min_clear"] for t in goals])),
        len_goal=float(np.mean([t["length"] for t in goals])),
        ok=[t["outcome"] == "goal" for t in trs], los_ep=[t["los_frac"] for t in trs],
    )
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    n = ap.parse_args().episodes
    with Pool(12) as pool:
        res = pool.map(job, [(b, k, n) for b in RUNS for k in range(5)], chunksize=1)
    (HERE / "figures" / "budget_eval.json").write_text(json.dumps(res, ensure_ascii=False), encoding="utf-8")
    keys = ["goal", "capture", "collision", "timeout", "cost", "cost_step", "length", "los", "los_pooled", "los_first25", "los_goal", "clear_goal", "len_goal"]
    for b in RUNS:
        rs = [r for r in res if r["budget"] == b]
        print(f"B={b}")
        for k in keys:
            v = [r[k] for r in rs]
            print(f"   {k:12s} 평균 {np.mean(v):.4f}  시드별 " + " ".join(f"{x:.4f}" for x in v))

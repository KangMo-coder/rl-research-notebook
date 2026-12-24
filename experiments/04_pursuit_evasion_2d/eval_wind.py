"""움직임 오차(바람)가 있을 때 예산별 정책 비교. 새 학습 없이 평가만 한다.

바람은 AR(1) 외란으로 회피자 위치에만 더한다. 같은 맵에서는 모든 정책이 같은 바람을 맞는다.
정책은 바람 값을 관측하지 못한다 (자기 속도에는 바람이 섞여 보인다).

실행 (끝난 조건은 runs/wind에서 이어받는다):
  python eval_wind.py             바람 없이 학습한 정책 → figures/wind_eval.json
  python eval_wind.py --trained   바람 속에서 학습한 정책 (runs/wind_*) → figures/windtrain_eval.json
  python eval_wind.py --finetune  바람 없이 학습한 뒤 100만 스텝 이어 학습한 정책 (runs/ft_*) → figures/finetune_eval.json
"""
import argparse
import json
from multiprocessing import Pool

import numpy as np
import torch
from analyze import HERE, SEED0, rollout
from compare_budgets import RUNS
from sanity import policy
from stable_baselines3 import PPO

WINDS = [0.0, 0.1, 0.2, 0.3, 0.5]
# 학습 방식별 (캐시 이름 앞, 폴더 이름 앞)
TRAIN = {"calm": ("", ""), "wind": ("wt_", "wind_"), "ft_calm": ("fc_", "ft_calm_"), "ft_wind": ("fw_", "ft_wind_")}


def job(a):
    b, k, w, corr, n, trained = a
    f = HERE / "runs" / "wind" / f"{TRAIN[trained][0]}{b}_s{k}_w{w}_c{corr}_n{n}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    if b == "APF":
        act = lambda env, obs: policy("apf", env, None)
    else:
        model = PPO.load(HERE / "runs" / (TRAIN[trained][1] + RUNS[b]) / f"seed{k}" / "model", device="cpu")
        act = lambda env, obs: model.predict(obs, deterministic=True)[0]
    trs = [rollout(act, s, wind=w, wind_corr=corr) for s in range(SEED0, SEED0 + n)]
    r = {o: sum(t["outcome"] == o for t in trs) / n for o in ("goal", "capture", "collision", "timeout")}
    r.update(budget=b, seed=k, train=trained, wind=w, corr=corr, cost=float(np.mean([t["cost"] for t in trs])),
             los=float(np.mean([t["los_frac"] for t in trs])), length=float(np.mean([t["length"] for t in trs])))
    f.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    return r


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--trained", action="store_true")
    ap.add_argument("--finetune", action="store_true")
    args = ap.parse_args()
    n, t = args.episodes, "wind" if args.trained else "calm"
    (HERE / "runs" / "wind").mkdir(parents=True, exist_ok=True)
    jobs = [(b, k, w, 0.9, n, t) for w in WINDS for b in RUNS for k in range(5)]
    if args.finetune:
        jobs = [(b, k, w, 0.9, n, t) for w in WINDS for t in ("ft_calm", "ft_wind") for b in ("없음", "0.4") for k in range(5)]
    elif t == "calm":
        jobs += [("APF", 0, w, 0.9, n, t) for w in WINDS]
        jobs += [(b, k, 0.5, 0.0, n, t) for b in ("없음", "0.1") for k in range(5)]   # 매 스텝 독립인 잡음과 비교
    with Pool(12) as pool:
        R = pool.map(job, jobs, chunksize=1)
    if n >= 600 and (args.finetune or args.trained):
        (HERE / "figures" / ("finetune_eval.json" if args.finetune else "windtrain_eval.json")).write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    elif n >= 600:
        old = json.loads((HERE / "figures" / "budget_eval.json").read_text(encoding="utf-8"))
        for o in old:
            r = next(r for r in R if (r["budget"], r["seed"], r["wind"]) == (o["budget"], o["seed"], 0.0))
            assert all(abs(r[f] - o[f]) < 1e-9 for f in ("goal", "collision", "cost", "los")), "바람 0이 이전 평가와 다름"
        print("바람 0은 이전 평가 20개와 일치")
        (HERE / "figures" / "wind_eval.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    print(len(R), "개 완료")

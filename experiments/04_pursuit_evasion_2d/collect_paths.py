"""노출 원인 분석용 경로 수집. 결과: runs/cause/*.pkl (git 제외)

- 모델 20개(4조건 x 시드 5개)를 평가 맵 600개에서 돌려 스텝별 위치·시야선을 저장한다.
- 개입: 이미 학습된 정책은 그대로 두고, 장애물에서 keep 이상 떨어지도록 이동 방향만 바꾼다.
  속도 크기는 유지하고, 원래 방향에서 가장 적게 돌린 안전한 방향을 고른다. 없으면 멈춘다.

실행: python collect_paths.py --episodes 600   (이미 있는 파일은 건너뛴다)
"""
import argparse
import pickle
from multiprocessing import Pool

import numpy as np
import torch
from analyze import HERE, SEED0, rollout
from compare_budgets import RUNS
from stable_baselines3 import PPO

TURNS = np.deg2rad(sorted(range(-180, 180, 5), key=abs))


def keep_away(env, a, keep):
    a = np.asarray(a, dtype=np.float64)
    a = a / max(np.linalg.norm(a), 1.0)
    c, s = np.cos(TURNS), np.sin(TURNS)
    cand = np.stack([c * a[0] - s * a[1], s * a[0] + c * a[1]], axis=1)
    pts = np.clip(env.p_e + cand * env.v_e, 0.0, env.size)
    d = (np.linalg.norm(pts[:, None] - env.obs_c[None], axis=2) - env.obs_r[None]).min(axis=1)
    ok = np.nonzero(d >= keep)[0]
    return cand[ok[0]] if ok.size else np.zeros(2)


def job(a):
    b, k, keep, n, out = a
    f = out / f"{RUNS[b]}_s{k}_keep{keep}.pkl"
    if f.exists():
        return f"{f.name} 건너뜀"
    torch.set_num_threads(1)
    model = PPO.load(HERE / "runs" / RUNS[b] / f"seed{k}" / "model", device="cpu")

    def act(env, obs):
        x = model.predict(obs, deterministic=True)[0]
        return keep_away(env, x, keep) if keep else x

    trs = [rollout(act, s) for s in range(SEED0, SEED0 + n)]
    for t in trs:
        t["e"], t["p"], t["los"] = np.array(t["e"]), np.array(t["p"]), np.array(t["los"])
    tmp = f.with_suffix(".tmp")
    tmp.write_bytes(pickle.dumps(trs))
    tmp.replace(f)
    return f"{f.name} 저장"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--out", default="runs/cause")
    args = ap.parse_args()
    out = HERE / args.out
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(b, k, 0, args.episodes, out) for b in RUNS for k in range(5)]
    jobs += [("없음", k, keep, args.episodes, out) for keep in (0.3, 0.6) for k in range(5)]
    jobs += [("0.1", k, 0.6, args.episodes, out) for k in range(5)]   # 대조: 이미 떨어져 다니는 정책
    with Pool(12) as pool:
        for m in pool.imap_unordered(job, jobs, chunksize=1):
            print(m, flush=True)

"""느린 추격자(0.8~1.0배)로 처음부터 학습: 예산의 도달률 손해는 숨을 기회를 잃어서 생기는가?

앞 실험(eval_occlusion.py)에서는 추격자가 항상 보면 도달률이 12%까지 떨어져, 손해가 줄어든 것이 바닥 효과인지 가릴 수 없었다.
그래서 도달률이 바닥에서 떨어진 속도에서, 시야 차단 있음/없음 × 예산 없음/B=0.1을 시드 15개씩 새로 학습한다.

학습 결과를 보기 전에 정한 것 (2026-12-27)
  시드 수는 15개로 고정한다. 결과를 보고 늘리지 않는다.
  전제: 시야 차단이 있을 때 B=0.1의 도달률 손해가 실제로 있어야 한다 (차이의 95% 구간이 0을 포함하지 않음).
        없으면 '느린 추격자에서는 손해 자체가 뚜렷하지 않다'가 결론이고, 아래 비교는 참고로만 적는다.
  주 비교: 목표 도달률에서 예산의 효과(B=0.1 - 예산 없음)가 시야 차단 유무에 따라 다른가.
        차이(%p)의 변화와 비율(B=0.1 / 예산 없음)의 변화가 모두 0보다 크고 95% 구간이 0을 포함하지 않으면 → 숨을 기회를 잃은 것이 손해의 원인이라는 근거.
        둘 중 하나라도 0을 포함하면 → 확정하지 못함. '효과가 없다'는 뜻은 아니다.
  보조: 열린 비율, 포획률, 충돌률에서 같은 비교.
  예상 정밀도: 앞 실험의 시드 간 흩어짐으로 계산하면 차이의 변화는 약 ±5%p. 앞 실험에서 본 크기(5%p)와 비슷해 확정하지 못할 수도 있다.

구간: 시드 부트스트랩 95%. 예산 간 비교의 p: 시드 이름을 무작위로 섞는 순열 검정(20만 번). 보정하지 않은 값.
실행: python run_sweep.py --slow 다음에 python eval_slow.py → figures/slow_eval.json
"""
import json
from multiprocessing import Pool

import numpy as np
import torch
from analyze import HERE, SEED0, rollout
from stable_baselines3 import PPO

N, SEEDS, RATIO = 600, 15, (0.8, 1.0)
RUNS = {(True, "없음"): "slow_ppo_2m", (True, "0.1"): "slow_lag_B0.1", (False, "없음"): "slow_noocc_ppo_2m", (False, "0.1"): "slow_noocc_lag_B0.1"}
FIELDS = ("goal", "capture", "collision", "timeout", "cost", "open", "length")


def job(a):
    occ, b, k = a
    f = HERE / "runs" / "slow_eval" / f"{RUNS[occ, b]}_s{k}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    model = PPO.load(HERE / "runs" / RUNS[occ, b] / f"seed{k}" / "model", device="cpu")
    T = [rollout(lambda env, obs: model.predict(obs, deterministic=True)[0], s, occlusion=occ, speed_ratio=RATIO) for s in range(SEED0, SEED0 + N)]
    r = {o: sum(t["outcome"] == o for t in T) / N for o in ("goal", "capture", "collision", "timeout")}
    r.update(occ=occ, budget=b, seed=k, cost=float(np.mean([t["cost"] for t in T])),
             open=float(np.mean([t["open_frac"] for t in T])), length=float(np.mean([t["length"] for t in T])))
    f.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    return r


def boot(cells, fn, n=20000):
    """cells: 조건별 시드 값 배열들. 조건마다 시드를 다시 뽑은 평균들로 fn을 계산한 95% 구간."""
    rng = np.random.default_rng(0)
    return np.percentile(fn(*[c[rng.integers(0, len(c), (n, len(c)))].mean(1) for c in cells]), [2.5, 97.5])


def perm(x, y, n=200000):
    rng, z, d = np.random.default_rng(0), np.concatenate([x, y]), abs(x.mean() - y.mean())
    s = rng.permuted(np.tile(z, (n, 1)), axis=1)
    return (1 + np.sum(np.abs(s[:, :len(x)].mean(1) - s[:, len(x):].mean(1)) >= d - 1e-12)) / (n + 1)


if __name__ == "__main__":
    (HERE / "runs" / "slow_eval").mkdir(parents=True, exist_ok=True)
    with Pool(12) as pool:
        R = pool.map(job, [(o, b, k) for o, b in RUNS for k in range(SEEDS)], chunksize=1)
    (HERE / "figures" / "slow_eval.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")
    for f in FIELDS:
        v = {c: np.array([next(r[f] for r in R if (r["occ"], r["budget"], r["seed"]) == (*c, k)) for k in range(SEEDS)]) for c in RUNS}
        print(f"\n[{f}]", "  ".join(f"{'차단O' if o else '차단X'} {b} {x.mean():.3f}(sd {x.std(ddof=1):.3f})" for (o, b), x in v.items()))
        C = list(v.values())
        for i, name in ((0, "차단 O"), (2, "차단 X")):
            print(f"  {name}: B=0.1-없음 {C[i + 1].mean() - C[i].mean():+.3f} {np.round(boot(C[i:i + 2], lambda a, b: b - a), 3)} p={perm(C[i], C[i + 1]):.4f}")
        m = [c.mean() for c in C]
        for name, fn in (("차이의 변화", lambda a, b, c, d: (d - c) - (b - a)), ("비율의 변화", lambda a, b, c, d: d / c - b / a)):
            if name == "차이의 변화" or f == "goal":
                print(f"  {name} {fn(*m):+.3f} {np.round(boot(C, fn), 3)}")
        if f == "goal":
            print(f"  비율: 차단 O {m[1] / m[0]:.3f}, 차단 X {m[3] / m[2]:.3f}")

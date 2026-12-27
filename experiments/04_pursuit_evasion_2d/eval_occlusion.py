"""시야 차단을 끈 비교 실험 (정의서 Phase 3): 예산을 조였을 때의 손해는 숨을 기회를 잃어서 생기는가?

장애물은 그대로 두고 추격자가 항상 회피자를 보게 한 환경에서 학습한 정책(runs/noocc_*)과
원래 환경에서 학습한 정책을, 각자 학습한 환경에서 같은 맵 600개로 평가한다.

학습 결과를 보기 전에 정한 것 (2026-12-27)
  주 비교: B=0.1과 예산 없음의 차이가 시야 차단이 있을 때와 없을 때 다른가
    (1) 목표 도달률의 차이(%p)와 비율(B=0.1 / 예산 없음)
        예비 측정에서 시야 차단을 끄면 도달률이 5~9%까지 떨어졌다. 바닥에 가까우면 차이(%p)는 저절로 줄어든다.
        그래서 차이가 줄고 비율도 1에 가까워져야 '숨을 기회를 잃은 것이 손해의 원인'이라는 근거로 본다.
    (2) 열린 비율(open): 추격자와의 직선이 장애물에 막히지 않은 스텝의 비율. 두 환경에서 똑같이 잰다.
  보조: 느린 추격자(속도비 0.8~1.0, 바닥에서 떨어진 조건)에서 같은 정책으로 (1)을 반복. 학습 때와 다른 속도다.
  보조: 원래 환경에서 학습한 정책을 시야 차단 없는 환경에서 평가 (학습 효과와 환경 효과를 구분)

검정: 시드 단위. 두 환경의 효과 차이(상호작용)는 부트스트랩 95% 구간, 예산 간 차이는 perm_p. 보정하지 않은 값.
실행: python eval_occlusion.py   (끝난 조건은 runs/occ에서 이어받는다) → figures/occlusion_eval.json
"""
import json
from multiprocessing import Pool

import numpy as np
import torch
from analyze import HERE, SEED0, rollout
from compare_budgets import RUNS
from stable_baselines3 import PPO
from stats_budgets import perm_p

N = 600
BUDGETS = ("없음", "0.4", "0.1")
RATIOS = {"기본": (1.2, 1.5), "느림": (0.8, 1.0)}


def job(a):
    train, ev, b, k, ratio = a  # train/ev: 시야 차단이 있는 환경이면 True
    f = HERE / "runs" / "occ" / f"{'occ' if train else 'noocc'}_{'occ' if ev else 'noocc'}_{RUNS[b]}_s{k}_{RATIOS[ratio][0]}.json"
    if f.exists():
        return json.loads(f.read_text(encoding="utf-8"))
    torch.set_num_threads(1)
    model = PPO.load(HERE / "runs" / (("" if train else "noocc_") + RUNS[b]) / f"seed{k}" / "model", device="cpu")
    act = lambda env, obs: model.predict(obs, deterministic=True)[0]
    T = [rollout(act, s, occlusion=ev, speed_ratio=RATIOS[ratio]) for s in range(SEED0, SEED0 + N)]
    r = {o: sum(t["outcome"] == o for t in T) / N for o in ("goal", "capture", "collision", "timeout")}
    r.update(train_occ=train, eval_occ=ev, budget=b, seed=k, ratio=ratio, cost=float(np.mean([t["cost"] for t in T])),
             open=float(np.mean([t["open_frac"] for t in T])), length=float(np.mean([t["length"] for t in T])))
    f.write_text(json.dumps(r, ensure_ascii=False), encoding="utf-8")
    return r


def boot(fn, n=10000):
    """시드를 조건마다 다시 뽑아 fn(뽑은 번호 4묶음)의 95% 구간을 낸다."""
    rng = np.random.default_rng(0)
    return np.percentile([fn(*rng.integers(0, 5, (4, 5))) for _ in range(n)], [2.5, 97.5])


if __name__ == "__main__":
    (HERE / "runs" / "occ").mkdir(parents=True, exist_ok=True)
    jobs = [(t, e, b, k, r) for t, e in ((True, True), (False, False), (True, False)) for r in RATIOS for b in BUDGETS for k in range(5)]
    with Pool(12) as pool:
        R = pool.map(job, jobs, chunksize=1)
    for o in json.loads((HERE / "figures" / "budget_eval.json").read_text(encoding="utf-8")):
        for r in R:
            if (r["train_occ"], r["eval_occ"], r["ratio"], r["budget"], r["seed"]) == (True, True, "기본", o["budget"], o["seed"]):
                assert all(abs(r[f] - o[g]) < 1e-9 for f, g in (("goal", "goal"), ("cost", "cost"), ("open", "los"))), "이전 평가와 다름"
    print("원래 환경의 결과는 이전 평가와 일치")
    (HERE / "figures" / "occlusion_eval.json").write_text(json.dumps(R, ensure_ascii=False, indent=1), encoding="utf-8")

    def g(t, e, r, b, f):
        return np.array([x[f] for k in range(5) for x in R if (x["train_occ"], x["eval_occ"], x["ratio"], x["budget"], x["seed"]) == (t, e, r, b, k)])

    for r in RATIOS:
        print(f"\n===== 추격자 속도 {r} {RATIOS[r]}")
        for t, e in ((True, True), (False, False), (True, False)):
            print(f"[학습 차단 {'O' if t else 'X'} / 평가 차단 {'O' if e else 'X'}]")
            for f in ("goal", "capture", "collision", "timeout", "cost", "open", "length"):
                v = {b: g(t, e, r, b, f) for b in BUDGETS}
                print(f"  {f:9s}", "  ".join(f"{b} {x.mean():.3f}({x.min():.3f}~{x.max():.3f})" + ("" if b == "없음" else f" p={perm_p(v['없음'], x):.3f}") for b, x in v.items()))
        for e, name in (((False, False), "학습·평가 모두 차단 X"), ((True, False), "평가만 차단 X")):
            for b in ("0.4", "0.1"):
                for f in ("goal", "open", "capture", "collision"):
                    a0, a1, n0, n1 = g(True, True, r, "없음", f), g(True, True, r, b, f), g(*e, r, "없음", f), g(*e, r, b, f)
                    d = lambda i, j, k, l: (n1[l].mean() - n0[k].mean()) - (a1[j].mean() - a0[i].mean())
                    al = np.arange(5)
                    print(f"  {name} B={b} {f:9s} 차이: 차단 O {a1.mean() - a0.mean():+.3f}, X {n1.mean() - n0.mean():+.3f}, 변화 {d(al, al, al, al):+.3f} {np.round(boot(d), 3)}", end="")
                    if f == "goal":
                        q = lambda i, j, k, l: n1[l].mean() / n0[k].mean() - a1[j].mean() / a0[i].mean()
                        print(f" | 비율: O {a1.mean() / a0.mean():.2f}, X {n1.mean() / n0.mean():.2f}, 변화 {q(al, al, al, al):+.2f} {np.round(boot(q), 2)}", end="")
                    print()

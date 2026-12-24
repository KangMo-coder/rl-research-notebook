"""예산별 비교 그림. compare_budgets.py를 먼저 실행해야 한다.

figures/budget_metrics.png : 지표별 시드 5개(점)와 평균(선)
figures/budget_paths.png   : 네 정책(시드 0)이 모두 성공한 첫 3개 맵에서의 경로 (성공한 맵만 골랐으므로 대표 표본은 아니다)
"""
import json

import numpy as np
from analyze import HERE, SEED0, evaluate_one, rollout
from compare_budgets import RUNS
from sanity import draw, plt
from stable_baselines3 import PPO

if __name__ == "__main__":
    res = json.loads((HERE / "figures" / "budget_eval.json").read_text(encoding="utf-8"))
    apf = evaluate_one(("apf", 600))
    a = {k: np.mean([t["outcome"] == k for t in apf]) for k in ("goal", "capture", "collision")}
    a.update(los=np.mean([t["los_frac"] for t in apf]), cost=np.mean([t["cost"] for t in apf]))
    print("apf 600맵", {k: round(float(v), 4) for k, v in a.items()})

    bs = list(RUNS)
    fig, axes = plt.subplots(1, 5, figsize=(17, 3.8))
    for ax, (k, title) in zip(axes, [("cost", "에피소드 안전 비용"), ("los", "노출 비율"), ("goal", "목표 도달률"),
                                     ("capture", "포획률"), ("collision", "충돌률")]):
        for s in range(5):
            ax.plot(range(4), [next(r[k] for r in res if r["budget"] == b and r["seed"] == s) for b in bs],
                    "o", color="tab:blue", alpha=0.45, label="시드별" if s == 0 else None)
        ax.plot(range(4), [np.mean([r[k] for r in res if r["budget"] == b]) for b in bs], "-", color="tab:blue", lw=2, label="평균")
        ax.axhline(a[k], color="0.5", ls="--", lw=1, label="APF")
        if k == "cost":
            ax.plot([1, 2, 3], [0.8, 0.4, 0.1], "_", color="tab:red", ms=22, mew=2, label="예산 B")
            ax.legend(fontsize=8)
        ax.set_xticks(range(4)); ax.set_xticklabels(bs)
        ax.set_xlabel("예산 B (오른쪽일수록 빡빡함)"); ax.set_title(title, fontsize=11)
        ax.set_ylim(bottom=0); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "budget_metrics.png", dpi=110)

    ok = [next(r["ok"] for r in res if r["budget"] == b and r["seed"] == 0) for b in bs]
    maps = [i for i in range(600) if all(o[i] for o in ok)]
    print("네 정책 모두 성공한 맵 수", len(maps), "사용", maps[:3])
    fig, axes = plt.subplots(3, 4, figsize=(13, 10))
    for c, b in enumerate(bs):
        model = PPO.load(HERE / "runs" / RUNS[b] / "seed0" / "model", device="cpu")
        for r, m in enumerate(maps[:3]):
            t = rollout(lambda env, obs: model.predict(obs, deterministic=True)[0], SEED0 + m)
            draw(axes[r, c], t, f"B={b}, 맵 {m}, 비용 {t['cost']:.2f}")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "budget_paths.png", dpi=100)

"""시야 차단이 있을 때와 없을 때 예산의 효과. eval_occlusion.py를 먼저 실행한다. 결과: figures/occlusion_metrics.png

추가 비교(결과를 본 뒤에 넣음): 시야 차단이 없는 같은 환경에서, 차단을 겪으며 학습한 정책과 그렇지 않은 정책의 예산 효과를 비교한다.
평가 환경이 같으므로 차이는 학습에서 온다.
"""
import json

import numpy as np
from analyze import HERE
from eval_occlusion import BUDGETS, boot
from sanity import plt
from stats_budgets import perm_p

R = json.loads((HERE / "figures" / "occlusion_eval.json").read_text(encoding="utf-8"))


def g(t, e, ratio, b, f):
    return np.array([next(r[f] for r in R if (r["train_occ"], r["eval_occ"], r["ratio"], r["budget"], r["seed"]) == (t, e, ratio, b, k)) for k in range(5)])


if __name__ == "__main__":
    al = np.arange(5)
    for f in ("open", "goal"):
        a0, a1, n0, n1 = (g(t, False, "기본", b, f) for t in (True, False) for b in ("없음", "0.1"))
        d = lambda i, j, k, l: (n1[l].mean() - n0[k].mean()) - (a1[j].mean() - a0[i].mean())
        print(f"[{f}] 같은 환경(차단 X): B=0.1-없음, 차단 속 학습 {a1.mean() - a0.mean():+.3f}, 차단 없이 학습 {n1.mean() - n0.mean():+.3f}, 변화 {d(al, al, al, al):+.3f} {np.round(boot(d), 3)}")
    for b in BUDGETS:
        x, y = g(True, True, "기본", b, "open"), g(False, False, "기본", b, "open")
        print(f"[open] 예산 {b}: 차단 O {x.mean():.3f} → X {y.mean():.3f} p={perm_p(x, y):.3f}")

    fig, axes = plt.subplots(1, 3, figsize=(12, 4.6))
    x = np.arange(3)
    for ax, (f, ratio, title) in zip(axes, (("goal", "기본", "목표 도달률 (추격자 1.2~1.5배)"), ("goal", "느림", "목표 도달률 (추격자 0.8~1.0배)"), ("open", "기본", "열린 비율 (추격자 1.2~1.5배)"))):
        for occ, c, m, dx, name in ((True, "#2a78d6", "o", -0.06, "장애물이 시야를 가림 (원래 환경)"), (False, "#eb6834", "D", 0.06, "추격자가 항상 봄")):
            v = np.array([g(occ, occ, ratio, b, f) for b in BUDGETS]) * 100
            ax.vlines(x + dx, v.min(1), v.max(1), color=c, lw=1.5, alpha=0.45)
            ax.plot(x + dx, v.mean(1), "-", marker=m, color=c, lw=2, ms=8, mec="white", mew=1, label=name)
            up = occ == (f == "goal")  # 숫자는 최소~최대 선의 바깥에 적는다
            for i in range(3):
                ax.annotate(f"{v[i].mean():.1f}", (x[i] + dx, v[i].max() if up else v[i].min()), xytext=(0, 4 if up else -4), textcoords="offset points",
                            ha="center", va="bottom" if up else "top", fontsize=9, color="#52514e")
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x); ax.set_xticklabels(["예산 없음", "B=0.4", "B=0.1"]); ax.set_xlim(-0.5, 2.5)
        ax.set_ylim(*((35, 55) if f == "open" else (0, 65) if ratio == "느림" else (0, 40)))
        ax.grid(axis="y", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("%")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("시야 차단 유무에 따른 예산의 효과 (점: 시드 5개 평균, 세로선: 최소~최대)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "figures" / "occlusion_metrics.png", dpi=110)

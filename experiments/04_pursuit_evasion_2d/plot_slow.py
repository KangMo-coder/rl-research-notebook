"""느린 추격자(0.8~1.0배)로 학습한 정책에서 시야 차단 유무에 따른 예산의 효과. eval_slow.py를 먼저 실행한다. 결과: figures/slow_metrics.png

추가 계산(결과를 본 뒤에 넣음): 같은 예산에서 시야 차단 유무의 차이, 그리고 도달률 손해 중 숨을 기회를 잃은 몫의 95% 구간.
"""
import json

import numpy as np
from analyze import HERE
from eval_slow import boot, perm
from sanity import plt

R = json.loads((HERE / "figures" / "slow_eval.json").read_text(encoding="utf-8"))


def g(occ, b, f):
    return np.array([r[f] for r in sorted(R, key=lambda r: r["seed"]) if (r["occ"], r["budget"]) == (occ, b)])


if __name__ == "__main__":
    for f in ("goal", "capture", "open"):
        for b in ("없음", "0.1"):
            o, n = g(True, b, f), g(False, b, f)
            print(f"[{f}] 예산 {b}: 차단 X-O {n.mean() - o.mean():+.3f} {np.round(boot([o, n], lambda p, q: q - p), 3)} p={perm(o, n):.4f}")
    C = [g(o, b, "goal") for o in (True, False) for b in ("없음", "0.1")]
    print("도달률 손해 중 숨을 기회의 몫 95% 구간", np.round(boot(C, lambda p, q, r, s: 1 - (s - r) / (q - p)), 2))
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.8))
    x = np.arange(2)
    for ax, (f, title, lim) in zip(axes, (("goal", "목표 도달률", (45, 90)), ("capture", "포획률", (10, 55)), ("open", "열린 비율", (35, 60)))):
        for occ, c, m, side, name in ((True, "#2a78d6", "o", -1, "장애물이 시야를 가림 (원래 환경)"), (False, "#eb6834", "D", 1, "추격자가 항상 봄")):
            v = [g(occ, b, f) * 100 for b in ("없음", "0.1")]
            for i in range(2):
                ax.scatter(np.full(len(v[i]), x[i] + side * 0.09) + side * np.linspace(0, 0.08, len(v[i])), v[i], s=14, color=c, alpha=0.35, lw=0)
                ax.annotate(f"{v[i].mean():.1f}", (x[i] + side * 0.23, v[i].mean()), xytext=(0, 7 * (1 if (i == 0) == (f == "goal") else -1)), textcoords="offset points", ha="right" if side < 0 else "left", va="center", fontsize=10, color="#52514e")
            ax.plot(x + side * 0.04, [a.mean() for a in v], "-", marker=m, color=c, lw=2, ms=9, mec="white", mew=1.2, label=name, zorder=3)
        ax.set_title(title, fontsize=11)
        ax.set_xticks(x); ax.set_xticklabels(["예산 없음", "B=0.1"]); ax.set_xlim(-0.5, 1.5); ax.set_ylim(*lim)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    axes[0].set_ylabel("%")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False)
    fig.suptitle("추격자 0.8~1.0배로 학습·평가 (큰 점: 시드 15개 평균, 작은 점: 시드 하나, 축은 0에서 시작하지 않음)", fontsize=12)
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(HERE / "figures" / "slow_metrics.png", dpi=110)

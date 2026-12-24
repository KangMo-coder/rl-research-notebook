"""거리 강제 개입이 '예산 없음 → B=0.1' 차이를 얼마나 재현하는가. analyze_cause.py를 먼저 실행한다.

회색 선은 같은 모델(시드)에 거리만 강제한 짝이다. B=0.1은 따로 학습한 모델이라 잇지 않는다.
재현율 = (거리 강제 − 없음) / (B=0.1 − 없음), 범위는 시드 부트스트랩 95%.
결과: figures/cause_intervention.png
"""
import json

import numpy as np
from analyze import HERE
from sanity import plt
from stats_budgets import perm_p

M = [("los", "노출 비율 (에피소드 평균)"), ("los25", "노출 비율 (처음 25스텝)"), ("h_seen", "숨어 있다 들킬 확률 (스텝당)"),
     ("h_hide", "보이다가 다시 숨을 확률 (스텝당)"), ("capture", "포획률"), ("goal", "목표 도달률")]
BLUE, INK, MUTED = "#2a78d6", "#0b0b0b", "#898781"

if __name__ == "__main__":
    R = json.loads((HERE / "figures" / "cause_eval.json").read_text(encoding="utf-8"))
    get = lambda b, k, f: np.array([r[f] for r in R if (r["budget"], r["keep"]) == (b, k)])
    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    for ax, (f, title) in zip(axes.ravel(), M):
        a, m, z = get("없음", 0, f), get("없음", 0.6, f), get("0.1", 0, f)
        i, j = rng.integers(0, 5, (2, 20000, 5))
        lo, hi = np.percentile((m[i] - a[i]).mean(1) / (z[j].mean(1) - a[i].mean(1)), [2.5, 97.5])
        frac = (m - a).mean() / (z.mean() - a.mean())
        print(f"{f:8s} {a.mean():.4f} → {m.mean():.4f} / {z.mean():.4f}  p(없음-0.1) {perm_p(a, z):.3f}  재현율 {frac:.0%} ({lo:.0%}~{hi:.0%})")
        for u, v in zip(a, m):
            ax.plot([0, 1], [u, v], color="#c3c2b7", lw=1, zorder=1)
        for x, v in enumerate((a, m, z)):
            ax.scatter([x] * 5, v, s=42, color=BLUE, alpha=0.55, edgecolors="white", linewidths=1, zorder=2)
            ax.plot([x - 0.2, x + 0.2], [v.mean()] * 2, color=INK, lw=2, zorder=3)
            ax.text(x + 0.24, v.mean(), f"{v.mean():.3f}", va="center", fontsize=9, color=INK, zorder=4,
                    bbox=dict(fc="white", ec="none", pad=1))
        ax.set_xlim(-0.4, 2.65); ax.set_ylim(0, max(a.max(), m.max(), z.max()) * 1.15)
        ax.set_xticks(range(3)); ax.set_xticklabels(["예산 없음", "예산 없음\n+ 거리 0.6 강제", "B=0.1"])
        ax.set_title(title, fontsize=11, color=INK)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(colors=MUTED, length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    fig.suptitle("거리만 강제했을 때 어디까지 재현되는가 (점: 시드 5개, 가로선: 평균)", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "cause_intervention.png", dpi=110)

"""바람 없이 학습한 정책과 바람 속에서 학습한 정책 비교. 결과: figures/windtrain_metrics.png

eval_wind.py와 eval_wind.py --trained를 먼저 실행한다. p값은 시드 단위 양측 순열 검정, 보정하지 않은 값.
"""
import json

import numpy as np
from analyze import HERE
from plot_wind import STY
from sanity import plt
from stats_budgets import perm_p

if __name__ == "__main__":
    R = {t: json.loads((HERE / "figures" / f).read_text(encoding="utf-8"))
         for t, f in (("무풍", "wind_eval.json"), ("바람", "windtrain_eval.json"))}
    W = sorted({r["wind"] for r in R["바람"]})
    g = lambda t, b, w, f: np.array([r[f] for r in R[t] if (r["budget"], r["wind"], r["corr"]) == (b, w, 0.9)])
    for f in ("goal", "collision", "capture", "timeout", "cost", "los", "length"):
        print(f"\n[{f}] 바람 {W}")
        for b in STY:
            for t in R:
                print(f"  {b:4s}{t}학습 ", "  ".join(f"{g(t, b, w, f).mean():.3f}({g(t, b, w, f).min():.3f}~{g(t, b, w, f).max():.3f})" for w in W))
            print("     바람-무풍 ", "  ".join(f"{g('바람', b, w, f).mean() - g('무풍', b, w, f).mean():+.3f} p={perm_p(g('무풍', b, w, f), g('바람', b, w, f)):.3f}" for w in W))
        for b in ("0.8", "0.4", "0.1"):
            print(f"  바람학습끼리 {b}-없음 ", "  ".join(f"{g('바람', b, w, f).mean() - g('바람', '없음', w, f).mean():+.3f} p={perm_p(g('바람', '없음', w, f), g('바람', b, w, f)):.3f}" for w in W))
    print("\n바람학습 없음 - 무풍학습 예산 (경험이 예산을 대신하는가)")
    for f in ("goal", "collision"):
        for b in ("0.8", "0.4", "0.1"):
            print(f"  {f} vs {b}", "  ".join(f"{g('바람', '없음', w, f).mean() - g('무풍', b, w, f).mean():+.3f} p={perm_p(g('무풍', b, w, f), g('바람', '없음', w, f)):.3f}" for w in W))

    fig, axes = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True, sharey="row")
    x = np.arange(len(W))
    for j, (b, (c, m, lab)) in enumerate(STY.items()):
        for i, (f, t) in enumerate([("goal", "목표 도달률"), ("collision", "충돌률")]):
            ax = axes[i, j]
            for k, (tr, col, ls, mk) in enumerate([("무풍", "#898781", "--", "o"), ("바람", c, "-", m)]):
                v = np.array([g(tr, b, w, f) for w in W]) * 100
                dx = (k - 0.5) * 0.14
                ax.vlines(x + dx, v.min(1), v.max(1), color=col, lw=1.5, alpha=0.45)
                ax.plot(x + dx, v.mean(1), ls, marker=mk, color=col, lw=2, ms=7, mec="white", mew=1,
                        label=f"{'바람 없이' if tr == '무풍' else '바람 속에서'} 학습")
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{t} (%)")
        axes[0, j].set_title(lab, fontsize=11)
        axes[0, j].legend(frameon=False, fontsize=8.5, loc="lower left")
        axes[1, j].set_xticks(x); axes[1, j].set_xticklabels([f"{w:.0%}" for w in W])
        axes[1, j].set_xlabel("평가할 때의 바람 세기")
    fig.suptitle("바람을 겪으며 학습하면 달라지는가 (점: 시드 5개 평균, 세로선: 시드 최소~최대)", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "windtrain_metrics.png", dpi=110)

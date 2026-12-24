"""바람 세기별 비교표와 그림. eval_wind.py를 먼저 실행한다. 결과: figures/wind_metrics.png"""
import json

import numpy as np
from analyze import HERE
from sanity import plt
from stats_budgets import perm_p

STY = {"없음": ("#2a78d6", "o", "예산 없음"), "0.8": ("#eb6834", "s", "B=0.8"), "0.4": ("#1baf7a", "^", "B=0.4"),
       "0.1": ("#4a3aa7", "D", "B=0.1")}

if __name__ == "__main__":
    R = json.loads((HERE / "figures" / "wind_eval.json").read_text(encoding="utf-8"))
    W = sorted({r["wind"] for r in R})
    g = lambda b, w, f, c=0.9: np.array([r[f] for r in R if (r["budget"], r["wind"], r["corr"]) == (b, w, c)])
    for f in ("goal", "collision", "capture", "timeout", "cost", "los"):
        print(f"\n[{f}] 바람 " + " ".join(f"{w:>16}" for w in W))
        for b in (*STY, "APF"):
            print(f"  {b:4s}", "  ".join(f"{g(b, w, f).mean():.3f}({g(b, w, f).min():.3f}~{g(b, w, f).max():.3f})" for w in W))
        for b in ("0.8", "0.4", "0.1"):
            print(f"  {b}-없음 ", "  ".join(f"{g(b, w, f).mean() - g('없음', w, f).mean():+.3f} p={perm_p(g('없음', w, f), g(b, w, f)):.3f}" for w in W))
    print("\n매 스텝 독립 잡음 0.5:", {b: {f: round(float(g(b, 0.5, f, 0.0).mean()), 3) for f in ("goal", "collision", "capture")} for b in ("없음", "0.1")})
    # 바람이 0→최대로 갈 때의 변화량 (같은 모델끼리 짝지어 뺀 값)을 예산 간에 비교
    for f in ("goal", "collision", "capture"):
        d = {b: g(b, W[-1], f) - g(b, 0.0, f) for b in STY}
        print(f"바람 0→{W[-1]} {f} 변화:", "  ".join(f"{b} {v.mean():+.3f}" + ("" if b == "없음" else f" (p={perm_p(d['없음'], v):.3f})") for b, v in d.items()))

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.6))
    x = np.arange(len(W))
    for ax, (f, t) in zip(axes, [("goal", "목표 도달률"), ("collision", "충돌률"), ("capture", "포획률")]):
        for i, (b, (c, m, lab)) in enumerate(STY.items()):
            dx = (i - 1.5) * 0.09
            v = np.array([g(b, w, f) for w in W])
            ax.vlines(x + dx, v.min(1), v.max(1), color=c, lw=1.5, alpha=0.45)
            ax.plot(x + dx, v.mean(1), "-", marker=m, color=c, lw=2, ms=7, mec="white", mew=1, label=lab)
        ax.plot(x, [g("APF", w, f).mean() for w in W], "--", color="#898781", lw=1.5, label="APF")
        ax.set_xticks(x); ax.set_xticklabels([f"{w:.0%}" for w in W]); ax.set_ylim(bottom=0)
        ax.set_xlabel("바람 세기 (회피자 속도 대비)"); ax.set_title(t, fontsize=11)
        ax.grid(axis="y", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for s in ("top", "right", "left"):
            ax.spines[s].set_visible(False)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=5, frameon=False)
    fig.suptitle("바람 없이 학습한 정책을 바람 속에서 평가 (점: 시드 5개 평균, 세로선: 시드 최소~최대)", fontsize=12)
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    fig.savefig(HERE / "figures" / "wind_metrics.png", dpi=110)

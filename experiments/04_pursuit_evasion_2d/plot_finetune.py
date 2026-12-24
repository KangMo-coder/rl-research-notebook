"""바람 없이 학습한 정책을 100만 스텝 이어 학습: 바람 속에서 vs 바람 없이. 결과: figures/finetune_metrics.png

eval_wind.py를 옵션 없이, --trained, --finetune으로 각각 먼저 실행한다.
주 비교(결과를 보기 전에 정함): 평가 바람 30%, 50%의 목표 도달률, 바람 속 추가 학습 대 바람 없이 추가 학습.
같은 시드끼리는 출발 모델이 같으므로 시드별 차이의 부호 뒤집기 검정(짝지은 순열, 32가지)을 쓴다. 시드 5개에서 가능한 가장 작은 p는 0.0625다.
짝짓지 않은 순열 검정의 p(perm_p)도 함께 적는다. 모두 보정하지 않은 값.
"""
import json
from itertools import product

import numpy as np
from analyze import HERE
from sanity import plt
from stats_budgets import perm_p

STY = {"calm": ("#898781", ":", "o", "바람 없이 200만 (출발점)"), "ft_calm": ("#2a78d6", "--", "s", "+100만 바람 없이"),
       "ft_wind": ("#eb6834", "-", "D", "+100만 바람 속에서"), "wind": ("#1baf7a", "-.", "^", "처음부터 바람 속 200만")}


def pair_p(d):
    s = np.array(list(product([1, -1], repeat=len(d))))
    return float(np.mean(np.abs((s * d).mean(1)) >= abs(d.mean()) - 1e-12))


if __name__ == "__main__":
    R = []
    for f, t in (("wind_eval.json", "calm"), ("windtrain_eval.json", "wind"), ("finetune_eval.json", None)):
        for r in json.loads((HERE / "figures" / f).read_text(encoding="utf-8")):
            R.append({**r, "train": t or r["train"]})
    W = sorted({r["wind"] for r in R})

    def g(t, b, w, f):  # 시드 순서대로. w가 None이면 다섯 세기의 평균
        if w is None:
            return np.mean([g(t, b, x, f) for x in W], axis=0)
        return np.array([next(r[f] for r in R if (r["train"], r["budget"], r["seed"], r["wind"], r["corr"]) == (t, b, k, w, 0.9)) for k in range(5)])

    for f in ("goal", "collision", "capture", "timeout", "cost", "los"):
        for b in ("없음", "0.4"):
            print(f"\n[{f}] 예산 {b}  바람 {W} + 평균")
            for t in STY:
                print(f"  {t:8s}", "  ".join(f"{g(t, b, w, f).mean():.3f}({g(t, b, w, f).min():.3f}~{g(t, b, w, f).max():.3f})" for w in (*W, None)))
            for a, c in (("ft_wind", "ft_calm"), ("ft_calm", "calm"), ("ft_wind", "calm"), ("ft_wind", "wind")):
                ds = [(g(a, b, w, f) - g(c, b, w, f), perm_p(g(c, b, w, f), g(a, b, w, f))) for w in (*W, None)]
                print(f"  {a}-{c}:", "  ".join(f"{d.mean():+.3f} 짝 {pair_p(d):.3f}/{p:.3f}" for d, p in ds))
        print("  예산 0.4-없음:", {t: "  ".join(f"{(g(t, '0.4', w, f) - g(t, '없음', w, f)).mean():+.3f} p={perm_p(g(t, '없음', w, f), g(t, '0.4', w, f)):.3f}" for w in (*W, None)) for t in ("ft_calm", "ft_wind")})
    print("\n주 비교 시드별 차이:", {(b, w): np.round(g("ft_wind", b, w, "goal") - g("ft_calm", b, w, "goal"), 3).tolist() for b in ("없음", "0.4") for w in (0.3, 0.5)})

    fig, axes = plt.subplots(2, 2, figsize=(11, 7.6), sharex=True, sharey="row")
    x = np.arange(len(W))
    for j, b in enumerate(("없음", "0.4")):
        for i, (f, lab) in enumerate((("goal", "목표 도달률"), ("collision", "충돌률"))):
            ax = axes[i, j]
            for k, (t, (c, ls, m, name)) in enumerate(STY.items()):
                v = np.array([g(t, b, w, f) for w in W]) * 100
                dx = (k - 1.5) * 0.1
                ax.vlines(x + dx, v.min(1), v.max(1), color=c, lw=1.5, alpha=0.45)
                ax.plot(x + dx, v.mean(1), ls, marker=m, color=c, lw=2, ms=7, mec="white", mew=1, label=name)
            ax.set_ylim(bottom=0)
            ax.grid(axis="y", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
            for s in ("top", "right", "left"):
                ax.spines[s].set_visible(False)
            if j == 0:
                ax.set_ylabel(f"{lab} (%)")
        axes[0, j].set_title("예산 없음" if b == "없음" else f"B={b}", fontsize=11)
        axes[1, j].set_xticks(x); axes[1, j].set_xticklabels([f"{w:.0%}" for w in W])
        axes[1, j].set_xlabel("평가할 때의 바람 세기")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("쉬운 조건에서 먼저 배운 뒤 바람 속에서 이어 학습하면 (점: 시드 5개 평균, 세로선: 최소~최대)", fontsize=12)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    fig.savefig(HERE / "figures" / "finetune_metrics.png", dpi=110)

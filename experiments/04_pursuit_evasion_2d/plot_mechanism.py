"""거리 강제에 따른 도달률 손해가 개입마다 얼마나 남는가. eval_mechanism.py, explore_where.py를 먼저 실행한다. 결과: figures/mechanism.png"""
import json

import numpy as np
from analyze_mechanism import HERE, ci, g
from sanity import plt

W = json.loads((HERE / "figures" / "where_eval.json").read_text(encoding="utf-8"))
ROWS = (("거리 0.6 강제", "none", "keep", "#2a78d6"), ("+ 추격자가 장애물을 통과", "ghost_none", "ghost_keep", "#2a78d6"), ("+ 길어진 만큼 빠르게", "none", "keep_fast", "#2a78d6"),
        ("추격자가 가까울 때만 강제*", "none", "keep_near", "#eb6834"), ("추격자가 멀 때만 강제*", "none", "keep_far", "#eb6834"))


def v(s, c):
    return np.array([r["goal"] for r in W if (r["set"], r["cond"]) == (s, c)]) if c in ("keep_near", "keep_far") else g(s, c)


if __name__ == "__main__":
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.3), sharey=True, sharex=True)
    y = np.array([5, 4, 3, 1.6, 0.6])
    for ax, (s, title) in zip(axes, (("slow_noocc", "느린 추격자, 항상 봄 (주 비교, 시드 15개)"), ("slow", "느린 추격자, 시야 가림 (시드 15개)"), ("fast", "빠른 추격자, 시야 가림 (시드 5개)"))):
        ax.axvline(0, color="#898781", lw=1)
        for yy, (_, a, b, c) in zip(y, ROWS):
            m, lo, hi = (100 * z for z in ci(lambda p, q: p - q, v(s, a), v(s, b)))
            ax.plot([lo, hi], [yy, yy], color=c, lw=2)
            ax.plot(m, yy, "o", color=c, ms=8, mec="white", mew=1)
            ax.annotate(f"{m:.1f}", (max(hi, 0), yy), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9.5, color="#52514e")
        ax.set_title(title, fontsize=10.5); ax.set_yticks(y); ax.set_yticklabels([r[0] for r in ROWS]); ax.set_ylim(0, 5.6); ax.set_xlim(-2, 15)
        ax.set_xlabel("도달률 손해 (%p)"); ax.grid(axis="x", color="#e1e0d9", lw=0.8); ax.set_axisbelow(True); ax.tick_params(length=0)
        for q in ("top", "right", "left"):
            ax.spines[q].set_visible(False)
    fig.suptitle("예산 없는 정책에 거리를 강제했을 때의 도달률 손해 (선: 95% 구간, *: 결과를 본 뒤 추가한 탐색)", fontsize=12)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / "mechanism.png", dpi=110)

"""같은 맵에서 규칙 기반 회피자 둘(낮게 돌아가기 / 높이 날기)의 비행을 그린다. 실행: python plot_env.py"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from baselines import Valley, high
from pe3d_env import rollout
from terrain import Terrain

plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False, "font.size": 9})
EV, PU, INK = "#2a78d6", "#d9541e", "#52514e"
NAMES = {"goal": "목표 도달", "capture": "포획", "collision": "충돌", "timeout": "시간초과"}

R = rollout(Valley(), list(range(1000, 1060)), record=True)
k = next(i for i, o in enumerate(R) if o["outcome"] == "goal")       # valley가 목표에 도달한 첫 맵
runs = [("낮게 돌아가는 회피자 (valley)", R[k]), ("높이 나는 회피자 (high)", rollout(high, [1000 + k], record=True)[0])]
fig, ax = plt.subplots(2, 2, figsize=(10.5, 8), height_ratios=[2.1, 1], constrained_layout=True)
for c, (name, o) in enumerate(runs):
    a, b, e, p, op, t = ax[0, c], ax[1, c], o["e"], o["p"], o["open"], np.arange(o["length"]) * 0.3
    im = a.imshow(o["H"].T, origin="lower", extent=(0, 200, 0, 200), cmap="Greys", vmin=0, vmax=90)
    a.plot(p[:, 0], p[:, 1], color=PU, lw=2, label="추격자")
    a.plot(e[:, 0], e[:, 1], color=EV, lw=2, label="회피자")
    a.scatter(e[~op, 0], e[~op, 1], s=22, facecolor="white", edgecolor=EV, zorder=4, label="회피자가 가려진 때")
    a.scatter(*e[0, :2], s=60, color=EV, zorder=5)
    a.scatter(*p[0, :2], s=60, color=PU, zorder=5)
    a.add_patch(plt.Circle(o["goal"][:2], 10, fill=False, ec=INK, ls="--", lw=1.5))
    a.annotate("목표", o["goal"][:2] + [0, 13], ha="center", color=INK)
    a.set(title=f"{name}: {NAMES[o['outcome']]}, 열린 비율 {op.mean():.2f}", xlabel="x (m)", ylabel="y (m)",
          xlim=(0, 200), ylim=(0, 200))
    T = Terrain(1)
    T.H[0] = o["H"]
    b.fill_between(t, T.height(e[None, :, :2])[0], color="#c9c8c2", lw=0, label="회피자 아래 지면")
    b.plot(t, p[:, 2], color=PU, lw=2, label="추격자")
    b.plot(t, e[:, 2], color=EV, lw=2, label="회피자")
    b.scatter(t[~op], e[~op, 2], s=16, facecolor="white", edgecolor=EV, zorder=4)
    b.set(xlabel="시간 (초)", ylabel="높이 (m)", ylim=(0, 82))
    b.spines[["top", "right"]].set_visible(False)
ax[0, 0].legend(loc="lower left", fontsize=8)
ax[1, 0].legend(loc="upper right", fontsize=8)
fig.colorbar(im, ax=ax[0], shrink=0.7, label="지면 높이 (m)")
out = Path(__file__).resolve().parent / "figures" / "env.png"
fig.savefig(out, dpi=130)
print(out.name, 1000 + k)

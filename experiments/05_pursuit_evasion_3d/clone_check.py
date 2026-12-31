"""경로 탐색 모방이 왜 안 되는가: 경로를 찾은 맵에서 선생님이 앞부분을 날아 준 뒤 정책이 이어받는다.

"배운 맵"은 모방에 쓴 맵, "빼 둔 맵"은 모방에서 뺀 맵(번호가 10의 배수)이다. 처음부터 맡겼을 때는 선생님의 길에서 벌어진 거리도 잰다.
실행: python clone_check.py <정책 경로(runs/ 아래)>
"""
import sys
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO

from headroom import Plan
from pe3d_env import rollout

th.set_num_threads(1)
HERE = Path(__file__).resolve().parent
name = sys.argv[1]
m = PPO.load(HERE / "runs" / name, device="cpu")
KW = {"pursuer_rule": "search", "obs_look": "vis" if m.observation_space.shape[0] == 74 else None}
D = [np.load(f) for f in sorted((HERE / "runs" / "demos_vis").glob("plans*.npz"))]
mp, wp, seg, skip = (np.concatenate([d[k] for d in D]) for k in ("map", "wp", "seg", "skip"))
val = mp % 10 == 0
out = []
for label, sel in (("배운 맵", np.nonzero(~val)[0][::7][:150]), ("빼 둔 맵", np.nonzero(val)[0])):
    M, path = mp[sel].tolist(), None
    for k in (10**6, 0, 10, 20, 30):       # 선생님이 날아 주는 스텝 수 (첫 줄은 끝까지)
        plan, t = Plan(wp[sel], seg[sel], skip[sel]), [0]

        def f(o, e):
            a, b = plan(o, e), m.predict(o, deterministic=True)[0]
            t[0] += 1
            return a if t[0] <= k else b
        R = rollout(f, M, record=True, **KW)
        g = np.mean([r["outcome"] == "goal" for r in R])
        if path is None:
            path = R
            assert g == 1, g
            continue
        s = f"이어받음 {k:2d}스텝 뒤 {g:.0%}"
        if k == 0:
            gap = [np.median([np.linalg.norm(r["e"][i] - p["e"][i]) for r, p in zip(R, path) if min(len(r["e"]), len(p["e"])) > i]) for i in (5, 10, 20, 30)]
            s += f" (선생님과의 거리 5/10/20/30스텝: {'/'.join(f'{x:.0f}' for x in gap)} m)"
        out.append(f"{label} {len(M)}개 {s}")
print(name, *out, sep="\n   ")

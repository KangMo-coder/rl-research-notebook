"""학습이 안 되는 이유 진단: 보상이 숨는 행동을 좋게 쳐주는가, 정책이 추격자에 반응하는가 (점검용 맵 2000~2299).

실행: python diagnose.py <이름>   (hider, valley, plan, search0.., search_cur0.., ...)
"""
import sys
from pathlib import Path

import numpy as np

import headroom as hr
from baselines import Valley
from pe3d_env import PursuitEvasion3D

name = sys.argv[1]
seeds = list(range(2000, 2300)) if name != "plan" else list(range(2000, 2060))


def run(policy, ratio=(1.2, 1.5), gamma=0.99, **kw):
    n = len(seeds)
    env = PursuitEvasion3D(n, pursuer_rule="search", speed_ratio=ratio, **kw)
    obs = env.reset(seeds)
    alive, ret, disc, prog = np.ones(n, bool), np.zeros(n), np.zeros(n), np.zeros(n)
    out, t, cos = np.array([None] * n, dtype=object), 0, {True: [], False: []}
    while alive.any():
        g, e, los = env.goal - env.p_e, env.p_e.copy(), env.los.copy()
        a = policy(obs, env)
        c = (a[:, :2] * g[:, :2]).sum(1) / np.maximum(np.linalg.norm(a[:, :2], axis=1) * np.linalg.norm(g[:, :2], axis=1), 1e-9)
        for s in (True, False):
            cos[s] += list(c[alive & (los == s)])
        obs, r, done, info = env.step(a)
        ret += alive * r
        disc += alive * r * gamma**t
        t += 1
        for i in np.nonzero(done & alive)[0]:
            out[i] = info[i]["outcome"]
            prog[i] = ret[i] - (10 if out[i] == "goal" else -10 if out[i] != "timeout" else 0)
        alive &= ~done
    ok = out == "goal"
    return ok.mean(), ret.mean(), disc.mean(), disc[ok].mean() if ok.any() else np.nan, disc[~ok].mean(), prog[~ok].mean(), np.mean(cos[True]), np.mean(cos[False])


kw = {}
if name == "hider":
    mk = lambda: hr.Hider(1.0, 0.0, 14.0)
elif name == "valley":
    mk = Valley
elif name == "plan":
    plan, found = hr.search(seeds, iters=6, pursuer_rule="search")
    mk = lambda: hr.Plan(*plan)
else:
    import torch as th
    from stable_baselines3 import PPO
    th.set_num_threads(1)
    m = PPO.load(Path(__file__).parent / "runs" / f"{name[:-1]}_5m" / f"seed{name[-1]}" / "model", device="cpu")
    kw["obs_extra"] = "obs" in name or "both" in name
    mk = lambda: (lambda o, e: m.predict(o, deterministic=True)[0])
for ratio in ((1.2, 1.5), (0.8, 1.0), (0.5, 0.8)) if name != "plan" else ((1.2, 1.5),):
    v = run(mk(), ratio, **kw)
    print(f"{name:12s} 속도비 {ratio} 성공 {v[0]:.3f} | 보상합 {v[1]:6.2f} 할인합 {v[2]:6.2f} (성공 {v[3]:.2f}, 실패 {v[4]:.2f}) 실패 때 진척 {v[5]:.2f}"
          f" | 목표 쪽 정렬: 보일 때 {v[6]:.2f}, 가려질 때 {v[7]:.2f}")

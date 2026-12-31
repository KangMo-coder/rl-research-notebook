"""찾은 경로가 어떻게 성공하는지, 조금 어긋나도 성공하는지 확인한다 (점검용 맵 1000~).

실행: python headroom_check.py --occ 1 --part 0 --parts 4   /   python headroom_check.py --table
"""
import argparse
import json

import numpy as np

import headroom as hr
from pe3d_env import PursuitEvasion3D, rollout

ap = argparse.ArgumentParser()
ap.add_argument("--occ", type=int, default=1)
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--parts", type=int, default=4)
ap.add_argument("--episodes", type=int, default=240)
ap.add_argument("--pursuer", default="chase")
ap.add_argument("--table", action="store_true")
a = ap.parse_args()
tag = "check" if a.pursuer == "chase" else f"check_{a.pursuer}"


class Jitter(PursuitEvasion3D):
    """같은 맵에서 추격자의 출발 위치(수평, 표준편차 m)와 속도비를 조금 바꾼다."""
    pos, spd = 0.0, 0.0

    def reset(self, map_seeds=None):
        super().reset(map_seeds)
        r = np.random.default_rng(5)
        self.p_p[:, :2] = np.clip(self.p_p[:, :2] + r.normal(0, 1, (self.num_envs, 2)) * self.pos, 0, self.size)
        self.p_p[:, 2] = np.maximum(self.p_p[:, 2], self.terrain.height(self.p_p[:, None, :2])[:, 0] + 2)
        self.ratio *= 1 + r.normal(0, 1, self.num_envs) * self.spd
        self._update_los()
        return self._obs()


def replay(plan, seeds, pos, spd, **kw):
    env = Jitter(len(seeds), **kw)
    env.pos, env.spd = pos, spd
    obs, pol, out = env.reset(seeds), hr.Plan(*plan), [None] * len(seeds)
    while any(o is None for o in out):
        obs, _, done, infos = env.step(pol(obs, env))
        for i in np.nonzero(done)[0]:
            out[i] = out[i] or infos[i]["outcome"]
    return [o == "goal" for o in out]


NOISE = {"그대로": (0, 0), "위치 0.5 m": (0.5, 0), "위치 2 m": (2, 0), "위치 5 m": (5, 0), "속도 2%": (0, 0.02), "속도 5%": (0, 0.05)}
if not a.table:
    seeds = list(range(1000, 1000 + a.episodes))[a.part::a.parts]
    kw = {"occlusion": bool(a.occ), "pursuer_rule": a.pursuer}
    plan, found = hr.search(seeds, iters=10, **kw)
    ok = np.nonzero(found >= 0)[0]
    R = rollout(hr.Plan(*plan), seeds, record=True, **kw)
    rows = []
    for i in ok:
        o = R[i]
        r = np.linalg.norm(o["e"] - o["p"], axis=1)
        g = np.linalg.norm(o["goal"] - o["e"], axis=1)
        gp = np.linalg.norm(o["goal"] - o["p"], axis=1)
        inside = r < 25                                   # 25 m 안으로 붙었다가 벗어난 횟수 = 따돌린 횟수
        rows.append({"rmin": float(r.min()), "dodges": int((inside[:-1] & ~inside[1:]).sum()),
                     "passed": bool(gp[-1] > g[-1]), "detour": float(np.linalg.norm(np.diff(o["e"], axis=0), axis=1).sum() / g[0])})
    rep = {k: [replay(plan, seeds, *v, **kw)[i] for i in ok] for k, v in NOISE.items()}
    (hr.OUT / f"{tag}_occ{a.occ}_{a.part}.json").write_text(json.dumps({"n": len(seeds), "rows": rows, "rep": rep}), encoding="utf-8")
else:
    for occ in (1, 0):
        if not (hr.OUT / f"{tag}_occ{occ}_0.json").exists():
            continue
        D = [json.loads((hr.OUT / f"{tag}_occ{occ}_{p}.json").read_text(encoding="utf-8")) for p in range(a.parts)]
        rows = sum((d["rows"] for d in D), [])
        r = np.array([x["rmin"] for x in rows]); dg = np.array([x["dodges"] for x in rows])
        print("가림" if occ else "항상 보임", f"성공 {len(rows)}/{sum(d['n'] for d in D)}")
        print(f"  가장 가까웠던 거리 중앙값 {np.median(r):.1f} m, 15 m 안으로 스침 {np.mean(r < 15):.0%}, 25 m 안에서 따돌림 1회 이상 {np.mean(dg > 0):.0%},"
              f" 평균 {dg.mean():.2f}회, 이동거리/직선 {np.mean([x['detour'] for x in rows]):.2f}")
        print("  다시 돌렸을 때 성공:", {k: f"{np.mean(sum((d['rep'][k] for d in D), [])):.0%}" for k in NOISE})

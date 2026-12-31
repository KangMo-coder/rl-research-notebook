"""모방 학습용 자료: 경로 탐색이 찾은 성공 경로를 따라가며 (관측, 행동)을 모은다. 평가·점검과 겹치지 않는 맵 300000~.

같은 경로를 행동에 잡음을 섞어 3번 더 돌리고, 그때도 성공한 것만 쓴다. 적는 행동은 잡음을 섞기 전의 것이라
길에서 조금 벗어났을 때 돌아오는 법도 자료에 들어간다.

관측에는 방향별 노출(vis)까지 적는다. 노출 없는 관측은 그 앞 42개와 같다. 찾은 경로도 plans에 함께 남긴다.

실행: python demos.py --part 0   → runs/demos_vis/part0.npz, plans0.npz
"""
import argparse
from pathlib import Path

import numpy as np

import headroom as hr
from pe3d_env import PursuitEvasion3D

ap = argparse.ArgumentParser()
ap.add_argument("--part", type=int, default=0)
ap.add_argument("--chunks", type=int, default=5)
ap.add_argument("--maps", type=int, default=100)
ap.add_argument("--out", default="demos_vis")
ap.add_argument("--iters", type=int, default=6)
a = ap.parse_args()
KW = {"pursuer_rule": "search"}
O, A, M, P = [], [], [], []
n_plan = n_ok = 0
for c in range(a.chunks):
    first = 300_000 + (a.part * a.chunks + c) * a.maps
    seeds = list(range(first, first + a.maps))
    plan, found = hr.search(seeds, iters=a.iters, **KW)
    sel = np.nonzero(found >= 0)[0]
    n_plan += len(sel)
    P.append([np.array(seeds)[sel], *(p[sel] for p in plan)])
    rng = np.random.default_rng(first)
    for noise in (0.0, 0.05, 0.1, 0.2):
        env = PursuitEvasion3D(len(sel), obs_look="vis", **KW)
        obs = env.reset([seeds[i] for i in sel])
        pol, alive, keep = hr.Plan(*(p[sel] for p in plan)), np.ones(len(sel), bool), np.zeros(len(sel), bool)
        o_, a_, m_ = [], [], []
        while alive.any():
            act = pol(obs, env)
            lab = np.clip(act, -1, 1)
            lab[:, :2] /= np.maximum(np.linalg.norm(lab[:, :2], axis=1, keepdims=True), 1)
            o_.append(obs[alive]); a_.append(lab[alive]); m_.append(np.nonzero(alive)[0])
            obs, _, done, info = env.step(act + noise * rng.normal(size=act.shape))
            for i in np.nonzero(done & alive)[0]:
                keep[i] = info[i]["outcome"] == "goal"
            alive &= ~done
        m = np.concatenate(m_)
        k = keep[m]
        O.append(np.concatenate(o_)[k]); A.append(np.concatenate(a_)[k].astype(np.float32)); M.append(np.array(seeds)[sel][m[k]])
        n_ok += keep.sum()
    print(f"part {a.part} chunk {c}: 경로 {n_plan}개, 성공 비행 {n_ok}회, 표본 {sum(map(len, O)):,}", flush=True)
out = Path(__file__).resolve().parent / "runs" / a.out
out.mkdir(parents=True, exist_ok=True)
np.savez_compressed(out / f"part{a.part}.npz", obs=np.concatenate(O), act=np.concatenate(A), map=np.concatenate(M))
np.savez_compressed(out / f"plans{a.part}.npz", **{k: np.concatenate(x) for k, x in zip(("map", "wp", "seg", "skip"), zip(*P))})

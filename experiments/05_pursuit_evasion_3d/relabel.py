"""마지막 3D 학습의 앞부분: 정책이 실제로 지나간 상태에서 경로 탐색에 길을 다시 묻고, 그 답을 배운다 (경로 탐색을 선생님으로 한 DAgger).

자료  정책이 성공한 비행은 자기 행동을 그대로 정답으로 쓴다 (잘하던 것을 잊지 않게).
      실패한 비행은 T스텝 뒤의 상태마다 탐색을 돌려, 찾은 길을 끝까지 난 기록을 쓴다. 행동에 잡음을 섞은 비행도 한 번 더 (성공한 것만).
      길이 여럿이면 정책이 가려던 방향에 가까운 것을 고른다. 비슷한 상태의 정답이 서로 달라 평균이 되는 일을 줄이기 위해서다.
회차  1회차는 ftvis가 날고, 2회차는 1회차에서 배운 정책이 난다. 매번 ftvis의 가중치에서 시작해 모은 자료 전체로 배운다.

실행: python relabel.py collect --who ftvis0 --round 1 --part 0      → runs/relabel/data/r1_ftvis0_0.npz
      python relabel.py fit --cond far --seed 0 --round 1            → runs/relabel/r1_far0.zip
      python relabel.py gate --who r2_far0                           → 판정용 새 맵 600개의 결과
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO

import headroom as hr
from baselines import summary
from dagger import fit
from pe3d_env import PursuitEvasion3D, rollout
from remaining import states

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "relabel"
KW = {"pursuer_rule": "search", "obs_look": "far"}      # 관측은 가장 긴 것으로 적고, 정책은 자기 길이만큼 앞부분만 본다
T = (0, 4, 8, 12, 16, 20, 30)
DIM = {"vis": 74, "far": 122}
OWN = 0.25                                              # 배울 때 자기 성공 비행이 차지하는 비율


def load(who):
    m = PPO.load(HERE / "runs" / (f"search_ftvis_5m/seed{who[-1]}/model" if who.startswith("ftvis") else f"relabel/{who}"), device="cpu")
    d = m.observation_space.shape[0]
    return m, lambda o, e: m.predict(o[:, :d], deterministic=True)[0]


def take(e, rows):
    """환경 e에서 rows 자리의 상태만 옮긴 새 환경."""
    n = PursuitEvasion3D(len(rows), **KW)
    for s in hr.STATE:
        setattr(n, s, getattr(e, s)[rows].copy())
    n.terrain.H, n.max_steps = e.terrain.H[rows].copy(), e.max_steps
    n.prev_d = np.linalg.norm(n.goal - n.p_e, axis=1)
    return n


def fly(env, obs, pol, noise=0.0, rng=None):
    """끝까지 날며 (관측, 정답 행동, 몇 번째 비행)을 적는다. 성공 여부도 돌려준다."""
    N = env.num_envs
    alive, good, o_, a_, i_ = np.ones(N, bool), np.zeros(N, bool), [], [], []
    while alive.any():
        act = pol(obs, env)
        lab = np.clip(act, -1, 1).astype(np.float64)
        lab[:, :2] /= np.maximum(np.linalg.norm(lab[:, :2], axis=1, keepdims=True), 1)
        o_.append(obs[alive]); a_.append(lab[alive].astype(np.float32)); i_.append(np.nonzero(alive)[0])
        obs, _, done, info = env.step(act + noise * rng.normal(size=act.shape) if noise else act)
        for k in np.nonzero(done & alive)[0]:
            good[k] = info[k]["outcome"] == "goal"
        alive &= ~done
    o, a, i = (np.concatenate(x) for x in (o_, a_, i_))
    return o[good[i]], a[good[i]], i[good[i]], good


def collect(a):
    _, pol = load(a.who)
    t0, D, n_map, n_own, asked, got = time.time(), [], 0, 0, np.zeros(len(T), int), np.zeros(len(T), int)
    for c in range(a.chunks):
        first = 400_000 + 100_000 * (a.round - 1) + (a.part * a.chunks + c) * a.maps      # 다른 자료·평가와 겹치지 않는 맵
        maps, rng = np.arange(first, first + a.maps), np.random.default_rng(first)
        env = PursuitEvasion3D(a.maps, **KW)
        o, act, i, good = fly(env, env.reset(maps.tolist()), pol)
        D.append((o, act, maps[i], np.full(len(o), -1)))                               # t = -1: 자기 성공 비행
        n_map, n_own, bad = n_map + a.maps, n_own + good.sum(), maps[~good]
        for t, (i, e) in states(pol, bad.tolist(), T, KW).items():
            e.prev_d = np.linalg.norm(e.goal - e.p_e, axis=1)
            plan, found = hr.search(bad[i].tolist(), iters=a.iters, env=e, prefer=pol(e._obs(), e)[:, :2])
            s = np.nonzero(found >= 0)[0]
            k = T.index(t)
            asked[k] += len(i); got[k] += len(s)
            for noise in (0.0, 0.1) if len(s) else ():
                n = take(e, s)
                o, act, j, ok = fly(n, n._obs(), hr.Plan(*(p[s] for p in plan)), noise, rng)
                assert noise or ok.all(), "탐색이 찾은 길이 진짜 환경에서 재현되지 않았다"
                D.append((o, act, bad[i][s][j], np.full(len(o), t)))
        print(f"{a.who} {a.part}: 맵 {n_map}, 자기 성공 {n_own}, 물은 상태 {asked.tolist()}, 길 {got.tolist()}, 표본 {sum(len(d[0]) for d in D):,}, {time.time() - t0:.0f}초", flush=True)
    (OUT / "data").mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT / "data" / f"r{a.round}_{a.who}_{a.part}.npz", **{k: np.concatenate(x) for k, x in zip(("obs", "act", "map", "t"), zip(*D))})


def student(cond, seed):
    """ftvis의 가중치에서 시작한다. 새로 더한 입력의 가중치는 0이라, 배우기 전에는 ftvis와 똑같이 행동한다."""
    src = load(f"ftvis{seed}")[0].policy.state_dict()
    m = PPO("MlpPolicy", PursuitEvasion3D(1, pursuer_rule="search", obs_look=cond), seed=seed, device="cpu")
    new = m.policy.state_dict()
    for k, v in src.items():
        if v.shape != new[k].shape:
            w = th.zeros_like(new[k]); w[:, :v.shape[1]] = v; v = w
        new[k] = v
    m.policy.load_state_dict(new)
    return m


def learn(a):
    th.set_num_threads(1)
    who = [f"r1_ftvis{a.seed}"] + ([f"r2_r1_{a.cond}{a.seed}"] if a.round == 2 else [])
    D = [np.load(f) for w in who for f in sorted((OUT / "data").glob(f"{w}_*.npz"))]
    O, A, mp, t = (np.concatenate([d[k] for d in D]) for k in ("obs", "act", "map", "t"))
    O, val, own = O[:, :DIM[a.cond]], mp % 10 == 0, t < 0
    rng = np.random.default_rng(a.seed)
    tr = np.nonzero(~val & ~own)[0]
    tr = np.concatenate([tr, rng.choice(np.nonzero(~val & own)[0], int(len(tr) * OWN / (1 - OWN)))])
    m = student(a.cond, a.seed)
    pol = m.policy
    mean = lambda o: pol.action_net(pol.mlp_extractor.policy_net(o))
    X = [th.as_tensor(x) for x in (O, A)]

    def err():
        with th.no_grad():
            return {n: round(float(((mean(X[0][s]) - X[1][s]) ** 2).mean() / X[1][s].var(0).mean()), 3)
                    for n, s in (("길(배운 맵)", ~val & ~own), ("길(빼 둔 맵)", val & ~own), ("길 초반(빼 둔 맵)", val & ~own & (t <= 8)), ("자기 성공(빼 둔 맵)", val & own))}
    e0, t0 = err(), time.time()
    fit(mean, [*pol.mlp_extractor.policy_net.parameters(), *pol.action_net.parameters()], X[0][tr], X[1][tr], a.epochs, 1e-3, th.Generator().manual_seed(a.seed))
    name = f"r{a.round}_{a.cond}{a.seed}"
    with th.no_grad():
        pol.log_std.fill_(float(np.log(0.2)))
    m.save(OUT / name)
    g = summary(rollout(lambda o, e: m.predict(o, deterministic=True)[0], list(range(2000, 2200)), pursuer_rule="search", obs_look=a.cond))
    print(name, f"표본 {len(tr):,} | 오차 전 {e0} 후 {err()} | 점검 맵 200개 목표 {g['goal']:.1%} 충돌 {g['collision']:.1%} | {time.time() - t0:.0f}초", flush=True)


def gate(a):
    th.set_num_threads(1)
    R = rollout(load(a.who)[1], list(range(600_000, 600_600)), **KW)
    (OUT / f"gate_{a.who}.json").write_text(json.dumps(R), encoding="utf-8")
    s = summary(R)
    print(a.who, f"판정용 맵 600개 목표 {s['goal']:.1%} 포획 {s['capture']:.1%} 충돌 {s['collision']:.1%}", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["collect", "fit", "gate"])
    ap.add_argument("--who", default="ftvis0")
    ap.add_argument("--cond", choices=DIM, default="vis")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--round", type=int, default=1)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--chunks", type=int, default=6)
    ap.add_argument("--maps", type=int, default=50)
    ap.add_argument("--iters", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=20)
    a = ap.parse_args()
    {"collect": collect, "fit": learn, "gate": gate}[a.mode](a)

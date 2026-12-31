"""환경의 여지 재기: 잘 숨으면 목표에 얼마나 도달할 수 있는가 (학습 없음).

hider    추격자 위치와 지도를 보고, 안 보이면서 목표에 가까워지는 방향을 매 스텝 고르는 규칙
search   맵마다 경유지 경로를 많이 만들어 끝까지 시뮬레이션하고, 성공하는 경로가 있는지 찾는다.
         환경에 난수가 없으므로 찾은 경로는 실제로도 성공한다 (진짜 환경에서 다시 돌려 확인한다).
         지도 전체와 추격자의 규칙을 다 아는 계산이라, 학습된 정책이 이만큼 할 수 있다는 뜻은 아니다.
         못 찾았다고 불가능한 맵이라는 뜻도 아니다 (찾은 비율은 최댓값의 하한).

실행: python headroom.py tune                         점검용 맵에서 hider 설정 고르기
      python headroom.py run --occ 1 --part 0 --parts 4   새 맵 600개 중 일부를 계산
      python headroom.py table                        합쳐서 표 만들기
"""
import argparse
import itertools
import json
from pathlib import Path

import numpy as np

from baselines import Valley, _go, _low_z, summary
from pe3d_env import LOOK, PursuitEvasion3D, rollout
from terrain import Terrain

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "headroom"
STATE = ("p_e", "v_e", "p_p", "v_p", "goal", "seen", "seen_v", "ratio", "since", "los")


class Hider(Valley):
    """후보 방향 16개 × 높이 2개를 한 걸음(look m) 내다보고 가장 좋은 것을 고른다."""

    def __init__(self, w_vis=1.0, w_near=1.0, look=12.0, agls=(10.0, 18.0), weight=2.0):
        super().__init__(weight=weight)
        self.w_vis, self.w_near, self.look, self.agls = w_vis, w_near, look, agls

    def _go_cost(self, env, q):
        """q (N, 16, 2)에서 목표까지 남은 거리. weight가 0이면 지형을 쓰지 않는 격자 거리라 지도 계산이 필요 없다."""
        c = np.rint(q / self.res).astype(int)
        if self.w == 0:
            d = np.abs(c - np.rint(env.goal[:, None, :2] / self.res).astype(int))
            return (d.max(-1) + (np.sqrt(2) - 1) * d.min(-1)) * self.res / self.look
        if self.V is None:
            self._plan(env)
        return self.V[np.arange(env.num_envs)[:, None], c[..., 0] + 1, c[..., 1] + 1] * self.res / self.look

    def __call__(self, obs, env):
        N, n = env.num_envs, np.arange(env.num_envs)
        z, vis, pos = env.look_ahead(self.look, self.agls)
        climb = z - env.p_e[:, 2, None, None]
        r = np.linalg.norm(pos - (env.p_p + env.v_p * (self.look / 10.0))[:, None, None], axis=-1)
        s = (self._go_cost(env, pos[:, :, 0, :2])[..., None] + self.w_vis * vis
             + self.w_near * np.clip(1 - r / 80, 0, 1) * 2 + 0.05 * np.maximum(climb, 0))
        i, j = np.divmod(np.round(s, 9).reshape(N, -1).argmin(1), len(self.agls))
        act = _go(env, z[n, i, j], LOOK[i])
        act[:, :2] *= np.clip(1.0 - (climb[n, i, j] - 3.0) / 15.0, 0.15, 1.0)[:, None]
        g = env.goal - env.p_e
        near = np.linalg.norm(g[:, :2], axis=1) < 20
        act[near] = _go(env, env.goal[:, 2], g[:, :2])[near]
        return act


# ---------------------------------------------------------------- 경로 탐색
class SharedTerrain(Terrain):
    """여러 시뮬레이션이 같은 지도를 나눠 쓴다 (which: 각 행의 지도 번호)."""

    def __init__(self, base, which):
        self.n, self.size, self.grid, self.t, self.H, self.which = len(which), base.size, base.grid, base.t, base.H, which

    def height(self, xy, idx=None):
        return super().height(xy, self.which if idx is None else idx)


NW = 4      # 경유지 수. 경로 하나 = 경유지마다 (x, y, 지면 위 높이, 속력), 마지막 구간의 (높이, 속력)


def follow(env, wp, seg, k):
    """경로를 따라가는 제어기. 행동을 돌려주고, 경유지에 닿으면 k를 올린다 (k는 제자리에서 바뀐다)."""
    n = np.arange(len(k))
    hit = (k < NW) & (np.linalg.norm(wp[n, np.minimum(k, NW - 1)] - env.p_e[:, :2], axis=1) < 8)
    k += hit
    last = k >= NW
    xy = np.where(last[:, None], env.goal[:, :2], wp[n, np.minimum(k, NW - 1)]) - env.p_e[:, :2]
    z = _low_z(env, xy, seg[n, k, 0])
    z = np.where(last & (np.linalg.norm(xy, axis=1) < 16), env.goal[:, 2], z)
    a = _go(env, z, xy)
    a[:, :2] *= (np.clip(1.0 - (z - env.p_e[:, 2] - 3.0) / 15.0, 0.15, 1.0) * seg[n, k, 1])[:, None]
    return a


def simulate(env0, which, wp, seg, skip):
    """env0의 현재 상태에서 경로들을 끝까지 돌린다 → (결과 코드, 점수). 끝난 행은 빼며 계산한다."""
    M = len(which)
    sim = PursuitEvasion3D.__new__(PursuitEvasion3D)
    sim.__dict__.update({k: v for k, v in env0.__dict__.items() if k not in ("rngs",)})
    for s in STATE:
        setattr(sim, s, getattr(env0, s)[which].copy())
    code, dist, steps = np.full(M, 4), np.zeros(M), np.full(M, env0.max_steps)
    alive, k = np.arange(M), skip.copy()
    for t in range(1, env0.max_steps + 1):
        sim.num_envs, sim.terrain = len(alive), SharedTerrain(env0.terrain, which[alive])
        sim._act = follow(sim, wp[alive], seg[alive], k)
        crash = sim._move()
        sim._update_los()
        caught = sim.los & (np.linalg.norm(sim.p_p - sim.p_e, axis=1) < sim.r_cap)
        d = np.linalg.norm(sim.goal - sim.p_e, axis=1)
        c = np.select([crash, caught, d < sim.r_goal], [3, 2, 1], 0)
        dist[alive] = d
        end = c > 0
        code[alive[end]], steps[alive[end]] = c[end], t
        if end.any():
            keep = ~end
            alive, k = alive[keep], k[keep]
            for s in STATE:
                setattr(sim, s, getattr(sim, s)[keep])
        if not len(alive):
            break
    return code, np.where(code == 1, 100.0, 0.0) - dist / 20 + 0.01 * np.minimum(steps, 100)


def sample(rng, n, size):
    wp = rng.uniform(5, size - 5, (n, NW, 2))
    seg = np.stack([rng.uniform(8, 35, (n, NW + 1)), np.where(rng.random((n, NW + 1)) < 0.7, 1.0, rng.uniform(0.2, 1, (n, NW + 1)))], -1)
    return wp, seg, rng.integers(0, NW + 1, n)      # skip: 앞의 경유지를 건너뛰어 경유지 수를 0~4개로 바꾼다


def search(map_seeds, pop=128, iters=24, elite=8, env=None, prefer=None, **env_kw):
    """맵마다 진화 탐색. 성공 경로를 찾은 맵은 멈춘다. (맵별 최고 경로, 찾은 회차)를 돌려준다. env를 주면 그 환경의 지금 상태에서 찾는다.
    prefer (맵 수, 2)를 주면 성공한 경로 중 처음 가는 방향이 그쪽에 가까운 것을 고른다 (찾는 비율은 바뀌지 않는다)."""
    if env is None:
        env = PursuitEvasion3D(len(map_seeds), **env_kw)
        env.reset(map_seeds)
    n = len(map_seeds)
    rng = np.random.default_rng(int(map_seeds[0]))
    pool = [None] * n                               # 맵별 (점수, wp, seg, skip) 상위 elite개
    found = np.full(n, -1)
    for it in range(iters):
        todo = np.nonzero(found < 0)[0]
        if not len(todo):
            break
        P = []
        for i in todo:
            wp, seg, skip = sample(rng, pop, env.size)
            if it:                                  # 3/4은 좋은 경로를 조금 바꾼 것, 1/4은 새 경로
                m = pop * 3 // 4
                _, ew, es, ek = pool[i]
                j = rng.integers(0, len(ek), m)
                sc = rng.choice([3.0, 10.0, 30.0], (m, 1, 1))
                on = rng.random((m, NW, 1)) < 0.5
                wp[:m] = np.clip(ew[j] + on * rng.normal(0, 1, (m, NW, 2)) * sc, 2, env.size - 2)
                ns = es[j] + (rng.random((m, NW + 1, 1)) < 0.4) * rng.normal(0, 1, (m, NW + 1, 2)) * [5, 0.25]
                seg[:m] = np.clip(ns, [6, 0.1], [45, 1.0])
                skip[:m] = np.where(rng.random(m) < 0.15, rng.integers(0, NW + 1, m), ek[j])
            P.append((wp, seg, skip))
        wp, seg, skip = (np.concatenate(x) for x in zip(*P))
        code, score = simulate(env, np.repeat(todo, pop), wp, seg, skip)
        if prefer is not None:
            rep = np.repeat(todo, pop)
            to = np.where((skip >= NW)[:, None], env.goal[rep, :2], wp[np.arange(len(rep)), np.minimum(skip, NW - 1)]) - env.p_e[rep, :2]
            cos = (to * prefer[rep]).sum(1) / np.maximum(np.linalg.norm(to, axis=1) * np.linalg.norm(prefer[rep], axis=1), 1e-9)
            score = score + 100 * (code == 1) * (1 + cos)
        for r, i in enumerate(todo):
            s = slice(r * pop, (r + 1) * pop)
            c = [score[s], wp[s], seg[s], skip[s]]
            if pool[i] is not None:
                c = [np.concatenate(x) for x in zip(pool[i], c)]
            top = np.argsort(-c[0], kind="stable")[:elite]
            pool[i] = [x[top] for x in c]
            if (code[s] == 1).any():
                found[i] = it
    return [np.stack([p[q][0] for p in pool]) for q in (1, 2, 3)], found


class Plan:
    """찾은 경로를 진짜 환경에서 따라간다. 경로는 첫 에피소드에만 유효하다 (rollout은 첫 에피소드만 센다)."""

    def __init__(self, wp, seg, skip):
        self.wp, self.seg, self.k = wp, seg, skip.copy()

    def __call__(self, obs, env):
        return follow(env, self.wp, self.seg, self.k)


def show(name, s):
    print(f"  {name:28s} 목표 {s['goal']:.1%} 포획 {s['capture']:.1%} 충돌 {s['collision']:.1%} 시간초과 {s['timeout']:.1%} | 열린 {s['ep_open_frac']:.2f}"
          f" 비용 {s['ep_cost']:.2f} 높이 {s['ep_agl_mean']:.0f} m", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "run", "table"])
    ap.add_argument("--occ", type=int, default=1)
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=1)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--first", type=int, default=100000)
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--hider", default="{}")
    ap.add_argument("--pursuer", default="chase")
    ap.add_argument("--env", default="{}", help="환경 설정 JSON (추격자 설정 비교용)")
    ap.add_argument("--name", default="", help="--env를 쓸 때 결과 파일 이름")
    a = ap.parse_args()
    tag = f"{a.first}" + ("" if a.pursuer == "chase" else f"_{a.pursuer}{a.name}")
    OUT.mkdir(parents=True, exist_ok=True)
    if a.mode == "tune":
        grid = list(itertools.product((0.0, 1.0, 3.0), (0.0, 1.0, 3.0), (8.0, 14.0)))
        for w_vis, w_near, look in grid[a.part::a.parts]:
            show(f"vis {w_vis} near {w_near} look {look}", summary(rollout(Hider(w_vis, w_near, look), list(range(1000, 1300)), pursuer_rule=a.pursuer)))
    elif a.mode == "run":
        seeds = list(range(a.first, a.first + a.episodes))[a.part::a.parts]
        kw = {"occlusion": bool(a.occ), "pursuer_rule": a.pursuer, **json.loads(a.env)}
        plan, found = search(seeds, iters=a.iters, **kw)
        R = rollout(Plan(*plan), seeds, **kw)
        ok = np.array([o["outcome"] == "goal" for o in R])
        H = rollout(Hider(**json.loads(a.hider)), seeds, **kw)
        env = PursuitEvasion3D(len(seeds), **kw)
        env.reset(seeds)
        f = OUT / f"{tag}_occ{a.occ}_{a.part}of{a.parts}.json"
        f.write_text(json.dumps({"seeds": seeds, "found": found.tolist(), "ratio": env.ratio.tolist(), "search": R, "hider": H}), encoding="utf-8")
        print(f"{f.name}: 찾음 {np.mean(found >= 0):.1%}, 실제 환경 재현 불일치 {int((ok != (found >= 0)).sum())}개")
    else:
        res = {}
        for occ in (1, 0):
            D = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob(f"{tag}_occ{occ}_*.json"))]
            seeds = sum((d["seeds"] for d in D), [])
            assert len(set(seeds)) == len(seeds) == a.episodes, "빠지거나 겹친 맵이 있다"
            print("가림" if occ else "항상 보임", len(seeds), "맵")
            for who in ("search", "hider"):
                R = sum((d[who] for d in D), [])
                s = summary(R)
                G = [o for o in R if o["outcome"] == "goal"]
                G = G or [dict.fromkeys(R[0], float("nan"))]
                s["succ"] = {k: float(np.mean([o[k] for o in G])) for k in ("unseen", "wall_frac", "ep_open_frac", "ep_cost", "ep_agl_mean", "length")}
                show(who, s)
                print("      성공한 경우:", {k: round(v, 3) for k, v in s["succ"].items()})
                if who == "search":
                    found, ratio = (np.array(sum((d[k] for d in D), [])) for k in ("found", "ratio"))
                    s["by_iter"] = [float(np.mean((found >= 0) & (found <= i))) for i in range(a.iters)]
                    s["by_ratio"] = [float(np.mean(found[(ratio >= lo) & (ratio < lo + 0.1)] >= 0)) for lo in (1.2, 1.3, 1.4)]
                    print("      회차별 누적:", [round(x, 3) for x in s["by_iter"]])
                    print("      속도비 1.2/1.3/1.4~:", [round(x, 3) for x in s["by_ratio"]])
                res[f"{'occ' if occ else 'open'}|{who}"] = s
        name = "headroom.json" if a.pursuer == "chase" else f"headroom_{a.pursuer}{a.name}.json"
        if a.episodes >= 600:
            (HERE / "figures" / name).write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")

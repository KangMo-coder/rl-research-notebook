"""정책이 직접 날다가 도착한 상태에서 성공할 길이 아직 남아 있는가 (학습 없음).

정책이 t스텝 난 뒤의 상태에서 경로 탐색을 다시 돌린다. 찾은 길은 진짜 환경에서 "정책 t스텝 → 그 길" 순서로 다시 날려 확인한다.
탐색이 놓치는 정도를 알기 위해, 탐색이 찾은 성공 비행(plan)의 중간 상태에서도 똑같이 다시 찾게 한다.

실행: python remaining.py --part 0 --parts 8   → runs/remaining/part0of8.json
      python remaining.py --table
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np

import headroom as hr
from pe3d_env import PursuitEvasion3D, rollout

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "remaining"
KW = {"pursuer_rule": "search", "obs_look": "vis"}
T = (5, 10, 20, 30, 40, 60)


def states(policy, maps, T=T, KW=KW):
    """{t: (살아 있는 맵의 자리, 그 상태를 담은 환경)}. 자동으로 다시 시작되기 전의 상태만 담는다."""
    env = PursuitEvasion3D(len(maps), **KW)
    obs, alive, out = env.reset(maps), np.ones(len(maps), bool), {}
    H = env.terrain.H.copy()
    for t in range(max(T) + 1):
        if t:
            obs, _, done, _ = env.step(policy(obs, env))
            alive &= ~done
        if t in T and alive.any():
            i = np.nonzero(alive)[0]
            e = PursuitEvasion3D(len(i), **KW)
            for s in hr.STATE:
                setattr(e, s, getattr(env, s)[i].copy())
            e.terrain.H = H[i].copy()
            e.max_steps = env.max_steps - t
            out[t] = i, e
    return out


def switch(first, i, plan, t):
    """처음 t스텝은 first, 그 뒤는 찾은 길. first는 맵 i의 자리로 돌린다."""
    p, n = hr.Plan(*plan), [0]

    def f(o, e):
        a = first(o, e)
        n[0] += 1
        return a if n[0] <= t else p(o, e)
    return f


def measure(make, maps, iters):
    """make(자리 목록) → 그 맵들을 나는 정책. {t: (맵 자리, 찾은 회차)}"""
    R = rollout(make(np.arange(len(maps))), maps, **KW)
    res = {"outcome": [r["outcome"] for r in R], "length": [r["length"] for r in R], "found": {}}
    for t, (i, e) in states(make(np.arange(len(maps))), maps).items():
        sub = [maps[k] for k in i]
        plan, found = hr.search(sub, iters=iters, env=e)
        full = np.full(len(maps), -2)                  # -2: 그 전에 비행이 끝났다, -1: 못 찾았다
        full[i] = found
        s = np.nonzero(found >= 0)[0]
        if len(s):
            V = rollout(switch(make(i[s]), i[s], [p[s] for p in plan], t), [sub[k] for k in s], **KW)
            bad = sum(v["outcome"] != "goal" for v in V)
            assert bad == 0, f"t={t}: 진짜 환경에서 재현되지 않은 길 {bad}개"
        res["found"][t] = full.tolist()
    return res


def main(a):
    import torch as th
    from stable_baselines3 import PPO
    th.set_num_threads(1)
    maps, t0 = list(range(a.first, a.first + a.maps))[a.part::a.parts], time.time()
    plan, f0 = hr.search(maps, iters=a.iters, **KW)
    res = {"maps": maps, "found0": f0.tolist()}
    for s in (0, 1):
        m = PPO.load(HERE / "runs" / f"search_ftvis_5m/seed{s}/model", device="cpu")
        res[f"ftvis{s}"] = measure(lambda i: lambda o, e: m.predict(o, deterministic=True)[0], maps, a.iters)
        print(f"part {a.part} ftvis{s} {time.time() - t0:.0f}초", flush=True)
    ok = np.nonzero(f0 >= 0)[0]
    pl = [p[ok] for p in plan]
    res["plan"] = measure(lambda i: hr.Plan(*(p[i] for p in pl)), [maps[k] for k in ok], a.iters)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"part{a.part}of{a.parts}.json").write_text(json.dumps(res), encoding="utf-8")
    print(f"part {a.part} 끝 {time.time() - t0:.0f}초", flush=True)


def table(a):
    D = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob(f"part*of{a.parts}.json"))]
    assert len(D) == a.parts and len({m for d in D for m in d["maps"]}) == a.maps, "빠진 부분이 있다"
    cat = lambda f: np.array(sum((list(f(d)) for d in D), []))
    f0, P = cat(lambda d: d["found0"]) >= 0, {}
    ok = cat(lambda d: [o == "goal" for o in d["plan"]["outcome"]])
    print(f"맵 {len(f0)}개, 출발할 때 찾은 길 {f0.mean():.1%} | 탐색이 찾은 비행의 재현 {ok.mean():.0%}")
    for t in T:
        x = cat(lambda d: d["plan"]["found"].get(str(t), [-2] * len(d["plan"]["outcome"])))
        print(f"  탐색 점검 {t:2d}스텝: 아직 나는 비행 {np.sum(x > -2):3d}개 중 다시 찾음 {np.mean(x[x > -2] >= 0):.1%}")
    G, A, raw, over, easy = [], [], [], [], []
    for s in (0, 1):
        n = f"ftvis{s}"
        g = cat(lambda d: [o == "goal" for o in d[n]["outcome"]])
        x = np.stack([f0 * 1 - 1] + [cat(lambda d: d[n]["found"].get(str(t), [-2] * len(d["maps"]))) for t in T])
        r = (x >= 0) | ((x == -2) & g)                             # 그 시점의 탐색만으로 센 것
        G.append(g); raw.append(r); over.append(x == -2); easy.append(x == 0)
        A.append(np.logical_or.accumulate((r | g)[::-1])[::-1])     # 뒤에서 길이 있었으면 앞에서도 있었다
    G, A, raw, over = map(np.array, (G, A, raw, over))              # (시드, [시점,] 맵)
    I = np.random.default_rng(0).integers(0, len(f0), (4000, len(f0)))
    base = A[:, 0]                                                  # 출발할 때 길이 있었다
    print(f"보정한 출발 시점의 길 {base.mean(1).round(3)}, 정책 성공 {G.mean(1).round(3)}, 길이 있던 맵에서의 성공 {[round(float(g[b].mean()), 3) for g, b in zip(G, base)]}")

    def ratio(num, den):
        n, d = num.sum(0).astype(float), den.sum(0).astype(float)
        lo, hi = np.percentile(n[I].sum(1) / d[I].sum(1), [2.5, 97.5])
        each = "/".join(f"{x[y].mean():.0%}" for x, y in zip(num, den))
        return f"{n.sum() / d.sum():5.1%} ({lo:.1%}~{hi:.1%}; 시드 {each})"
    fail = base & ~G
    print("스텝 | 길이 있던 맵 전체에서 남은 비율 | 그중 정책이 실패한 비행에서 남은 비율 | (보정 전) | 실패 비행 중 이미 끝난 비율")
    for k, t in enumerate((0, *T)):
        print(f"{t:3d} | {ratio(A[:, k] & base, base)} | {ratio(A[:, k] & fail, fail)} | {(raw[:, k] & fail).sum() / fail.sum():.1%} | {(over[:, k] & fail).sum() / fail.sum():.1%}")
    out = [cat(lambda d: d[f"ftvis{s}"]["outcome"]) for s in (0, 1)]
    print("실패 비행의 끝:", {o: int(sum(((x == o) & f).sum() for x, f in zip(out, fail))) for o in ("capture", "collision", "timeout")})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--part", type=int, default=0)
    ap.add_argument("--parts", type=int, default=8)
    ap.add_argument("--first", type=int, default=2000)
    ap.add_argument("--maps", type=int, default=300)
    ap.add_argument("--iters", type=int, default=24)
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    (table if a.table else main)(a)

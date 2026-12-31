"""정보 부족 시험: 숨는 규칙(선생님)을 관측만 보고 따라 할 수 있는가 (DAgger).

선생님은 먼 지형을 쓰지 않는 hider다 (weight=0). 정책이 직접 날고, 지나간 모든 상태에서 선생님의 행동을 정답으로 적는다.
첫 회차는 선생님이 날고, 다음부터는 정책이 난다. 매 회차 모은 자료 전체로 다시 맞춘다. 보상은 쓰지 않는다.

관측 조건 (--look)
    none   지금까지 쓰던 42개
    vis    + 방향 16개 × 높이 2개로 가면 추격자에게 보이는가 (32개)
    all    vis + 각 방향에서 필요한 상승 높이 (32개). 선생님이 보는 값이 다 들어 있어, 배우는 방법 자체의 확인용이다

실행 전에 정한 판정 (새 맵 600개, 시드 2개 평균)
    "따라간다" = 선생님 도달률의 75% 이상
    none은 못 따라가고 vis는 따라가며, 같은 맵끼리 비교한 차이의 95% 구간이 0보다 크면 → 정보 부족이 원인
    vis도 못 따라가고 all만 따라가면 → 부족한 정보는 노출만이 아니다.  all도 못 따라가면 → 배우는 방법이나 신경망 문제
    none도 따라가면 → 정보는 충분했고 PPO 학습 과정이 문제

실행: python dagger.py --look vis --width 64 --seed 0   → runs/dagger/vis_w64_s0.json (.zip)
      python dagger.py --table
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO

from baselines import summary
from headroom import Hider
from pe3d_env import PursuitEvasion3D, rollout

HERE = Path(__file__).resolve().parent
OUT = HERE / "runs" / "dagger"
LOOKS = {"none": None, "vis": "vis", "all": "all"}


def teacher(obs, env):
    a = np.clip(Hider(w_vis=1.0, w_near=0.0, look=14.0, weight=0.0)(obs, env), -1, 1)
    a[:, :2] /= np.maximum(np.linalg.norm(a[:, :2], axis=1, keepdims=True), 1)
    return a


def fit(mean, params, O, A, epochs, lr, gen, batch=512):
    opt = th.optim.Adam(params, lr=lr)
    n = epochs * -(-len(O) // batch)
    sched = th.optim.lr_scheduler.LambdaLR(opt, lambda i: max(1 - i / n, 0.02))
    for _ in range(epochs):
        for b in th.randperm(len(O), generator=gen).split(batch):
            loss = ((mean(O[b]) - A[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()


def table():
    T = [o["outcome"] == "goal" for o in json.loads((OUT / "teacher.json").read_text(encoding="utf-8"))]
    t, rng, G = np.mean(T), np.random.default_rng(0), {}
    print(f"선생님 {t:.1%}, 따라간다의 기준 {0.75 * t:.1%}")
    for w in (64, 256):
        for look in LOOKS:
            D = [json.loads(f.read_text(encoding="utf-8")) for f in sorted(OUT.glob(f"{look}_w{w}_s*.json"))]
            if not D:
                continue
            g = G[look, w] = np.mean([[o["outcome"] == "goal" for o in d["final"]] for d in D], 0)
            ci = np.percentile(g[rng.integers(0, len(g), (4000, len(g)))].mean(1), [2.5, 97.5])
            s = [summary(d["final"]) for d in D]
            print(f"{look:5s} 폭 {w:3d} 목표 {[round(x['goal'] * 100, 1) for x in s]} 평균 {g.mean():.1%} ({ci[0]:.1%}~{ci[1]:.1%})"
                  f" 선생님의 {g.mean() / t:.0%} | 충돌 {np.mean([x['collision'] for x in s]):.1%} 열린 {np.mean([x['ep_open_frac'] for x in s]):.2f}"
                  f" | 오차 비율: 배운 상태 {np.mean([d['log'][-1]['fit'] for d in D]):.2f}, 처음 보는 상태 {np.mean([d['log'][-1]['new'] for d in D]):.2f}")
        for a, b in (("vis", "none"), ("all", "vis")):
            if (a, w) in G and (b, w) in G:
                d = G[a, w] - G[b, w]
                ci = np.percentile(d[rng.integers(0, len(d), (4000, len(d)))].mean(1), [2.5, 97.5])
                print(f"      {a} - {b}: {d.mean():+.1%} ({ci[0]:+.1%}~{ci[1]:+.1%})")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--look", choices=LOOKS, default="none")
    ap.add_argument("--width", type=int, default=64)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--iters", type=int, default=12)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--n-envs", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--teacher", action="store_true", help="선생님만 새 맵에서 잰다")
    ap.add_argument("--table", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    final = list(range(100_000, 100_000 + a.episodes))
    if a.table:
        table(); raise SystemExit
    if a.teacher:
        R = rollout(teacher, final, pursuer_rule="search")
        (OUT / "teacher.json").write_text(json.dumps(R), encoding="utf-8")
        print("선생님", summary(R)); raise SystemExit
    th.set_num_threads(1)
    kw = {"pursuer_rule": "search", "obs_look": LOOKS[a.look]}
    env = PursuitEvasion3D(a.n_envs, seed=1000 + a.seed, **kw)       # 같은 시드면 관측 조건이 달라도 같은 맵에서 시작한다
    model = PPO("MlpPolicy", env, seed=a.seed, device="cpu", policy_kwargs={"net_arch": [a.width, a.width]})
    pol, gen = model.policy, th.Generator().manual_seed(a.seed)
    mean = lambda o: pol.action_net(pol.mlp_extractor.policy_net(o))
    params = [*pol.mlp_extractor.policy_net.parameters(), *pol.action_net.parameters()]
    act = lambda obs, env: model.predict(obs, deterministic=True)[0]
    err = lambda O, A: float((((mean(O) - A) ** 2).mean() / A.var(0).mean()).item())      # 0 완벽, 1 평균만 맞히는 수준
    O, A, log, t0 = [], [], [], time.time()
    obs = env.reset()
    for it in range(a.iters):
        o_, a_ = [], []
        for _ in range(a.steps):
            lab = teacher(obs, env)
            o_.append(obs); a_.append(lab.astype(np.float32))
            obs, *_ = env.step(lab if it == 0 else act(obs, env))
        o_, a_ = th.as_tensor(np.concatenate(o_)), th.as_tensor(np.concatenate(a_))
        with th.no_grad():
            new = err(o_, a_)                       # 아직 배우지 않은, 정책이 스스로 간 상태에서의 오차
        O.append(o_); A.append(a_)
        X, Y = th.cat(O), th.cat(A)
        last = it == a.iters - 1
        fit(mean, params, X, Y, a.epochs * (4 if last else 1), 1e-3, gen)
        with th.no_grad():
            log.append({"n": len(X), "new": new, "fit": err(X, Y)})
        if it % 4 == 3 or last:
            log[-1]["check"] = summary(rollout(act, list(range(2000, 2200)), **kw))["goal"]
        print(it, {k: round(v, 3) for k, v in log[-1].items()}, f"{time.time() - t0:.0f}초", flush=True)
    with th.no_grad():
        pol.log_std.fill_(-1.0)
    name = f"{a.look}_w{a.width}_s{a.seed}"
    model.save(OUT / name)
    R = rollout(act, final, **kw)
    (OUT / f"{name}.json").write_text(json.dumps({"log": log, "final": R}), encoding="utf-8")
    print(name, {k: round(v, 3) for k, v in summary(R).items()}, f"{time.time() - t0:.0f}초")

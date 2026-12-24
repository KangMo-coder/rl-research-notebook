"""Lagrangian PPO 검증. 실행: python test_lag_ppo.py

1) budget=None 이면 SB3 PPO와 가중치가 완전히 같다 (얹은 코드가 원래 학습을 건드리지 않음)
2) λ가 충분히 크면 (B=0) 비용이 제약 없는 정책보다 줄어드는 방향으로 간다: λ 증가 확인
3) λ는 비용이 예산보다 작으면 0에 머문다
4) 비용 advantage가 직접 계산한 GAE와 같다 (에피소드 경계 포함)
5) 저장한 모델을 PPO.load로 읽어 같은 행동을 낸다
6) 이어서 학습: λ와 정책을 이어받고, warmup 동안은 비용 critic만 바뀐다
"""
import tempfile
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from lag_ppo import LagrangianPPO
from pe_env import PursuitEvasion2D

KW = dict(seed=0, n_steps=256, batch_size=256, device="cpu")
STEPS = 256 * 4 * 3


def env():
    return make_vec_env(PursuitEvasion2D, n_envs=4, seed=0, env_kwargs={"max_steps": 40})  # 짧게 끊어 시간초과도 나오게


def same(a, b):
    return all(th.equal(x, y) for x, y in zip(a.policy.state_dict().values(), b.policy.state_dict().values()))


if __name__ == "__main__":
    th.set_num_threads(2)
    base = PPO("MlpPolicy", env(), **KW).learn(STEPS)
    free = LagrangianPPO("MlpPolicy", env(), **KW).learn(STEPS)
    assert same(base, free), "budget=None인데 PPO와 다르다"
    print("1) budget=None == PPO 통과")

    tight = LagrangianPPO("MlpPolicy", env(), budget=0.0, **KW).learn(STEPS)
    assert tight.lam > 0 and not same(base, tight)
    print(f"2) B=0 에서 λ 증가 통과 (λ={tight.lam:.3f})")

    loose = LagrangianPPO("MlpPolicy", env(), budget=1e6, **KW).learn(STEPS)
    assert loose.lam == 0 and same(base, loose)
    print("3) 예산이 넉넉하면 λ=0, PPO와 동일 통과")

    m = LagrangianPPO("MlpPolicy", env(), budget=0.0, cost_epochs=0, **KW)
    m.learn(256 * 4)  # cost_epochs=0: 비용 critic이 안 변하므로 아래에서 같은 값을 다시 계산할 수 있다
    b, T = m.cost_buffer, 256
    adv = np.zeros_like(b.rewards)
    for k in range(4):
        g = 0.0
        for t in reversed(range(T)):
            last = t == T - 1
            nonterm = 1.0 - (m._last_episode_starts[k] if last else b.episode_starts[t + 1, k])
            nv = m._cost_value(m._last_obs)[k] if last else b.values[t + 1, k]
            g = b.rewards[t, k] + m.gamma * nv * nonterm - b.values[t, k] + m.gamma * m.gae_lambda * nonterm * g
            adv[t, k] = g
    assert np.allclose(adv, b.advantages, atol=1e-4)
    assert b.episode_starts[1:].sum() > 0
    print("4) 비용 GAE 통과")

    p = Path(tempfile.mkdtemp()) / "m"
    tight.save(p)
    obs = np.random.default_rng(0).normal(size=(5, 27)).astype(np.float32)
    assert np.array_equal(PPO.load(p, device="cpu").predict(obs, deterministic=True)[0], tight.predict(obs, deterministic=True)[0])
    print("5) 저장/불러오기 통과")

    r = LagrangianPPO.load(p, env=env(), device="cpu")
    assert r.lam == tight.lam and r.budget == 0.0 and same(r, tight)
    before = r.cost_critic[0].weight.clone()
    r.warmup = 2
    r.learn(256 * 4 * 2)
    assert r.warmup == 0 and r.lam == tight.lam and same(r, tight) and not th.equal(before, r.cost_critic[0].weight)
    r.learn(256 * 4)
    assert r.lam > tight.lam and not same(r, tight)
    print("6) 이어서 학습 통과")

"""Lagrangian PPO: 에피소드 안전 비용의 기댓값을 예산 B 이하로 묶는 PPO

문제:  max E[Σ r_t]   s.t.  E[Σ c_t] <= B
완화:  max_π min_{λ>=0}  E[Σ r_t] - λ (E[Σ c_t] - B)

SB3 PPO에 얹은 것은 세 가지뿐이다.
  1. 비용 critic : 앞으로 받을 안전 비용을 예측하는 별도 신경망
  2. advantage 합성 : A = A_보상 - λ·A_비용  → 정책 업데이트는 SB3 PPO 그대로
  3. λ 갱신 : 최근 에피소드 평균 비용이 B보다 크면 λ를 키우고, 작으면 줄인다 (0 이상)

budget=None(제약 없음)이면 λ=0으로 고정되어 원래 PPO와 똑같이 학습된다 (test_lag_ppo.py에서 확인).

주의: 제약은 '할인 안 한' 에피소드 합계로 재고, 비용 critic은 PPO와 같은 gamma로 할인한다.
흔히 쓰는 근사이며, λ가 실제 합계를 보고 조정되므로 제약 자체는 할인 안 한 값에 걸린다.
"""

import csv
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.buffers import RolloutBuffer
from torch import nn


class LagrangianPPO(PPO):
    def __init__(self, *args, budget=None, lambda_lr=1.0, lambda_max=100.0,
                 cost_lr=3e-4, cost_epochs=10, log_path=None, **kwargs):
        self.budget = budget
        self.lambda_lr, self.lambda_max = lambda_lr, lambda_max
        self.cost_lr, self.cost_epochs = cost_lr, cost_epochs
        self.lam = 0.0
        self.log_path = str(log_path) if log_path else None
        self.warmup = 0  # 이 횟수만큼의 롤아웃에서는 비용 critic만 학습하고 정책과 λ는 그대로 둔다 (이어서 학습할 때)
        self._costs, self._finished = [], []
        super().__init__(*args, **kwargs)

    def _setup_model(self):
        super()._setup_model()
        # 난수 상태를 되돌려, 비용 critic이 있어도 정책 쪽 난수는 원래 PPO와 같게 한다
        with th.random.fork_rng(devices=[]):
            th.manual_seed((self.seed or 0) + 12345)
            d = int(np.prod(self.observation_space.shape))
            self.cost_critic = nn.Sequential(
                nn.Linear(d, 64), nn.Tanh(), nn.Linear(64, 64), nn.Tanh(), nn.Linear(64, 1))
        self.cost_opt = th.optim.Adam(self.cost_critic.parameters(), lr=self.cost_lr)
        self._cost_rng = np.random.default_rng((self.seed or 0) + 12345)
        self.cost_buffer = RolloutBuffer(
            self.n_steps, self.observation_space, self.action_space, device="cpu",
            gae_lambda=self.gae_lambda, gamma=self.gamma, n_envs=self.n_envs)

    def _cost_value(self, obs) -> np.ndarray:
        with th.no_grad():
            return self.cost_critic(th.as_tensor(np.asarray(obs), dtype=th.float32)).squeeze(-1).numpy()

    # 매 환경 스텝마다 SB3가 부르는 함수. 여기서 비용을 모은다
    def _update_info_buffer(self, infos, dones=None):
        super()._update_info_buffer(infos, dones)
        c = np.array([i["cost"] for i in infos], dtype=np.float32)
        for k, i in enumerate(infos):
            if dones is not None and dones[k]:
                self._finished.append(i["ep_cost"])
                if i.get("TimeLimit.truncated", False):  # 시간초과는 진짜 끝이 아니므로 이후 비용을 critic으로 채운다
                    c[k] += self.gamma * self._cost_value(i["terminal_observation"][None])[0]
        self._costs.append(c)

    def collect_rollouts(self, env, callback, rollout_buffer, n_rollout_steps):
        self._costs, self._finished = [], []
        ok = super().collect_rollouts(env, callback, rollout_buffer, n_rollout_steps)
        if not ok:
            return False

        # --- 비용 advantage (SB3의 GAE 계산을 그대로 재사용) ---
        b = self.cost_buffer
        b.reset()
        b.rewards[:] = np.stack(self._costs)
        b.episode_starts[:] = rollout_buffer.episode_starts
        b.values[:] = self._cost_value(rollout_buffer.observations)
        b.compute_returns_and_advantage(th.as_tensor(self._cost_value(self._last_obs)), self._last_episode_starts)

        # --- λ 갱신 ---
        ep_cost = float(np.mean(self._finished)) if self._finished else float("nan")
        if self.budget is not None:
            if self._finished and self.warmup == 0:
                self.lam = float(np.clip(self.lam + self.lambda_lr * (ep_cost - self.budget), 0.0, self.lambda_max))
            rollout_buffer.advantages = rollout_buffer.advantages - self.lam * b.advantages
            # returns(보상 critic의 학습 목표)는 이미 계산되어 있어 바뀌지 않는다
        self._fit_cost_critic(rollout_buffer.observations, b.returns)
        self._log(ep_cost)
        return True

    def train(self):
        if self.warmup > 0:
            self.warmup -= 1
            return
        super().train()

    def _fit_cost_critic(self, obs, returns):
        x = th.as_tensor(obs.reshape(-1, obs.shape[-1]), dtype=th.float32)
        y = th.as_tensor(returns.reshape(-1), dtype=th.float32)
        for _ in range(self.cost_epochs):
            for idx in np.array_split(self._cost_rng.permutation(len(x)), max(1, len(x) // self.batch_size)):
                loss = nn.functional.mse_loss(self.cost_critic(x[idx]).squeeze(-1), y[idx])
                self.cost_opt.zero_grad()
                loss.backward()
                self.cost_opt.step()

    def _log(self, ep_cost):
        if self.log_path is None:
            return
        new = not Path(self.log_path).exists()
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if new:
                w.writerow(["steps", "ep_cost", "lambda", "episodes"])
            w.writerow([self.num_timesteps, ep_cost, self.lam, len(self._finished)])

    def _excluded_save_params(self):
        # 평가에는 정책만 필요하다. PPO.load로 그대로 읽을 수 있게 학습용 객체는 저장하지 않는다
        return super()._excluded_save_params() + ["cost_critic", "cost_opt", "cost_buffer", "_cost_rng", "_costs", "_finished"]

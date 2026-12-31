"""3D 환경에서 PPO 또는 Lagrangian PPO 학습.

실행 예
    python train.py --seed 0 --timesteps 600000                                # 예산 없음
    python train.py --seed 0 --timesteps 600000 --budget 0.1 --out runs/B0.1   # 안전 예산
    python train.py --seed 0 --timesteps 600000 --no-occlusion --out runs/open # 항상 보이는 대조군
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "04_pursuit_evasion_2d"))   # 검증된 lag_ppo.py를 그대로 쓴다
from baselines import summary
from lag_ppo import LagrangianPPO
from pe3d_env import PURSUERS, PursuitEvasion3D, rollout


class Progress(BaseCallback):
    """every 스텝마다 점검용 맵(2000~2199)으로 평가해 progress.jsonl에 적는다. 학습 난수는 건드리지 않는다."""

    def __init__(self, path, every, env_kw):
        super().__init__()
        self.path, self.every, self.env_kw, self.next = path, every, env_kw, every
        path.unlink(missing_ok=True)

    def _on_rollout_start(self):      # 정책 갱신이 끝난 직후
        if self.num_timesteps >= self.next:
            self.next += self.every
            r = summary(rollout(lambda o, e: self.model.predict(o, deterministic=True)[0], list(range(2000, 2200)), **self.env_kw))
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"steps": self.num_timesteps, **r}) + "\n")

    def _on_step(self):
        return True


class Curriculum(BaseCallback):
    """추격자 속도비를 start에서 목표 범위까지 학습의 frac 지점까지 일정하게 올린다. 평가는 항상 목표 범위로 한다."""

    def __init__(self, env, start, goal, total, frac):
        super().__init__()
        self.env, self.start, self.goal, self.total, self.frac = env, start, goal, total, frac
        env.speed_ratio = tuple(start)

    def _on_rollout_start(self):      # 새로 시작하는 에피소드부터 적용된다
        x = min(1.0, self.num_timesteps / (self.frac * self.total))
        self.env.speed_ratio = tuple(s + x * (g - s) for s, g in zip(self.start, self.goal))

    def _on_step(self):
        return True


def clone(model, folder, seed, epochs=30, log_std=-1.0):
    """모방 학습: 정책의 평균 행동이 자료의 행동과 같아지게 한다. 맵의 10%는 빼 두고 오차를 잰다. (학습 오차, 검증 오차) 기록을 돌려준다."""
    D = [np.load(f) for f in sorted(Path(folder).glob("part*.npz"))]
    obs, act, mp = (th.as_tensor(np.concatenate([d[k] for d in D])) for k in ("obs", "act", "map"))
    obs = obs[:, :model.observation_space.shape[0]]      # 자료에는 노출 관측이 뒤에 붙어 있다. 안 쓰는 조건은 앞부분만 쓴다
    val = mp % 10 == 0
    obs, act, vo, va = obs[~val], act[~val], obs[val], act[val]
    pol, g = model.policy, th.Generator().manual_seed(seed)
    mean = lambda o: pol.action_net(pol.mlp_extractor.forward_actor(pol.extract_features(o, pol.pi_features_extractor)))
    params = [*pol.mlp_extractor.policy_net.parameters(), *pol.action_net.parameters()]
    opt = th.optim.Adam(params, lr=1e-3)
    log = []
    for _ in range(epochs):
        tot = 0.0
        for b in th.randperm(len(obs), generator=g).split(512):
            loss = ((mean(obs[b]) - act[b]) ** 2).mean()
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(b)
        with th.no_grad():
            log.append((tot / len(obs), ((mean(vo) - va) ** 2).mean().item()))
    with th.no_grad():
        pol.log_std.fill_(log_std)       # 처음 값(표준편차 1)으로 두면 PPO의 탐험 잡음이 배운 행동을 덮어 버린다
    return {"n_train": len(obs), "n_val": len(vo), "n_maps": len(mp.unique()), "val_zero": (va**2).mean().item(), "loss": log}


class CriticFirst(BaseCallback):
    """모방 학습 뒤 처음 steps 스텝은 정책을 고정하고 가치 함수만 배운다. 엉터리 가치로 정책을 망가뜨리지 않기 위해서다."""

    def __init__(self, steps):
        super().__init__()
        self.steps = steps

    def _on_rollout_start(self):
        on = self.num_timesteps >= self.steps
        p = self.model.policy
        for x in (*p.mlp_extractor.policy_net.parameters(), *p.action_net.parameters(), p.log_std):
            x.requires_grad_(on)

    def _on_step(self):
        return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=600_000)
    ap.add_argument("--n-envs", type=int, default=64)
    ap.add_argument("--ratio", type=float, nargs=2, default=[1.2, 1.5])
    ap.add_argument("--budget", type=float, default=None)
    ap.add_argument("--lambda-lr", type=float, default=1.0)
    ap.add_argument("--pursuer", choices=PURSUERS, default="chase", help="추격자 규칙 (현재 기준은 search)")
    ap.add_argument("--obs-extra", action="store_true", help="놓친 뒤 지난 시간과 마지막으로 보인 위치를 관측에 추가")
    ap.add_argument("--curriculum", type=float, nargs=2, default=None, help="처음 속도비 범위 (예: 0.5 0.8). 학습의 60%% 지점에 --ratio에 이른다")
    ap.add_argument("--w-prog", type=float, default=1.0, help="목표로 20 m 다가갈 때의 보상")
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--demos", default=None, help="모방 학습 자료 폴더. 주면 모방 학습 뒤 PPO로 이어서 학습한다")
    ap.add_argument("--look", choices=("none", "vis", "all", "far"), default="none", help="방향별 노출 관측 (pe3d_env의 obs_look)")
    ap.add_argument("--init", default=None, help="이 정책(.zip, 확장자 없이)의 가중치에서 시작한다")
    ap.add_argument("--init-std", type=float, default=0.2, help="--init을 쓸 때 탐험 잡음의 표준편차")
    ap.add_argument("--bc-std", type=float, default=None, help="모방 학습 뒤 탐험 잡음의 표준편차 (기본 0.37)")
    ap.add_argument("--no-occlusion", action="store_true")
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--eval-every", type=int, default=500_000)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", default="runs/none")
    a = ap.parse_args()
    th.set_num_threads(a.threads)
    out = HERE / a.out / f"seed{a.seed}"
    out.mkdir(parents=True, exist_ok=True)
    kw = {"speed_ratio": tuple(a.ratio), "occlusion": not a.no_occlusion, "pursuer_rule": a.pursuer, "obs_extra": a.obs_extra, "w_prog": a.w_prog,
          "obs_look": None if a.look == "none" else a.look}
    ppo = dict(seed=a.seed, n_steps=128, batch_size=256, ent_coef=0.0, gamma=a.gamma, device="cpu", verbose=0)
    env = PursuitEvasion3D(a.n_envs, seed=a.seed, **kw)
    if a.budget is None:
        model = PPO("MlpPolicy", env, **ppo)
    else:
        (out / "lambda.csv").unlink(missing_ok=True)
        model = LagrangianPPO("MlpPolicy", env, budget=a.budget, lambda_lr=a.lambda_lr, log_path=out / "lambda.csv", **ppo)
    t0 = time.time()
    cb = [Progress(out / "progress.jsonl", a.eval_every, kw)]
    if a.curriculum:
        cb.append(Curriculum(env, a.curriculum, a.ratio, a.timesteps, 0.6))
    act = lambda obs, env: model.predict(obs, deterministic=True)[0]
    if a.demos:
        info = clone(model, HERE / a.demos, a.seed, log_std=float(np.log(a.bc_std)) if a.bc_std else -1.0)
        info["before_ppo"] = summary(rollout(act, list(range(2000, 2200)), **kw))      # 모방만 했을 때의 성적
        (out / "clone.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
        model.save(out / "cloned")
        cb.append(CriticFirst(300_000))
    if a.init:
        model.policy.load_state_dict(PPO.load(HERE / a.init, device="cpu").policy.state_dict())
        with th.no_grad():
            model.policy.log_std.fill_(float(np.log(a.init_std)))
        cb.append(CriticFirst(300_000))
    model.learn(a.timesteps, callback=cb)
    wall = time.time() - t0
    model.save(out / "model")
    # 학습·점검에 쓰지 않은 맵으로 평가한다
    r = summary(rollout(act, list(range(100_000, 100_000 + a.episodes)), **kw))
    r.update(seed=a.seed, timesteps=a.timesteps, budget=a.budget, occlusion=not a.no_occlusion, ratio=a.ratio, pursuer=a.pursuer, obs_extra=a.obs_extra, curriculum=a.curriculum, w_prog=a.w_prog, gamma=a.gamma, demos=a.demos, look=a.look, bc_std=a.bc_std, init=a.init, wall_sec=round(wall))
    (out / "result.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
    print({k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})

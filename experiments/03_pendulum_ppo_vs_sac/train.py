"""실습 03: Pendulum에서 PPO vs SAC — on-policy와 off-policy의 샘플 효율 비교

Pendulum-v1: 아래로 매달린 진자를 흔들어 올려서 거꾸로 세워 유지하는 문제.
- 관측: [cos(각도), sin(각도), 각속도] 3개
- 행동: 토크(회전시키는 힘) -2.0 ~ +2.0 사이의 **연속값 1개** ← CartPole(왼/오 2개)과 가장 큰 차이
- 보상: 매 스텝 음수. 똑바로 서 있고 힘을 적게 쓸수록 0에 가깝다.
        에피소드는 항상 200스텝. 총 보상 약 -150 이상이면 잘 푼 것, -1200 근처면 못 푼 것.

조건 3개:
- sac        : SAC 기본 하이퍼파라미터 (off-policy, GPU)
- ppo        : PPO 기본 하이퍼파라미터 (on-policy, CPU)
- ppo_tuned  : PPO + RL Baselines3 Zoo의 Pendulum 튜닝값 (on-policy, CPU)
  → "PPO가 원래 못하는 건지, 설정을 안 맞춰서 못하는 건지"를 가르기 위한 조건

실행 예:
    python train.py --algo sac --seeds 0 1 2 --timesteps 50000
"""

import argparse
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy

HERE = Path(__file__).resolve().parent
ENV_ID = "Pendulum-v1"

# RL Baselines3 Zoo (hyperparams/ppo.yml, Pendulum-v1) 튜닝값
PPO_TUNED = dict(
    n_steps=1024,        # 환경 4개 × 1024 = 4096스텝 모으고 업데이트
    gae_lambda=0.95,
    gamma=0.9,           # 기본 0.99보다 짧은 미래만 본다 (Pendulum은 지금 자세가 중요)
    n_epochs=10,
    ent_coef=0.0,
    learning_rate=1e-3,  # 기본 3e-4보다 큼
    clip_range=0.2,
    use_sde=True,        # 상태에 따라 달라지는 탐험 노이즈 (연속 행동용)
    sde_sample_freq=4,
)


def build(algo: str, seed: int, run_dir: Path):
    if algo == "sac":
        env = make_vec_env(ENV_ID, n_envs=1, seed=seed, monitor_dir=str(run_dir))
        return SAC("MlpPolicy", env, seed=seed, verbose=0, device="cuda"), env
    if algo == "ppo":
        env = make_vec_env(ENV_ID, n_envs=1, seed=seed, monitor_dir=str(run_dir))
        return PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu"), env
    if algo == "ppo_tuned":
        env = make_vec_env(ENV_ID, n_envs=4, seed=seed, monitor_dir=str(run_dir))
        return PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu", **PPO_TUNED), env
    raise ValueError(algo)


def train_one_seed(algo, seed, timesteps, out_dir: Path):
    run_dir = out_dir / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    model, env = build(algo, seed, run_dir)
    t0 = time.time()
    model.learn(total_timesteps=timesteps)
    wall = time.time() - t0
    model.save(run_dir / "model")

    eval_env = make_vec_env(ENV_ID, n_envs=1, seed=seed + 10_000)
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
    print(f"[{algo} seed={seed}] 평가 보상 {mean_r:.1f} ± {std_r:.1f} · 학습 시간 {wall:.0f}초", flush=True)
    (run_dir / "result.txt").write_text(f"eval_mean {mean_r}\neval_std {std_r}\nwall_sec {wall}\n")
    env.close()
    eval_env.close()
    return mean_r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--algo", choices=["sac", "ppo", "ppo_tuned"], required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=100_000)
    args = p.parse_args()
    out_dir = HERE / "runs" / args.algo
    results = [train_one_seed(args.algo, s, args.timesteps, out_dir) for s in args.seeds]
    print(f"[{args.algo}] 평균 평가 보상 {np.mean(results):.1f} (시드 {len(results)}개)")


if __name__ == "__main__":
    main()

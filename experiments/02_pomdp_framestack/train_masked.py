"""실습 02: 막대 각속도를 '처음부터' 가린 채, 최근 관측 k개를 쌓아서 PPO 학습

질문: 각속도 센서가 없어도, 최근 관측 몇 개를 같이 보여 주면
      정책이 '각도의 변화'로 각속도를 스스로 추정해서 균형을 잡을 수 있을까?

- 관측: [카트 위치, 카트 속도, 막대 각도, 0(각속도 가림)]
- frame stacking k개: 최근 k 스텝의 관측을 이어 붙여 정책에 넣는다 (k=1이면 쌓지 않음)
  예) k=2 → [지금 관측 4개, 직전 관측 4개] = 8개 숫자
      → 지금 각도 - 직전 각도 ≈ 각속도 × 시간 이므로, 이론상 각속도를 추정할 수 있다

실행 예:
    python train_masked.py --stack 2 --seeds 0 1 2 --timesteps 200000
"""

import argparse
from pathlib import Path

import gymnasium as gym
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecFrameStack

HERE = Path(__file__).resolve().parent
OBS_NAMES = ["cart_pos", "cart_vel", "pole_angle", "pole_angvel"]


class MaskObs(gym.ObservationWrapper):
    """관측값 중 index 번째를 항상 0으로 바꾼다 (= 그 센서가 없음)."""

    def __init__(self, env, index: int):
        super().__init__(env)
        self.index = index

    def observation(self, obs):
        obs = np.array(obs, copy=True)
        obs[self.index] = 0.0
        return obs


def make_env(seed: int, mask: int, stack: int, monitor_dir=None):
    venv = make_vec_env(
        "CartPole-v1",
        n_envs=1,
        seed=seed,
        monitor_dir=monitor_dir,          # 에피소드 기록: monitor_dir/0.monitor.csv
        wrapper_class=MaskObs,
        wrapper_kwargs={"index": mask},
    )
    if stack > 1:
        venv = VecFrameStack(venv, n_stack=stack)
    return venv


def train_one_seed(seed, mask, stack, timesteps, out_dir: Path) -> float:
    run_dir = out_dir / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)
    env = make_env(seed, mask, stack, monitor_dir=str(run_dir))
    model = PPO("MlpPolicy", env, seed=seed, verbose=0, device="cpu")
    model.learn(total_timesteps=timesteps)
    model.save(run_dir / "model")

    eval_env = make_env(seed + 10_000, mask, stack)
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=20, deterministic=True)
    print(f"[stack={stack} seed={seed}] 평가 보상: {mean_r:.1f} ± {std_r:.1f}", flush=True)
    (run_dir / "eval.txt").write_text(f"{mean_r} {std_r}\n")
    env.close()
    eval_env.close()
    return mean_r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mask", type=int, default=3, help="가릴 관측 번호 (기본 3 = 막대 각속도)")
    p.add_argument("--stack", type=int, default=1, help="쌓을 최근 관측 개수 k")
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=200_000)
    p.add_argument("--out", type=str, default=None)
    args = p.parse_args()

    out_dir = Path(args.out) if args.out else HERE / f"runs/mask{args.mask}_stack{args.stack}"
    results = [train_one_seed(s, args.mask, args.stack, args.timesteps, out_dir) for s in args.seeds]
    print(f"[stack={args.stack}] 전체 평균 평가 보상: {np.mean(results):.1f} (시드 {len(results)}개)")


if __name__ == "__main__":
    main()

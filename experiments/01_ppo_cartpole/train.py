"""실습 01: CartPole을 PPO로 학습하기

CartPole: 카트 위에 세운 막대가 넘어지지 않게 카트를 좌/우로 미는 문제.
- 관측(observation): [카트 위치, 카트 속도, 막대 각도, 막대 각속도] 4개 숫자
- 행동(action): 0=왼쪽으로 밀기, 1=오른쪽으로 밀기
- 보상(reward): 막대가 서 있는 매 스텝마다 +1 → 최대 500 (CartPole-v1의 에피소드 최대 길이)

실행 예:
    python train.py --seeds 0 1 2 --timesteps 100000
"""

import argparse
from pathlib import Path

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

HERE = Path(__file__).resolve().parent


def train_one_seed(seed: int, timesteps: int, out_dir: Path, clip_range: float = 0.2) -> float:
    run_dir = out_dir / f"seed{seed}"
    run_dir.mkdir(parents=True, exist_ok=True)

    # Monitor: 에피소드마다 (총 보상, 길이, 시간)을 monitor.csv에 기록 → 학습곡선 그릴 때 사용
    env = Monitor(gym.make("CartPole-v1"), filename=str(run_dir / "monitor"))

    # PPO 하이퍼파라미터는 일단 SB3 기본값.
    # - n_steps=2048: 정책을 한 번 업데이트하기 전에 모으는 경험(스텝) 수
    # - batch_size=64, n_epochs=10: 모은 경험을 64개씩 나눠 10번 반복 학습
    # - clip_range=0.2: 한 번 업데이트할 때 정책이 너무 크게 바뀌지 않도록 막는 PPO의 핵심 장치
    model = PPO("MlpPolicy", env, seed=seed, clip_range=clip_range, verbose=0, device="cpu")
    model.learn(total_timesteps=timesteps)
    model.save(run_dir / "model")

    # 학습이 끝난 정책을 '무작위성 없이(deterministic)' 10 에피소드 평가
    eval_env = Monitor(gym.make("CartPole-v1"))
    mean_r, std_r = evaluate_policy(model, eval_env, n_eval_episodes=10, deterministic=True)
    print(f"[seed {seed}] 평가 보상: {mean_r:.1f} ± {std_r:.1f}")
    env.close()
    eval_env.close()
    return mean_r


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--timesteps", type=int, default=100_000)
    p.add_argument("--clip-range", type=float, default=0.2, help="PPO clip_range (기본 0.2)")
    p.add_argument("--out", type=str, default=str(HERE / "runs"))
    args = p.parse_args()

    out_dir = Path(args.out)
    # 시드를 여러 개 돌리는 이유: RL은 운에 따라 결과 편차가 커서, 1번 돌린 결과로는 결론을 내면 안 됨
    results = [train_one_seed(s, args.timesteps, out_dir, args.clip_range) for s in args.seeds]
    print(f"전체 평균 평가 보상: {sum(results) / len(results):.1f} (시드 {len(results)}개)")


if __name__ == "__main__":
    main()

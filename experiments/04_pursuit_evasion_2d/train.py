"""PPO 기준선 (제약 없음): 2D 추격-회피에서 회피자가 무엇을 배우는가

이 단계의 목적
    - 환경이 학습 가능한지 확인 (정의서 Phase 1의 첫 질문)
    - 규칙 기반 회피자(apf: 성공 약 9%)보다 나아지는지
    - 안전 제약이 없을 때 장애물에 얼마나 붙는지(누적 비용)와 노출 비율을 기록
      → 이 값이 나중에 예산 B를 정할 때의 기준점이 된다

실행 예
    python train.py --seed 0 --timesteps 500000
    python train.py --seed 0 --timesteps 2000000 --budget 0.4 --out runs/lag_B0.4   # 안전 예산 제약
    python train.py --seed 0 --timesteps 1000000 --init runs/ppo_2m --wind 0 0.5 --out runs/ft_wind_ppo_2m   # 이어서 학습
"""

import argparse
import json
import time
from collections import Counter
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.env_util import make_vec_env

from lag_ppo import LagrangianPPO
from pe_env import PursuitEvasion2D

HERE = Path(__file__).resolve().parent
WARMUP = 10  # 이어서 학습할 때 비용 critic을 먼저 맞추는 롤아웃 수 (저장된 모델에는 비용 critic이 없다)


def evaluate(model, episodes=200, seed0=100_000, ratio=(1.2, 1.5), occlusion=True):
    """학습에 쓰지 않은 맵(seed0 이후)으로 결정적 정책을 평가한다."""
    env = PursuitEvasion2D(speed_ratio=ratio, occlusion=occlusion)
    outcomes, costs, los, lengths = Counter(), [], [], []
    for ep in range(episodes):
        obs, info = env.reset(seed=seed0 + ep)
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(action)
            done = term or trunc
        outcomes[info["outcome"]] += 1
        costs.append(info["ep_cost"])
        los.append(info["ep_los_frac"])
        lengths.append(env.t)
    return {
        "outcomes": {k: v / episodes for k, v in sorted(outcomes.items())},
        "ep_cost_mean": float(np.mean(costs)),
        "los_frac_mean": float(np.mean(los)),
        "length_mean": float(np.mean(lengths)),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--timesteps", type=int, default=500_000)
    ap.add_argument("--n-envs", type=int, default=8)
    ap.add_argument("--ratio", type=float, nargs=2, default=[1.2, 1.5])
    ap.add_argument("--budget", type=float, default=None, help="에피소드 안전 비용 예산 B (없으면 제약 없는 PPO)")
    ap.add_argument("--lambda-lr", type=float, default=1.0)
    ap.add_argument("--wind", type=float, nargs=2, default=None, help="학습 중 바람 세기 범위 (에피소드마다 무작위)")
    ap.add_argument("--no-occlusion", action="store_true", help="장애물이 추격자의 시야를 가리지 않는 환경에서 학습")
    ap.add_argument("--init", default=None, help="이어받을 학습 폴더 (같은 시드의 모델, 최적화 상태, λ를 이어받는다)")
    ap.add_argument("--out", default="runs/ppo")
    args = ap.parse_args()

    ratio = tuple(args.ratio)
    out = HERE / args.out / f"seed{args.seed}"
    out.mkdir(parents=True, exist_ok=True)

    env = make_vec_env(
        PursuitEvasion2D, n_envs=args.n_envs, seed=args.seed + (1000 if args.init else 0),  # 이어서 학습할 때는 새 맵
        env_kwargs={"speed_ratio": ratio, "occlusion": not args.no_occlusion, **({"wind": tuple(args.wind)} if args.wind else {})},
        monitor_dir=str(out),
        monitor_kwargs={"info_keywords": ("outcome", "ep_cost", "ep_los_frac")},
    )
    kw = dict(seed=args.seed, n_steps=1024, batch_size=256, ent_coef=0.0, device="cpu", verbose=0)
    steps = args.timesteps
    if args.init:
        src = HERE / args.init / f"seed{args.seed}" / "model"
        if args.budget is None:
            model = PPO.load(src, env=env, device="cpu")
        else:
            log = out / "lambda.csv"
            log.unlink(missing_ok=True)
            model = LagrangianPPO.load(src, env=env, device="cpu")
            assert model.budget == args.budget and model.lambda_lr == args.lambda_lr, "이어받을 모델과 예산 설정이 다르다"
            model.log_path, model.warmup = str(log), WARMUP
            steps += WARMUP * model.n_steps * args.n_envs  # 정책이 학습하는 양은 예산 없는 쪽과 같게
        model.set_random_seed(args.seed + 1000)
    elif args.budget is None:
        model = PPO("MlpPolicy", env, **kw)
    else:
        log = out / "lambda.csv"
        log.unlink(missing_ok=True)
        model = LagrangianPPO("MlpPolicy", env, budget=args.budget, lambda_lr=args.lambda_lr, log_path=log, **kw)

    t0 = time.time()
    model.learn(total_timesteps=steps)
    wall = time.time() - t0
    model.save(out / "model")

    result = evaluate(model, ratio=ratio, occlusion=not args.no_occlusion)  # 바람 없이 평가 (바람 속 평가는 eval_wind.py)
    result.update(occlusion=not args.no_occlusion, train_wind=args.wind, init=args.init, seed=args.seed, timesteps=args.timesteps, ratio=ratio, budget=args.budget, lambda_lr=args.lambda_lr if args.budget is not None else None,
                  wall_sec=round(wall))
    (out / "result.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False))

"""학습 곡선과 학습된 정책의 에피소드 그림

1) learning_curves.png : 시드별 목표 도달률 / 포획률 / 노출 비율 / 누적 비용 (최근 500 에피소드 이동평균)
2) policy_episodes.png : 학습된 정책(seed0)으로 평가 맵 8개를 돌린 궤적

실행: python plot.py --run runs/ppo
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from pe_env import PursuitEvasion2D
from sanity import draw  # 같은 그림 스타일을 쓴다 (폰트 설정도 여기서 적용됨)

HERE = Path(__file__).resolve().parent


def load_monitor(seed_dir: Path) -> pd.DataFrame:
    dfs = [pd.read_csv(f, skiprows=1) for f in sorted(seed_dir.glob("*.monitor.csv"))]
    df = pd.concat(dfs).sort_values("t").reset_index(drop=True)
    df["steps"] = df["l"].cumsum()
    return df


def learning_curves(run: Path):
    fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
    panels = [
        ("목표 도달률", lambda d: (d["outcome"] == "goal").astype(float)),
        ("포획률", lambda d: (d["outcome"] == "capture").astype(float)),
        ("노출 비율 (시야선 열린 스텝 비율)", lambda d: d["ep_los_frac"]),
        ("에피소드 누적 안전 비용", lambda d: d["ep_cost"]),
    ]
    for seed_dir in sorted(run.glob("seed*")):
        df = load_monitor(seed_dir)
        for ax, (title, f) in zip(axes, panels):
            ax.plot(df["steps"], f(df).rolling(500, min_periods=50).mean(), label=seed_dir.name)
    for ax, (title, _) in zip(axes, panels):
        ax.set_title(title, fontsize=10)
        ax.set_xlabel("환경 스텝")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(HERE / "figures" / f"learning_curves_{run.name}.png", dpi=110)
    print("저장:", HERE / "figures" / f"learning_curves_{run.name}.png")


def policy_episodes(run: Path, n=8, seed0=100_000):
    model = PPO.load(run / "seed0" / "model", device="cpu")
    env = PursuitEvasion2D()
    fig, axes = plt.subplots(2, n // 2, figsize=(3 * n // 2, 6))
    for i, ax in enumerate(axes.ravel()):
        obs, _ = env.reset(seed=seed0 + i)
        tr = {"e": [env.p_e.copy()], "p": [env.p_p.copy()], "los": [env.los],
              "obs": (env.obs_c.copy(), env.obs_r.copy()), "goal": env.goal.copy()}
        done = False
        while not done:
            a, _ = model.predict(obs, deterministic=True)
            obs, _, term, trunc, info = env.step(a)
            done = term or trunc
            tr["e"].append(env.p_e.copy()); tr["p"].append(env.p_p.copy()); tr["los"].append(info["los"])
        tr["outcome"] = info["outcome"]
        draw(ax, tr, f"평가 맵 {i}")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "figures" / f"policy_episodes_{run.name}.png", dpi=110)
    print("저장:", HERE / "figures" / f"policy_episodes_{run.name}.png")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/ppo")
    args = ap.parse_args()
    run = HERE / args.run
    learning_curves(run)
    policy_episodes(run)

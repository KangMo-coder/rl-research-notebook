"""clip_range 0.05 / 0.2 / 0.5 비교

- 학습곡선: 시드 3개 평균(선) + 최소~최대(음영)
- 숫자 비교:
    · 평가 보상: 학습이 끝난 모델을 deterministic으로 20 에피소드 평가
    · 처음 450점 도달: 이동평균 보상이 처음 450을 넘은 스텝 (작을수록 빨리 배움)
    · 450 도달 후 최저점: 그 뒤 이동평균이 가장 낮았던 값 (낮을수록 불안정)
"""

from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.monitor import Monitor

for _font in ("Malgun Gothic", "NanumGothic"):
    if any(f.name == _font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
CONDITIONS = [("clip 0.05", "runs_clip005"), ("clip 0.2 (기본)", "runs"), ("clip 0.5", "runs_clip05")]
GRID = np.linspace(0, 100_000, 300)
THRESH = 450


def load(csv: Path, window: int = 20):
    df = pd.read_csv(csv, skiprows=1)
    return df["l"].cumsum().to_numpy(), df["r"].rolling(window, min_periods=1).mean().to_numpy()


def main():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    rows = []
    for name, folder in CONDITIONS:
        curves, evals, reach, lows = [], [], [], []
        for seed_dir in sorted((HERE / folder).glob("seed*")):
            steps, smooth = load(seed_dir / "monitor.monitor.csv")
            curves.append(np.interp(GRID, steps, smooth))
            hit = np.argmax(smooth >= THRESH) if (smooth >= THRESH).any() else None
            reach.append(steps[hit] if hit is not None else np.nan)
            lows.append(smooth[hit:].min() if hit is not None else np.nan)
            model = PPO.load(seed_dir / "model.zip", device="cpu")
            env = Monitor(gym.make("CartPole-v1"))
            mean_r, _ = evaluate_policy(model, env, n_eval_episodes=20, deterministic=True)
            evals.append(mean_r)
            env.close()
        curves = np.array(curves)
        line, = ax.plot(GRID, curves.mean(0), linewidth=2, label=name)
        ax.fill_between(GRID, curves.min(0), curves.max(0), color=line.get_color(), alpha=0.15)
        rows.append((name, evals, reach, lows))

    ax.axhline(500, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("환경 스텝")
    ax.set_ylabel("에피소드 보상 (20 에피소드 이동평균)")
    ax.set_title("PPO clip_range 비교 (CartPole-v1, 시드 3개)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "compare_clip.png", dpi=150)

    print(f"{'조건':16s} | {'평가 보상 (시드 0/1/2)':24s} | {'처음 450 도달 스텝':22s} | 450 도달 후 최저점")
    for name, evals, reach, lows in rows:
        e = " / ".join(f"{v:.0f}" for v in evals)
        r = " / ".join("-" if np.isnan(v) else f"{v/1000:.0f}k" for v in reach)
        lo = " / ".join("-" if np.isnan(v) else f"{v:.0f}" for v in lows)
        print(f"{name:16s} | {e:24s} | {r:22s} | {lo}")
    print("저장: compare_clip.png")


if __name__ == "__main__":
    main()

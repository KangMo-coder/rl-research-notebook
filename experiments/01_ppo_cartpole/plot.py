"""runs/seed*/monitor.csv를 읽어 학습곡선(스텝 대비 에피소드 보상)을 그린다.

- 연한 선: 시드별 이동평균
- 진한 선: 시드 평균, 음영: 시드 간 최소~최대 범위
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
RUNS = HERE / "runs"
from matplotlib import font_manager

# 한글 폰트: Windows는 맑은 고딕, 서버(Linux)는 나눔고딕이 있으면 사용
for _font in ("Malgun Gothic", "NanumGothic"):
    if any(f.name == _font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False


def load(csv: Path, window: int = 20) -> pd.DataFrame:
    df = pd.read_csv(csv, skiprows=1)  # 첫 줄은 메타데이터(JSON)
    df["timesteps"] = df["l"].cumsum()  # 에피소드 길이를 누적하면 '지금까지 진행한 스텝 수'
    df["smooth"] = df["r"].rolling(window, min_periods=1).mean()
    return df


def main():
    csvs = sorted(RUNS.glob("seed*/monitor.monitor.csv"))
    grid = np.linspace(0, min(load(c)["timesteps"].max() for c in csvs), 200)
    curves = []
    fig, ax = plt.subplots(figsize=(7, 4))
    for c in csvs:
        df = load(c)
        y = np.interp(grid, df["timesteps"], df["smooth"])
        curves.append(y)
        ax.plot(grid, y, alpha=0.35, linewidth=1, label=c.parent.name)
    curves = np.array(curves)
    ax.plot(grid, curves.mean(0), color="black", linewidth=2, label="시드 평균")
    ax.fill_between(grid, curves.min(0), curves.max(0), color="gray", alpha=0.15)
    ax.axhline(500, color="red", linestyle="--", linewidth=1, label="최대 보상 500")
    ax.set_xlabel("환경 스텝")
    ax.set_ylabel("에피소드 보상 (20 에피소드 이동평균)")
    ax.set_title("PPO on CartPole-v1")
    ax.legend(loc="lower right", fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = HERE / "learning_curve.png"
    fig.savefig(out, dpi=150)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()

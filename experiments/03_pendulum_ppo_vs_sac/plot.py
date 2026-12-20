"""PPO vs SAC 학습곡선 + 요약표

- 환경이 여러 개(ppo_tuned는 4개)면 monitor 파일도 여러 개 → 끝난 시각(t) 순으로 합쳐서
  '전체 환경 스텝' 기준으로 다시 센다.
- 요약: 평가 보상, 이동평균이 처음 -300을 넘은 스텝(빨리 배운 정도), 학습 시간(초)
"""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import font_manager

for _font in ("Malgun Gothic", "NanumGothic"):
    if any(f.name == _font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
CONDITIONS = [("SAC (기본값)", "sac"), ("PPO (기본값)", "ppo"), ("PPO (RL Zoo 튜닝값)", "ppo_tuned")]
GRID = np.linspace(0, 100_000, 300)
THRESH = -300
WINDOW = 10


def load_run(run_dir: Path):
    frames = [pd.read_csv(f, skiprows=1) for f in sorted(run_dir.glob("*.monitor.csv"))]
    df = pd.concat(frames).sort_values("t")
    steps = df["l"].cumsum().to_numpy()
    smooth = df["r"].rolling(WINDOW, min_periods=1).mean().to_numpy()
    return steps, smooth


def read_result(run_dir: Path):
    vals = dict(line.split() for line in (run_dir / "result.txt").read_text().splitlines())
    return float(vals["eval_mean"]), float(vals["wall_sec"])


def main():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    print(f"{'조건':22s} | {'평가 보상 (시드 0/1/2)':26s} | {'처음 -300 도달':18s} | 학습 시간(초)")
    for name, key in CONDITIONS:
        runs = sorted((HERE / "runs" / key).glob("seed*"))
        if not runs:
            continue
        curves, evals, reach, walls = [], [], [], []
        for r in runs:
            steps, smooth = load_run(r)
            curves.append(np.interp(GRID, steps, smooth, right=np.nan))
            ok = smooth >= THRESH
            reach.append(steps[np.argmax(ok)] if ok.any() else np.nan)
            e, w = read_result(r)
            evals.append(e)
            walls.append(w)
        curves = np.array(curves)
        line, = ax.plot(GRID, np.nanmean(curves, 0), linewidth=2, label=name)
        ax.fill_between(GRID, np.nanmin(curves, 0), np.nanmax(curves, 0), color=line.get_color(), alpha=0.15)
        ev = " / ".join(f"{v:.0f}" for v in evals)
        rc = " / ".join("-" if np.isnan(v) else f"{v / 1000:.0f}k" for v in reach)
        wl = " / ".join(f"{v:.0f}" for v in walls)
        print(f"{name:22s} | {ev:26s} | {rc:18s} | {wl}")
    ax.axhline(THRESH, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("환경 스텝")
    ax.set_ylabel(f"에피소드 보상 ({WINDOW} 에피소드 이동평균)")
    ax.set_title("Pendulum-v1: PPO vs SAC (시드 3개, 높을수록 좋음)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(HERE / "ppo_vs_sac.png", dpi=150)
    print("저장: ppo_vs_sac.png")


if __name__ == "__main__":
    main()

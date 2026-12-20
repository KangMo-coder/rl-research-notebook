"""여러 실험 조건의 학습곡선을 한 그래프에 겹쳐 그린다.

조건마다: 시드별 곡선을 같은 스텝 격자에 맞춘 뒤 → 평균(선) + 최소~최대(음영)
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
EXP01 = HERE.parent / "01_ppo_cartpole"

# (그래프 이름, 시드별 monitor.csv 경로 패턴의 기준 폴더, 파일 패턴)
CONDITIONS = [
    ("기준: 각속도 보임 (실습 01)", EXP01 / "runs", "seed*/monitor.monitor.csv"),
    ("각속도 가림, k=1 (쌓지 않음)", HERE / "runs/mask3_stack1", "seed*/0.monitor.csv"),
    ("각속도 가림, k=2", HERE / "runs/mask3_stack2", "seed*/0.monitor.csv"),
    ("각속도 가림, k=4", HERE / "runs/mask3_stack4", "seed*/0.monitor.csv"),
]
GRID = np.linspace(0, 200_000, 300)


def load_curve(csv: Path, window: int = 20):
    df = pd.read_csv(csv, skiprows=1)
    steps = df["l"].cumsum().to_numpy()
    smooth = df["r"].rolling(window, min_periods=1).mean().to_numpy()
    # 실습 01처럼 학습을 더 짧게 한 경우, 끝난 뒤 구간은 NaN으로 둔다
    return np.interp(GRID, steps, smooth, right=np.nan)


def main():
    fig, ax = plt.subplots(figsize=(8, 4.5))
    for name, base, pattern in CONDITIONS:
        csvs = sorted(base.glob(pattern))
        if not csvs:
            print(f"(건너뜀: {name} — 결과 없음)")
            continue
        curves = np.array([load_curve(c) for c in csvs])
        mean = np.nanmean(curves, 0)
        line, = ax.plot(GRID, mean, linewidth=2, label=f"{name} (시드 {len(csvs)}개 평균)")
        ax.fill_between(GRID, np.nanmin(curves, 0), np.nanmax(curves, 0), color=line.get_color(), alpha=0.15)
    ax.axhline(500, color="red", linestyle="--", linewidth=1)
    ax.set_xlabel("환경 스텝")
    ax.set_ylabel("에피소드 보상 (20 에피소드 이동평균)")
    ax.set_title("막대 각속도 없이 학습하기: 최근 관측을 몇 개 쌓아야 할까?")
    ax.legend(fontsize=8, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = HERE / "learning_curves_compare.png"
    fig.savefig(out, dpi=150)
    print(f"저장: {out}")


if __name__ == "__main__":
    main()

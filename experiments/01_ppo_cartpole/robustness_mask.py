"""실습 01-b: 관측값 하나를 가렸을 때(센서 고장) 학습된 정책이 얼마나 버티는가

- 이미 학습된 모델(runs/seed*/model.zip)은 그대로 쓰고, 평가할 때만 관측값 1개를 0으로 바꾼다.
- 조건마다 시드 3개 × 에피소드 20개를 평가한다.
- 에피소드가 왜 끝났는지(막대 각도 초과 / 카트 위치 초과 / 500스텝 성공)도 같이 센다.
- 상상을 돕기 위해 조건마다 에피소드 1개의 카트 위치·막대 각도 변화를 그래프로 저장한다.

실행:
    python robustness_mask.py
"""

import json
from pathlib import Path

import gymnasium as gym
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from stable_baselines3 import PPO

for _font in ("Malgun Gothic", "NanumGothic"):
    if any(f.name == _font for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _font
        break
plt.rcParams["axes.unicode_minus"] = False

HERE = Path(__file__).resolve().parent
OBS_NAMES = ["카트 위치", "카트 속도", "막대 각도", "막대 각속도"]
CONDITIONS = [("가림 없음", None)] + [(f"{n} 가림", i) for i, n in enumerate(OBS_NAMES)]
ANGLE_LIMIT = 12 * 2 * np.pi / 360  # CartPole-v1 실패 기준: ±12도
POS_LIMIT = 2.4                      # 실패 기준: 카트 위치 ±2.4
N_EPISODES = 20


class MaskObs(gym.ObservationWrapper):
    """관측값 중 index 번째를 항상 0으로 바꿔서 정책에 넘긴다 (= 그 센서 고장)."""

    def __init__(self, env, index):
        super().__init__(env)
        self.index = index

    def observation(self, obs):
        obs = obs.copy()
        if self.index is not None:
            obs[self.index] = 0.0
        return obs


def run_episode(model, index, seed):
    env = MaskObs(gym.make("CartPole-v1"), index)
    obs, _ = env.reset(seed=seed)
    true_states = []  # 정책은 못 보더라도 '실제' 상태는 기록해 둔다
    done = False
    steps = 0
    while not done:
        action, _ = model.predict(obs, deterministic=True)
        obs, _, terminated, truncated, _ = env.step(action)
        true_states.append(env.unwrapped.state.copy())
        steps += 1
        done = terminated or truncated
    x, _, theta, _ = env.unwrapped.state
    if truncated and not terminated:
        reason = "성공(500)"
    elif abs(theta) > ANGLE_LIMIT:
        reason = "막대 넘어짐"
    elif abs(x) > POS_LIMIT:
        reason = "레일 이탈"
    else:
        reason = "기타"
    env.close()
    return steps, reason, np.array(true_states)


def main():
    models = [PPO.load(p, device="cpu") for p in sorted(HERE.glob("runs/seed*/model.zip"))]
    print(f"모델 {len(models)}개 로드")
    summary, traces = {}, {}
    for name, index in CONDITIONS:
        rewards, reasons = [], {}
        for m_i, model in enumerate(models):
            for ep in range(N_EPISODES):
                steps, reason, states = run_episode(model, index, seed=1000 + ep)
                rewards.append(steps)
                reasons[reason] = reasons.get(reason, 0) + 1
                if m_i == 0 and ep == 0:
                    traces[name] = states
        summary[name] = {"mean": float(np.mean(rewards)), "std": float(np.std(rewards)), "reasons": reasons}
        print(f"{name:12s} 평균 {np.mean(rewards):6.1f} ± {np.std(rewards):5.1f}   종료 이유: {reasons}")

    (HERE / "robustness_mask.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    # 그림 1: 조건별 평균 보상 막대그래프
    fig, ax = plt.subplots(figsize=(7, 3.8))
    names = list(summary)
    means = [summary[n]["mean"] for n in names]
    stds = [summary[n]["std"] for n in names]
    ax.bar(names, means, yerr=stds, capsize=4, color=["#4a7"] + ["#79c"] * 4)
    ax.axhline(500, color="red", linestyle="--", linewidth=1)
    ax.set_ylabel("평균 보상 (버틴 스텝 수)")
    ax.set_title(f"관측값 하나를 가렸을 때 (시드 {len(models)}개 × {N_EPISODES} 에피소드)")
    ax.set_ylim(0, 540)
    for i, m in enumerate(means):
        ax.text(i, m + 12, f"{m:.0f}", ha="center", fontsize=9)
    fig.tight_layout()
    fig.savefig(HERE / "robustness_mask_bar.png", dpi=150)

    # 그림 2: 조건별 에피소드 1개의 실제 카트 위치·막대 각도 변화 (어떻게 실패하는지 보기)
    fig, axes = plt.subplots(2, 1, figsize=(8, 6), sharex=True)
    for name, s in traces.items():
        axes[0].plot(s[:, 0], label=name)
        axes[1].plot(np.degrees(s[:, 2]), label=name)
    for ax, lim, lab in [(axes[0], POS_LIMIT, "카트 위치"), (axes[1], 12, "막대 각도 (도)")]:
        ax.axhline(lim, color="red", linestyle="--", linewidth=0.8)
        ax.axhline(-lim, color="red", linestyle="--", linewidth=0.8)
        ax.set_ylabel(lab)
        ax.grid(alpha=0.3)
    axes[1].set_xlabel("스텝")
    axes[0].set_title("실제 상태 변화 (빨간 점선을 넘으면 실패)")
    axes[0].legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(HERE / "robustness_mask_trace.png", dpi=150)
    print("저장: robustness_mask.json, robustness_mask_bar.png, robustness_mask_trace.png")


if __name__ == "__main__":
    main()

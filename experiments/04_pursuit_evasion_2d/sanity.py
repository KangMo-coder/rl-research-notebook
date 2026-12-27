"""환경 검증 + 난이도 확인

1) gym 규약 검사 (SB3 check_env)
2) 기하 함수 단위 테스트 (시야선, clearance)
3) 규칙 기반 회피자 3종으로 결과 분포 보기 — 학습 전에 "너무 쉽거나 너무 어렵지 않은가" 확인
     random   : 무작위 행동
     straight : 목표로 곧장 (장애물 무시)
     apf      : 목표 인력 + 장애물 척력 (APF). 추격자는 무시한다
   기대: straight/apf가 대부분 잡히면 추격자가 충분히 위협적이다.
         그래도 일부 성공이 있어야 학습할 여지가 있다.
4) 몇 에피소드를 그림으로 저장 (sanity_episodes.png)

실행: python sanity.py --episodes 300
"""

import argparse
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from stable_baselines3.common.env_checker import check_env

from pe_env import PursuitEvasion2D

HERE = Path(__file__).resolve().parent
for f in ["Malgun Gothic", "NanumGothic"]:
    try:
        matplotlib.font_manager.findfont(f, fallback_to_default=False)
        plt.rcParams["font.family"] = f
        break
    except Exception:
        pass
plt.rcParams["axes.unicode_minus"] = False


def unit_tests():
    env = PursuitEvasion2D()
    env.reset(seed=0)
    env.obs_c = np.array([[5.0, 5.0]])
    env.obs_r = np.array([1.0])
    assert not env.line_of_sight(np.array([2.0, 5.0]), np.array([8.0, 5.0])), "원을 관통하는 선은 막혀야 함"
    assert env.line_of_sight(np.array([2.0, 7.0]), np.array([8.0, 7.0])), "원 위를 지나는 선은 열려야 함"
    assert env.line_of_sight(np.array([2.0, 5.0]), np.array([3.0, 5.0])), "원에 닿기 전에 끝나는 선분은 열려야 함"
    assert abs(env.clearance(np.array([7.0, 5.0])) - 1.0) < 1e-9
    assert env.clearance(np.array([5.5, 5.0])) < 0
    rays = env._rays(np.array([2.0, 5.0]))
    assert abs(rays[0] - 2.0) < 1e-6, rays[0]          # +x 방향 광선은 원 표면(4,5)까지 2
    for occ in (True, False):  # 원 뒤에 숨은 회피자: 시야 차단을 끄면 추격자에게 보인다
        e = PursuitEvasion2D(occlusion=occ)
        e.reset(seed=0)
        e.obs_c, e.obs_r = np.array([[5.0, 5.0]]), np.array([1.0])
        e.p_e, e.p_p = np.array([2.0, 5.0]), np.array([8.0, 5.0])
        e._update_los()
        assert not e.open and e.los == (not occ)
    print("기하 단위 테스트 통과")


def policy(name, env, rng):
    if name == "random":
        return rng.uniform(-1, 1, 2)
    to_goal = env.goal - env.p_e
    to_goal = to_goal / (np.linalg.norm(to_goal) + 1e-9)
    if name == "straight":
        return to_goal
    if name == "apf":
        rep = np.zeros(2)
        for c, r in zip(env.obs_c, env.obs_r):
            v = env.p_e - c
            d = np.linalg.norm(v) - r
            if d < 1.5:
                rep += v / np.linalg.norm(v) * (1.5 - d) / max(d, 0.05)
        a = to_goal + 0.5 * rep
        return a / (np.linalg.norm(a) + 1e-9)
    if name == "apf_p":
        return apf_pursuer(env, *APF_P)
    raise ValueError(name)


APF_P = (0.3, 2.0)  # (추격자 척력 세기, 작용 거리). tune_apf.py로 점검용 맵에서 고른 값


def apf_pursuer(env, gain, reach):
    """APF + 추격자 척력. 추격자 위치를 쓰므로 PPO와 정보 조건이 더 비슷하다."""
    a = policy("apf", env, None)
    v = env.p_e - env.p_p
    d = np.linalg.norm(v)
    if d < reach:
        a = a + gain * v / max(d, 1e-9) * (reach - d) / max(d, 0.05)
    return a / (np.linalg.norm(a) + 1e-9)


def run(name, episodes, seed0=1000, ratio=(1.2, 1.5)):
    env = PursuitEvasion2D(speed_ratio=ratio)
    rng = np.random.default_rng(0)
    outcomes, los_frac, costs, lengths, trajs = Counter(), [], [], [], []
    for ep in range(episodes):
        env.reset(seed=seed0 + ep)
        tr = {"e": [env.p_e.copy()], "p": [env.p_p.copy()], "los": [env.los],
              "obs": (env.obs_c.copy(), env.obs_r.copy()), "goal": env.goal.copy()}
        done, n_los, c_sum, t = False, 0, 0.0, 0
        while not done:
            _, _, term, trunc, info = env.step(policy(name, env, rng))
            done = term or trunc
            n_los += info["los"]
            c_sum += info["cost"]
            t += 1
            tr["e"].append(env.p_e.copy()); tr["p"].append(env.p_p.copy()); tr["los"].append(info["los"])
        tr["outcome"] = info["outcome"]
        outcomes[info["outcome"]] += 1
        los_frac.append(n_los / t); costs.append(c_sum); lengths.append(t)
        if ep < 4:
            trajs.append(tr)
    pct = {k: f"{100 * v / episodes:.0f}%" for k, v in sorted(outcomes.items())}
    print(f"{name:9s} 결과 {pct}  | 노출 비율 {np.mean(los_frac):.2f}  누적 비용 {np.mean(costs):.2f}  길이 {np.mean(lengths):.0f}")
    return trajs


def draw(ax, tr, title):
    for c, r in zip(*tr["obs"]):
        ax.add_patch(plt.Circle(c, r, color="0.6"))
    e, p = np.array(tr["e"]), np.array(tr["p"])
    los = np.array(tr["los"])
    ax.plot(p[:, 0], p[:, 1], "-", color="tab:red", lw=1.2, label="추격자")
    ax.plot(e[:, 0], e[:, 1], "-", color="tab:blue", lw=1.2, label="회피자")
    ax.scatter(e[~los, 0], e[~los, 1], s=6, color="tab:green", zorder=3, label="시야선 끊김")
    ax.plot(*e[0], "bo"); ax.plot(*p[0], "ro")
    ax.add_patch(plt.Circle(tr["goal"], 0.5, fill=False, color="tab:blue", ls="--"))
    ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.set_aspect("equal")
    ax.set_title(f"{title} → {tr['outcome']}", fontsize=9)
    ax.set_xticks([]); ax.set_yticks([])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--ratio", type=float, nargs=2, default=[1.2, 1.5], help="추격자/회피자 속도비 범위")
    args = ap.parse_args()
    ratio = tuple(args.ratio)
    print("속도비", ratio)

    check_env(PursuitEvasion2D(), warn=True)
    print("check_env 통과")
    unit_tests()

    all_trajs = {name: run(name, args.episodes, ratio=ratio) for name in ["random", "straight", "apf"]}

    fig, axes = plt.subplots(3, 4, figsize=(12, 9))
    for row, (name, trajs) in enumerate(all_trajs.items()):
        for col, tr in enumerate(trajs):
            draw(axes[row, col], tr, name)
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    fig.savefig(HERE / "sanity_episodes.png", dpi=110)
    print("저장:", HERE / "sanity_episodes.png")

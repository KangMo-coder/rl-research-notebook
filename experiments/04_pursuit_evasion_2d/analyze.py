"""APF와 PPO를 같은 평가 맵에서 비교하고, 성공 에피소드를 그림으로 저장한다.

- 결과 비율, 노출 비율, 누적 비용 (전체 / 목표 도달 에피소드만)
- 추격자가 '외삽'을 실제로 쓰는지:
    never_seen  : 아직 한 번도 못 봐서 회피자 출발 위치로 가는 스텝
    extrapolate : 봤다가 놓쳐서 마지막 위치+속도로 추정하는 스텝

실행: python analyze.py --episodes 200 --run runs/ppo_2m
"""

import argparse
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from pe_env import PursuitEvasion2D
from sanity import draw, plt, policy

HERE = Path(__file__).resolve().parent
SEED0 = 100_000  # train.py의 evaluate와 같은 평가 맵


def rollout(act, seed, **env_kw):
    env = PursuitEvasion2D(**env_kw)
    obs, info = env.reset(seed=seed)
    tr = {"e": [env.p_e.copy()], "p": [env.p_p.copy()], "los": [env.los],
          "obs": (env.obs_c.copy(), env.obs_r.copy()), "goal": env.goal.copy(), "seed": seed}
    seen, modes, done, min_clear = env.los, Counter(), False, np.inf
    while not done:
        modes["pursue" if env.los else ("extrapolate" if seen else "never_seen")] += 1
        obs, _, term, trunc, info = env.step(act(env, obs))
        seen = seen or env.los
        done = term or trunc
        min_clear = min(min_clear, info["clearance"])
        tr["e"].append(env.p_e.copy()); tr["p"].append(env.p_p.copy()); tr["los"].append(info["los"])
    tr.update(outcome=info["outcome"], cost=info["ep_cost"], los_frac=info["ep_los_frac"], open_frac=info["ep_open_frac"],
              length=env.t, modes=modes, min_clear=min_clear, ratio=env.v_p / env.v_e,
              relost=modes["extrapolate"] > 0)
    return tr


def summarize(name, trs):
    n = len(trs)
    out = Counter(t["outcome"] for t in trs)
    print(f"\n[{name}] n={n} " + "  ".join(f"{k} {v / n:.1%}" for k, v in sorted(out.items())))
    for label, sel in [("전체", trs), ("성공만", [t for t in trs if t["outcome"] == "goal"])]:
        if not sel:
            continue
        m = lambda k: np.mean([t[k] for t in sel])
        tot = sum((t["modes"] for t in sel), Counter())
        s = sum(tot.values())
        print(f"  {label:4s} 노출 {m('los_frac'):.2f}  비용 {m('cost'):.2f}  스텝당 비용 {sum(t['cost'] for t in sel) / s:.4f}"
              f"  최소여유 {m('min_clear'):.2f}  길이 {m('length'):.0f}  속도비 {m('ratio'):.2f}"
              f"  | 추격 {tot['pursue'] / s:.0%} 미발견 {tot['never_seen'] / s:.0%} 외삽 {tot['extrapolate'] / s:.0%}"
              f"  봤다가 놓친 에피소드 {m('relost'):.0%}")


def figure(trs, path, title):
    trs = [t for t in trs if t["outcome"] == "goal"][:8]
    if not trs:
        print(title, "성공 에피소드 없음")
        return
    fig, axes = plt.subplots(2, 4, figsize=(13, 6.8))
    for ax in axes.ravel():
        ax.axis("off")
    for ax, t in zip(axes.ravel(), trs):
        ax.axis("on")
        draw(ax, t, f"맵 {t['seed'] - SEED0} (속도비 {t['ratio']:.2f}, {t['length']}스텝)")
    axes[0, 0].legend(fontsize=7, loc="lower left")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    print("저장:", path)


def evaluate_one(job):
    """정책 하나를 모든 평가 맵에서 돌린다 (프로세스 하나가 맡는 일)."""
    model_path, episodes = job
    torch.set_num_threads(1)
    if isinstance(model_path, str):  # 규칙 기반 정책 이름
        act = lambda env, obs: policy(model_path, env, None)
    else:
        model = PPO.load(model_path, device="cpu")
        act = lambda env, obs: model.predict(obs, deterministic=True)[0]
    return [rollout(act, s) for s in range(SEED0, SEED0 + episodes)]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=200)
    ap.add_argument("--run", default="runs/ppo")
    args = ap.parse_args()
    run = HERE / args.run
    figs = HERE / "figures"
    figs.mkdir(exist_ok=True)

    jobs = [("apf", args.episodes), ("apf_p", args.episodes)] + [(run / f"seed{k}" / "model", args.episodes) for k in range(3)]
    with Pool(5) as pool:
        apf, apf_p, *ppo = pool.map(evaluate_one, jobs)

    summarize("apf", apf)
    summarize("apf_p (추격자도 피함)", apf_p)
    for k, trs in enumerate(ppo):
        summarize(f"ppo seed{k}", trs)
    if args.episodes >= 200:  # 짧은 점검 실행이 그림을 덮어쓰지 않도록
        figure(apf, figs / "success_apf.png", "APF 회피자: 목표에 도달한 에피소드")
        figure(ppo[0], figs / f"success_{run.name}.png", "PPO 회피자(시드 0): 목표에 도달한 에피소드")

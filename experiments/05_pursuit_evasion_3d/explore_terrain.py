"""지형이 시야를 충분히 가리는지 후보를 비교한다 (학습 전에, 지형의 기하만 보고 고른다).

고르는 기준 (결과를 보기 전에 정함)
  1. 골짜기로 돌아가는 valley 회피자의 열린 비율이 2D 환경의 APF 회피자(0.53)와 비슷할 것
  2. 90%가 넘는 땅이 경사 60도 이하일 것 (절벽뿐인 지형 방지)
  3. valley 회피자의 충돌이 10% 이하일 것
처음에는 low 회피자로 쟀으나 능선 꼭대기를 타고 넘어 12개 모두 0.65 이상이었다. 2D 회피자는 장애물을 돌아가야
했으므로, 같은 뜻이 되도록 재는 회피자를 valley로 바꿨다 (기준 수치는 그대로).
"""
import sys

import numpy as np

from baselines import Valley, summary
from pe3d_env import rollout
from terrain import make_hills


CAND = [dict(sigma=w, height=h, n_hills=n) for w, h, n in [
    ((12, 25), (35, 60), (10, 16)), ((12, 25), (50, 60), (10, 16)), ((10, 20), (50, 60), (10, 16)),
    ((10, 16), (50, 60), (10, 16)), ((9, 14), (50, 60), (10, 16)), ((10, 20), (50, 60), (14, 20))]]
if __name__ == "__main__":
    c, maps = CAND[int(sys.argv[1])], list(range(1000, 1200))
    H = np.stack([make_hills(np.random.default_rng(s), 200, 101, **c) for s in range(50)])
    g = np.hypot(*np.gradient(H, 2.0, axis=(1, 2)))
    s, off = (summary(rollout(Valley(), maps, terrain_kw=c, occlusion=o)) for o in (True, False))
    print(f"폭{c['sigma']} 높이{c['height']} n{c['n_hills']} | 60도 이하 {np.mean(g < 1.732):.0%} | 열린 {s['ep_open_frac']:.2f} 목표 {s['goal']:.0%}"
          f" 포획 {s['capture']:.0%} 충돌 {s['collision']:.0%} 비용 {s['ep_cost']:.2f} | 항상 보이면 목표 {off['goal']:.0%}")

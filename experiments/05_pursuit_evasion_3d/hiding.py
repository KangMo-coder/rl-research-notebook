"""숨기 지표: 갈 수 있는 방향 중 추격자에게 덜 보이는 쪽을 고르는가.

매 스텝, 목표 방향에서 ±67.5도 안의 방향들을 후보로 놓고 (look_ahead로 잰 노출, 두 높이의 평균)
    숨는 선택 = 후보들의 평균 노출 − 실제로 고른 방향의 노출
을 잰다. 0이면 노출을 따지지 않은 것이고, 클수록 덜 보이는 쪽을 골랐다. 후보들의 노출이 모두 같은 스텝은
고를 것이 없으므로 뺀다. 고른 방향이 후보 밖(뒤로 돌아감)이어도 그 방향의 노출을 쓴다.
낮은 길로 가다 우연히 가려지는 만큼은 0이 아닐 수 있으므로 '노출 항을 뺀 hider'와 비교해서 읽는다.
"""
import numpy as np

from pe3d_env import LOOK, PursuitEvasion3D


def hiding(policy, map_seeds, **env_kw):
    """맵마다 숨는 선택의 평균 (고를 것이 없던 맵은 nan)."""
    env = PursuitEvasion3D(len(map_seeds), **env_kw)
    obs = env.reset(map_seeds)
    N = len(map_seeds)
    alive, tot, cnt = np.ones(N, bool), np.zeros(N), np.zeros(N)
    while alive.any():
        act = policy(obs, env)
        r = np.nonzero(alive)[0]
        vis = env.look_ahead(rows=r)[1].mean(-1)                       # (r, 16)
        g = (env.goal - env.p_e)[r, :2]
        g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-9)
        cand = g @ LOOK.T > np.cos(np.radians(67.6))
        lo, hi = np.where(cand, vis, 9).min(1), np.where(cand, vis, -9).max(1)
        pick = vis[np.arange(len(r)), (act[r, :2] @ LOOK.T).argmax(1)]
        ok = hi > lo
        tot[r] += ok * ((vis * cand).sum(1) / cand.sum(1) - pick)
        cnt[r] += ok
        obs, _, done, _ = env.step(act)
        alive &= ~done
    return np.where(cnt > 0, tot / np.maximum(cnt, 1), np.nan)

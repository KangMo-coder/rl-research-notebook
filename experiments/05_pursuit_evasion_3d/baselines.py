"""규칙 기반 회피자로 난이도 점검: 학습 전에 너무 쉽거나 어렵지 않은지, 높이 선택이 의미가 있는지 본다.

    straight   목표로 곧장 (지형 무시)
    high       높이 70 m로 올라가 직진한 뒤 내려온다
    low        지면 위 15 m를 유지하며 직진 (추격자 무시)
    low+avoid  low에 추격자를 피하는 힘을 더한다
    valley     높은 땅을 피해 골짜기로 돌아가며 지면 위 15 m를 유지한다 (추격자 무시, 경로는 지도를 다 아는 상태에서 계산)

실행: python baselines.py --episodes 300
"""
import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

from pe3d_env import rollout

HERE = Path(__file__).resolve().parent


def _go(env, z_des, xy):
    n = np.linalg.norm(xy, axis=1, keepdims=True)
    vz = np.clip((z_des - env.p_e[:, 2]) / (4.0 * 0.6), -1, 1)
    return np.concatenate([xy / np.maximum(n, 1e-9), vz[:, None]], 1)


def straight(obs, env):
    d = env.goal - env.p_e
    return np.concatenate([d[:, :2], d[:, 2:] * 10 / 4], 1) / np.linalg.norm(d[:, :2], axis=1, keepdims=True)


def high(obs, env):
    d = env.goal - env.p_e
    near = np.linalg.norm(d[:, :2], axis=1) < 8
    z = np.where(near, env.goal[:, 2], 70.0)
    a = _go(env, z, d[:, :2])
    a[:, :2] *= np.where(near, 0.2, np.where(env.p_e[:, 2] < env.p_e[:, 2] * 0 + 45, 0.3, 1.0))[:, None]
    return a


def _low_z(env, xy, agl=15.0):
    u = xy / np.maximum(np.linalg.norm(xy, axis=1, keepdims=True), 1e-9)
    s = np.linspace(0, 25, 9)[None, :, None]
    return env.terrain.height(env.p_e[:, None, :2] + s * u[:, None]).max(1) + agl


def low(obs, env):
    d = env.goal - env.p_e
    return _go(env, _low_z(env, d[:, :2]), d[:, :2])


def low_avoid(obs, env, gain=1.5, reach=80.0):
    d = env.goal[:, :2] - env.p_e[:, :2]
    d = d / np.maximum(np.linalg.norm(d, axis=1, keepdims=True), 1e-9)
    w = env.p_e[:, :2] - env.p_p[:, :2]
    r = np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-9)
    xy = d + gain * w / r * np.clip(1 - r / reach, 0, 1)
    return _go(env, _low_z(env, xy), xy)


class Valley:
    """땅이 높을수록 지나가는 비용이 큰 지도에서 목표까지 가장 싼 길을 따라간다."""

    def __init__(self, weight=2.0, agl=15.0, res=4.0):
        self.w, self.agl, self.res, self.V, self.H = weight, agl, res, None, None

    def _plan(self, env):
        k = int(round(self.res / (env.size / (env.terrain.grid - 1))))
        c = 1.0 + self.w * (env.terrain.H[:, ::k, ::k] / 20.0) ** 2
        N, G = c.shape[0], c.shape[1]
        V = np.full((N, G + 2, G + 2), 1e9)
        g = np.rint(env.goal[:, :2] / self.res).astype(int)
        src = (np.arange(N), g[:, 0] + 1, g[:, 1] + 1)
        V[src] = 0.0
        for _ in range(4 * G):
            old = V[:, 1:-1, 1:-1].copy()
            for i, j in NB:
                V[:, 1:-1, 1:-1] = np.minimum(V[:, 1:-1, 1:-1], V[:, 1 + i:G + 1 + i, 1 + j:G + 1 + j] + c * np.hypot(i, j))
            V[src] = 0.0
            if np.array_equal(old, V[:, 1:-1, 1:-1]):
                break
        self.V = V

    def __call__(self, obs, env):
        if self.V is None:                      # 평가용: 첫 에피소드의 지도로 한 번만 계산한다
            self._plan(env)
        n = np.arange(env.num_envs)
        cell = np.rint(env.p_e[:, :2] / self.res).astype(int)
        for _ in range(3):                      # 세 칸 앞을 향한다
            v = np.stack([self.V[n, cell[:, 0] + 1 + i, cell[:, 1] + 1 + j] for i, j in NB], 1)
            cell = cell + np.array(NB)[v.argmin(1)]
        d = env.goal[:, :2] - env.p_e[:, :2]
        far = np.linalg.norm(d, axis=1) > 16
        xy = np.where(far[:, None], cell * self.res - env.p_e[:, :2], d)
        z = _low_z(env, xy, self.agl)
        a = _go(env, z, xy)
        a[:, :2] *= np.clip(1.0 - (z - env.p_e[:, 2] - 3.0) / 15.0, 0.15, 1.0)[:, None]   # 덜 올라갔으면 천천히
        return a


NB = [(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1) if i or j]
POLICIES = {"straight": straight, "high": high, "low": low, "low+avoid": low_avoid, "valley": None}


def summary(R):
    n = len(R)
    c = Counter(o["outcome"] for o in R)
    s = {k: c[k] / n for k in ("goal", "capture", "collision", "timeout")}
    s.update({k: float(np.mean([o[k] for o in R])) for k in ("ep_open_frac", "ep_cost", "ep_agl_mean", "length", "unseen", "wall_frac")})
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--episodes", type=int, default=300)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    seeds, out = list(range(1000, 1000 + a.episodes)), {}
    for tag, kw in {"빠른 추격자 1.2~1.5": {}, "느린 추격자 0.8~1.0": {"speed_ratio": (0.8, 1.0)},
                    "빠른 추격자, 항상 보임": {"occlusion": False}}.items():
        print(tag)
        for name, f in POLICIES.items():
            f = Valley() if name == "valley" else f
            s = out[f"{tag}|{name}"] = summary(rollout(f, seeds, **kw))
            print(f"  {name:10s} 목표 {s['goal']:.0%} 포획 {s['capture']:.0%} 충돌 {s['collision']:.0%} 시간초과 {s['timeout']:.0%}"
                  f" | 열린 비율 {s['ep_open_frac']:.2f} 비용 {s['ep_cost']:.2f} 지면 위 {s['ep_agl_mean']:.0f} m 길이 {s['length']:.0f}")
    if a.save:
        (HERE / "figures").mkdir(exist_ok=True)
        (HERE / "figures" / "baselines.json").write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
